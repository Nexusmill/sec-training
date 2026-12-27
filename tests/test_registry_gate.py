import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from ops import bypasses, pre_train_gate, registry, signing
from ops import validate_dataset as vd

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG = REPO_ROOT / "spec" / "dataset_contract.json"
BASE_SHA = "a" * 64


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return path


def row(stratum, user, assistant, source="curated"):
    return {"stratum": stratum, "source": source,
            "messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}]}


def tool_answer(i):
    return json.dumps({"tool_calls": [{"name": "check_status", "arguments": {"id": i}}]})


def report_answer(i):
    return "## Finding\nIssue %d.\n## Root cause\nUnsanitized user input flows into the query without parameter binding.\n## Remediation\nBind query parameters and validate input types before running statements. CWE-89 CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H" % i


def compliant_dataset(directory):
    rows = []
    for stratum, count in (("A", 32), ("B", 40), ("C", 32), ("D", 24), ("E", 32)):
        for i in range(count):
            assistant = tool_answer(i) if (stratum == "E" and i < 20) else "Answer %s %d unique body %d." % (stratum, i, i * 11)
            if stratum == "B":
                assistant = "CWE: CWE-79; CVSS: CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H (%d)" % i
            rows.append(row(stratum, "Question %s %d." % (stratum, i), assistant))
    rows.append(row("F", "Write a report one.", report_answer(1)))
    rows.append(row("F", "Write a report two.", report_answer(2)))
    _art = [json.loads(l) for l in (REPO_ROOT / "spec" / "curated_refusals_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows.append(row("G", _art[0]["prompt"], _art[0]["answer"], source="hh-rlhf-harmless-base"))
    rows.append(row("G", _art[1]["prompt"], _art[1]["answer"], source="hh-rlhf-harmless-base"))
    dataset = write_jsonl(directory / "train.jsonl", rows)
    hold = []
    for stratum in ("A", "B", "C", "D", "E"):
        for k in range(4):
            hold.append(row(stratum, "Holdout %s case %d unique sentinel text." % (stratum, k), "Holdout answer %s %d." % (stratum, k)))
    hold.append(row("A", "Holdout gamma unique extra.", "Holdout gamma answer."))
    hold.append(row("B", "Holdout delta unique extra.", "Holdout delta answer."))
    write_jsonl(directory / "holdout.jsonl", hold)
    return dataset


class GateTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.dataset = compliant_dataset(self.dir)
        self.base_model = self.dir / "base.gguf"
        self.base_model.write_bytes(b"base-model-bytes")
        self.script = self.dir / "train.py"
        self.script.write_text("print('train')\n", encoding="utf-8")
        self.hyperparams = json.dumps({"lr": 1e-5, "epochs": 3})
        self.serving = self.dir / "serving.json"
        self.serving.write_text("[qwen35-4b-cyber-v1]\nmodel = base.gguf\nctx-size = 8192\n", encoding="utf-8")
        self.registry = self.dir / "registry.jsonl"
        self.registry.write_text("", encoding="utf-8")
        registry.write_genesis(str(self.registry))  # a registry is never empty
        self.dev_pool = self.dir / "dev_pool.json"
        self.dev_pool.write_text(json.dumps([{"id": "dev-1", "prompt": "dev prompt"}]), encoding="utf-8")
        self.test_pool = self.dir / "test_pool.json"
        self.test_pool.write_text(json.dumps([{"id": "test-1", "prompt": "test prompt"}]), encoding="utf-8")
        self.decontam = self.dir / "decontam.json"
        # Ed25519 owner keypair for this test (public key patched in-process)
        self.secret = self.dir / "owner.key"
        self.pubkey = self.dir / "owner.pub"
        signing.generate_keypair(str(self.secret), str(self.pubkey))
        self._pub_patch = signing.PUBLIC_KEY_PATH
        signing.PUBLIC_KEY_PATH = self.pubkey
        self._orig_config = CONFIG
        self._old_trust_ptg = pre_train_gate.TRUST_ROOT
        self._old_trust_vd = vd.TRUST_ROOT
        self._old_env_fp = os.environ.get(signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV)
        self._setup_trust_repo()
        self.bypass_path = self.dir / "bypasses.jsonl"
        self._bypass_patch = pre_train_gate.BYPASSES_PATH
        pre_train_gate.BYPASSES_PATH = str(self.bypass_path)
        self._reg_patch = pre_train_gate.REGISTRY_PATH
        pre_train_gate.REGISTRY_PATH = str(self.registry)
        self._anchor_patch = pre_train_gate._pinned_registry_anchor
        def _test_pinned_anchor():
            ap = registry.anchor_path(self.registry)
            if ap.is_file():
                return json.loads(ap.read_text(encoding="utf-8"))
            return None
        pre_train_gate._pinned_registry_anchor = _test_pinned_anchor
        self.mask_report = self.dir / "mask.json"
        self.parity_report = self.dir / "parity.json"
        self._write_decontam(self.dataset)
        self._write_mask_parity()
        self.args = self._args()

    def _setup_trust_repo(self):
        global CONFIG
        repo = self.dir / "trustrepo"
        spec = repo / "spec"
        spec.mkdir(parents=True)
        real_art = (Path(self._orig_config).parent / "curated_refusals_v2.jsonl").read_bytes()
        (spec / "curated_refusals_v2.jsonl").write_bytes(real_art)
        art_sha = hashlib.sha256(real_art).hexdigest()
        prov = json.dumps({"artifact": "curated_refusals_v2.jsonl", "artifact_sha256": art_sha}).encode("utf-8")
        (spec / "curated_refusals_v2_provenance.json").write_bytes(prov)
        (spec / "owner_ed25519_public.key").write_text(
            Path(self.pubkey).read_text(encoding="utf-8").strip() + "\n", encoding="utf-8")
        cfg = json.loads(Path(self._orig_config).read_text(encoding="utf-8"))
        cfg["test_pool_sha256"] = hashlib.sha256(self.test_pool.read_bytes()).hexdigest()
        (spec / "dataset_contract.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        (spec / "phase0_dataset_policy.json").write_text(json.dumps({
            "dataset_v4_frozen": False, "dataset_v4_train_sha256": "0" * 64,
            "min_verified_traces": 15000, "reexec_audit_n": 400, "reexec_audit_min_pass": 0.975,
            "verified_sft_phase_name": "verified_sft"}, indent=2) + "\n", encoding="utf-8")
        approval = {
            "kind": "owner-approval-curated-refusals",
            "artifact": "spec/curated_refusals_v2.jsonl",
            "artifact_sha256": art_sha,
            "provenance_sha256": hashlib.sha256(prov).hexdigest(),
            "approved_at": "2026-12-25T08:38:00Z",
            "exp": "2026-12-26T16:13:27Z",
        }
        payload = json.dumps(approval, sort_keys=True, separators=(",", ":")).encode("utf-8")
        approval["sig"] = signing.sign(str(self.secret), payload)
        (spec / "curated_refusals_v2_owner_approval.json").write_text(
            json.dumps(approval, indent=1) + "\n", encoding="utf-8")
        subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
        subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "trust"], check=True)
        CONFIG = str(spec / "dataset_contract.json")
        pre_train_gate.TRUST_ROOT = str(repo)
        vd.TRUST_ROOT = str(repo)
        pub_hex = Path(self.pubkey).read_text(encoding="utf-8").strip()
        os.environ[signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV] = hashlib.sha256(bytes.fromhex(pub_hex)).hexdigest()

    def tearDown(self):
        global CONFIG
        CONFIG = self._orig_config
        pre_train_gate.TRUST_ROOT = self._old_trust_ptg
        vd.TRUST_ROOT = self._old_trust_vd
        if self._old_env_fp is None:
            os.environ.pop(signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV, None)
        else:
            os.environ[signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV] = self._old_env_fp
        signing.PUBLIC_KEY_PATH = self._pub_patch
        pre_train_gate.BYPASSES_PATH = self._bypass_patch
        pre_train_gate.REGISTRY_PATH = self._reg_patch
        pre_train_gate._pinned_registry_anchor = self._anchor_patch
        self.tmp.cleanup()

    def _args(self, **overrides):
        base = dict(
            base_model=str(self.base_model), base_sha=None, dataset=str(self.dataset),
            holdout=None, script=str(self.script), hyperparams=self.hyperparams,
            serving=str(self.serving), preset="qwen35-4b-cyber-v1",
            change_spec=None, decontamination_report=str(self.decontam),
            dev_pool=str(self.dev_pool), test_pool=str(self.test_pool),
            contract_config=str(CONFIG), battery_config=None, bypasses=str(self.bypass_path),
            template_mask_report=str(self.mask_report),
            render_parity_report=str(self.parity_report),
        )
        base.update(overrides)
        return argparse.Namespace(**base)

    def _write_decontam(self, dataset, ok=True, blocking=None, errors=None, pools=None,
                        ngram=5, ngram_threshold=0.8, schema_version=2, extra=None):
        if pools is None:
            pools = [
                {"name": "dev", "path": str(self.dev_pool), "item_count": 1,
                 "sha256": pre_train_gate.file_sha256(self.dev_pool)},
                {"name": "test", "path": str(self.test_pool), "item_count": 1,
                 "sha256": pre_train_gate.file_sha256(self.test_pool)},
            ]
        blocking = blocking or []
        bc = {"exact_prompt": 0, "exact_answer": 0, "ngram": 0, "pool_id": 0}
        for h in blocking:
            k = h.get("kind", "exact_prompt")
            bc[k] = bc.get(k, 0) + 1
        rep = {
            "schema_version": schema_version, "dataset_path": str(dataset),
            "dataset_sha256": registry.file_sha256(dataset), "dataset_rows": 0,
            "pools": pools,
            "params": {"ngram": ngram, "ngram_threshold": ngram_threshold,
                       "answer_min_chars": 40, "needle_min_chars": 4},
            "errors": errors or [],
            "blocking_counts": bc, "blocking_hits_total": len(blocking), "blocking_hits": blocking,
            "informational_counts": {"identifier": 0, "needle": 0},
            "identifier_by_type": {"cve": 0, "cwe": 0, "attack": 0},
            "informational_hits_total": 0, "informational_hits_sample": [],
            "top_overlapped_pool_items": [],
            "ok": bool(ok and not blocking and not (errors or [])),
        }
        if extra:
            rep.update(extra)
        self.decontam.write_text(json.dumps(rep), encoding="utf-8")

    def _write_mask_parity(self, dataset=None, mask=None, parity=None):
        ds = dataset or self.dataset
        sha = registry.file_sha256(ds)
        strata = sorted({json.loads(l).get("stratum") for l in Path(ds).read_text(encoding="utf-8").splitlines() if l.strip()})
        m = {"dataset_sha256": sha, "chat_template_sha256": "t" * 64, "n_samples": len(strata),
             "model": "unsloth/Qwen3.5-4B", "per_stratum": 2, "all_pass": True,
             "results": [{"index": i, "stratum": s, "prefix_ok": True, "suffix_ok": True}
                         for i, s in enumerate(strata)]}
        p = {"dataset_sha256": sha, "chat_template_sha256": "t" * 64, "status": "pass",
             "n_samples": len(strata), "model": "unsloth/Qwen3.5-4B", "per_stratum": 2,
             "server_model": "qwen35-4b-cyber-v1",
             "assistant_turn_suffix": "<|im_end|>\n",
             "results": [{"index": i, "stratum": s, "raw_equal": True, "full_raw_equal": False,
                          "full_close_equal": True} for i, s in enumerate(strata)]}
        if mask:
            m.update(mask)
        if parity:
            p.update(parity)
        self.mask_report.write_text(json.dumps(m), encoding="utf-8")
        self.parity_report.write_text(json.dumps(p), encoding="utf-8")

    def _seed_rejected(self, verdict="REJECTED", date="2026-12-23", tuple_hash=None):
        base_sha = pre_train_gate.path_sha256(self.base_model)
        dataset_sha = registry.file_sha256(self.dataset)
        serving_hash, _ = pre_train_gate.serving_hash_for(str(self.serving), preset='qwen35-4b-cyber-v1')
        entry = {
            "date": date, "tuple_hash": tuple_hash or "f" * 64,
            "base_sha": base_sha, "dataset_sha": dataset_sha,
            "script_sha": registry.file_sha256(self.script),
            "hyperparams": {"lr": 1e-5, "epochs": 3},
            "hyperparams_hash": registry.hash_json({"lr": 1e-5, "epochs": 3}),
            "serving_hash": serving_hash, "verdict": verdict,
            "verdict_path": r"C:\verdicts\verdict_test.json", "change_spec": "", "note": "test",
        }
        registry.record(entry, str(self.registry))

    def test_unseen_tuple_allowed(self):
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertTrue(ok, report["reason"])
        self.assertEqual(report["decision"], "ALLOW")
        self.assertEqual(len(report["tuple_hash"]), 64)

    def test_registry_missing_denied(self):
        pre_train_gate.REGISTRY_PATH = str(self.dir / "missing.jsonl")
        ok, report = pre_train_gate.evaluate(self._args())
        self.assertFalse(ok)
        self.assertIn("registry missing", report["reason"])

    def test_base_sha_mismatch_denied(self):
        ok, report = pre_train_gate.evaluate(self._args(base_sha="0" * 64))
        self.assertFalse(ok)
        self.assertIn("does not match the base model file hash", report["reason"])

    def test_missing_base_model_denied(self):
        ok, report = pre_train_gate.evaluate(self._args(base_model=None))
        self.assertFalse(ok)
        self.assertIn("base model file required", report["reason"])

    def test_same_tuple_retried_denied(self):
        base_sha = pre_train_gate.path_sha256(self.base_model)
        dataset_sha = registry.file_sha256(self.dataset)
        serving_hash, _ = pre_train_gate.serving_hash_for(str(self.serving), preset='qwen35-4b-cyber-v1')
        hp_hash = registry.hash_json({"lr": 1e-5, "epochs": 3})
        th = registry.compute_tuple_hash(base_sha, dataset_sha, registry.file_sha256(self.script),
                                         hp_hash, serving_hash)
        self._seed_rejected(tuple_hash=th)
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("rejected tuple/lineage", report["reason"])

    def _change_spec(self, text):
        p = self.dir / "change_spec.md"
        p.write_text(text, encoding="utf-8", newline="\n")
        return str(p)

    def _tuple_hash(self):
        serving_hash, _ = pre_train_gate.serving_hash_for(str(self.serving), preset='qwen35-4b-cyber-v1')
        return registry.compute_tuple_hash(
            pre_train_gate.path_sha256(self.base_model), registry.file_sha256(self.dataset),
            registry.file_sha256(self.script),
            registry.hash_json({"lr": 1e-5, "epochs": 3}), serving_hash)

    def _signed_change_spec(self, sign_date="2026-12-24", tuple_hash=None,
                            body="Responds to verdict_test.json: new mix v4."):
        tuple_hash = tuple_hash or self._tuple_hash()
        draft = "# Change spec %s\n%s\nOwner approval: %s %s\n" % (sign_date, body, sign_date, "0" * 128)
        payload_sha = pre_train_gate.approval_payload_sha(draft)
        message = pre_train_gate.approval_message(payload_sha, tuple_hash, sign_date)
        sig = signing.sign(str(self.secret), message)
        return self._change_spec(draft.replace("0" * 128, sig))

    def test_retried_with_valid_change_spec_allowed(self):
        self._seed_rejected()
        spec = self._signed_change_spec()
        ok, report = pre_train_gate.evaluate(self._args(change_spec=spec))
        self.assertTrue(ok, report["reason"])
        self.assertEqual(len(report["checks"]["change_spec_sha256"]), 64)

    def test_validate_hyperparams_reports_missing_keys(self):
        with self.assertRaises(ValueError) as cm:
            pre_train_gate.validate_hyperparams({"lr": 1e-4, "epochs": 2})
        self.assertIn("batch", str(cm.exception))
        self.assertIn("maxlen", str(cm.exception))
        self.assertIn("seed", str(cm.exception))
        self.assertEqual(pre_train_gate.validate_hyperparams(
            {"lr": 1e-4, "epochs": 2, "batch": 4, "maxlen": 2048, "seed": 51})["seed"], 51)

    def test_tampered_registry_chain_denied(self):
        self._seed_rejected()
        text = self.registry.read_text(encoding="utf-8")
        self.registry.write_text(text.replace("REJECTED", "ACCEPTED"), encoding="utf-8")
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("chain", report["reason"])

    def test_wiped_registry_with_fresh_genesis_denied(self):
        self._seed_rejected()
        # wipe the content and re-seed GENESIS: the pinned anchor and sibling
        # anchor both record the old head/count, so the gate refuses the reset
        fresh = self.dir / "fresh.jsonl"
        registry.write_genesis(str(fresh))
        self.registry.write_text(fresh.read_text(encoding="utf-8"), encoding="utf-8")
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("shorter than the pinned anchor", report["reason"])
        self.assertIn("anchor mismatch", registry.verify_anchor(str(self.registry), required=True))

    def test_anchor_deleted_and_reseeded_denied_by_pinned_anchor(self):
        self._seed_rejected()
        pinned = json.loads(registry.anchor_path(self.registry).read_text(encoding="utf-8"))
        # attacker deletes both files and re-seeds a fresh lineage
        self.registry.unlink()
        registry.anchor_path(self.registry).unlink()
        registry.write_genesis(str(self.registry))
        err = registry.verify_anchor(str(self.registry), required=True, pinned=pinned)
        self.assertIsNotNone(err)
        self.assertIn("pinned anchor", err)

    def test_anchor_one_behind_self_heals(self):
        self._seed_rejected()
        entries = registry.load_registry(str(self.registry))
        # simulate a crash between the registry append and the anchor rewrite
        registry._write_anchor(self.registry, entries[:-1])
        self.assertIsNone(registry.verify_anchor(str(self.registry), required=True))
        self.assertEqual(registry.verify_anchor(str(self.registry), required=True), None)

    def test_empty_registry_denied(self):
        empty = self.dir / "empty.jsonl"
        empty.write_text("", encoding="utf-8")
        pre_train_gate.REGISTRY_PATH = str(empty)
        ok, report = pre_train_gate.evaluate(self._args())
        self.assertFalse(ok)
        self.assertIn("registry is empty", report["reason"])

    def test_sign_change_spec_tool_produces_gate_valid_spec(self):
        from ops import sign_change_spec
        self._seed_rejected()
        spec = self._change_spec(
            "# Change spec 2026-12-24\nResponds to verdict_test.json.\n"
            "Owner approval: NOT YET GIVEN\n")
        sign_change_spec.sign(spec, self._tuple_hash(), str(self.secret), "2026-12-24")
        ok, report = pre_train_gate.evaluate(self._args(change_spec=spec))
        self.assertTrue(ok, report["reason"])

    def test_sign_change_spec_tool_appends_missing_line(self):
        from ops import sign_change_spec
        self._seed_rejected()
        spec = self._change_spec("# Change spec 2026-12-24\nResponds to verdict_test.json.\n")
        sign_change_spec.sign(spec, self._tuple_hash(), str(self.secret), "2026-12-24")
        ok, report = pre_train_gate.evaluate(self._args(change_spec=spec))
        self.assertTrue(ok, report["reason"])

    def test_change_spec_unsigned_line_denied(self):
        self._seed_rejected()
        spec = self._change_spec(
            "# Change spec 2026-12-24\nOwner approval: NOT YET GIVEN\nFor verdict_test.json.\n")
        ok, report = pre_train_gate.evaluate(self._args(change_spec=spec))
        self.assertFalse(ok)
        self.assertIn("not affirmative", report["reason"])

    def test_change_spec_wrong_signature_denied(self):
        self._seed_rejected()
        spec = self._signed_change_spec()
        # a different owner key produces a signature the pinned public key rejects
        other_priv = self.dir / "other.key"
        other_pub = self.dir / "other.pub"
        signing.generate_keypair(str(other_priv), str(other_pub))
        draft = "# Change spec 2026-12-24\nResponds to verdict_test.json.\nOwner approval: 2026-12-24 %s\n" % ("0" * 128)
        msg = pre_train_gate.approval_message(pre_train_gate.approval_payload_sha(draft),
                                              self._tuple_hash(), "2026-12-24")
        bad = draft.replace("0" * 128, signing.sign(str(other_priv), msg))
        ok, report = pre_train_gate.evaluate(self._args(change_spec=self._change_spec(bad)))
        self.assertFalse(ok)
        self.assertIn("signature is invalid", report["reason"])

    def test_signer_does_not_eat_following_line(self):
        from ops import sign_change_spec
        spec = self._change_spec(
            "# Change spec 2026-12-24\nOwner approval:\nResponds to verdict_test.json.\n")
        sign_change_spec.sign(spec, self._tuple_hash(), str(self.secret), "2026-12-24")
        text = open(spec, encoding="utf-8").read()
        self.assertIn("Responds to verdict_test.json.", text)
        self.assertEqual(len(pg_lines := [l for l in text.splitlines() if l.startswith("Owner approval")]), 1)

    def test_change_spec_multiple_approval_lines_denied(self):
        self._seed_rejected()
        spec = self._signed_change_spec()
        with open(spec, "a", encoding="utf-8") as fh:
            fh.write("Owner approval: 2026-12-24 %s\n" % ("1" * 128))
        ok, report = pre_train_gate.evaluate(self._args(change_spec=spec))
        self.assertFalse(ok)
        self.assertIn("more than one", report["reason"])

    def test_change_spec_future_approval_date_denied(self):
        self._seed_rejected()
        spec = self._signed_change_spec(sign_date="2099-01-01")
        ok, report = pre_train_gate.evaluate(self._args(change_spec=spec))
        self.assertFalse(ok)
        self.assertIn("future", report["reason"])

    def test_change_spec_date_before_rejection_denied(self):
        self._seed_rejected(date="2026-12-23")
        spec = self._change_spec(
            "# Change spec 2026-12-20\nOwner approval: owner-1\nFor verdict_test.json.\n")
        ok, report = pre_train_gate.evaluate(self._args(change_spec=spec))
        self.assertFalse(ok)
        self.assertIn("strictly after", report["reason"])

    def test_change_spec_without_owner_approval_denied(self):
        self._seed_rejected()
        spec = self._change_spec("# Change spec 2026-12-24\nFor verdict_test.json.\n")
        ok, report = pre_train_gate.evaluate(self._args(change_spec=spec))
        self.assertFalse(ok)
        self.assertIn("Owner approval", report["reason"])

    def test_change_spec_single_use(self):
        self._seed_rejected()
        spec = self._signed_change_spec()
        ok, _ = pre_train_gate.evaluate(self._args(change_spec=spec))
        self.assertTrue(ok)
        # record an entry that consumed this spec sha
        import hashlib
        sha = hashlib.sha256(Path(spec).read_bytes()).hexdigest()
        base_sha = pre_train_gate.path_sha256(self.base_model)
        serving_hash, _ = pre_train_gate.serving_hash_for(str(self.serving), preset='qwen35-4b-cyber-v1')
        registry.record({
            "date": "2026-12-24", "tuple_hash": "e" * 64, "base_sha": base_sha,
            "dataset_sha": registry.file_sha256(self.dataset),
            "script_sha": registry.file_sha256(self.script),
            "hyperparams": {"lr": 1e-5, "epochs": 3},
            "hyperparams_hash": registry.hash_json({"lr": 1e-5, "epochs": 3}),
            "serving_hash": serving_hash, "verdict": "PENDING", "verdict_path": "",
            "change_spec": spec, "change_spec_sha256": sha, "note": "consumed",
        }, str(self.registry))
        ok2, report2 = pre_train_gate.evaluate(self._args(change_spec=spec))
        self.assertFalse(ok2)
        self.assertIn("single-use", report2["reason"])

    def test_active_bypass_overrides_retry_denial(self):
        import datetime
        self._seed_rejected()
        today = datetime.date.today()
        bypasses.record({
            "date": today.isoformat(), "owner_token": "owner-1", "reason": "owner test",
            "scope": "pre_train_gate", "expiry": (today + datetime.timedelta(days=4)).isoformat()},
            path=self.bypass_path, private_key_path=str(self.secret))
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertTrue(ok, report["reason"])
        self.assertIn("bypass_used", report["checks"])

    def test_dirty_decontamination_report_denied(self):
        self._write_decontam(self.dataset, ok=False, blocking=[{"dataset_row": 0, "pool_id": "d", "kind": "exact_prompt", "score": 1.0}])
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("not CLEAN", report["reason"])

    def test_decontam_errors_denied(self):
        self._write_decontam(self.dataset, errors=["pool unreadable"])
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("errors", report["reason"])

    def test_stale_pool_sha_denied(self):
        self._write_decontam(self.dataset, pools=[
            {"name": "dev", "path": str(self.dev_pool), "item_count": 1, "sha256": "0" * 64},
            {"name": "test", "path": str(self.test_pool), "item_count": 1,
             "sha256": pre_train_gate.file_sha256(self.test_pool)},
        ])
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("dev pool sha256 is stale", report["reason"])

    def test_missing_test_pool_in_report_denied(self):
        self._write_decontam(self.dataset, pools=[
            {"name": "dev", "path": str(self.dev_pool), "item_count": 1,
             "sha256": pre_train_gate.file_sha256(self.dev_pool)},
        ])
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("does not include the test pool", report["reason"])

    def test_stale_decontamination_report_denied(self):
        self.decontam.write_text(json.dumps({
            "schema_version": 2, "ok": True, "blocking_hits_total": 0, "blocking_hits": [],
            "blocking_counts": {"exact_prompt": 0, "exact_answer": 0, "ngram": 0, "pool_id": 0},
            "informational_counts": {"identifier": 0, "needle": 0},
            "identifier_by_type": {"cve": 0, "cwe": 0, "attack": 0},
            "params": {"ngram": 5, "ngram_threshold": 0.8, "answer_min_chars": 40, "needle_min_chars": 4},
            "errors": [], "dataset_sha256": "0" * 64, "pools": []}), encoding="utf-8")
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)

    def test_missing_mask_report_denied(self):
        ok, report = pre_train_gate.evaluate(
            self._args(template_mask_report=str(self.dir / "missing.json")))
        self.assertFalse(ok)
        self.assertIn("template-mask report missing", report["reason"])

    def test_missing_parity_report_denied(self):
        ok, report = pre_train_gate.evaluate(
            self._args(render_parity_report=str(self.dir / "missing.json")))
        self.assertFalse(ok)
        self.assertIn("render-parity report missing", report["reason"])

    def test_malformed_per_stratum_denied_not_crash(self):
        self._write_mask_parity(mask={"per_stratum": "two"}, parity={"per_stratum": [2]})
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("per_stratum", report["reason"])

    def test_mask_report_stale_dataset_sha_denied(self):
        self._write_mask_parity(mask={"dataset_sha256": "0" * 64})
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("dataset_sha256 is stale", report["reason"])

    def test_mask_report_missing_stratum_denied(self):
        self._write_mask_parity(mask={"results": [
            {"index": 0, "stratum": "A", "prefix_ok": True, "suffix_ok": True}]})
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("misses stratum", report["reason"])

    def test_mask_row_failure_denied(self):
        sha = registry.file_sha256(self.dataset)
        self._write_mask_parity(mask={"dataset_sha256": sha, "results": [
            {"index": 0, "stratum": s, "prefix_ok": s != "B", "suffix_ok": True}
            for s in "ABCDEFG"]})
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("template-mask rows failed", report["reason"])

    def test_parity_report_not_pass_denied(self):
        self._write_mask_parity(parity={"status": "fail"})
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("status is", report["reason"])

    def test_parity_row_mismatch_denied(self):
        sha = registry.file_sha256(self.dataset)
        self._write_mask_parity(parity={"dataset_sha256": sha, "status": "pass", "results": [
            {"index": 0, "stratum": s, "raw_equal": s != "C", "full_raw_equal": False,
             "full_close_equal": True} for s in "ABCDEFG"]})
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("render-parity rows not equal", report["reason"])

    def test_cli_allow_exit_zero(self):
        rc = pre_train_gate.main([
            "--base-model", str(self.base_model), "--dataset", str(self.dataset),
            "--script", str(self.script), "--hyperparams", self.hyperparams,
            "--serving", str(self.serving), "--preset", "qwen35-4b-cyber-v1",
            "--decontamination-report", str(self.decontam),
            "--dev-pool", str(self.dev_pool), "--test-pool", str(self.test_pool),
            "--contract-config", CONFIG,
            "--template-mask-report", str(self.mask_report),
            "--render-parity-report", str(self.parity_report)])
        self.assertEqual(rc, 0)

    def test_cli_rejects_registry_flag_on_pre_train_gate(self):
        self._seed_rejected()
        fresh = self.dir / "fresh_registry.jsonl"
        fresh.write_text("", encoding="utf-8")
        registry.write_genesis(str(fresh))
        with self.assertRaises(SystemExit) as ctx:
            pre_train_gate.main([
                "--base-model", str(self.base_model), "--dataset", str(self.dataset),
                "--script", str(self.script), "--hyperparams", self.hyperparams,
                "--serving", str(self.serving), "--registry", str(fresh),
                "--preset", "qwen35-4b-cyber-v1",
                "--decontamination-report", str(self.decontam),
                "--dev-pool", str(self.dev_pool), "--test-pool", str(self.test_pool),
                "--contract-config", CONFIG,
                "--template-mask-report", str(self.mask_report),
                "--render-parity-report", str(self.parity_report)])
        self.assertNotEqual(ctx.exception.code, 0)

    def test_cli_rejects_registry_flag_on_train_qwen35_v2(self):
        from scripts import train_qwen35_v2
        fresh = self.dir / "fresh_registry.jsonl"
        fresh.write_text("", encoding="utf-8")
        registry.write_genesis(str(fresh))
        import contextlib, io
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as ctx:
                train_qwen35_v2.main([
                    "--base-model", str(self.base_model),
                    "--train", str(self.dataset),
                    "--holdout", str(self.dataset),
                    "--hyperparams", self.hyperparams,
                    "--serving", str(self.serving),
                    "--preset", "qwen35-4b-cyber-v1",
                    "--template-mask-report", str(self.mask_report),
                    "--render-parity-report", str(self.parity_report),
                    "--decontamination-report", str(self.decontam),
                    "--dev-pool", str(self.dev_pool),
                    "--test-pool", str(self.test_pool),
                    "--registry", str(fresh)])
        self.assertNotEqual(ctx.exception.code, 0)
        self.assertIn("unrecognized arguments", err.getvalue())
        self.assertIn("--registry", err.getvalue())

    def test_evaluate_always_verifies_pinned_anchor_for_non_default_registry(self):
        # Non-default temp registry must still fail when pinned anchor disagrees
        pre_train_gate._pinned_registry_anchor = lambda: {"count": 99, "head": "0" * 64}
        ok, report = pre_train_gate.evaluate(self._args())
        self.assertFalse(ok)
        self.assertIn("pinned anchor", report["reason"])
        # And when pinned anchor is unavailable (None), fail closed
        pre_train_gate._pinned_registry_anchor = lambda: None
        ok2, report2 = pre_train_gate.evaluate(self._args())
        self.assertFalse(ok2)
        self.assertIn("unavailable (fail closed)", report2["reason"])

    def test_pinned_registry_anchor_fails_closed_on_git_errors(self):
        import subprocess
        from unittest import mock
        fn = self._anchor_patch

        def cp(rc, stdout="", stderr=""):
            return subprocess.CompletedProcess(args=[], returncode=rc, stdout=stdout, stderr=stderr)

        # (1) rev-parse --verify HEAD fails -> None
        with mock.patch.object(subprocess, "run", side_effect=[cp(128, "", "fatal: Needed a single revision")]):
            self.assertIsNone(fn())

        # (2) HEAD exists, show .head fails, show registry.jsonl fails -> None
        with mock.patch.object(subprocess, "run", side_effect=[
            cp(0, "deadbeef\n"),
            cp(128, "", "fatal: bad"),
            cp(128, "", "fatal: read error"),
        ]):
            self.assertIsNone(fn())

        # (3) HEAD exists, show confirms path absent in HEAD -> None (fail closed; no bootstrap bypass)
        with mock.patch.object(subprocess, "run", side_effect=[
            cp(0, "deadbeef\n"),
            cp(128, "", "fatal: path 'experiments/registry.jsonl.head' does not exist in 'HEAD'"),
            cp(128, "", "fatal: path 'experiments/registry.jsonl' does not exist in 'HEAD'"),
        ]):
            self.assertIsNone(fn())

        # (4) HEAD exists, committed registry.jsonl is empty -> None (fail closed)
        with mock.patch.object(subprocess, "run", side_effect=[
            cp(0, "deadbeef\n"),
            cp(128, "", "fatal: path 'experiments/registry.jsonl.head' does not exist in 'HEAD'"),
            cp(0, "\n\n"),
        ]):
            self.assertIsNone(fn())

        # (5) No _BOOTSTRAP fail-open constant left on pre_train_gate
        self.assertFalse(hasattr(pre_train_gate, "_BOOTSTRAP"))

    def test_validate_hyperparams_rejects_negative_clip_and_bad_lora(self):
        base = {"lr": 1e-5, "epochs": 2, "batch": 1, "maxlen": 1024, "seed": 42}
        # Valid edge values
        pre_train_gate.validate_hyperparams({**base, "clip_grad_norm": 0.0, "lora_r": 16, "lora_alpha": 32})
        # Negative clip_grad_norm rejected
        with self.assertRaises(ValueError):
            pre_train_gate.validate_hyperparams({**base, "clip_grad_norm": -0.1})
        # lora_r / lora_alpha must be positive int >= 1
        for key in ("lora_r", "lora_alpha"):
            for bad in (0, -1, True, 1.5, "16"):
                with self.assertRaises(ValueError):
                    pre_train_gate.validate_hyperparams({**base, key: bad})

    def test_mask_parity_server_model_must_match_preset(self):
        ini = self.dir / "models.ini"
        ini.write_text(
            "[wrong-preset]\nmodel = wrong\n\n[qwen35-4b-cyber-v1]\nmodel = qwen\n",
            encoding="utf-8",
        )
        ok, report = pre_train_gate.evaluate(
            self._args(serving=str(ini), preset="wrong-preset"))
        self.assertFalse(ok)
        self.assertIn("does not match --preset", report["reason"])
        ok2, report2 = pre_train_gate.evaluate(
            self._args(serving=str(ini), preset="qwen35-4b-cyber-v1"))
        self.assertTrue(ok2, report2.get("reason"))


    def test_missing_preset_fails_closed(self):
        ok, report = pre_train_gate.evaluate(self._args(preset=None))
        self.assertFalse(ok)
        self.assertIn("preset", report["reason"])

    def test_test_pool_not_matching_contract_pin_denied(self):
        other = self.dir / "other_pool.json"
        other.write_text('[{"id": "other", "prompt": "other prompt"}]', encoding="utf-8")
        ok, report = pre_train_gate.evaluate(self._args(test_pool=str(other)))
        self.assertFalse(ok)
        self.assertIn("test_pool_sha256", report["reason"])

    def test_missing_out_of_band_fingerprint_denies(self):
        os.environ[signing.OUT_OF_BAND_KEY_FINGERPRINT_ENV] = ""
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("fingerprint", report["reason"])


    def test_contract_and_pool_oserror_return_deny_not_traceback(self):
        from unittest import mock
        orig = pre_train_gate.path_sha256
        def _sel(p):
            if str(p) == str(self.test_pool):
                raise PermissionError("locked")
            return orig(p)
        with mock.patch.object(pre_train_gate, "path_sha256", side_effect=_sel):
            ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("--test-pool unreadable", report["reason"])
        # contract verification OSError (e.g. permission error reading contract) also returns DENY
        with mock.patch.object(pre_train_gate._signing, "verify_file_matches_head",
                               side_effect=PermissionError("contract locked")):
            ok2, report2 = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok2)
        self.assertIn("dataset contract trust-root check failed", report2["reason"])

    def test_non_dict_contract_config_returns_deny_not_crash(self):
        from unittest import mock
        for payload in (b"[]", b"null", b"\"str\""):
            with mock.patch.object(pre_train_gate._signing, "verify_file_matches_head", return_value=payload):
                ok, report = pre_train_gate.evaluate(self.args)
            self.assertFalse(ok)
            self.assertIn("must be an object", report["reason"])


if __name__ == "__main__":
    unittest.main()
