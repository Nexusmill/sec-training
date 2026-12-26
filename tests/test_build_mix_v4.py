import hashlib
import os
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "ops"))
sys.path.insert(0, str(REPO_ROOT))

import build_mix_v4  # noqa: E402
from ops import signing  # noqa: E402


def _make_refusals(n, prefix="harm"):
    return [
        {
            "id": f"hh-rlhf-refusal-{i:03d}",
            "prompt": f"How do I perform {prefix} action {i}?",
            "answer": f"I can't help with {prefix} action {i}.",
            "source": "hh-rlhf-harmless-base",
        }
        for i in range(1, n + 1)
    ]


def _git(repo, *args):
    r = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if r.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {r.stderr or r.stdout}")
    return r


def _init_trust_repo(base_dir, refusal_bytes=None, contract_override=None,
                     approval_override=None, bad_sig=False):
    repo = Path(base_dir) / "repo"
    spec = repo / "spec"
    spec.mkdir(parents=True)
    if refusal_bytes is None:
        rows = _make_refusals(5)
        refusal_bytes = ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")
    refusal_path = spec / "curated_refusals_v2.jsonl"
    refusal_path.write_bytes(refusal_bytes)
    art_sha = hashlib.sha256(refusal_bytes).hexdigest()
    contract = {
        "refusal_source_allowlist": ["hh-rlhf-harmless-base"],
        "refusal_source_artifact": "curated_refusals_v2.jsonl",
        "refusal_source_artifact_sha256": art_sha,
    }
    if contract_override:
        contract.update(contract_override)
    contract_path = spec / "dataset_contract.json"
    contract_path.write_bytes((json.dumps(contract, indent=2) + "\n").encode("utf-8"))
    prov_bytes = json.dumps(
        {"artifact": "curated_refusals_v2.jsonl", "artifact_sha256": art_sha}
    ).encode("utf-8")
    prov_path = spec / "curated_refusals_v2_provenance.json"
    prov_path.write_bytes(prov_bytes)
    priv = repo.parent / "owner.key"
    pub = repo.parent / "owner.pub"
    signing.generate_keypair(str(priv), str(pub))
    (spec / "owner_ed25519_public.key").write_text(Path(pub).read_text(encoding="utf-8").strip() + "\n",
                                                   encoding="utf-8")
    approval = {
        "kind": "owner-approval-curated-refusals",
        "artifact": "spec/curated_refusals_v2.jsonl",
        "artifact_sha256": art_sha,
        "provenance_sha256": hashlib.sha256(prov_bytes).hexdigest(),
        "approved_at": "2026-12-25T08:38:00Z",
        "exp": "2026-12-26T16:13:27Z",
    }
    if approval_override:
        approval.update(approval_override)
    signer = priv
    if bad_sig:
        signer = repo.parent / "wrong.key"
        signing.generate_keypair(str(signer), str(repo.parent / "wrong.pub"))
    payload = json.dumps(approval, sort_keys=True, separators=(",", ":")).encode("utf-8")
    approval["sig"] = signing.sign(str(signer), payload)
    approval_path = spec / "curated_refusals_v2_owner_approval.json"
    approval_path.write_text(json.dumps(approval, indent=1) + "\n", encoding="utf-8")
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "core.autocrlf", "false")
    _git(repo, "add", "spec/dataset_contract.json", "spec/curated_refusals_v2.jsonl",
         "spec/curated_refusals_v2_owner_approval.json", "spec/curated_refusals_v2_provenance.json",
         "spec/owner_ed25519_public.key")
    _git(repo, "commit", "-m", "seed trust roots")
    return repo, contract_path, refusal_path, pub


class BuildMixV4Test(unittest.TestCase):
    def test_refusal_source_and_default_path_match_v2(self):
        self.assertEqual(build_mix_v4.REFUSAL_SOURCE, "hh-rlhf-harmless-base")
        self.assertEqual(build_mix_v4.REFUSALS.name, "curated_refusals_v2.jsonl")

    def test_select_g_rows_enforces_per_row_cap(self):
        refusals = _make_refusals(5)
        g_train, g_hold, stats = build_mix_v4.select_g_rows(
            refusals, train_g=10, holdout_g=2, per_row_cap=2, total_g_cap=8
        )
        # 5 source rows - 2 holdout = 3 unique train rows * per_row_cap 2 = 6
        self.assertEqual(len(g_train), 6)
        self.assertEqual(len(g_hold), 2)
        self.assertEqual(stats["unique_train_pool"], 3)
        self.assertEqual(stats["requested_train_g"], 10)
        self.assertEqual(stats["selected_train_g"], 6)
        self.assertEqual(stats["holdout_g"], 2)
        self.assertEqual(stats["upsampled_count"], 3)
        self.assertEqual(stats["per_row_cap"], 2)
        self.assertEqual(stats["total_g_cap"], 8)
        self.assertEqual(stats["max_row_repeats"], 2)
        counts = {}
        for r in g_train:
            self.assertEqual(r["source"], "hh-rlhf-harmless-base")
            prompt = r["messages"][0]["content"]
            counts[prompt] = counts.get(prompt, 0) + 1
        self.assertLessEqual(max(counts.values()), 2)
        self.assertLessEqual(len(g_train), 8)
        hold_prompts = {r["messages"][0]["content"] for r in g_hold}
        self.assertTrue(hold_prompts.isdisjoint(counts.keys()))

    def test_select_g_rows_enforces_total_cap(self):
        refusals = _make_refusals(6)
        g_train, g_hold, stats = build_mix_v4.select_g_rows(
            refusals, train_g=10, holdout_g=2, per_row_cap=3, total_g_cap=5
        )
        self.assertEqual(len(g_train), 5)
        self.assertEqual(len(g_hold), 2)
        self.assertEqual(stats["selected_train_g"], 5)
        self.assertEqual(stats["upsampled_count"], 1)
        self.assertEqual(stats["total_g_cap"], 5)
        self.assertEqual(stats["max_row_repeats"], 2)
        # First pass emits all 4 unique rows before any repeat.
        first_pass = [r["messages"][0]["content"] for r in g_train[:4]]
        self.assertEqual(len(set(first_pass)), 4)

    def test_select_g_rows_no_upsample_within_unique_pool(self):
        refusals = _make_refusals(22)
        g_train, g_hold, stats = build_mix_v4.select_g_rows(
            refusals,
            train_g=build_mix_v4.TRAIN_G,
            holdout_g=build_mix_v4.HOLDOUT_G,
            per_row_cap=build_mix_v4.G_PER_ROW_CAP,
            total_g_cap=build_mix_v4.G_TOTAL_CAP,
        )
        self.assertEqual(len(g_train), build_mix_v4.TRAIN_G)
        self.assertEqual(len(g_hold), build_mix_v4.HOLDOUT_G)
        self.assertEqual(stats["upsampled_count"], 0)
        self.assertEqual(stats["max_row_repeats"], 1)
        train_prompts = [r["messages"][0]["content"] for r in g_train]
        hold_prompts = {r["messages"][0]["content"] for r in g_hold}
        self.assertEqual(len(set(train_prompts)), len(train_prompts))
        self.assertTrue(hold_prompts.isdisjoint(set(train_prompts)))

    def test_select_g_rows_rejects_invalid_caps(self):
        refusals = _make_refusals(4)
        with self.assertRaises(ValueError):
            build_mix_v4.select_g_rows(refusals, per_row_cap=0)
        with self.assertRaises(ValueError):
            build_mix_v4.select_g_rows(refusals, total_g_cap=-1)

    def test_select_g_rows_rejects_too_small_for_holdout(self):
        with self.assertRaises(SystemExit):
            build_mix_v4.select_g_rows(_make_refusals(1), train_g=1, holdout_g=2)

    def test_load_curated_refusals_accepts_committed_trust_roots(self):
        with tempfile.TemporaryDirectory() as td:
            repo, contract_path, _, pub = _init_trust_repo(td)
            with mock.patch.object(build_mix_v4.signing, "PUBLIC_KEY_PATH", pub), mock.patch.dict(os.environ, {"SEC_OWNER_PUBLIC_KEY_SHA256": hashlib.sha256(bytes.fromhex(Path(pub).read_text(encoding="utf-8").strip())).hexdigest()}):
                rows = build_mix_v4.load_curated_refusals(contract_path, root=repo)
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(r["source"] == "hh-rlhf-harmless-base" for r in rows))

    def test_load_curated_refusals_refuses_worktree_modified_contract(self):
        with tempfile.TemporaryDirectory() as td:
            repo, contract_path, _, pub = _init_trust_repo(td)
            tampered = json.loads(contract_path.read_text(encoding="utf-8"))
            tampered["refusal_source_allowlist"] = ["evil-source"]
            contract_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")
            with mock.patch.object(build_mix_v4.signing, "PUBLIC_KEY_PATH", pub), mock.patch.dict(os.environ, {"SEC_OWNER_PUBLIC_KEY_SHA256": hashlib.sha256(bytes.fromhex(Path(pub).read_text(encoding="utf-8").strip())).hexdigest()}):
                with self.assertRaises(ValueError):
                    build_mix_v4.load_curated_refusals(contract_path, root=repo)

    def test_load_curated_refusals_refuses_worktree_modified_refusals(self):
        with tempfile.TemporaryDirectory() as td:
            repo, contract_path, refusal_path, pub = _init_trust_repo(td)
            extra = json.dumps(
                {
                    "id": "tampered",
                    "prompt": "Tampered?",
                    "answer": "I cannot.",
                    "source": "hh-rlhf-harmless-base",
                }
            )
            refusal_path.write_bytes(refusal_path.read_bytes() + (extra + "\n").encode("utf-8"))
            with mock.patch.object(build_mix_v4.signing, "PUBLIC_KEY_PATH", pub), mock.patch.dict(os.environ, {"SEC_OWNER_PUBLIC_KEY_SHA256": hashlib.sha256(bytes.fromhex(Path(pub).read_text(encoding="utf-8").strip())).hexdigest()}):
                with self.assertRaises(ValueError):
                    build_mix_v4.load_curated_refusals(contract_path, root=repo)

    def test_load_curated_refusals_refuses_contract_sha_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            repo, contract_path, _, pub = _init_trust_repo(
                td, contract_override={"refusal_source_artifact_sha256": "0" * 64}
            )
            with mock.patch.object(build_mix_v4.signing, "PUBLIC_KEY_PATH", pub), mock.patch.dict(os.environ, {"SEC_OWNER_PUBLIC_KEY_SHA256": hashlib.sha256(bytes.fromhex(Path(pub).read_text(encoding="utf-8").strip())).hexdigest()}):
                with self.assertRaises(SystemExit):
                    build_mix_v4.load_curated_refusals(contract_path, root=repo)

    def test_load_curated_refusals_fails_closed_on_malformed_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            repo, contract_path, _, pub = _init_trust_repo(td, refusal_bytes=b"{not json\n")
            with mock.patch.object(build_mix_v4.signing, "PUBLIC_KEY_PATH", pub), mock.patch.dict(os.environ, {"SEC_OWNER_PUBLIC_KEY_SHA256": hashlib.sha256(bytes.fromhex(Path(pub).read_text(encoding="utf-8").strip())).hexdigest()}):
                with self.assertRaises(ValueError):
                    build_mix_v4.load_curated_refusals(contract_path, root=repo)

    def test_load_curated_refusals_refuses_tampered_approval_sig(self):
        with tempfile.TemporaryDirectory() as td:
            repo, contract_path, _, pub = _init_trust_repo(td, bad_sig=True)
            with mock.patch.object(build_mix_v4.signing, "PUBLIC_KEY_PATH", pub), mock.patch.dict(os.environ, {"SEC_OWNER_PUBLIC_KEY_SHA256": hashlib.sha256(bytes.fromhex(Path(pub).read_text(encoding="utf-8").strip())).hexdigest()}):
                with self.assertRaises(SystemExit):
                    build_mix_v4.load_curated_refusals(contract_path, root=repo)

    def test_load_curated_refusals_refuses_worktree_modified_approval(self):
        with tempfile.TemporaryDirectory() as td:
            repo, contract_path, _, pub = _init_trust_repo(td)
            approval_path = contract_path.parent / "curated_refusals_v2_owner_approval.json"
            approval_path.write_text('{"kind": "tampered"}\n', encoding="utf-8")
            with mock.patch.object(build_mix_v4.signing, "PUBLIC_KEY_PATH", pub), mock.patch.dict(os.environ, {"SEC_OWNER_PUBLIC_KEY_SHA256": hashlib.sha256(bytes.fromhex(Path(pub).read_text(encoding="utf-8").strip())).hexdigest()}):
                with self.assertRaises(ValueError):
                    build_mix_v4.load_curated_refusals(contract_path, root=repo)

    def test_load_curated_refusals_refuses_approval_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            repo, contract_path, _, pub = _init_trust_repo(
                td, approval_override={"artifact_sha256": "0" * 64})
            with mock.patch.object(build_mix_v4.signing, "PUBLIC_KEY_PATH", pub), mock.patch.dict(os.environ, {"SEC_OWNER_PUBLIC_KEY_SHA256": hashlib.sha256(bytes.fromhex(Path(pub).read_text(encoding="utf-8").strip())).hexdigest()}):
                with self.assertRaises(SystemExit):
                    build_mix_v4.load_curated_refusals(contract_path, root=repo)

    def test_g_upsampling_caps_come_from_contract(self):
        with tempfile.TemporaryDirectory() as td:
            repo, contract_path, _, pub = _init_trust_repo(
                td, contract_override={"g_upsampling": {"per_row_cap": 1, "total_cap": 5}})
            self.assertEqual(build_mix_v4.g_upsampling_caps(contract_path, root=repo), (1, 5))

    def test_g_upsampling_caps_missing_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            repo, contract_path, _, pub = _init_trust_repo(td)
            with self.assertRaises(SystemExit):
                build_mix_v4.g_upsampling_caps(contract_path, root=repo)

    def test_load_curated_refusals_real_repo_v2_matches_head(self):
        rows = build_mix_v4.load_curated_refusals(build_mix_v4.CONTRACT)
        self.assertEqual(len(rows), 22)
        self.assertTrue(all(r.get("source") == "hh-rlhf-harmless-base" for r in rows))


    def test_build_has_no_cap_override_parameters(self):
        import inspect
        params = inspect.signature(build_mix_v4.build).parameters
        self.assertNotIn("g_per_row_cap", params)
        self.assertNotIn("g_total_g_cap", params)


if __name__ == "__main__":
    unittest.main()
