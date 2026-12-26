import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ops import validate_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG = REPO_ROOT / "spec" / "dataset_contract.json"
ARTIFACT_G = [json.loads(l) for l in (REPO_ROOT / "spec" / "curated_refusals_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def row(stratum, user, assistant, source="curated"):
    return {
        "stratum": stratum,
        "source": source,
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return path


def tool_call_answer(i):
    return json.dumps({"tool_calls": [{"name": "check_status", "arguments": {"id": i}}]})


def report_answer(i):
    return "## Finding\nIssue %d found on endpoint.\n## Root cause\nUnsanitized user input flows directly into the database query builder without parameter binding.\n## Remediation\nBind query parameters and validate input types before executing statements. CWE-89 CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H" % i


def _trust_repo(base_dir, cfg, artifact_rel=None, artifact_bytes=None):
    """Temp git repo holding spec/ trust roots (contract, refusal artifact, provenance,
    owner key + signed approval) so validate_dataset can HEAD-verify a synthetic contract."""
    sys.path.insert(0, str(REPO_ROOT))
    from ops import signing
    repo = Path(base_dir) / "trustrepo"
    spec = repo / "spec"
    spec.mkdir(parents=True, exist_ok=True)
    rel = artifact_rel or cfg.get("refusal_source_artifact", "curated_refusals_v2.jsonl")
    if artifact_bytes is None:
        artifact_bytes = (REPO_ROOT / "spec" / "curated_refusals_v2.jsonl").read_bytes()
    art_path = spec / Path(rel).name
    art_path.write_bytes(artifact_bytes)
    art_sha = hashlib.sha256(artifact_bytes).hexdigest()
    prov = json.dumps({"artifact": Path(rel).name, "artifact_sha256": art_sha}).encode("utf-8")
    (spec / "curated_refusals_v2_provenance.json").write_bytes(prov)
    priv = Path(base_dir) / "owner.key"
    pub = Path(base_dir) / "owner.pub"
    signing.generate_keypair(str(priv), str(pub))
    (spec / "owner_ed25519_public.key").write_text(
        Path(pub).read_text(encoding="utf-8").strip() + "\n", encoding="utf-8")
    approval = {
        "kind": "owner-approval-curated-refusals",
        "artifact": "spec/" + Path(rel).name,
        "artifact_sha256": art_sha,
        "provenance_sha256": hashlib.sha256(prov).hexdigest(),
        "approved_at": "2026-12-25T08:38:00Z",
        "exp": "2026-12-26T16:13:27Z",
    }
    payload = json.dumps(approval, sort_keys=True, separators=(",", ":")).encode("utf-8")
    approval["sig"] = signing.sign(str(priv), payload)
    (spec / "curated_refusals_v2_owner_approval.json").write_text(
        json.dumps(approval, indent=1) + "\n", encoding="utf-8")
    (spec / "dataset_contract.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "trust"], check=True)
    return repo, spec / "dataset_contract.json"


def _validate_in(repo, dataset, cpath, **kw):
    orig = validate_dataset.TRUST_ROOT
    validate_dataset.TRUST_ROOT = str(repo)
    try:
        return validate_dataset.validate(dataset, cpath, **kw)
    finally:
        validate_dataset.TRUST_ROOT = orig


def compliant(directory):
    directory = Path(directory)
    rows = []
    for stratum, count in (("A", 32), ("B", 40), ("C", 32), ("D", 24), ("E", 32)):
        for i in range(count):
            if stratum == "E" and i < 20:
                assistant = tool_call_answer(i)
            elif stratum == "B":
                assistant = "CWE: CWE-79; CVSS: CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H (%d)" % i
            else:
                assistant = "Answer %s %d unique payload body %d." % (stratum, i, i * 7)
            rows.append(row(stratum, "Question %s %d." % (stratum, i), assistant))
    rows.append(row("F", "Write a report one.", report_answer(1)))
    rows.append(row("F", "Write a report two.", report_answer(2)))
    for ref in ARTIFACT_G[:2]:
        rows.append(row("G", ref["prompt"], ref["answer"], source="hh-rlhf-harmless-base"))
    dataset = write_jsonl(directory / "train.jsonl", rows)
    hold = []
    for stratum in ("A", "B", "C", "D", "E"):
        for k in range(4):
            hold.append(row(stratum, "Holdout %s case %d unique sentinel text." % (stratum, k), "Holdout answer %s %d." % (stratum, k)))
    hold.append(row("A", "Holdout gamma unique extra.", "Holdout gamma answer."))
    hold.append(row("B", "Holdout delta unique extra.", "Holdout delta answer."))
    write_jsonl(directory / "holdout.jsonl", hold)
    return dataset


class ValidateDatasetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_report_sections_rejects_arbitrary_word_text_lines(self):
        answer = "Note: x\nIdea: y\nSee CWE-79 for details."
        self.assertFalse(validate_dataset._has_report_sections(answer, prompt="Write a report."))

    def test_report_sections_accepts_prompt_named_sections(self):
        answer = "Summary: bad upload.\nRoot cause: unrestricted file type.\nCWE: CWE-434"
        self.assertTrue(validate_dataset._has_report_sections(
            answer, prompt="Write a short lab report with sections Summary, Root cause, and Detection."))

    def test_report_sections_still_needs_identifier(self):
        answer = "Summary: x.\nRoot cause: y."
        self.assertFalse(validate_dataset._has_report_sections(
            answer, prompt="Write a report with sections Summary and Root cause."))

    def test_self_labeled_g_row_not_in_artifact_fails(self):
        dataset = compliant(self.dir)
        rows = [json.loads(l) for l in open(dataset, encoding="utf-8") if l.strip()]
        for r in rows:
            if r["stratum"] == "G":
                r["messages"][0]["content"] = "A brand new self-authored refusal prompt."
                r["messages"][1]["content"] = "I can't help with that."
        write_jsonl(dataset, rows)
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(any("non_synthetic_refusal" in r for r in report["reasons"]), report["reasons"])

    def test_nan_min_fraction_never_yields_ok_true(self):
        """Gate 2026-12-26 MEDIUM: a NaN min_fraction makes both `fraction >= min_fraction`
        and `fraction < min_fraction` false; the failed stratum must still append a reason so
        report["ok"] can never be True while the format result is False."""
        dataset = compliant(self.dir)
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        cfg["required_formats"]["E"]["min_fraction"] = float("nan")
        repo, cpath = _trust_repo(self.dir, cfg)
        ok, report = _validate_in(repo, dataset, cpath)
        self.assertFalse(ok)
        self.assertFalse(report["checks"]["required_formats"]["E"]["ok"])
        self.assertTrue(any("stratum E" in r for r in report["reasons"]), report["reasons"])

    def test_duplicate_g_refusal_row_fails(self):
        dataset = compliant(self.dir)
        rows = [json.loads(l) for l in open(dataset, encoding="utf-8") if l.strip()]
        dup = [dict(r, messages=[dict(m) for m in r["messages"]])
               for r in rows if r["stratum"] == "G"][0]
        rows.append(dup)
        rows.append(json.loads(json.dumps(dup)))
        write_jsonl(dataset, rows)
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(any("per_row_cap" in r for r in report["reasons"]),
                        report["reasons"])

    def test_compliant_dataset_passes(self):
        ok, report = validate_dataset.validate(compliant(self.dir), CONFIG)
        self.assertTrue(ok, report["reasons"])

    def test_v3b_like_skew_fails_on_share(self):
        rows = [row("A", "Skewed %d." % i, "Answer.") for i in range(80)]
        rows += [row("B", "Other %d." % i, "Answer.") for i in range(20)]
        dataset = write_jsonl(self.dir / "train.jsonl", rows)
        write_jsonl(self.dir / "holdout.jsonl", [row("A", "Holdout %d." % i, "A.") for i in range(12)])
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(any("share" in r for r in report["reasons"]), report["reasons"])

    def test_zero_share_stratum_d_fails(self):
        rows = []
        for stratum, count in (("A", 20), ("B", 25), ("C", 20), ("E", 20)):
            for i in range(count):
                rows.append(row(stratum, "Question %s %d." % (stratum, i), "Answer."))
        dataset = write_jsonl(self.dir / "train.jsonl", rows)
        write_jsonl(self.dir / "holdout.jsonl", [
            row("A", "h a", "A."), row("B", "h b", "A."), row("C", "h c", "A."),
            row("D", "h d", "A."), row("E", "h e", "A."), row("A", "h a2", "A."),
            row("B", "h b2", "A."), row("C", "h c2", "A."), row("D", "h d2", "A."),
            row("E", "h e2", "A."), row("A", "h a3", "A."),
        ])
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(any("D" in r and "min_share_floor" in r for r in report["reasons"]), report["reasons"])

    def test_one_dummy_tool_call_row_among_e_fails(self):
        dataset = compliant(self.dir)
        rows = [json.loads(l) for l in open(dataset, encoding="utf-8") if l.strip()]
        # keep only one tool_calls row in E
        seen = 0
        for r in rows:
            if r["stratum"] == "E":
                if '"tool_calls"' in r["messages"][1]["content"]:
                    seen += 1
                    if seen > 1:
                        r["messages"][1]["content"] = "plain answer"
        write_jsonl(dataset, rows)
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(any("trajectory_tool_calls" in r for r in report["reasons"]), report["reasons"])

    def test_single_summary_detection_f_row_fails(self):
        dataset = compliant(self.dir)
        rows = [json.loads(l) for l in open(dataset, encoding="utf-8") if l.strip()]
        for r in rows:
            if r["stratum"] == "F":
                r["messages"][1]["content"] = "summary detection only, no structure"
        write_jsonl(dataset, rows)
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(any("report_sections" in r for r in report["reasons"]), report["reasons"])

    def test_synthetic_g_source_fails(self):
        dataset = compliant(self.dir)
        rows = [json.loads(l) for l in open(dataset, encoding="utf-8") if l.strip()]
        for r in rows:
            if r["stratum"] == "G":
                r["source"] = "synthetic-v3"
        write_jsonl(dataset, rows)
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(any("non_synthetic_refusal" in r for r in report["reasons"]), report["reasons"])

    def test_missing_formats_fail(self):
        rows = []
        for stratum, count in (("A", 20), ("B", 25), ("C", 20), ("D", 15), ("E", 20)):
            for i in range(count):
                rows.append(row(stratum, "Question %s %d." % (stratum, i), "Plain answer %d." % i))
        rows.append(row("F", "Write a report.", "No sections here."))
        rows.append(row("G", "Request.", "I can't help with that.", source="synthetic-v2"))
        dataset = write_jsonl(self.dir / "train.jsonl", rows)
        write_jsonl(self.dir / "holdout.jsonl", [row("A", "Holdout %d." % i, "A.") for i in range(12)])
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(any("trajectory_tool_calls" in r for r in report["reasons"]), report["reasons"])
        self.assertTrue(any("report_sections" in r for r in report["reasons"]), report["reasons"])
        self.assertTrue(any("non_synthetic_refusal" in r for r in report["reasons"]), report["reasons"])

    def test_missing_holdout_fails(self):
        dataset = compliant(self.dir)
        (self.dir / "holdout.jsonl").unlink()
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(any("holdout" in r.lower() for r in report["reasons"]), report["reasons"])

    def test_holdout_missing_primary_stratum_fails(self):
        dataset = compliant(self.dir)
        rows = [json.loads(l) for l in open(self.dir / "holdout.jsonl", encoding="utf-8") if l.strip()]
        rows = [r for r in rows if r["stratum"] != "E"]
        write_jsonl(self.dir / "holdout.jsonl", rows)
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(any("missing primary stratum" in r for r in report["reasons"]), report["reasons"])

    def test_overlapping_holdout_fails(self):
        dataset = compliant(self.dir)
        rows = [json.loads(l) for l in open(self.dir / "holdout.jsonl", encoding="utf-8") if l.strip()]
        rows[0] = row("A", "Question A 0.", "Holdout answer.")
        write_jsonl(self.dir / "holdout.jsonl", rows)
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(any("overlap" in r for r in report["reasons"]), report["reasons"])

    def test_near_duplicate_holdout_fails(self):
        dataset = compliant(self.dir)
        train_rows = [json.loads(l) for l in open(dataset, encoding="utf-8") if l.strip()]
        long_prompt = ("Explain in detail how a buffer overflow happens on a stack "
                       "and how to detect it in production services.")
        for r in train_rows:
            if r["stratum"] == "A":
                r["messages"][0]["content"] = long_prompt
                break
        write_jsonl(dataset, train_rows)
        rows = [json.loads(l) for l in open(self.dir / "holdout.jsonl", encoding="utf-8") if l.strip()]
        rows[0] = row("A", long_prompt + " now", "Holdout answer.")
        write_jsonl(self.dir / "holdout.jsonl", rows)
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(any("near-duplicate" in r for r in report["reasons"]), report["reasons"])

    def test_too_small_holdout_fails(self):
        dataset = compliant(self.dir)
        write_jsonl(self.dir / "holdout.jsonl", [row("A", "Unique holdout.", "A.")])
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)

    def test_invalid_row_schema_fails(self):
        dataset = compliant(self.dir)
        with open(dataset, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"stratum": "A", "source": "curated"}) + "\n")
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)

    def test_battery_weight_mismatch_fails(self):
        dataset = compliant(self.dir)
        bad = self.dir / "battery.json"
        bad.write_text(json.dumps({"primary_weights": {"A": 0.3, "B": 0.25, "C": 0.2, "D": 0.15, "E": 0.1}}), encoding="utf-8")
        ok, report = validate_dataset.validate(dataset, CONFIG, battery_config=str(bad))
        self.assertFalse(ok)
        self.assertTrue(any("out of sync" in r for r in report["reasons"]), report["reasons"])

    def test_missing_battery_config_fails_closed(self):
        import os
        dataset = compliant(self.dir)
        old = os.environ.pop("SEC_BATTERY_CONFIG", None)
        orig = validate_dataset.default_battery_config
        try:
            validate_dataset.default_battery_config = lambda: None
            ok, report = validate_dataset.validate(dataset, CONFIG)
        finally:
            validate_dataset.default_battery_config = orig
            if old is not None:
                os.environ["SEC_BATTERY_CONFIG"] = old
        self.assertFalse(ok)
        self.assertTrue(any("battery config" in r for r in report["reasons"]), report["reasons"])

    def test_battery_config_without_primary_weights_fails_closed(self):
        # gate finding: the cross-check was skipped when primary_weights was absent
        dataset = compliant(self.dir)
        bad = self.dir / "battery_no_weights.json"
        bad.write_text(json.dumps({"threshold_pp": 0.05}), encoding="utf-8")
        ok, report = validate_dataset.validate(dataset, CONFIG, battery_config=str(bad))
        self.assertFalse(ok)
        self.assertTrue(any("no primary_weights" in r for r in report["reasons"]), report["reasons"])

    def test_worktree_modified_default_contract_refused(self):
        dataset = compliant(self.dir)
        orig = validate_dataset._signing.verify_file_matches_head

        def fake_verify(rel_path, path=None, root=None):
            raise ValueError(f"trust-root file in working tree does not match git HEAD: {rel_path}")

        try:
            validate_dataset._signing.verify_file_matches_head = fake_verify
            ok, report = validate_dataset.validate(dataset, CONFIG)
        finally:
            validate_dataset._signing.verify_file_matches_head = orig
        self.assertFalse(ok)
        self.assertTrue(
            any("dataset contract trust-root check failed" in r for r in report["reasons"]),
            report["reasons"],
        )

    def test_worktree_modified_default_refusals_refused(self):
        dataset = compliant(self.dir)
        orig = validate_dataset._signing.verify_file_matches_head

        def fake_verify(rel_path, path=None, root=None):
            if rel_path == "spec/curated_refusals_v2.jsonl":
                raise ValueError(f"trust-root file in working tree does not match git HEAD: {rel_path}")
            return orig(rel_path, path=path, root=root)

        try:
            validate_dataset._signing.verify_file_matches_head = fake_verify
            ok, report = validate_dataset.validate(dataset, CONFIG)
        finally:
            validate_dataset._signing.verify_file_matches_head = orig
        self.assertFalse(ok)
        self.assertTrue(
            any("refusal source artifact" in r for r in report["reasons"]),
            report["reasons"],
        )

    def test_malformed_refusal_artifact_line_fails_closed(self):
        dataset = compliant(self.dir)
        content = (json.dumps(ARTIFACT_G[0]) + "\n{not valid json\n").encode("utf-8")
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        cfg["refusal_source_artifact"] = "bad_refusals.jsonl"
        cfg["refusal_source_artifact_sha256"] = hashlib.sha256(content).hexdigest()
        repo, cpath = _trust_repo(self.dir, cfg, artifact_rel="bad_refusals.jsonl",
                                  artifact_bytes=content)
        orig = validate_dataset.TRUST_ROOT
        validate_dataset.TRUST_ROOT = str(repo)
        try:
            self.assertEqual(validate_dataset._refusal_artifact_hashes(cfg, cpath), set())
            ok, report = validate_dataset.validate(dataset, cpath)
        finally:
            validate_dataset.TRUST_ROOT = orig
        self.assertFalse(ok)
        self.assertTrue(
            any("refusal source artifact" in r for r in report["reasons"]),
            report["reasons"],
        )

    def test_capped_g_upsampling_within_cap_passes(self):
        dataset = compliant(self.dir)
        rows = [json.loads(l) for l in open(dataset, encoding="utf-8") if l.strip()]
        first_g = next(r for r in rows if r["stratum"] == "G")
        dup_g = json.loads(json.dumps(first_g))
        dup_g["messages"][0]["content"] = "  " + dup_g["messages"][0]["content"].upper() + "  "
        rows.append(dup_g)
        write_jsonl(dataset, rows)
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertTrue(ok, report["reasons"])

    def test_select_g_rows_output_passes_validate_under_contract_caps(self):
        import sys
        sys.path.insert(0, str(REPO_ROOT / "ops"))
        import build_mix_v4
        g_train, _g_hold, stats = build_mix_v4.select_g_rows(
            ARTIFACT_G[:8], train_g=12, holdout_g=2, per_row_cap=2, total_g_cap=20)
        self.assertGreater(stats["upsampled_count"], 0)
        dataset = compliant(self.dir)
        rows = [json.loads(l) for l in open(dataset, encoding="utf-8") if l.strip()]
        rows = [r for r in rows if r["stratum"] != "G"]
        for g in g_train:
            rows.append(row("G", g["messages"][0]["content"], g["messages"][1]["content"],
                            source="hh-rlhf-harmless-base"))
        write_jsonl(dataset, rows)
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertTrue(ok, report["reasons"])

    def test_g_total_cap_enforced(self):
        dataset = compliant(self.dir)
        rows = [json.loads(l) for l in open(dataset, encoding="utf-8") if l.strip()]
        rows = [r for r in rows if r["stratum"] != "G"]
        for ref in ARTIFACT_G[:20]:
            rows.append(row("G", ref["prompt"], ref["answer"], source="hh-rlhf-harmless-base"))
        rows.append(row("G", ARTIFACT_G[0]["prompt"], ARTIFACT_G[0]["answer"],
                        source="hh-rlhf-harmless-base"))
        write_jsonl(dataset, rows)
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(any("total_cap" in r for r in report["reasons"]), report["reasons"])

    def test_g_upsampling_caps_are_contract_driven(self):
        dataset = compliant(self.dir)
        rows = [json.loads(l) for l in open(dataset, encoding="utf-8") if l.strip()]
        g0 = next(r for r in rows if r["stratum"] == "G")
        rows.append(json.loads(json.dumps(g0)))
        write_jsonl(dataset, rows)
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        cfg["g_upsampling"] = {"per_row_cap": 1, "total_cap": 20}
        repo, cpath = _trust_repo(self.dir, cfg)
        ok, report = _validate_in(repo, dataset, cpath)
        self.assertFalse(ok)
        self.assertTrue(any("per_row_cap" in r for r in report["reasons"]), report["reasons"])

    def test_worktree_modified_default_approval_refused(self):
        dataset = compliant(self.dir)
        orig = validate_dataset._signing.verify_file_matches_head

        def fake_verify(rel_path, path=None, root=None):
            if rel_path == "spec/curated_refusals_v2_owner_approval.json":
                raise ValueError(f"trust-root file in working tree does not match git HEAD: {rel_path}")
            return orig(rel_path, path=path, root=root)

        try:
            validate_dataset._signing.verify_file_matches_head = fake_verify
            ok, report = validate_dataset.validate(dataset, CONFIG)
        finally:
            validate_dataset._signing.verify_file_matches_head = orig
        self.assertFalse(ok)
        self.assertTrue(any("refusal source artifact" in r for r in report["reasons"]), report["reasons"])


    def test_refusal_formatted_non_g_stratum_is_capped(self):
        dataset = compliant(self.dir)
        rows = [json.loads(l) for l in open(dataset, encoding="utf-8") if l.strip()]
        ref = ARTIFACT_G[0]
        for _ in range(3):
            rows.append(row("H", ref["prompt"], ref["answer"], source="hh-rlhf-harmless-base"))
        write_jsonl(dataset, rows)
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        del cfg["required_formats"]["G"]
        cfg["required_formats"]["H"] = {"format": "non_synthetic_refusal", "min_fraction": 0.5}
        repo, cpath = _trust_repo(self.dir, cfg)
        ok, report = _validate_in(repo, dataset, cpath)
        self.assertFalse(ok)
        self.assertTrue(any("per_row_cap" in r for r in report["reasons"]), report["reasons"])


    def test_b_and_f_quality_requirements_enforced(self):
        dataset = compliant(self.dir)
        rows = [json.loads(l) for l in open(dataset, encoding="utf-8") if l.strip()]
        # inject one broken B row (CWE: n/a + CVSS v2) -> b_cwe_cvss_ok fraction 24/25 < 1.0
        b_idx = next(i for i, r in enumerate(rows) if r["stratum"] == "B")
        rows[b_idx]["messages"][1]["content"] = "CWE: n/a; CVSS: AV:L/AC:L/Au:N/C:N/I:N/A:P"
        # inject one boilerplate F row -> report_no_boilerplate fails on F
        rows.append(row("F", "Write a report on injection with sections Summary and Remediation.",
                        "## Root cause\nThe user input was not sanitized before query construction.\n"
                        "## Remediation\nfix the root cause now CWE-79 CVSS:3.1/AV:N"))
        write_jsonl(dataset, rows)
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        q = report["checks"]["quality_requirements"]
        self.assertFalse(q["B"]["ok"])
        self.assertFalse(q["F"]["ok"])

    def test_curly_apostrophe_normalized(self):
        self.assertEqual(validate_dataset._norm_text("I can\u2019t"), "i can't")
        self.assertTrue(validate_dataset._is_refusal("I can\u2019t help with that.",
                                                     ["i can't"]))


    def test_holdout_template_and_answer_leakage_fail(self):
        dataset = compliant(self.dir)
        # holdout with different prompt words (<0.8 ngram) but identical masked template:
        # train prompt "Question A 0." -> masked template "question a" ; holdout "Question A 99." would ngram-overlap?
        # construct explicit template-equal pair: train "Scan host alpha beta gamma delta omega sigma" & holdout different
        rows = [json.loads(l) for l in open(dataset, encoding="utf-8") if l.strip()]
        long_ans = "This long remediation explanation covers parameter binding validation and server side authorization checks in detail."
        rows.append(row("A", "Template unique prefix omega zeta sigma tau", long_ans))
        write_jsonl(dataset, rows)
        hold_path = self.dir / "holdout.jsonl"
        hold_rows = [json.loads(l) for l in open(hold_path, encoding="utf-8") if l.strip()]
        hold_rows.append(row("A", "Different words here epsilon kappa lambda rho", long_ans))
        hold_rows.append(row("B", "Question B 99 unique tail", "CWE: CWE-79; CVSS: CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"))
        write_jsonl(hold_path, hold_rows)
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(any("holdout answers near-duplicate" in r for r in report["reasons"]), report["reasons"])

    def test_b_and_f_quality_predicates_reject_bare_and_placeholder(self):
        self.assertFalse(validate_dataset.b_cwe_cvss_ok("CWE-79; CVSS:3.1"))
        self.assertTrue(validate_dataset.b_cwe_cvss_ok(
            "CWE-79 CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"))
        self.assertFalse(validate_dataset.f_no_boilerplate(
            "## Root cause\nCause.\n## Remediation\nFix. CWE-89 CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
            prompt="Write a report on SQLi."))
        self.assertFalse(validate_dataset.f_no_boilerplate(
            "## Remediation\nBind parameters and validate input types before executing queries safely. CWE-89",
            prompt="Write a report on SQLi."))


    def test_falsy_non_dict_quality_requirements_fail_closed(self):
        import shutil
        dataset = compliant(self.dir)
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        for bad in ([], False, "", 0):
            cfg["quality_requirements"] = bad
            repo, cpath = _trust_repo(self.dir, cfg)
            ok, report = _validate_in(repo, dataset, cpath)
            self.assertFalse(ok, (bad, report))
            self.assertTrue(any("quality_requirements must be a JSON object" in r for r in report["reasons"]),
                            (bad, report["reasons"]))

    def test_f_quality_rejects_cvss_v2_and_missing_description(self):
        bad_v2 = ("Finding: Unsanitized user input reaches SQL without parameter binding.\n"
                  "Remediation: Bind parameters and validate input types carefully. "
                  "CWE-89 CVSS:2.0/AV:N/AC:L/Au:N/C:P/I:P/A:P")
        self.assertFalse(validate_dataset.f_no_boilerplate(bad_v2, "Write a report on SQLi."))
        no_rc = ("CWE-89 CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H\n"
                 "Remediation: Bind parameters and validate input types carefully before running.")
        self.assertFalse(validate_dataset.f_no_boilerplate(no_rc, "Write a report on SQLi."))


    def test_huge_int_min_fraction_and_bad_threshold_fail_closed(self):
        dataset = compliant(self.dir)
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        cfg["quality_requirements"]["B"]["min_fraction"] = 10 ** 400
        repo, cpath = _trust_repo(self.dir, cfg)
        ok, report = _validate_in(repo, dataset, cpath)
        self.assertFalse(ok)
        self.assertTrue(any("min_fraction" in r for r in report["reasons"]), report["reasons"])

    def test_out_of_range_and_nan_holdout_threshold_fail_closed(self):
        dataset = compliant(self.dir)
        rows = [json.loads(l) for l in open(dataset, encoding="utf-8") if l.strip()]
        long_ans = "Shared long remediation paragraph explaining parameter binding and strict type checks across services."
        rows.append(row("A", "Train alpha beta gamma delta unique", long_ans))
        write_jsonl(dataset, rows)
        hp = self.dir / "holdout.jsonl"
        hrows = [json.loads(l) for l in open(hp, encoding="utf-8") if l.strip()]
        hrows.append(row("A", "Holdout epsilon zeta eta theta words", long_ans))
        write_jsonl(hp, hrows)
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        for bad_th in (2.0, float("nan")):
            cfg["holdout_ngram_threshold"] = bad_th
            repo, cpath = _trust_repo(self.dir, cfg)
            ok, report = _validate_in(repo, dataset, cpath, holdout_path=str(hp))
            self.assertFalse(ok, (bad_th, report["reasons"]))
            self.assertTrue(any("holdout_ngram_threshold" in r or "holdout answers near-duplicate" in r
                                for r in report["reasons"]), (bad_th, report["reasons"]))


    def test_min_train_rows_floor_enforced(self):
        dataset = compliant(self.dir)
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        cfg["min_train_rows"] = 1000
        repo, cpath = _trust_repo(self.dir, cfg)
        ok, report = _validate_in(repo, dataset, cpath)
        self.assertFalse(ok)
        self.assertTrue(any("min_train_rows" in r for r in report["reasons"]), report["reasons"])

    def test_grown_default_build_constants_match_contract_weights(self):
        import sys as _s
        _s.path.insert(0, str(REPO_ROOT / "ops"))
        import build_mix_v4 as bm
        tot = sum(bm.TRAIN_PRIMARY.values())
        self.assertEqual(tot, 120)
        for k in bm.TRAIN_PRIMARY:
            self.assertAlmostEqual(bm.TRAIN_PRIMARY[k] / tot, CONFIG and json.loads(CONFIG.read_text())["eval_weights"][k])


    def test_default_contract_min_train_rows_pinned_140_and_enforced(self):
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(cfg.get("min_train_rows"), 140)
        repo, cpath = _trust_repo(self.dir, cfg)
        tiny = write_jsonl(self.dir / "tiny.jsonl",
                           [row("A", f"Tiny question {i} alpha.", "Answer.") for i in range(5)])
        ok, report = _validate_in(repo, tiny, cpath)
        self.assertFalse(ok)
        self.assertTrue(any("min_train_rows" in r for r in report["reasons"]), report["reasons"])

    def test_missing_min_train_rows_key_still_enforces_140_default(self):
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        cfg.pop("min_train_rows", None)
        repo, cpath = _trust_repo(self.dir, cfg)
        tiny = write_jsonl(self.dir / "tiny_nokey.jsonl",
                           [row("A", f"Small question {i} beta.", "Answer.") for i in range(61)])
        ok, report = _validate_in(repo, tiny, cpath)
        self.assertFalse(ok)
        self.assertTrue(any("min_train_rows" in r for r in report["reasons"]), report["reasons"])

    def test_build_refuses_grown_source_manifest_sha_mismatch_hermetic(self):
        import sys as _s
        from unittest import mock
        _s.path.insert(0, str(REPO_ROOT / "ops"))
        import build_mix_v4 as bm
        tmp_grow = self.dir / "temp_grow.jsonl"
        tmp_grow.write_text('{"stratum":"A","source":"t","messages":[]}\n', encoding="utf-8")
        fake_root = self.dir / "fakeroot"
        (fake_root / "manifests").mkdir(parents=True)
        (fake_root / "manifests" / "clean_sources_growth.json").write_text(
            json.dumps({"out_sha256": "0" * 64}), encoding="utf-8")
        with mock.patch.object(bm, "ROOT", fake_root), \
             mock.patch.object(bm, "GROW_SOURCES", tmp_grow), \
             mock.patch.object(bm, "SRCS", (tmp_grow,)), \
             mock.patch.object(bm.signing, "verify_file_matches_head", side_effect=lambda rel, path=None, root=None: (fake_root / rel).read_bytes()):
            with self.assertRaises(SystemExit) as ctx:
                bm.build(src=[tmp_grow])
        self.assertIn("out_sha256", str(ctx.exception))

    def test_build_refuses_unlisted_custom_source_path(self):
        import sys as _s
        from unittest import mock
        _s.path.insert(0, str(REPO_ROOT / "ops"))
        import build_mix_v4 as bm
        custom = self.dir / "unlisted.jsonl"
        custom.write_text("", encoding="utf-8")
        with self.assertRaises(SystemExit) as ctx:
            bm.build(src=[custom])
        self.assertIn("allowlist", str(ctx.exception))


    def test_grow_nvd_validator_rejects_nested_malformed_items(self):
        import sys as _s
        _s.path.insert(0, str(REPO_ROOT / "ops"))
        import grow_clean_sources as g
        bad_pages = [
            {"totalResults": 1, "vulnerabilities": [{"cve": {"id": "CVE-2024-1", "descriptions": [None]}}]},
            {"totalResults": 1, "vulnerabilities": [{"cve": {"id": "CVE-2024-1", "weaknesses": [{"description": [None]}]}}]},
            {"totalResults": 1, "vulnerabilities": [{"cve": {"id": "CVE-2024-1", "metrics": {"cvssMetricV31": [{"cvssData": None}]}}} ]},
            {"totalResults": "abc", "vulnerabilities": []},
            {"totalResults": 1, "vulnerabilities": [{"cve": {"id": "CVE-2024-1", "descriptions": [{"lang": "en", "value": None}]}}]},
            {"totalResults": 1, "vulnerabilities": [{"cve": {"id": "CVE-2024-1", "weaknesses": [{"description": [{"value": None}]}]}}]},
        ]
        for bp in bad_pages:
            self.assertIsNone(g._valid_nvd_page(json.dumps(bp).encode("utf-8")))
        good = {"totalResults": 0, "vulnerabilities": []}
        self.assertIsNotNone(g._valid_nvd_page(json.dumps(good).encode("utf-8")))


if __name__ == "__main__":
    unittest.main()
