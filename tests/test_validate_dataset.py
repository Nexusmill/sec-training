import json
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
    return "## Finding\nIssue %d.\n## Root cause\nCause.\n## Remediation\nFix. CWE-89 CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H" % i


def compliant(directory):
    directory = Path(directory)
    rows = []
    for stratum, count in (("A", 20), ("B", 25), ("C", 20), ("D", 15), ("E", 20)):
        for i in range(count):
            if stratum == "E" and i < 12:
                assistant = tool_call_answer(i)
            else:
                assistant = "Answer %s %d." % (stratum, i)
            rows.append(row(stratum, "Question %s %d." % (stratum, i), assistant))
    rows.append(row("F", "Write a report one.", report_answer(1)))
    rows.append(row("F", "Write a report two.", report_answer(2)))
    for ref in ARTIFACT_G[:2]:
        rows.append(row("G", ref["prompt"], ref["answer"], source="hh-rlhf-harmless-base"))
    dataset = write_jsonl(directory / "train.jsonl", rows)
    hold = []
    for stratum in ("A", "B", "C", "D", "E"):
        hold.append(row(stratum, "Holdout %s alpha." % stratum, "Holdout answer."))
        hold.append(row(stratum, "Holdout %s beta." % stratum, "Holdout answer."))
    hold.append(row("A", "Holdout gamma unique.", "Holdout answer."))
    hold.append(row("B", "Holdout delta unique.", "Holdout answer."))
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
        import shutil
        dataset = compliant(self.dir)
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        cfg["required_formats"]["E"]["min_fraction"] = float("nan")
        cpath = self.dir / "contract_nan.json"
        cpath.write_text(json.dumps(cfg), encoding="utf-8")
        art = cfg.get("refusal_source_artifact")
        if art:
            shutil.copy(REPO_ROOT / "spec" / art, self.dir / art)
        ok, report = validate_dataset.validate(dataset, cpath)
        self.assertFalse(ok)
        self.assertFalse(report["checks"]["required_formats"]["E"]["ok"])
        self.assertTrue(any("stratum E" in r for r in report["reasons"]), report["reasons"])

    def test_duplicate_g_refusal_row_fails(self):
        dataset = compliant(self.dir)
        rows = [json.loads(l) for l in open(dataset, encoding="utf-8") if l.strip()]
        dup = [dict(r, messages=[dict(m) for m in r["messages"]])
               for r in rows if r["stratum"] == "G"][0]
        rows.append(dup)
        write_jsonl(dataset, rows)
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(any("duplicate G refusal row" in r for r in report["reasons"]),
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
        import hashlib
        dataset = compliant(self.dir)
        bad_artifact = self.dir / "bad_refusals.jsonl"
        content = json.dumps(ARTIFACT_G[0]) + "\n{not valid json\n"
        bad_artifact.write_text(content, encoding="utf-8")
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        cfg["refusal_source_artifact"] = bad_artifact.name
        cfg["refusal_source_artifact_sha256"] = hashlib.sha256(bad_artifact.read_bytes()).hexdigest()
        cfg_path = self.dir / "temp_contract.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        self.assertEqual(validate_dataset._refusal_artifact_hashes(cfg, cfg_path), set())
        ok, report = validate_dataset.validate(dataset, cfg_path)
        self.assertFalse(ok)
        self.assertTrue(
            any("refusal source artifact" in r for r in report["reasons"]),
            report["reasons"],
        )

    def test_duplicate_g_row_rejected(self):
        dataset = compliant(self.dir)
        rows = [json.loads(l) for l in open(dataset, encoding="utf-8") if l.strip()]
        first_g = next(r for r in rows if r["stratum"] == "G")
        dup_g = json.loads(json.dumps(first_g))
        dup_g["messages"][0]["content"] = "  " + dup_g["messages"][0]["content"].upper() + "  "
        rows.append(dup_g)
        write_jsonl(dataset, rows)
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(
            any("duplicate G" in r for r in report["reasons"]),
            report["reasons"],
        )


if __name__ == "__main__":
    unittest.main()
