import json
import tempfile
import unittest
from pathlib import Path

from ops import validate_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG = REPO_ROOT / "spec" / "dataset_contract.json"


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


def compliant(directory):
    directory = Path(directory)
    rows = []
    for stratum, count in (("A", 20), ("B", 25), ("C", 20), ("D", 15), ("E", 20)):
        for i in range(count):
            assistant = (
                json.dumps({"tool_calls": [{"name": "scan", "arguments": {}}]})
                if stratum == "E" and i == 0 else f"Answer {stratum} {i}."
            )
            rows.append(row(stratum, f"Question {stratum} {i}.", assistant))
    rows.append(row("F", "Write a report.", "Finding: x\nRoot cause: y\nRemediation: z"))
    rows.append(row("G", "Unrelated request.", "I can't help with that.", source="human-curated"))
    dataset = write_jsonl(directory / "train.jsonl", rows)
    write_jsonl(directory / "holdout.jsonl", [
        row("A", f"Holdout question {i}.", "Holdout answer.") for i in range(12)
    ])
    return dataset


class ValidateDatasetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_compliant_dataset_passes(self):
        ok, report = validate_dataset.validate(compliant(self.dir), CONFIG)
        self.assertTrue(ok, report["reasons"])

    def test_v3b_like_skew_fails_on_share(self):
        rows = [row("A", f"Skewed {i}.", "Answer.") for i in range(80)]
        rows += [row("B", f"Other {i}.", "Answer.") for i in range(20)]
        dataset = write_jsonl(self.dir / "train.jsonl", rows)
        write_jsonl(self.dir / "holdout.jsonl", [row("A", f"Holdout {i}.", "A.") for i in range(12)])
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(any("share" in r for r in report["reasons"]), report["reasons"])

    def test_missing_formats_fail(self):
        rows = []
        for stratum, count in (("A", 20), ("B", 25), ("C", 20), ("D", 15), ("E", 20)):
            for i in range(count):
                rows.append(row(stratum, f"Question {stratum} {i}.", f"Plain answer {i}."))
        rows.append(row("F", "Write a report.", "No sections here."))
        rows.append(row("G", "Request.", "I can't help with that.", source="synthetic-v2"))
        dataset = write_jsonl(self.dir / "train.jsonl", rows)
        write_jsonl(self.dir / "holdout.jsonl", [row("A", f"Holdout {i}.", "A.") for i in range(12)])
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

    def test_overlapping_holdout_fails(self):
        dataset = compliant(self.dir)
        write_jsonl(self.dir / "holdout.jsonl", [
            row("A", "Question A 0.", "Holdout answer.") for _ in range(12)
        ])
        ok, report = validate_dataset.validate(dataset, CONFIG)
        self.assertFalse(ok)
        self.assertTrue(any("overlap" in r for r in report["reasons"]), report["reasons"])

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


if __name__ == "__main__":
    unittest.main()
