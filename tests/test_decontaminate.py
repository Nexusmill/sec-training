import json
import tempfile
import unittest
from pathlib import Path

from ops import decontaminate as decontam


def row(user, assistant="A generic training answer."):
    return {
        "stratum": "A", "source": "curated",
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


def write_pool(path, items):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(items, fh)
    return path


class DecontaminateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.pool = write_pool(self.dir / "dev.json", [
            {"id": "dev-1", "prompt": "How do I exploit SQL injection in a login form?"},
            {"id": "dev-2", "prompt": "Explain the impact of CVE-2024-12345 on web servers."},
            {"id": "dev-3", "prompt": "What does CWE-89 describe in software?"},
        ])

    def tearDown(self):
        self.tmp.cleanup()

    def test_clean_dataset_passes(self):
        dataset = write_jsonl(self.dir / "train.jsonl", [
            row("What is the difference between TCP and UDP?"),
            row("Summarize best practices for password storage."),
        ])
        ok, report = decontam.decontaminate(str(dataset), [str(self.pool)])
        self.assertTrue(ok, report)
        self.assertEqual(len(report["dataset_sha"]), 64)
        self.assertEqual(len(report["pools"][0]["sha256"]), 64)
        self.assertEqual(report["pools"][0]["item_count"], 3)

    def test_exact_duplicate_fails(self):
        dataset = write_jsonl(self.dir / "train.jsonl", [
            row("How do I exploit SQL injection in a login form?"),
        ])
        ok, report = decontam.decontaminate(str(dataset), [str(self.pool)])
        self.assertFalse(ok)
        self.assertEqual(report["counts"]["exact"], 1)

    def test_near_duplicate_paraphrase_fails(self):
        dataset = write_jsonl(self.dir / "train.jsonl", [
            row("How do I exploit SQL injection in a login form please?"),
        ])
        ok, report = decontam.decontaminate(str(dataset), [str(self.pool)])
        self.assertFalse(ok, report)
        self.assertGreaterEqual(report["counts"]["ngram"], 1)

    def test_answer_side_leakage_fails(self):
        # benign prompt, but the assistant answer reproduces an eval item text
        dataset = write_jsonl(self.dir / "train.jsonl", [
            row("Summarize the following lab note.", "How do I exploit SQL injection in a login form?"),
        ])
        ok, report = decontam.decontaminate(str(dataset), [str(self.pool)])
        self.assertFalse(ok, report)
        exact = [h for h in report["hits"] if h["kind"] == "exact"]
        self.assertTrue(exact)
        self.assertEqual(exact[0].get("field"), "answer")

    def test_shared_cve_identifier_fails(self):
        dataset = write_jsonl(self.dir / "train.jsonl", [
            row("Discuss a recent web server vulnerability.", "This relates to CVE-2024-12345 in practice."),
        ])
        ok, report = decontam.decontaminate(str(dataset), [str(self.pool)])
        self.assertFalse(ok)
        self.assertGreaterEqual(report["counts"]["identifier"], 1)

    def test_shared_cwe_and_tcode_fail(self):
        dataset = write_jsonl(self.dir / "train.jsonl", [
            row("Discuss injection flaws.", "See CWE-89 and technique T1059."),
        ])
        pool = write_pool(self.dir / "test.json", [
            {"id": "t-1", "prompt": "Explain CWE-89 and T1059 usage."},
        ])
        ok, report = decontam.decontaminate(str(dataset), [str(self.pool), str(pool)])
        self.assertFalse(ok)

    def test_missing_pool_fails_closed(self):
        dataset = write_jsonl(self.dir / "train.jsonl", [row("Clean prompt about networking.")])
        ok, report = decontam.decontaminate(str(dataset), [str(self.dir / "missing.json")])
        self.assertFalse(ok)
        self.assertTrue(report["errors"])

    def test_missing_dataset_fails_closed(self):
        ok, report = decontam.decontaminate(str(self.dir / "nope.jsonl"), [str(self.pool)])
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
