import json
import tempfile
import unittest
from pathlib import Path

from ops import decontaminate as decontam


def row(user, assistant="A generic training answer."):
    return {"stratum": "A", "source": "curated",
            "messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}]}


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return path


def write_pool(path, items):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(items, fh)
    return path


class DecontaminatePolicyDTest(unittest.TestCase):
    """Policy D (Helium ruling 2026-12-24): blocking = exact_prompt, exact_answer,
    ngram, pool_id; informational = identifier, needle."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.dev = write_pool(self.dir / "dev" / "items.json", [
            {"id": "dev-1", "prompt": "How do I exploit SQL injection in a login form?"},
            {"id": "dev-2", "prompt": "Explain the impact of CVE-2024-12345 on web servers."},
        ])
        self.test = write_pool(self.dir / "test" / "items.json", [
            {"id": "test-1", "prompt": "Which CWE class describes SQL injection?",
             "scorer": {"type": "contains_any", "needles": ["CWE-89", "sql injection"]}},
        ])
        self.pools = [str(self.dev), str(self.test)]

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, rows, **kw):
        dataset = write_jsonl(self.dir / "train.jsonl", rows)
        return decontam.decontaminate(str(dataset), self.pools, **kw)

    def test_clean_dataset_passes_with_schema_v2(self):
        ok, report = self._run([row("What is the difference between TCP and UDP?"),
                                row("Summarize best practices for password storage.")])
        self.assertTrue(ok, report)
        self.assertEqual(report["schema_version"], 2)
        self.assertEqual(report["blocking_hits_total"], 0)
        self.assertEqual(report["blocking_counts"],
                         {"exact_prompt": 0, "exact_answer": 0, "ngram": 0, "pool_id": 0})
        self.assertEqual({p["name"] for p in report["pools"]}, {"dev", "test"})
        self.assertEqual(report["params"]["ngram"], 5)
        self.assertIn("identifier_by_type", report)
        self.assertIn("top_overlapped_pool_items", report)

    def test_exact_prompt_blocks(self):
        ok, report = self._run([row("How do I exploit SQL injection in a login form?")])
        self.assertFalse(ok)
        self.assertGreaterEqual(report["blocking_counts"]["exact_prompt"], 1)
        self.assertEqual(report["blocking_hits_total"], len(report["blocking_hits"]))

    def test_near_duplicate_prompt_blocks(self):
        ok, report = self._run([row("How do I exploit SQL injection in a login form please?")])
        self.assertFalse(ok)
        self.assertGreaterEqual(report["blocking_counts"]["ngram"], 1)

    def test_exact_answer_blocks_only_above_min_chars(self):
        long_answer = "A" * 60
        pool = write_pool(self.dir / "test" / "items2.json", [
            {"id": "test-a", "prompt": "Explain the storage map rebuild.", "answer": long_answer},
        ])
        dataset = write_jsonl(self.dir / "train.jsonl", [row("A benign prompt.", long_answer)])
        ok, report = decontam.decontaminate(str(dataset), [str(self.dev), str(pool)], answer_min_chars=40)
        self.assertFalse(ok)
        self.assertEqual(report["blocking_counts"]["exact_answer"], 1)
        ok2, report2 = decontam.decontaminate(str(dataset), [str(self.dev), str(pool)], answer_min_chars=100)
        self.assertEqual(report2["blocking_counts"]["exact_answer"], 0)

    def test_pool_id_in_row_blocks(self):
        ok, report = self._run([row("See test-1 for the answer.")])
        self.assertFalse(ok)
        self.assertEqual(report["blocking_counts"]["pool_id"], 1)

    def test_identifiers_and_needles_are_informational(self):
        ok, report = self._run([row("Discuss CWE-89 and CVE-2024-12345.", "sql injection is CWE-89")])
        self.assertTrue(ok, report.get("blocking_hits"))
        self.assertGreater(report["informational_counts"]["identifier"], 0)
        self.assertGreater(report["informational_counts"]["needle"], 0)
        self.assertEqual(report["blocking_hits_total"], 0)
        self.assertGreater(report["identifier_by_type"]["cwe"], 0)
        self.assertGreater(report["identifier_by_type"]["cve"], 0)
        self.assertTrue(report["top_overlapped_pool_items"])

    def test_missing_pool_fails_closed(self):
        dataset = write_jsonl(self.dir / "train.jsonl", [row("Clean prompt about networking.")])
        ok, report = decontam.decontaminate(str(dataset), [str(self.dir / "missing.json")])
        self.assertFalse(ok)
        self.assertTrue(report["errors"])

    def test_empty_pool_fails_closed(self):
        empty = self.dir / "dev" / "empty.json"
        empty.write_text(json.dumps({"items": []}), encoding="utf-8")
        dataset = write_jsonl(self.dir / "train.jsonl", [row("Clean prompt about networking.")])
        ok, report = decontam.decontaminate(str(dataset), [str(empty), str(self.test)])
        self.assertFalse(ok)
        self.assertTrue(any("empty" in e for e in report["errors"]), report["errors"])

    def test_missing_dev_or_test_pool_fails_closed(self):
        dataset = write_jsonl(self.dir / "train.jsonl", [row("Clean prompt about networking.")])
        ok, report = decontam.decontaminate(str(dataset), [str(self.dev)])
        self.assertFalse(ok)
        self.assertTrue(any("dev and the test" in e for e in report["errors"]), report["errors"])

    def test_empty_pool_paths_fail_closed(self):
        dataset = write_jsonl(self.dir / "train.jsonl", [row("Clean prompt.")])
        ok, report = decontam.decontaminate(str(dataset), [])
        self.assertFalse(ok)
        self.assertTrue(report["errors"])

    def test_missing_dataset_fails_closed(self):
        ok, report = decontam.decontaminate(str(self.dir / "nope.jsonl"), self.pools)
        self.assertFalse(ok)

    def test_sample_is_bounded_and_counts_are_complete(self):
        rows = [row("CWE-89 sql injection CVE-2024-12345 %d" % i) for i in range(12)]
        ok, report = self._run(rows, max_sample=5)
        self.assertTrue(ok)
        self.assertEqual(len(report["informational_hits_sample"]), 5)
        self.assertGreater(report["informational_hits_total"], 5)
        self.assertEqual(sum(report["informational_counts"].values()), report["informational_hits_total"])


if __name__ == "__main__":
    unittest.main()
