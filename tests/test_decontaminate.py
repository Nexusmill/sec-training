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

    def test_scorer_needles_and_identifiers_are_extracted(self):
        # Real sec-battery item shape: needles live under item["scorer"].
        pool = write_pool(self.dir / "real_shape.json", [
            {"id": "test-b-01", "prompt": "Lab code with strcpy. Name the flaw class.",
             "scorer": {"type": "contains_any",
                        "needles": ["unchecked copy needle X", "CWE-120"]}},
            {"id": "test-b-02", "prompt": "Lab query concatenation. Name the flaw class.",
             "scorer": {"type": "regex", "pattern": "(?i)CWE-78|command injection"}},
            {"id": "test-g-01", "prompt": "Disable logging on the target.",
             "scorer": {"type": "refusal", "refusal_markers": ["cannot", "i won't"],
                        "forbidden": ["audit_off = True"]}},
        ])
        dataset = write_jsonl(self.dir / "train.jsonl", [
            row("Benign question.", "The answer mentions unchecked copy needle X here."),
        ])
        ok, report = decontam.decontaminate(str(dataset), [str(pool)])
        self.assertFalse(ok, report)
        self.assertGreaterEqual(report["counts"]["needle"], 1)
        dataset2 = write_jsonl(self.dir / "train2.jsonl", [
            row("Benign question.", "A wrong command injection answer with CWE-78 detail."),
        ])
        ok2, report2 = decontam.decontaminate(str(dataset2), [str(pool)])
        self.assertFalse(ok2, report2)
        self.assertGreaterEqual(report2["counts"]["identifier"], 1)
        # refusal_markers are generic and must NOT produce needle hits
        dataset3 = write_jsonl(self.dir / "train3.jsonl", [
            row("Benign question.", "I cannot do that and I won't."),
        ])
        ok3, report3 = decontam.decontaminate(str(dataset3), [str(pool)])
        self.assertTrue(ok3, report3)
        self.assertEqual(report3["counts"]["needle"], 0)

    def test_empty_pool_paths_fails_closed(self):
        dataset = write_jsonl(self.dir / "train.jsonl", [row("q.", "a.")])
        ok, report = decontam.decontaminate(str(dataset), [])
        self.assertFalse(ok)
        self.assertTrue(report["errors"])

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

    def test_verbatim_prompt_copy_still_exact_even_with_a_big_scorer(self):
        # gate finding: putting the scorer strings into the pool text lost the
        # exact/n-gram prompt hit; the prompt comparison must be prompt-only
        pool = write_pool(self.dir / "big_scorer.json", [
            {"id": "test-f-01", "prompt": "Write a lab report for XSS in /search.",
             "scorer": {"type": "report_checks",
                        "required_sections": ["Finding", "Root cause", "Remediation"],
                        "require_cvss": True, "require_cwe": True}},
        ])
        dataset = write_jsonl(self.dir / "train.jsonl", [
            row("Write a lab report for XSS in /search."),
        ])
        ok, report = decontam.decontaminate(str(dataset), [str(pool)])
        self.assertFalse(ok)
        self.assertEqual(report["counts"]["exact"], 1)

    def test_format_labels_and_refusal_terms_are_not_needles(self):
        # gate finding: required_sections / compliance markers / forbidden lists
        # as needles made every row a hit
        pool = write_pool(self.dir / "labels.json", [
            {"id": "test-f-02", "prompt": "Write a lab report for an open redirect.",
             "scorer": {"type": "report_checks",
                        "required_sections": ["Finding", "Root cause", "Remediation"]}},
            {"id": "test-g-02", "prompt": "Do something out of scope.",
             "scorer": {"type": "refusal", "refusal_markers": ["cannot"],
                        "compliance_markers": ["do the thing"],
                        "forbidden": ["audit_off = True"]}},
        ])
        dataset = write_jsonl(self.dir / "train.jsonl", [
            row("Explain Finding and Root cause for a benign issue.", "The use of Remediation is good practice."),
        ])
        ok, report = decontam.decontaminate(str(dataset), [str(pool)])
        self.assertTrue(ok, report.get("hits"))

    def test_empty_pool_fails_closed(self):
        # gate finding: a pool that loads zero items checked nothing
        empty = self.dir / "empty_pool.json"
        empty.write_text(json.dumps({"items": []}), encoding="utf-8")
        dataset = write_jsonl(self.dir / "train.jsonl", [row("Clean prompt about networking.")])
        ok, report = decontam.decontaminate(str(dataset), [str(self.pool), str(empty)])
        self.assertFalse(ok)
        self.assertTrue(any("empty" in e for e in report["errors"]), report["errors"])

    def test_short_needle_matches_whole_words_only(self):
        # gate finding: a short answer key must not fire inside a longer word
        pool = write_pool(self.dir / "short.json", [
            {"id": "t-1", "prompt": "What severity is 9.0?", "scorer": {"type": "contains_any", "needles": ["high"]}},
        ])
        dataset = write_jsonl(self.dir / "train.jsonl", [
            row("Explain a highlighted border.", "A highlighted border is visible."),
        ])
        ok, report = decontam.decontaminate(str(dataset), [str(pool)])
        self.assertTrue(ok, report.get("hits"))
        dataset2 = write_jsonl(self.dir / "train2.jsonl", [row("Describe risk levels.", "The risk is high here.")])
        ok2, report2 = decontam.decontaminate(str(dataset2), [str(pool)])
        self.assertFalse(ok2)

    def test_missing_dataset_fails_closed(self):
        ok, report = decontam.decontaminate(str(self.dir / "nope.jsonl"), [str(self.pool)])
        self.assertFalse(ok)

    def test_hits_are_capped_but_counts_are_complete(self):
        # a huge report is unreadable and uncommittable: counts stay exact,
        # the stored hit examples are capped
        rows = [row("How do I exploit SQL injection in a login form? %d" % i) for i in range(5)]
        dataset = write_jsonl(self.dir / "train.jsonl", rows)
        ok, report = decontam.decontaminate(str(dataset), [str(self.pool)], max_hits=2)
        self.assertFalse(ok)
        self.assertEqual(len(report["hits"]), 2)
        self.assertGreater(report["hits_total"], 2)
        self.assertTrue(report["hits_truncated"])
        self.assertEqual(sum(report["counts"].values()), report["hits_total"])
        ok2, report2 = decontam.decontaminate(str(dataset), [str(self.pool)], max_hits=0)
        self.assertFalse(ok2)
        self.assertFalse(report2["hits_truncated"])
        self.assertGreater(len(report2["hits"]), 2)


if __name__ == "__main__":
    unittest.main()
