import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ops"))
import make_dataset_manifest as mdm
import split_holdout as sh


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def row(stratum, source, prompt, answer):
    r = {"stratum": stratum, "messages": [{"role": "user", "content": prompt},
                                          {"role": "assistant", "content": answer}]}
    if source is not None:
        r["source"] = source
    return r


class TestDatasetManifest(unittest.TestCase):
    def test_counts_strata_sources_char_stats(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_jsonl(Path(d) / "data.jsonl", [
                row("A", "nvd-api", "hi", "ok"),          # chars 2 + 2 = 4
                row("A", None, "hello", "world"),          # 5 + 5 = 10
                row("B", "attack-stix", "x", "y"),         # 1 + 1 = 2
            ])
            m = mdm.build_manifest(p)
            self.assertEqual(m["rows"], 3)
            self.assertEqual(m["strata"], {"A": 2, "B": 1})
            self.assertEqual(m["sources"], {"attack-stix": 1, "nvd-api": 1, "null": 1})
            self.assertEqual(m["char_stats"], {"min": 2, "median": 4, "max": 10, "total": 16})
            self.assertEqual(len(m["sha256"]), 64)
            self.assertEqual(m["sha256"], mdm.sha256_file(p))
            self.assertEqual(m["generator"], mdm.DEFAULT_UNKNOWN_GENERATOR)

    def test_row_manifest_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            rows = [row("A", "nvd-api", "prompt one", "answer one")]
            p = write_jsonl(Path(d) / "data.jsonl", rows)
            m = mdm.build_manifest(p)
            entry = m["row_manifest"][0]
            self.assertEqual(entry["index"], 0)
            self.assertEqual(entry["stratum"], "A")
            self.assertEqual(entry["source"], "nvd-api")
            self.assertEqual(entry["prompt_sha256"],
                             hashlib.sha256(b"prompt one").hexdigest())
            canonical = json.dumps(rows[0], sort_keys=True, separators=(",", ":"),
                                   ensure_ascii=False).encode("utf-8")
            self.assertEqual(entry["row_sha256"], hashlib.sha256(canonical).hexdigest())

    def test_out_writes_rows_file_and_records_sha(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_jsonl(Path(d) / "data.jsonl", [row("A", "s", "p1", "a1"),
                                                     row("B", "s", "p2", "a2")])
            out = Path(d) / "manifest.json"
            m = mdm.build_manifest(p, out=str(out))
            self.assertTrue(out.exists())
            rows_path = Path(str(out) + ".rows.jsonl")
            self.assertTrue(rows_path.exists())
            self.assertEqual(m["row_manifest_sha256"], mdm.sha256_file(rows_path))
            self.assertEqual(m["row_manifest_path"], str(rows_path))
            self.assertEqual(len(rows_path.read_text(encoding="utf-8").splitlines()), 2)
            on_disk = json.loads(out.read_text(encoding="utf-8"))
            self.assertNotIn("row_manifest", on_disk)
            self.assertEqual(on_disk["row_manifest_sha256"], m["row_manifest_sha256"])

    def test_holdout_block(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_jsonl(Path(d) / "train.jsonl", [row("A", "s", "p", "a")])
            h = write_jsonl(Path(d) / "holdout.jsonl", [row("A", "s", "p2", "a2"),
                                                         row("C", "s", "p3", "a3")])
            m = mdm.build_manifest(p, holdout_path=str(h))
            self.assertEqual(m["holdout"]["rows"], 2)
            self.assertEqual(m["holdout"]["strata"], {"A": 1, "C": 1})
            self.assertEqual(m["holdout"]["sha256"], mdm.sha256_file(h))
            self.assertEqual(m["holdout"]["path"], str(h))

    def test_empty_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "empty.jsonl"; p.write_text("", encoding="utf-8")
            m = mdm.build_manifest(p)
            self.assertEqual(m["rows"], 0)
            self.assertEqual(m["char_stats"], {"min": 0, "median": 0, "max": 0, "total": 0})


class TestSplitHoldout(unittest.TestCase):
    def test_stratum_below_minimum_stays_in_train(self):
        rows = [row("A", "s", "p%d" % i, "a") for i in range(9)]
        rows += [row("B", "s", "q%d" % i, "a") for i in range(20)]
        train, holdout = sh.split_rows(rows, fraction=0.1, seed=20261223)
        self.assertEqual(len([r for r in holdout if r["stratum"] == "A"]), 0)
        self.assertEqual(len([r for r in holdout if r["stratum"] == "B"]), 2)
        self.assertEqual(len(train) + len(holdout), 29)

    def test_deterministic_and_disjoint(self):
        rows = [row("B", "s", "p%d" % i, "a") for i in range(50)]
        first = sh.split_rows(rows, fraction=0.1, seed=42)
        second = sh.split_rows(rows, fraction=0.1, seed=42)
        self.assertEqual(first, second)
        train_prompts = {r["messages"][0]["content"] for r in first[0]}
        hold_prompts = {r["messages"][0]["content"] for r in first[1]}
        self.assertEqual(len(hold_prompts), 5)
        self.assertTrue(train_prompts.isdisjoint(hold_prompts))
        self.assertEqual(len(first[0]) + len(first[1]), 50)

    def test_holdout_count_minimum_one(self):
        self.assertEqual(sh.holdout_count(10, 0.1), 1)
        self.assertEqual(sh.holdout_count(9, 0.5), 0)
        self.assertEqual(sh.holdout_count(100, 0.1), 10)


if __name__ == "__main__":
    unittest.main()
