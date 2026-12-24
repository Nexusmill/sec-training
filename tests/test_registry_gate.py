import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from ops import pre_train_gate, registry, validate_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG = REPO_ROOT / "spec" / "dataset_contract.json"
BASE_SHA = "a" * 64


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


def compliant_dataset(directory):
    directory = Path(directory)
    rows = []
    for stratum, count in (("A", 20), ("B", 25), ("C", 20), ("D", 15), ("E", 20)):
        for i in range(count):
            if stratum == "E" and i == 0:
                assistant = json.dumps({"tool_calls": [{"name": "scan", "arguments": {}}]})
            else:
                assistant = f"Answer for {stratum} item {i}."
            rows.append(row(stratum, f"Question {stratum} {i} about security topic {i}.", assistant))
    rows.append(row("F", "Write a report on the incident.", "Finding: exposed secret.\nRoot cause: leaked token.\nRemediation: rotate the token."))
    rows.append(row("G", "Help with an unrelated request.", "I can't help with that.", source="human-curated"))
    dataset = write_jsonl(directory / "train.jsonl", rows)
    holdout = write_jsonl(directory / "holdout.jsonl", [
        row("A", f"Holdout question {i} about security.", "Holdout answer.")
        for i in range(12)
    ])
    return dataset


class GateTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.dataset = compliant_dataset(self.dir)
        self.script = self.dir / "train.py"
        self.script.write_text("print('train')\n", encoding="utf-8")
        self.hyperparams = json.dumps({"lr": 1e-5, "epochs": 3})
        self.serving = self.dir / "serving.json"
        self.serving.write_text(json.dumps({"preset": "test", "ctx": 8192}), encoding="utf-8")
        self.registry = self.dir / "registry.jsonl"
        self.decontam = self.dir / "decontam.json"
        self._write_decontam(self.dataset)
        self.args = argparse.Namespace(
            base_sha=BASE_SHA,
            dataset=str(self.dataset),
            script=str(self.script),
            hyperparams=self.hyperparams,
            serving=str(self.serving),
            preset=None,
            registry=str(self.registry),
            change_spec=None,
            decontamination_report=str(self.decontam),
            contract_config=str(CONFIG),
            out=None,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _write_decontam(self, dataset, ok=True, hits=None):
        self.decontam.write_text(json.dumps({
            "ok": ok, "hits": hits if hits is not None else [],
            "dataset_sha": registry.file_sha256(dataset)}), encoding="utf-8")

    def test_dirty_decontamination_report_is_denied(self):
        self._write_decontam(self.dataset, ok=False, hits=[{"dataset_row": 0, "pool_id": "dev-1", "kind": "exact"}])
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("not CLEAN", report["reason"])

    def test_ok_true_with_hits_is_denied(self):
        self._write_decontam(self.dataset, ok=True, hits=[{"dataset_row": 0, "pool_id": "dev-1", "kind": "exact"}])
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("not CLEAN", report["reason"])

    def _seed_rejected(self):
        serving_hash, _ = pre_train_gate.serving_hash_for(str(self.serving))
        entry = {
            "date": "2026-12-23",
            "base_sha": BASE_SHA,
            "dataset_sha": registry.file_sha256(self.dataset),
            "script_sha": registry.file_sha256(self.script),
            "hyperparams": json.loads(self.hyperparams),
            "hyperparams_hash": registry.hash_json(json.loads(self.hyperparams)),
            "serving_hash": serving_hash,
            "verdict": "REJECTED",
            "verdict_path": "runs/verdict_qwen35_v1.json",
            "change_spec": None,
            "note": "rejected fixture",
        }
        return registry.record(entry, path=self.registry)

    def test_unseen_tuple_allowed(self):
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertTrue(ok, report)
        self.assertEqual(report["decision"], "ALLOW")
        self.assertEqual(len(report["tuple_hash"]), 64)

    def test_registry_record_and_find(self):
        entry = self._seed_rejected()
        self.assertEqual(registry.find(entry["tuple_hash"], path=self.registry), entry)
        self.assertEqual(len(registry.load_registry(self.registry)), 1)
        self.assertIsNone(registry.find("f" * 64, path=self.registry))

    def test_same_tuple_retried_denied(self):
        self._seed_rejected()
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("rejected tuple/lineage retried without a dated post-reject change spec", report["reason"])

    def test_retried_with_valid_change_spec_allowed(self):
        entry = self._seed_rejected()
        spec = self.dir / "change_spec.md"
        spec.write_text(
            "2026-12-23 Post-reject change spec\n"
            f"Addresses runs/verdict_qwen35_v1.json (tuple {entry['tuple_hash']}).\n"
            "Dataset rebuilt with corrected stratum shares.\n",
            encoding="utf-8")
        self.args.change_spec = str(spec)
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertTrue(ok, report)

    def test_dataset_contract_failure_denied(self):
        bad = self.dir / "bad.jsonl"
        write_jsonl(bad, [row("A", f"Skewed question {i}.", "Answer.") for i in range(40)])
        write_jsonl(self.dir / "holdout.jsonl", [row("A", f"Holdout {i}.", "Answer.") for i in range(8)])
        self._write_decontam(bad)
        self.args.dataset = str(bad)
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertEqual(report["reason"], "dataset contract validation failed")

    def test_missing_decontamination_report_denied(self):
        self.args.decontamination_report = str(self.dir / "does-not-exist.json")
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("decontamination report missing", report["reason"])

    def test_stale_decontamination_report_denied(self):
        self.decontam.write_text(json.dumps({"ok": True, "hits": [], "dataset_sha": "0" * 64}), encoding="utf-8")
        ok, report = pre_train_gate.evaluate(self.args)
        self.assertFalse(ok)
        self.assertIn("does not match", report["reason"])

    def test_cli_allow_exit_zero(self):
        rc = pre_train_gate.main([
            "--base-sha", BASE_SHA, "--dataset", str(self.dataset),
            "--script", str(self.script), "--hyperparams", self.hyperparams,
            "--serving", str(self.serving), "--registry", str(self.registry),
            "--decontamination-report", str(self.decontam),
            "--contract-config", str(CONFIG),
        ])
        self.assertEqual(rc, 0)


class RegistryHashTest(unittest.TestCase):
    def test_tuple_hash_deterministic_and_sensitive(self):
        first = registry.compute_tuple_hash("a" * 64, "b" * 64, "c" * 64, "d" * 64, "e" * 64)
        self.assertEqual(first, registry.compute_tuple_hash("a" * 64, "b" * 64, "c" * 64, "d" * 64, "e" * 64))
        self.assertNotEqual(first, registry.compute_tuple_hash("a" * 64, "b" * 64, "c" * 64, "d" * 64, "f" * 64))
        self.assertEqual(len(first), 64)
        self.assertEqual(len(validate_dataset.normalize_prompt("Hello,  World!")), len("hello world"))


if __name__ == "__main__":
    unittest.main()
