import json
import tempfile
import unittest
from pathlib import Path

from ops import bypasses


class BypassesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "bypasses.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def entry(self, **overrides):
        base = {
            "id": "b1", "date": "2026-12-23", "owner_token": "owner-1",
            "reason": "temporary exception", "scope": "pre_train_gate",
            "expiry": "2026-12-31",
        }
        base.update(overrides)
        return base

    def test_record_and_active_check(self):
        bypasses.record(self.entry(), path=self.path)
        active = bypasses.check("pre_train_gate", "2026-12-25", path=self.path)
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["owner_token"], "owner-1")

    def test_expired_bypass_not_active(self):
        bypasses.record(self.entry(), path=self.path)
        self.assertEqual(bypasses.check("pre_train_gate", "2027-01-01", path=self.path), [])
        # expiry on the query date itself still covers
        self.assertEqual(len(bypasses.check("pre_train_gate", "2026-12-31", path=self.path)), 1)

    def test_null_expiry_stays_active(self):
        bypasses.record(self.entry(expiry=None), path=self.path)
        self.assertEqual(len(bypasses.check("pre_train_gate", "2030-01-01", path=self.path)), 1)

    def test_scope_mismatch_not_active(self):
        bypasses.record(self.entry(), path=self.path)
        self.assertEqual(bypasses.check("other_scope", "2026-12-25", path=self.path), [])

    def test_missing_owner_token_rejected(self):
        with self.assertRaises(ValueError):
            bypasses.record(self.entry(owner_token=""), path=self.path)
        entry = self.entry()
        del entry["owner_token"]
        with self.assertRaises(ValueError):
            bypasses.record(entry, path=self.path)
        self.assertEqual(bypasses.load_bypasses(self.path), [])

    def test_cli_record_and_check(self):
        rc = bypasses.main([
            "record", "--date", "2026-12-23", "--owner-token", "owner-1",
            "--reason", "cli test", "--scope", "gate", "--expiry", "2026-12-31",
            "--path", str(self.path)])
        self.assertEqual(rc, 0)
        self.assertEqual(len(bypasses.load_bypasses(self.path)), 1)
        rc = bypasses.main(["check", "--scope", "gate", "--now-date", "2026-12-25", "--path", str(self.path)])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
