import json
import tempfile
import unittest
from pathlib import Path

from ops import bypasses


class BypassesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.path = self.dir / "bypasses.jsonl"
        self.secret = self.dir / "owner.key"
        self.secret.write_bytes(b"test-owner-secret-bytes")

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

    def rec(self, **overrides):
        return bypasses.record(self.entry(**overrides), path=self.path, secret_path=self.secret)

    def test_record_and_active_check(self):
        self.rec()
        active = bypasses.check("pre_train_gate", "2026-12-25", path=self.path, secret_path=self.secret)
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["owner_token"], "owner-1")

    def test_expired_bypass_not_active(self):
        self.rec()
        self.assertEqual(bypasses.check("pre_train_gate", "2027-01-01", path=self.path,
                                        secret_path=self.secret), [])
        self.assertEqual(len(bypasses.check("pre_train_gate", "2026-12-31", path=self.path,
                                            secret_path=self.secret)), 1)

    def test_scope_mismatch_not_active(self):
        self.rec()
        self.assertEqual(bypasses.check("other_scope", "2026-12-25", path=self.path,
                                        secret_path=self.secret), [])

    def test_check_without_secret_fails_closed(self):
        # gate finding: an unsigned forged entry was accepted when the caller
        # omitted the owner secret
        self.rec()
        with self.assertRaises(ValueError):
            bypasses.check("pre_train_gate", "2026-12-25", path=self.path)

    def test_forged_chain_entry_without_signature_is_refused(self):
        self.rec()
        entries = bypasses.load_bypasses(self.path)
        forged = dict(entries[-1])
        forged.pop("owner_sig", None)
        forged["id"] = "forged"
        forged["prev_hash"] = entries[-1]["entry_hash"]
        forged["entry_hash"] = bypasses._entry_hash(forged)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(forged, sort_keys=True) + "\n")
        with self.assertRaises(ValueError):
            bypasses.check("pre_train_gate", "2026-12-25", path=self.path, secret_path=self.secret)
        with self.assertRaises(ValueError):
            bypasses.check("pre_train_gate", "2026-12-25", path=self.path)

    def test_wildcard_scope_rejected(self):
        with self.assertRaises(ValueError):
            self.rec(scope="*")
        with self.assertRaises(ValueError):
            bypasses.check("*", "2026-12-25", path=self.path, secret_path=self.secret)

    def test_null_expiry_rejected(self):
        with self.assertRaises(ValueError):
            self.rec(expiry=None)

    def test_ttl_over_14_days_rejected(self):
        with self.assertRaises(ValueError):
            self.rec(date="2026-12-01", expiry="2026-12-20")  # 19 days
        self.assertEqual(bypasses.load_bypasses(self.path), [])

    def test_unsigned_record_rejected(self):
        with self.assertRaises(ValueError):
            bypasses.record(self.entry(), path=self.path)  # no secret_path

    def test_tampered_signature_fails_verify(self):
        self.rec()
        entries = bypasses.load_bypasses(self.path)
        entries[0]["reason"] = "tampered"
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(entries[0], sort_keys=True) + "\n")
        with self.assertRaises(ValueError):
            bypasses.check("pre_train_gate", "2026-12-25", path=self.path, secret_path=self.secret)

    def test_non_ascii_signature_is_a_value_error_not_a_crash(self):
        # gate finding: compare_digest raised TypeError on non-ASCII str
        self.rec()
        entries = bypasses.load_bypasses(self.path)
        forged = dict(entries[-1])
        forged["owner_sig"] = "sig-\u00e9\u00e8"
        forged["entry_hash"] = bypasses._entry_hash(forged)
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(forged, sort_keys=True) + "\n")
        with self.assertRaises(ValueError):
            bypasses.check("pre_train_gate", "2026-12-25", path=self.path, secret_path=self.secret)

    def test_tuple_bound_entry_only_matches_its_subject(self):
        self.rec(tuple_hash="a" * 64)
        self.assertEqual(len(bypasses.check("pre_train_gate", "2026-12-25", path=self.path,
                                            secret_path=self.secret, subject="a" * 64)), 1)
        self.assertEqual(bypasses.check("pre_train_gate", "2026-12-25", path=self.path,
                                        secret_path=self.secret, subject="b" * 64), [])
        # fail closed: a bound grant never matches when no subject is given
        self.assertEqual(bypasses.check("pre_train_gate", "2026-12-25", path=self.path,
                                        secret_path=self.secret), [])

    def test_tampered_chain_fails_load(self):
        self.rec()
        self.rec(id="b2", date="2026-12-24", expiry="2026-12-30")
        lines = self.path.read_text(encoding="utf-8").splitlines()
        # drop the first entry -> chain prev_hash broken
        self.path.write_text(lines[1] + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            bypasses.load_bypasses(self.path)

    def test_cli_record_and_check(self):
        rc = bypasses.main([
            "record", "--date", "2026-12-23", "--owner-token", "owner-1",
            "--reason", "cli test", "--scope", "gate", "--expiry", "2026-12-31",
            "--owner-secret", str(self.secret), "--path", str(self.path)])
        self.assertEqual(rc, 0)
        self.assertEqual(len(bypasses.load_bypasses(self.path)), 1)
        rc = bypasses.main(["check", "--scope", "gate", "--now-date", "2026-12-25",
                            "--owner-secret", str(self.secret), "--path", str(self.path)])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
