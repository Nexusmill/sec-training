import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ops import bypasses, signing


class BypassesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.path = self.dir / "bypasses.jsonl"
        self.priv = self.dir / "owner.key"
        self.pub = self.dir / "owner.pub"
        signing.generate_keypair(str(self.priv), str(self.pub))
        self._pub_patch = signing.PUBLIC_KEY_PATH
        signing.PUBLIC_KEY_PATH = self.pub

    def tearDown(self):
        signing.PUBLIC_KEY_PATH = self._pub_patch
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
        return bypasses.record(self.entry(**overrides), path=self.path,
                               private_key_path=str(self.priv))

    def test_record_and_active_check(self):
        self.rec()
        active = bypasses.check("pre_train_gate", "2026-12-25", path=self.path)
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["owner_token"], "owner-1")

    def test_expired_bypass_not_active(self):
        self.rec()
        self.assertEqual(bypasses.check("pre_train_gate", "2027-01-01", path=self.path), [])
        self.assertEqual(len(bypasses.check("pre_train_gate", "2026-12-31", path=self.path)), 1)

    def test_scope_mismatch_not_active(self):
        self.rec()
        self.assertEqual(bypasses.check("other_scope", "2026-12-25", path=self.path), [])

    def test_record_without_private_key_fails_closed(self):
        with self.assertRaises(ValueError):
            bypasses.record(self.entry(), path=self.path)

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
            bypasses.check("pre_train_gate", "2026-12-25", path=self.path)

    def test_tampered_signature_fails_verify(self):
        self.rec()
        entries = bypasses.load_bypasses(self.path)
        entries[0]["owner_sig"] = "0" * 128
        with self.assertRaises(ValueError):
            bypasses.verify_signatures(entries)

    def test_record_with_non_owner_key_is_refused(self):
        other_priv = self.dir / "other.key"
        other_pub = self.dir / "other.pub"
        signing.generate_keypair(str(other_priv), str(other_pub))
        with self.assertRaises(ValueError):
            bypasses.record(self.entry(), path=self.path, private_key_path=str(other_priv))
        self.assertFalse(self.path.exists() and self.path.read_text(encoding="utf-8").strip())

    def test_non_ascii_signature_is_a_value_error_not_a_crash(self):
        self.rec()
        entries = bypasses.load_bypasses(self.path)
        entries[0]["owner_sig"] = "\u00e9" * 128
        with self.assertRaises(ValueError):
            bypasses.verify_signatures(entries)

    def test_tampered_chain_fails_load(self):
        self.rec()
        self.rec(id="b2", reason="second")
        lines = self.path.read_text(encoding="utf-8").splitlines()
        second = json.loads(lines[1])
        second["reason"] = "tampered"
        lines[1] = json.dumps(second, sort_keys=True)
        self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            bypasses.load_bypasses(self.path)

    def test_null_expiry_rejected(self):
        with self.assertRaises(ValueError):
            self.rec(expiry=None)

    def test_ttl_over_14_days_rejected(self):
        with self.assertRaises(ValueError):
            self.rec(expiry="2027-02-01")

    def test_wildcard_scope_rejected(self):
        with self.assertRaises(ValueError):
            self.rec(scope="*")

    def test_tuple_bound_entry_only_matches_its_subject(self):
        self.rec(tuple_hash="a" * 64)
        self.assertEqual(len(bypasses.check("pre_train_gate", "2026-12-25", path=self.path,
                                            subject="a" * 64)), 1)
        self.assertEqual(bypasses.check("pre_train_gate", "2026-12-25", path=self.path,
                                        subject="b" * 64), [])
        self.assertEqual(bypasses.check("pre_train_gate", "2026-12-25", path=self.path), [])

    def test_future_dated_grant_not_active(self):
        self.rec(date="2026-12-30", expiry="2026-12-31")
        self.assertEqual(bypasses.check("pre_train_gate", "2026-12-25", path=self.path), [])
        self.assertEqual(len(bypasses.check("pre_train_gate", "2026-12-30", path=self.path)), 1)

    def test_cli_record_and_check(self):
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = bypasses.main(["record", "--id", "cli1", "--date", "2026-12-23",
                                "--owner-token", "owner-1", "--reason", "cli", "--scope", "s1",
                                "--expiry", "2026-12-31", "--owner-key", str(self.priv),
                                "--path", str(self.path)])
        self.assertEqual(rc, 0, buf.getvalue())
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = bypasses.main(["check", "--scope", "s1", "--now-date", "2026-12-25",
                                 "--path", str(self.path)])
        self.assertEqual(rc2, 0, buf2.getvalue())
        self.assertIn("owner-1", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
