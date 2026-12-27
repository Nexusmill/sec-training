import hashlib
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ops import override_ledger, signing


class LedgerBytesAndLockTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.priv = self.d / "k"
        self.pub = self.d / "k.pub"
        signing.generate_keypair(str(self.priv), str(self.pub))
        self.orig_pub = signing.PUBLIC_KEY_PATH
        signing.PUBLIC_KEY_PATH = self.pub

    def tearDown(self):
        signing.PUBLIC_KEY_PATH = self.orig_pub
        self.tmp.cleanup()

    def test_non_utf8_returns_false_and_append_raises_valueerror(self):
        p = self.d / "l.json"
        p.write_bytes(b"\xff\xfebad")
        ok, reasons, _ = override_ledger.verify_chain(str(p))
        self.assertFalse(ok)
        self.assertTrue(any("UTF-8" in r for r in reasons), reasons)
        with self.assertRaises(ValueError):
            override_ledger.append_event(str(p), {"type": "diagnostic_skip"}, str(self.priv), "2026-12-26T00:00:00Z")

    def test_concurrent_appends_serialized_no_lost_records(self):
        p = self.d / "conc.json"
        override_ledger.init_ledger(str(p))
        nthreads, per = 6, 8
        errors = []
        def worker(tid):
            try:
                for i in range(per):
                    override_ledger.append_event(str(p), {"type": "diagnostic_skip", "t": tid, "i": i},
                                                 str(self.priv), "2026-12-26T00:00:00Z")
            except Exception as exc:
                errors.append(repr(exc))
        ths = [threading.Thread(target=worker, args=(k,)) for k in range(nthreads)]
        for th in ths:
            th.start()
        for th in ths:
            th.join(timeout=30)
        self.assertEqual(errors, [], f"concurrent append errors: {errors}")
        ok, reasons, ents = override_ledger.verify_chain(str(p))
        self.assertTrue(ok, reasons)
        self.assertEqual(len(ents), 1 + nthreads * per)

    def test_invalid_input_before_any_lock_or_dir_mutation(self):
        lp = self.d / "newsub" / "deep" / "l.json"
        ap = self.d / "newsub" / "deep" / "a.json"
        for bad_ev, bad_ts in (({"type": "not-allowed"}, "2026-12-26T00:00:00Z"),
                               ({"type": "diagnostic_skip"}, "")):
            with self.assertRaises(ValueError):
                override_ledger.append_and_anchor(str(lp), str(ap), bad_ev, str(self.priv), bad_ts)
            self.assertFalse((self.d / "newsub").exists())
            with self.assertRaises(ValueError):
                override_ledger.append_event(str(lp), bad_ev, str(self.priv), bad_ts)
            self.assertFalse((self.d / "newsub").exists())

    def test_append_and_anchor_invalid_on_existing_mutates_nothing(self):
        lp, ap = self.d / "l.json", self.d / "a.json"
        override_ledger.init_ledger(str(lp))
        override_ledger.write_anchor(str(ap), [override_ledger.genesis_record()], skip_max=10)
        before_l, before_a = lp.read_bytes(), ap.read_bytes()
        with self.assertRaises(ValueError):
            override_ledger.append_and_anchor(str(lp), str(ap), {"type": "diagnostic_skip"}, str(self.priv), 123)
        self.assertEqual(lp.read_bytes(), before_l)
        self.assertEqual(ap.read_bytes(), before_a)

    def test_second_replace_failure_rolls_back_first_replaced_file(self):
        lp, ap = self.d / "l.json", self.d / "a.json"
        override_ledger.init_ledger(str(lp))
        override_ledger.write_anchor(str(ap), [override_ledger.genesis_record()], skip_max=10)
        before_l, before_a = lp.read_bytes(), ap.read_bytes()
        real_rep = override_ledger._replace_staged
        calls = {"n": 0}
        def flaky(tmp, target):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("simulated disk failure on ledger replace")
            return real_rep(tmp, target)
        with mock.patch.object(override_ledger, "_replace_staged", side_effect=flaky):
            with self.assertRaises(OSError):
                override_ledger.append_and_anchor(str(lp), str(ap),
                                                  {"type": "diagnostic_skip"}, str(self.priv),
                                                  "2026-12-26T00:00:00Z")
        self.assertEqual(lp.read_bytes(), before_l)
        self.assertEqual(ap.read_bytes(), before_a)

    def test_rollback_failure_raises_explicit_mixed_state_error_not_silent(self):
        lp, ap = self.d / "l.json", self.d / "a.json"
        override_ledger.init_ledger(str(lp))
        override_ledger.write_anchor(str(ap), [override_ledger.genesis_record()], skip_max=10)
        real_rep = override_ledger._replace_staged
        calls = {"n": 0}
        def flaky(tmp, target):
            calls["n"] += 1
            if calls["n"] in (2, 3):
                raise OSError("simulated failure on replace or rollback")
            return real_rep(tmp, target)
        with mock.patch.object(override_ledger, "_replace_staged", side_effect=flaky):
            with self.assertRaises(RuntimeError) as cm:
                override_ledger.append_and_anchor(str(lp), str(ap),
                                                  {"type": "diagnostic_skip"}, str(self.priv),
                                                  "2026-12-26T00:00:00Z")
        self.assertIn("MIXED_STATE_ROLLBACK_FAILED", str(cm.exception))

    def test_verifier_rejects_invalid_timestamp_even_with_valid_signature(self):
        p = self.d / "l.json"
        override_ledger.init_ledger(str(p))
        prev = override_ledger.genesis_record()["entry_hash"]
        body = {"index": 1, "prev_hash": prev, "timestamp": "bad-timestamp", "event": {"type": "diagnostic_skip"}}
        pb = signing.canonical_record_bytes(body)
        rec = dict(body, entry_hash=hashlib.sha256(pb).hexdigest(), signature=signing.sign(str(self.priv), pb))
        doc = json.loads(p.read_text(encoding="utf-8"))
        doc["entries"].append(rec)
        p.write_text(json.dumps(doc), encoding="utf-8")
        ok, reasons, _ = override_ledger.verify_chain(str(p))
        self.assertFalse(ok)
        self.assertTrue(any("timestamp" in r for r in reasons), reasons)

    def test_verify_for_gate_io_error_status_and_shared_lock(self):
        p = self.d / "g.json"
        override_ledger.init_ledger(str(p))
        anch = {"count": 1, "head": override_ledger.genesis_record()["entry_hash"], "diagnostic_only_skip_max": 10}
        st, rs, ents, _ad = override_ledger.verify_for_gate(str(p), lambda: json.dumps(anch).encode())
        self.assertEqual(st, "ok", rs)
        self.assertEqual(override_ledger.verify_for_gate(str(p), lambda: json.dumps({"count": 2, "head": "0"*64}).encode())[0], "invalid")
        with mock.patch.object(type(p), "read_bytes", side_effect=OSError("transient storage outage")):
            st2, rs2, _, _ = override_ledger.verify_for_gate(str(p), lambda: json.dumps(anch).encode())
        self.assertEqual(st2, "io_error", rs2)

    def test_lock_fd_closed_when_posix_acquire_raises(self):
        target = self.d / "x.json"
        lk = override_ledger._LedgerLock(target)
        captured = []
        real_open = os.open
        def spy_open(path, flags, mode=0o777):
            fd = real_open(path, flags, mode)
            captured.append(fd)
            return fd
        fake_fcntl = types.SimpleNamespace(
            LOCK_EX=2, LOCK_UN=8,
            flock=lambda fd, op: (_ for _ in ()).throw(RuntimeError("simulated flock failure")))
        with mock.patch.object(override_ledger.os, "name", "posix"), \
                mock.patch.object(override_ledger.os, "open", side_effect=spy_open), \
                mock.patch.dict(sys.modules, {"fcntl": fake_fcntl}):
            with self.assertRaises(RuntimeError):
                lk.__enter__()
        self.assertIsNone(lk.fd)
        self.assertTrue(captured)
        with self.assertRaises(OSError):
            os.fstat(captured[0])

    def test_init_ledger_refuses_overwrite_and_preserves_history(self):
        p = self.d / "keep.json"
        override_ledger.init_ledger(str(p))
        override_ledger.append_event(str(p), {"type": "diagnostic_skip", "why": "keep-me"},
                                     str(self.priv), "2026-12-26T00:00:00Z")
        before = p.read_bytes()
        with self.assertRaises(ValueError):
            override_ledger.init_ledger(str(p))
        self.assertEqual(p.read_bytes(), before, "re-init destroyed existing signed history")

    def test_atomic_write_cleans_staged_temp_on_replace_failure(self):
        target = self.d / "target.json"
        real_rep = override_ledger._replace_staged
        with mock.patch.object(override_ledger, "_replace_staged", side_effect=OSError("replace denied")):
            with self.assertRaises(OSError):
                override_ledger._atomic_write(target, b'{"x":1}')
        leftovers = [p.name for p in self.d.iterdir() if p.name.startswith(target.name + ".") and not p.name.endswith(".lock")]
        self.assertEqual(leftovers, [], f"orphan staged temp files left behind: {leftovers}")


if __name__ == "__main__":
    unittest.main()
