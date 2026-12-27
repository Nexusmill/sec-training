import contextlib
import hashlib
import http.client
import json
import math
import mmap
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ops import pre_train_gate, signing, reexec_audit, serving_bench_gate, promote_gate


@contextlib.contextmanager
def _stub_lock(p):
    with open(p, "rb") as fh:
        yield fh


def _child_http_server_source():
    return (
        "import json, sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    protocol_version='HTTP/1.1'\n"
        "    def do_GET(self):\n"
        "        b=b'{\"data\":[{\"id\":\"x\"}]}'\n"
        "        self.send_response(200); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)\n"
        "    def do_POST(self):\n"
        "        n=int(self.headers.get('Content-Length','0')); self.rfile.read(n)\n"
        "        b=json.dumps({'usage':{'completion_tokens':512},'choices':[{'message':{'content':'ok'}}]}).encode()\n"
        "        self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)\n"
        "    def log_message(self,*a): pass\n"
        "srv=HTTPServer(('127.0.0.1',int(sys.argv[1])),H)\nprint('READY',flush=True)\n"
        "srv.serve_forever()\n"
    )


class Phase0GatesCleanTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.priv = self.d / "k"
        self.pub = self.d / "k.pub"
        signing.generate_keypair(str(self.priv), str(self.pub))
        self.orig_pub = signing.PUBLIC_KEY_PATH
        signing.PUBLIC_KEY_PATH = self.pub
        self.pol = {"min_verified_traces": 2, "reexec_audit_n": 400, "reexec_audit_min_pass": 0.975}
        self.cfg = {"min_train_rows": 2}
        self.ds = self.d / "ds.jsonl"
        self.ds.write_text('{"a":1}\n{"a":2}\n', encoding="utf-8")
        self.ds_sha = hashlib.sha256(self.ds.read_bytes()).hexdigest()
        self.lic_man = self.d / "lic.json"
        self.lic_man.write_text(json.dumps({
            "sources": [{"id": "s1", "repo_url": "https://example.invalid/r", "commit_sha": "abc123",
                         "wrapper_spdx": "MIT", "components": [{"name": "c", "spdx": "MIT"}]}]
        }), encoding="utf-8")
        self.lm_sha = hashlib.sha256(self.lic_man.read_bytes()).hexdigest()
        self.aud = reexec_audit.build_signed_report(
            [True] * 390 + [False] * 10, 1, self.priv,
            dataset_sha256=self.ds_sha, license_manifest_sha256=self.lm_sha, teacher_kind="local_open_weight")
        self.aud_p = self.d / "audit.json"
        self.aud_p.write_text(json.dumps(self.aud), encoding="utf-8")

    def tearDown(self):
        signing.PUBLIC_KEY_PATH = self.orig_pub
        self.tmp.cleanup()

    def _policy(self):
        return dict(self.pol, license_policy_path=str(Path(pre_train_gate.__file__).resolve().parent.parent / "spec" / "license_policy.json"))

    def _audit_for_teacher(self, teacher):
        if teacher == "local_open_weight":
            return str(self.aud_p)
        ap = self.d / f"audit_{teacher}.json"
        if not ap.exists():
            doc = reexec_audit.build_signed_report(
                [True] * 390 + [False] * 10, 1, self.priv,
                dataset_sha256=self.ds_sha, license_manifest_sha256=self.lm_sha, teacher_kind=teacher)
            ap.write_text(json.dumps(doc), encoding="utf-8")
        return str(ap)

    def _receipts(self, teacher="local_open_weight", with_clearance=False, omit_teacher=False, ds_sha=None):
        r = {"reexec_audit_path": self._audit_for_teacher(teacher or "local_open_weight"),
             "license_manifest_path": str(self.lic_man),
             "dataset_sha256": self.ds_sha if ds_sha is None else ds_sha}
        if not omit_teacher:
            r["teacher_kind"] = teacher
        if with_clearance:
            pl = {"permitted_for_training": True, "teacher": "api-x"}
            cl = dict(pl, signature=signing.sign(str(self.priv), signing.canonical_record_bytes(pl)))
            cp = self.d / f"clear_{teacher}.json"
            cp.write_text(json.dumps(cl), encoding="utf-8")
            r["legal_clearance_path"] = str(cp)
        rp = self.d / f"receipts_{teacher}{'_omit' if omit_teacher else ''}.json"
        rp.write_text(json.dumps(r), encoding="utf-8")
        return str(rp)

    def test_receipt_verifier_positive_and_fail_closed_cases(self):
        pol = self._policy()
        self.assertTrue(pre_train_gate.verified_sft_receipts_check(str(self.ds), self.cfg, pol, self._receipts())[0])
        self.assertFalse(pre_train_gate.verified_sft_receipts_check(str(self.ds), self.cfg, pol, None)[0])
        self.assertFalse(pre_train_gate.verified_sft_receipts_check(str(self.ds), {"min_train_rows": 1}, pol, self._receipts())[0])
        self.assertFalse(pre_train_gate.verified_sft_receipts_check(str(self.ds), self.cfg, pol, self._receipts(teacher="paid_api"))[0])
        self.assertTrue(pre_train_gate.verified_sft_receipts_check(str(self.ds), self.cfg, pol, self._receipts(teacher="paid_api", with_clearance=True))[0])

    def test_missing_teacher_kind_never_defaults_to_exempt_local(self):
        pol = self._policy()
        for teacher, omit in ((None, True), ("", False), ("   ", False)):
            ok, why = pre_train_gate.verified_sft_receipts_check(
                str(self.ds), self.cfg, pol, self._receipts(teacher=teacher or "", omit_teacher=omit))
            self.assertFalse(ok)
            self.assertIn("teacher_kind", why)

    def test_cross_dataset_and_swapped_license_replay_denied(self):
        pol = self._policy()
        ds2 = self.d / "ds2.jsonl"
        ds2.write_text('{"b":1}\n{"b":2}\n{"b":3}\n', encoding="utf-8")
        ds2_sha = hashlib.sha256(ds2.read_bytes()).hexdigest()
        self.assertFalse(pre_train_gate.verified_sft_receipts_check(str(ds2), self.cfg, pol, self._receipts())[0])
        self.assertFalse(pre_train_gate.verified_sft_receipts_check(str(ds2), self.cfg, pol, self._receipts(ds_sha=ds2_sha))[0])
        lic_b = self.d / "lic_b.json"
        lic_b.write_text(json.dumps({
            "sources": [{"id": "s2", "repo_url": "https://example.invalid/r2", "commit_sha": "def456",
                         "wrapper_spdx": "MIT", "components": [{"name": "c2", "spdx": "MIT"}]}]
        }), encoding="utf-8")
        rp = json.loads(Path(self._receipts()).read_text(encoding="utf-8"))
        rp["license_manifest_path"] = str(lic_b)
        rp_sw = self.d / "receipts_sw.json"
        rp_sw.write_text(json.dumps(rp), encoding="utf-8")
        self.assertFalse(pre_train_gate.verified_sft_receipts_check(str(self.ds), self.cfg, pol, str(rp_sw))[0])
        bad_doc = dict(self.aud, dataset_sha256=ds2_sha)
        bad_p = self.d / "audit_tampered.json"
        bad_p.write_text(json.dumps(bad_doc), encoding="utf-8")
        clean_r = json.loads(Path(self._receipts(ds_sha=ds2_sha)).read_text(encoding="utf-8"))
        bad_r = dict(clean_r, reexec_audit_path=str(bad_p))
        rp_bad = self.d / "receipts_bad.json"
        rp_bad.write_text(json.dumps(bad_r), encoding="utf-8")
        ok4, why4 = pre_train_gate.verified_sft_receipts_check(str(ds2), self.cfg, pol, str(rp_bad))
        self.assertFalse(ok4)
        self.assertIn("signature", (why4 or "").lower(), why4)

    def test_unsigned_teacher_kind_edit_cannot_bypass_clearance(self):
        pol = self._policy()
        rp_paid = self._receipts(teacher="paid_api", with_clearance=True)
        self.assertTrue(pre_train_gate.verified_sft_receipts_check(str(self.ds), self.cfg, pol, rp_paid)[0])
        rec = json.loads(Path(rp_paid).read_text(encoding="utf-8"))
        rec["teacher_kind"] = "local_open_weight"
        rec.pop("legal_clearance_path", None)
        evil = self.d / "evil.json"
        evil.write_text(json.dumps(rec), encoding="utf-8")
        self.assertFalse(pre_train_gate.verified_sft_receipts_check(str(self.ds), self.cfg, pol, str(evil))[0])

    def test_license_manifest_single_read_toctou(self):
        pol = self._policy()
        orig_rb = Path.read_bytes
        state = {"done": False}
        def wrapped(self_p):
            data = orig_rb(self_p)
            if str(self_p) == str(self.lic_man) and not state["done"]:
                state["done"] = True
                self.lic_man.write_bytes(json.dumps({"sources": []}).encode("utf-8"))
            return data
        with mock.patch.object(Path, "read_bytes", wrapped):
            ok, why = pre_train_gate.verified_sft_receipts_check(str(self.ds), self.cfg, pol, self._receipts())
        self.assertTrue(state["done"])
        self.assertTrue(ok, why)

    def test_remediation_manifest_md_matches_json_snapshot_fix(self):
        jdoc = json.loads((REPO / "docs" / "remediation_manifest.json").read_text(encoding="utf-8"))
        mtxt = (REPO / "docs" / "REMEDIATION_MANIFEST.md").read_text(encoding="utf-8")
        rows = [r for r in jdoc["entries"] if r.get("id") == "P0-MODEL-SNAPSHOT-BIND"]
        self.assertEqual(len(rows), 1)
        self.assertIn(rows[0]["fix"], mtxt)

    def test_throughput_producer_consumer_interop(self):
        meas = [{"tok_s": 220.0, "completion_tokens": 512} for _ in range(5)]
        rep = serving_bench_gate.build_ignore_eos_report("a"*64, "b"*64, "qwen35-4b-cyber-v1", 200.0, 512, meas, True)
        self.assertEqual(rep["mode"], "throughput_ignore_eos")
        self.assertTrue(rep["ignore_eos"])
        self.assertEqual(promote_gate.check_serving(rep, "a"*64), [])
        bad = serving_bench_gate.build_ignore_eos_report("a"*64, "b"*64, "p", 200.0, 512,
                                                       [{"tok_s": 195.0, "completion_tokens": 512}] + meas[:4], True)
        self.assertFalse(bad["pass"])
        self.assertTrue(promote_gate.check_serving(bad, "a"*64))

    def test_builder_digests_numeric_bounds_and_json_safety(self):
        meas = [{"tok_s": 220.0, "completion_tokens": 512} for _ in range(4)]
        for bad_ms, bad_ini in ((None, "b"*64), ("not-hex", "b"*64), ("a"*64, None)):
            self.assertFalse(serving_bench_gate.build_ignore_eos_report(bad_ms, bad_ini, "p", 200.0, 512, meas, True)["pass"])
        self.assertFalse(serving_bench_gate.build_ignore_eos_report("a"*64, "b"*64, "p", 200.0, 512, meas, base_pass=False)["pass"])
        for bad_pt in (0, -4, 2.5, True, False):
            self.assertFalse(serving_bench_gate.build_ignore_eos_report("a"*64, "b"*64, "p", 200.0, bad_pt, meas, True)["pass"])
        for bad_v in (float("nan"), float("inf"), 10**1000, 10**5000):
            r = serving_bench_gate.build_ignore_eos_report("a"*64, "b"*64, "p", 200.0, 512,
                                                         [{"tok_s": bad_v, "completion_tokens": 512}] + meas[:3], True)
            self.assertFalse(r["pass"])
            json.dumps(r, allow_nan=False)
            self.assertFalse(serving_bench_gate.build_ignore_eos_report("a"*64, "b"*64, "p", bad_v, 512, meas, True)["pass"])
            json.dumps(serving_bench_gate.build_ignore_eos_report("a"*64, "b"*64, "p", 10**5000, bad_v, meas, True), allow_nan=False)
        for bad_pt in (10**1000, 10**5000):
            rp = serving_bench_gate.build_ignore_eos_report("a"*64, "b"*64, "p", 200.0, bad_pt, meas, True)
            self.assertFalse(rp["pass"])
            json.dumps(rp, allow_nan=False)
        even = [{"tok_s": v, "completion_tokens": 512} for v in (100, 200, 300, 400)]
        self.assertEqual(serving_bench_gate.build_ignore_eos_report("a"*64, "b"*64, "p", 50.0, 512, even, True)["measurement"]["median_tok_s"], 250.0)
        big = [{"tok_s": 1e308, "completion_tokens": 512}] * 2
        rb = serving_bench_gate.build_ignore_eos_report("a"*64, "b"*64, "p", 50.0, 512, big, True)
        self.assertTrue(math.isfinite(rb["measurement"]["median_tok_s"]))
        weird = [{"tok_s": 220.0, "completion_tokens": 512, "extra": object(), "nested": {"n": 10**5000}}]
        rw = serving_bench_gate.build_ignore_eos_report(object(), object(), object(), 200.0, 512, weird, True)
        json.dumps(rw, allow_nan=False)
        self.assertFalse(serving_bench_gate.build_ignore_eos_report("a"*64, "b"*64, "p", 200.0, 512, [None], True)["pass"])

    def test_missing_preset_structured_fail(self):
        ini = self.d / "models.ini"
        ini.write_text("[other]\nmodel = /nonexistent.gguf\n", encoding="utf-8")
        ok, rep = serving_bench_gate.evaluate_ignore_eos(str(ini), "absent", probe_tokens=512)
        self.assertFalse(ok and rep["pass"])
        with mock.patch.object(serving_bench_gate, "parse_ini_text", return_value=None):
            ok2, rep2 = serving_bench_gate.evaluate_ignore_eos(str(ini), "absent", probe_tokens=512)
        self.assertFalse(ok2 or rep2["pass"])

    def test_prelaunch_config_and_ini_sha_fail_before_measure(self):
        model_file = self.d / "dummy_model.gguf"
        model_file.write_bytes(b"dummy")
        ini = self.d / "models.ini"
        ini.write_text(f"[goodp]\nmodel = {model_file.as_posix()}\n", encoding="utf-8")
        meas = [{"tok_s": 220.0, "completion_tokens": 512} for _ in range(5)]
        for bad_pt, bad_mt in ((0, 200.0), (-4, 200.0), (2.5, 200.0), (True, 200.0), (512, float("nan")), (512, 0)):
            with mock.patch.object(serving_bench_gate, "_locked_model_read", side_effect=_stub_lock), \
                    mock.patch.object(serving_bench_gate, "quant_check", return_value=(True, "MOSTLY_Q8_0", None)), \
                    mock.patch.object(serving_bench_gate, "spec_check", return_value=(True, None)), \
                    mock.patch.object(serving_bench_gate, "measure_tps_ignore_eos", return_value=meas) as mm:
                ok, out = serving_bench_gate.evaluate_ignore_eos(str(ini), "goodp", min_tok_s=bad_mt, probe_tokens=bad_pt)
            self.assertFalse(ok or out["pass"])
            self.assertFalse(mm.called)
            self.assertTrue(any("probe_tokens" in r or "min_tok_s" in r for r in out["reasons"]), out["reasons"])

        # ini_sha read failure: real ini + model exist, read_bytes fails on ini -> fails before lock/measure with ini sha reason
        orig_rb = Path.read_bytes
        def flaky_rb(self_p):
            if str(self_p) == str(ini):
                raise OSError("ini read outage")
            return orig_rb(self_p)
        with mock.patch.object(Path, "read_bytes", flaky_rb):
            ok2, out2 = serving_bench_gate.evaluate_ignore_eos(str(ini), "goodp", probe_tokens=512)
        self.assertFalse(ok2 or out2["pass"])
        self.assertFalse(serving_bench_gate.build_ignore_eos_report("a"*64, None, "p", 200.0, 512, meas, True)["pass"])

    def test_ini_single_buffer_and_realpath_resolved_once(self):
        model_link = str(self.d / "link_model.gguf")
        model_real = str(self.d / "real_model.gguf")
        Path(model_real).write_bytes(b"MODEL_BYTES")
        ini = self.d / "models.ini"
        ini_bytes = f"[good]\nmodel = {model_link}\n".encode("utf-8")
        ini.write_bytes(ini_bytes)
        reads = {"ini": 0, "q_model": None, "m_model": None, "lock_path": None}
        orig_rb, orig_rt = Path.read_bytes, Path.read_text
        def spy_rb(self_p):
            if str(self_p) == str(ini):
                reads["ini"] += 1
            return orig_rb(self_p)
        def spy_rt(self_p, *a, **kw):
            if str(self_p) == str(ini):
                reads["ini"] += 1
            return orig_rt(self_p, *a, **kw)
        @contextlib.contextmanager
        def spy_lock(p):
            reads["lock_path"] = p
            with open(p, "rb") as fh:
                yield fh
        real_rp = os.path.realpath
        meas = [{"tok_s": 220.0, "completion_tokens": 512} for _ in range(5)]
        with mock.patch.object(Path, "read_bytes", spy_rb), mock.patch.object(Path, "read_text", spy_rt), \
                mock.patch.object(serving_bench_gate.os.path, "realpath", side_effect=lambda p: model_real if str(p) == model_link else real_rp(p)), \
                mock.patch.object(serving_bench_gate, "_locked_model_read", side_effect=spy_lock), \
                mock.patch.object(serving_bench_gate, "quant_check", side_effect=lambda p: (reads.__setitem__("q_model", p) or (True, "MOSTLY_Q8_0", None))), \
                mock.patch.object(serving_bench_gate, "spec_check", return_value=(True, None)), \
                mock.patch.object(serving_bench_gate, "measure_tps_ignore_eos", side_effect=lambda eng, pr, **kw: (reads.__setitem__("m_model", pr["model"]) or meas)):
            ok, out = serving_bench_gate.evaluate_ignore_eos(str(ini), "good", probe_tokens=512)
        self.assertTrue(ok and out["pass"], out["reasons"])
        self.assertEqual(reads["ini"], 1, reads)
        self.assertEqual(out["models_ini_sha256"], hashlib.sha256(ini_bytes).hexdigest())
        self.assertEqual(reads["q_model"], os.path.normcase(model_real))
        self.assertEqual(reads["m_model"], os.path.normcase(model_real))
        self.assertEqual(reads["lock_path"], os.path.normcase(model_real))

    @unittest.skipUnless(os.name == "nt", "Windows OS sharing lock")
    def test_windows_model_lock_blocks_write_and_replace_allows_mmap_and_non_nt_refuses(self):
        m = self.d / "m.gguf"
        o = self.d / "o.gguf"
        m.write_bytes(b"MODEL_A")
        o.write_bytes(b"MODEL_B")
        with serving_bench_gate._locked_model_read(m) as fh:
            with self.assertRaises(OSError):
                os.replace(o, m)
            with self.assertRaises(OSError):
                m.write_bytes(b"IN_PLACE")
            with open(m, "rb") as rf:
                mm = mmap.mmap(rf.fileno(), 0, access=mmap.ACCESS_READ)
                self.assertEqual(mm[:], b"MODEL_A")
                mm.close()
            self.assertEqual(serving_bench_gate._hash_open_file(fh), hashlib.sha256(b"MODEL_A").hexdigest())
        m.write_bytes(b"AFTER")
        with mock.patch.object(serving_bench_gate.os, "name", "posix"):
            with self.assertRaises(RuntimeError):
                with serving_bench_gate._locked_model_read(m):
                    pass

    @unittest.skipUnless(os.name == "nt", "Windows OS lock inside evaluate")
    def test_evaluate_holds_os_lock_during_quant_and_measure(self):
        model_f = self.d / "model.gguf"
        orig_b = b"ORIGINAL_MODEL_BYTES"
        model_f.write_bytes(orig_b)
        other_f = self.d / "other.gguf"
        other_f.write_bytes(b"OTHER")
        ini = self.d / "models.ini"
        ini.write_text(f"[good]\nmodel = {model_f.as_posix()}\n", encoding="utf-8")
        flags = {"rep": False, "wr": False}
        meas = [{"tok_s": 220.0, "completion_tokens": 512} for _ in range(5)]
        def qside(p):
            try:
                os.replace(other_f, p)
            except OSError:
                flags["rep"] = True
            return (True, "MOSTLY_Q8_0", None)
        def mside(*a, **kw):
            try:
                model_f.write_bytes(b"CORRUPT")
            except OSError:
                flags["wr"] = True
            return meas
        with mock.patch.object(serving_bench_gate, "quant_check", side_effect=qside), \
                mock.patch.object(serving_bench_gate, "spec_check", return_value=(True, None)), \
                mock.patch.object(serving_bench_gate, "measure_tps_ignore_eos", side_effect=mside):
            ok, out = serving_bench_gate.evaluate_ignore_eos(str(ini), "good", probe_tokens=512)
        self.assertTrue(flags["rep"] and flags["wr"], flags)
        self.assertTrue(ok and out["pass"], out["reasons"])
        self.assertEqual(out["model_sha256"], hashlib.sha256(orig_b).hexdigest())

    def test_port_precheck_and_port_oserror_fail_before_spawn(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        try:
            port = s.getsockname()[1]
            with mock.patch.object(serving_bench_gate.subprocess, "Popen", side_effect=AssertionError("Popen forbidden on occupied port")):
                with self.assertRaises(RuntimeError):
                    serving_bench_gate.measure_tps_ignore_eos("eng", {"model": "x"}, port=port, probe_tokens=32, n_runs=1)
        finally:
            s.close()
        fake_sock = mock.MagicMock()
        fake_sock.connect_ex.side_effect = OSError("socket subsystem failure")
        with mock.patch("socket.socket", return_value=fake_sock):
            with self.assertRaises(OSError):
                serving_bench_gate._port_in_use(18099)

    @unittest.skipUnless(os.name == "nt", "Windows TCP owner PID")
    def test_persistent_connection_owner_pid_and_measure_loop_against_real_child(self):
        model_f = self.d / "m.gguf"
        model_f.write_bytes(b"model")
        with _inprocess_http_server(str(model_f)) as (srv, port, _fp):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request("POST", "/v1/chat/completions", body=b"{}")
                conn.getresponse().read()
                self.assertTrue(serving_bench_gate._verify_conn_owner(conn, port, os.getpid()))
                with self.assertRaises(RuntimeError):
                    serving_bench_gate._verify_conn_owner(conn, port, os.getpid() + 4242)
            finally:
                conn.close()
        with _running_inprocess_server(str(model_f), "ok") as (port, holder):
            out = serving_bench_gate.measure_tps_ignore_eos("eng", {"model": str(model_f)}, port=port, probe_tokens=512, n_runs=3)
        self.assertEqual(len(out), 3)
        self.assertTrue(all(m["completion_tokens"] == 512 for m in out))



class _DummyProc:
    def __init__(self, srv):
        self.pid = os.getpid()
        self.returncode = None
        self._srv = srv
    def poll(self):
        return None
    def kill(self):
        pass


def _make_handler(model_path_str, mode, state):
    from http.server import BaseHTTPRequestHandler
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def do_GET(self):
            if self.path == "/props":
                state["props_calls"] = state.get("props_calls", 0) + 1
                if mode == "props_503_once" and state["props_calls"] == 1:
                    b = b"loading"
                    self.send_response(503)
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                    return
                b = json.dumps({"model_path": model_path_str}).encode()
            else:
                b = b'{"data":[{"id":"x"}]}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(n)
            if mode == "chat_503":
                b = b'{"usage":{"completion_tokens":512}}'
                self.send_response(503)
            else:
                b = json.dumps({"usage": {"completion_tokens": 512}, "choices": [{"message": {"content": "ok"}}]}).encode()
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        def log_message(self, *a):
            pass
    return H


def _build_server_tuple(port, model_path_str, mode):
    from http.server import HTTPServer
    state = {"props_calls": 0}
    srv = HTTPServer(("127.0.0.1", int(port)), _make_handler(model_path_str, mode, state))
    return srv, srv.server_address[1], state


@contextlib.contextmanager
def _inprocess_http_server(model_path_str, mode="ok"):
    import threading
    srv, port, _state = _build_server_tuple(0, model_path_str, mode)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield srv, port, None
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


@contextlib.contextmanager
def _running_inprocess_server(model_path_str, mode):
    """Start in-process HTTP server bound atomically on OS-assigned port 0 BEFORE measure_tps runs.

    The listening socket stays OPEN for the entire context; there is no reservation socket and no close/rebind.
    Popen is mocked to return a dummy handle to THIS process (server runs in this process), while _port_in_use is
    patched False ONLY so measure_tps's pre-launch check tolerates our already-listening server on that port.
    """
    import threading
    srv, port, _st = _build_server_tuple(0, model_path_str, mode)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    dummy = _DummyProc(srv)
    try:
        with mock.patch.object(serving_bench_gate, "_port_in_use", return_value=False), \
                mock.patch.object(serving_bench_gate, "build_server_args", side_effect=lambda eng, pr, p: ["x", "--port", str(p)]), \
                mock.patch.object(serving_bench_gate.subprocess, "Popen", return_value=dummy), \
                mock.patch.object(serving_bench_gate.time, "sleep", return_value=None):
            yield port, srv
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)




class Phase0ExtraTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.d = Path(self._td.name)

    def test_caller_timeout_applied_to_socket_not_stuck_at_5s(self):
        fake_conn = mock.MagicMock()
        fake_conn.sock = mock.MagicMock()
        serving_bench_gate._apply_timeout_to_conn(fake_conn, 37)
        self.assertEqual(fake_conn.timeout, 37.0)
        fake_conn.sock.settimeout.assert_called_with(37.0)

    @unittest.skipUnless(os.name == "nt", "Windows OS lock")
    def test_draft_model_path_resolved_and_locked_under_exit_stack(self):
        main_f = self.d / "main.gguf"
        draft_f = self.d / "draft.gguf"
        main_f.write_bytes(b"MAIN")
        draft_f.write_bytes(b"DRAFT_ORIG")
        ini = self.d / "models.ini"
        ini.write_text(f"[good]\nmodel = {main_f.as_posix()}\nspec-draft-model = {draft_f.as_posix()}\n", encoding="utf-8")
        meas = [{"tok_s": 220.0, "completion_tokens": 512} for _ in range(5)]
        seen = {"write_blocked": False, "draft_in_preset": None}
        def mside(eng, pr, **kw):
            seen["draft_in_preset"] = pr.get("spec-draft-model")
            try:
                draft_f.write_bytes(b"DRAFT_SWAPPED")
            except OSError:
                seen["write_blocked"] = True
            return meas
        with mock.patch.object(serving_bench_gate, "quant_check", return_value=(True, "MOSTLY_Q8_0", None)), \
                mock.patch.object(serving_bench_gate, "spec_check", return_value=(True, None)), \
                mock.patch.object(serving_bench_gate, "measure_tps_ignore_eos", side_effect=mside):
            ok, out = serving_bench_gate.evaluate_ignore_eos(str(ini), "good", probe_tokens=512)
        self.assertTrue(ok and out["pass"], out["reasons"])
        self.assertTrue(seen["write_blocked"], "draft model was not locked against writes")
        self.assertEqual(seen["draft_in_preset"], os.path.normcase(os.path.realpath(str(draft_f))))

    def test_builder_cleaned_measurement_values_match_pass_decision(self):
        r = serving_bench_gate.build_ignore_eos_report("a"*64, "b"*64, "p", 200.0, 512,
                                                     [{"tok_s": 10**16, "completion_tokens": 512}], base_pass=True)
        self.assertFalse(r["pass"], "raw 10**16 cleaned to None must not yield pass=True with null emitted tok_s")

    @unittest.skipUnless(os.name == "nt", "Windows TCP owner PID")
    def test_wrong_loaded_model_reported_by_process_refused(self):
        model_f = self.d / "m.gguf"
        model_f.write_bytes(b"locked model A")
        other_f = self.d / "other.gguf"
        other_f.write_bytes(b"other model B")
        with _running_inprocess_server(str(other_f), "ok") as (port, holder):
            with self.assertRaises(RuntimeError) as cm:
                serving_bench_gate.measure_tps_ignore_eos("eng", {"model": str(model_f)}, port=port, probe_tokens=512, n_runs=1)
        self.assertIn("model_path", str(cm.exception))

    @unittest.skipUnless(os.name == "nt", "Windows TCP owner PID")
    def test_http_503_chat_with_plausible_usage_rejected_as_throughput(self):
        model_f = self.d / "m.gguf"
        model_f.write_bytes(b"model")
        with _running_inprocess_server(str(model_f), "chat_503") as (port, holder):
            with self.assertRaises(RuntimeError) as cm:
                serving_bench_gate.measure_tps_ignore_eos("eng", {"model": str(model_f)}, port=port, probe_tokens=512, n_runs=2)
        self.assertIn("HTTP 503", str(cm.exception))

    @unittest.skipUnless(os.name == "nt", "Windows TCP owner PID")
    def test_props_503_at_startup_retried_then_succeeds(self):
        model_f = self.d / "m.gguf"
        model_f.write_bytes(b"model")
        with _running_inprocess_server(str(model_f), "props_503_once") as (port, holder):
            out = serving_bench_gate.measure_tps_ignore_eos("eng", {"model": str(model_f)}, port=port, probe_tokens=512, n_runs=2)
        self.assertEqual(len(out), 2)
        self.assertTrue(all(x["completion_tokens"] == 512 for x in out))


if __name__ == "__main__":
    unittest.main()
