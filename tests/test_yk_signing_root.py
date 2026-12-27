import hashlib
import os
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ops import signing, yk_owner_sign as yk


def _p384_keypair():
    priv = ec.generate_private_key(ec.SECP384R1())
    pub = priv.public_key()
    spki = pub.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return priv, pub, spki


def _init_repo_with_key(repo: Path, key_text: str):
    kp = repo / "spec" / "owner_ed25519_public.key"
    kp.parent.mkdir(parents=True, exist_ok=True)
    kp.write_text(key_text + "\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "spec/owner_ed25519_public.key"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "pin key"], check=True, capture_output=True)


def _mk_rm_spy(sink, key=None, real=True):
    """Hermetic rmtree spy: records call count and optionally performs real deletion via saved shutil reference."""
    import shutil as _shutil_mod
    real_rm = _shutil_mod.rmtree
    def _spy(path, *a, **k):
        if key is None:
            sink.append(1)
        else:
            sink[key] = sink.get(key, 0) + 1
        if real:
            return real_rm(path, ignore_errors=True)
        return None
    return _spy


class TestYkEcdsaRootVerify(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.orig_pub = signing.PUBLIC_KEY_PATH
        self.priv, self.pub, self.spki = _p384_keypair()
        self.spki_hex = self.spki.hex()
        self.msg = b"canonical-yubikey-payload-test"
        import tempfile as _tf_s
        self._pre_yk_tdirs = set(Path(_tf_s.gettempdir()).glob('yk-sign-*'))
    def tearDown(self):
        try:
            pre = getattr(self, "_pre_yk_tdirs", set())
            if "tempfile" in globals() or True:
                import tempfile as _tf
                for d in set(Path(_tf.gettempdir()).glob("yk-sign-*")) - pre:
                    try:
                        # Runs AFTER all mock.patch context managers inside the test have exited (no mocked child exists)
                        import shutil as _sh
                        _sh.rmtree(d, ignore_errors=True)
                    except Exception:
                        pass
        finally:
            signing.PUBLIC_KEY_PATH = self.orig_pub
            self.tmp.cleanup()

    def test_verify_ecdsa_der_hex_signature_via_nondefault_key_path_and_ed25519_still_ok(self):
        kp = self.d / "pub.key"
        kp.write_text(self.spki_hex + "\n", encoding="utf-8")
        signing.PUBLIC_KEY_PATH = kp
        sig = self.priv.sign(self.msg, ec.ECDSA(hashes.SHA384())).hex()
        self.assertTrue(signing.verify(self.msg, sig))
        self.assertFalse(signing.verify(self.msg + b"!", sig))
        other_priv = ec.generate_private_key(ec.SECP384R1())
        other_sig = other_priv.sign(self.msg, ec.ECDSA(hashes.SHA384())).hex()
        self.assertFalse(signing.verify(self.msg, other_sig))
        self.assertFalse(signing.verify(self.msg, "zz"))
        self.assertFalse(signing.verify(self.msg, "a" * 128))  # 128-hex Ed25519-shaped sig must not pass P-384
    def test_verify_with_head_key_ecdsa_p384_and_curated_approval_p256_curve_refused(self):
        repo = self.d / "repo"
        _init_repo_with_key(repo, self.spki_hex)
        sig = self.priv.sign(self.msg, ec.ECDSA(hashes.SHA384())).hex()
        with mock.patch.dict("os.environ", {"SEC_OWNER_PUBLIC_KEY_SHA256": ""}):
            self.assertTrue(signing._verify_with_head_key(self.msg, sig, root=repo))
            self.assertFalse(signing._verify_with_head_key(self.msg + b"x", sig, root=repo))
            self.assertFalse(signing._verify_with_head_key(self.msg, sig[:-2], root=repo))
        # P-256 key rejected as non-P-384 root
        # Curve-refusal test: signature MUST be valid under the pinned P-256 public key itself so wrong-key rejection cannot pass vacuously
        p256_priv = ec.generate_private_key(ec.SECP256R1())
        p256_spki = p256_priv.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        repo2 = self.d / "repo2"
        _init_repo_with_key(repo2, p256_spki.hex())
        s256 = p256_priv.sign(self.msg, ec.ECDSA(hashes.SHA384())).hex()
        p256_priv.public_key().verify(bytes.fromhex(s256), self.msg, ec.ECDSA(hashes.SHA384()))
        with mock.patch.dict("os.environ", {"SEC_OWNER_PUBLIC_KEY_SHA256": ""}):
            self.assertFalse(signing._verify_with_head_key(self.msg, s256, root=repo2))

    def test_java_compile_cli_help_bounded_java_reads_and_docs_polymorphism(self):
        import inspect
        base = Path(__file__).resolve().parent.parent
        java_src = (base / "ops" / "yk_java" / "YkRawSign.java").read_text(encoding="utf-8")
        py_src = (base / "ops" / "yk_owner_sign.py").read_text(encoding="utf-8")
        self.assertIn("System.in.read()", java_src)
        self.assertIn("Arrays.fill(pinChars", java_src)
        self.assertIn("Arrays.fill(pinRaw", java_src)
        self.assertIn("static byte[] readBounded(Path p)", java_src)
        self.assertNotIn("Files.readAllBytes", java_src)
        self.assertNotIn("pinStr", java_src)
        self.assertEqual(py_src.count('if __name__ == "__main__":'), 1)
        self.assertNotIn("read_bytes()", py_src)
        pc_txt = (base / "ops" / "program_contract.py").read_text(encoding="utf-8")
        self.assertIn("Ed25519 or ECDSA P-384 signature", pc_txt.splitlines()[0])
        r = subprocess.run([sys.executable, str(base / "ops" / "yk_owner_sign.py"), "--help"], capture_output=True, text=True, timeout=20)
        self.assertEqual(r.returncode, 0, r.stderr[-300:])
        javac = Path(r"E:\tools\jdk-21\bin\javac.exe")
        if javac.is_file():
            cls_out = self.d / "javac_out"
            cls_out.mkdir()
            rc = subprocess.run([str(javac), "-encoding", "UTF-8", "-d", str(cls_out), str(base / "ops" / "yk_java" / "YkRawSign.java")],
                                capture_output=True, timeout=60)
            self.assertEqual(rc.returncode, 0, (rc.stderr or b"").decode("utf-8", errors="replace")[-400:])

    def test_helper_args_timeout_bool_and_16mib_boundaries_and_bounded_file_reader(self):
        for bad in ("-1", "abc", "100"):
            with self.assertRaises(ValueError):
                yk.build_token_cfg_text("x.dll", bad)
        for bad_msgs in ([], [b""]):
            with self.assertRaises(ValueError):
                yk.sign_messages_batch(bad_msgs)
        with self.assertRaises(ValueError):
            yk.sign_messages_batch([b"m"], timeout=True)
        with self.assertRaises(ValueError):
            yk.sign_messages_batch([b"x" * (16 * 1024 * 1024)])
        with mock.patch.object(yk, "_expected_spki_from_head", side_effect=RuntimeError("reached-head-resolution")):
            with self.assertRaises(RuntimeError) as cm:
                yk.sign_messages_batch([b"x" * (16 * 1024 * 1024 - 1)])
        self.assertIn("reached-head-resolution", str(cm.exception))
        # Bounded file reader refuses sparse >=16 MiB without reading unbounded and rejects oversized sig files
        big_p = self.d / "sparse16.bin"
        with open(big_p, "wb") as fh:
            fh.truncate(16 * 1024 * 1024)
        with self.assertRaises(ValueError):
            yk._read_bounded_file(big_p, 16 * 1024 * 1024)
        ok_p = self.d / "small.bin"
        ok_p.write_bytes(b"abc")
        self.assertEqual(yk._read_bounded_file(ok_p, 1025), b"abc")

    def test_expected_spki_from_head_rejects_p256_der_and_non_der_and_enforces_oob(self):
        p256_priv = ec.generate_private_key(ec.SECP256R1())
        p256_spki = p256_priv.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        with mock.patch.object(yk.signing, "_git_head_public_key_hex", return_value=p256_spki.hex()), \
                mock.patch.dict("os.environ", {"SEC_OWNER_PUBLIC_KEY_SHA256": ""}, clear=False):
            with self.assertRaises(ValueError):
                yk._expected_spki_from_head()
        with mock.patch.object(yk.signing, "_git_head_public_key_hex", return_value=b"\x30\x03\x01\x01\xff".hex()), \
                mock.patch.dict("os.environ", {"SEC_OWNER_PUBLIC_KEY_SHA256": ""}, clear=False):
            with self.assertRaises(ValueError):
                yk._expected_spki_from_head()
        raw = self.spki
        with mock.patch.object(yk.signing, "_git_head_public_key_hex", return_value=raw.hex()), \
                mock.patch.dict("os.environ", {"SEC_OWNER_PUBLIC_KEY_SHA256": "0" * 64}, clear=False), \
                mock.patch.object(yk.subprocess, "Popen", side_effect=AssertionError("no Popen on OOB mismatch")):
            with self.assertRaises(ValueError):
                yk.sign_messages_batch([b"m"])

    def _mock_java_env(self):
        fake_jdk = self.d / "jdk" / "bin"
        fake_jdk.mkdir(parents=True, exist_ok=True)
        (fake_jdk / "java.exe").write_bytes(b"")
        (fake_jdk / "javac.exe").write_bytes(b"")
        lib_p = self.d / "lib.dll"
        lib_p.write_bytes(b"")
        return {"YK_JAVA_HOME": str(fake_jdk.parent), "YK_PKCS11_LIB": str(lib_p)}

    def test_batch_happy_path_stdin_pin_and_head_sha_bound(self):
        env = self._mock_java_env()
        head_sha = hashlib.sha256(self.spki).hexdigest()
        captured = {}
        class FakeProc:
            pid = 777001
            returncode = 0
            def communicate(self, input=None, timeout=None):
                captured["stdin_bytes"] = input
                return (b"OK", b"")
            def poll(self): return 0
            def wait(self, timeout=None): return 0
        def fake_popen(args, stdin=None, stdout=None, stderr=None, creationflags=0):
            self.assertEqual(stdin, subprocess.PIPE)
            self.assertEqual(creationflags, 0)
            wi = args.index("YkRawSign")
            captured["exp_sha_arg"] = args[wi + 2]
            out_dir = Path(args[wi + 3])
            in_files = args[wi + 4:]
            captured["n_inputs"] = len(in_files)
            for i, f in enumerate(in_files):
                (out_dir / f"sig_{i}.bin").write_bytes(self.priv.sign(Path(f).read_bytes(), ec.ECDSA(hashes.SHA384())))
            return FakeProc()
        with mock.patch.dict("os.environ", env, clear=False), \
                mock.patch.object(yk, "_expected_spki_from_head", return_value=self.spki), \
                mock.patch.object(yk, "_compile_java", return_value=None), \
                mock.patch.object(yk.getpass, "getpass", return_value="12345678") as gp_mock, \
                mock.patch.object(yk.subprocess, "Popen", side_effect=fake_popen):
            hexs = yk.sign_messages_batch([b"m1", b"m2"])
        gp_mock.assert_called_once()
        self.assertEqual(captured["stdin_bytes"], b"12345678\n")
        self.assertEqual(captured["exp_sha_arg"], head_sha)
        self.assertEqual(len(hexs), 2)
        self.assertTrue(yk.verify_der_ecdsa_p384(b"m2", bytes.fromhex(hexs[1]), self.spki))

    def test_oversized_child_signature_file_rejected_before_verify(self):
        env = self._mock_java_env()
        class FakeProc:
            pid = 777005
            returncode = 0
            def communicate(self, input=None, timeout=None): return (b"", b"")
            def poll(self): return 0
            def wait(self, timeout=None): return 0
        def fat_popen(args, **kw):
            wi = args.index("YkRawSign")
            out_dir = Path(args[wi + 3])
            (out_dir / "sig_0.bin").write_bytes(b"A" * 2048)  # oversized child output
            return FakeProc()
        with mock.patch.dict("os.environ", env, clear=False), \
                mock.patch.object(yk, "_expected_spki_from_head", return_value=self.spki), \
                mock.patch.object(yk, "_compile_java", return_value=None), \
                mock.patch.object(yk.getpass, "getpass", return_value="123456"), \
                mock.patch.object(yk.subprocess, "Popen", side_effect=fat_popen):
            with self.assertRaises(ValueError):
                yk.sign_messages_batch([b"message"])

    def test_budget_confirmation_precondition_on_batch_and_make_envelope(self):
        env = self._mock_java_env()
        m_contract = json.dumps({"budget_ceiling_usd": 500.0, "x": 1}, sort_keys=True).encode()
        # Wrong typed budget in batch -> ValueError BEFORE getpass/PIN and BEFORE Popen
        with mock.patch.object(yk, "_expected_spki_from_head", return_value=self.spki), \
                mock.patch("builtins.input", return_value="10"), \
                mock.patch.object(yk.getpass, "getpass", side_effect=AssertionError("PIN prompted before budget confirm")) as gp, \
                mock.patch.object(yk.subprocess, "Popen", side_effect=AssertionError("spawned")):
            with self.assertRaises(ValueError):
                yk.sign_messages_batch([m_contract])
        # make_envelope signer= callable gate: missing confirm or wrong value refused and callable never invoked
        from ops import program_contract
        calls = []
        def fake_signer(body):
            calls.append(body)
            return "ab" * 50
        p = {"budget_ceiling_usd": 500.0, "min_verified_tasks": 10}
        with self.assertRaises(ValueError):
            program_contract.make_envelope(p, signer=fake_signer)
        with self.assertRaises(ValueError):
            program_contract.make_envelope(p, signer=fake_signer, confirm_budget_ceiling=50.0)
        self.assertEqual(calls, [])
        env_out = program_contract.make_envelope(p, signer=fake_signer, confirm_budget_ceiling=500.0)
        self.assertEqual(env_out["signature"], "ab" * 50)
        self.assertEqual(calls, [signing.canonical_record_bytes(p)])

    def test_batch_rejects_valid_der_from_non_root_key(self):
        env = self._mock_java_env()
        attacker = ec.generate_private_key(ec.SECP384R1())
        class FakeProc:
            pid = 777002
            returncode = 0
            def communicate(self, input=None, timeout=None): return (b"", b"")
            def poll(self): return 0
            def wait(self, timeout=None): return 0
        def bad_popen(args, **kw):
            wi = args.index("YkRawSign")
            (Path(args[wi + 3]) / "sig_0.bin").write_bytes(attacker.sign(b"message", ec.ECDSA(hashes.SHA384())))
            return FakeProc()
        with mock.patch.dict("os.environ", env, clear=False), \
                mock.patch.object(yk, "_expected_spki_from_head", return_value=self.spki), \
                mock.patch.object(yk, "_compile_java", return_value=None), \
                mock.patch.object(yk.getpass, "getpass", return_value="123456"), \
                mock.patch.object(yk.subprocess, "Popen", side_effect=bad_popen):
            with self.assertRaises(RuntimeError):
                yk.sign_messages_batch([b"message"])

    def test_child_lifecycle_poll_and_unreaped_runtimeerror_in_inner_and_outer(self):
        import subprocess as real_subprocess
        env = self._mock_java_env()
        # A: KI in communicate + taskkill succeeds -> child exits before rmtree, KI re-raised
        st_a = {"rmtree": 0}
        class PA:
            pid = 771111
            returncode = None
            def __init__(self): self._x = None
            def poll(self): return self._x
            def communicate(self, input=None, timeout=None): raise KeyboardInterrupt()
            def wait(self, timeout=None):
                if self._x is None: self._x = 0
                return self._x
            def kill(self): self._x = -9
        pa = PA()
        with mock.patch.dict("os.environ", env, clear=False), \
                mock.patch.object(yk, "_expected_spki_from_head", return_value=self.spki), \
                mock.patch.object(yk, "_compile_java", return_value=None), \
                mock.patch.object(yk.getpass, "getpass", return_value="123456"), \
                mock.patch.object(yk.subprocess, "Popen", return_value=pa), \
                mock.patch.object(yk.subprocess, "run", side_effect=lambda *a, **k: (setattr(pa, "_x", -9) or mock.Mock(returncode=0))), \
                mock.patch.object(yk.shutil, "rmtree", side_effect=_mk_rm_spy(st_a, "rmtree", real=True)):
            with self.assertRaises(KeyboardInterrupt):
                yk.sign_messages_batch([b"m"])
        self.assertEqual(st_a["rmtree"], 1)

        # B: unreaped child (poll None forever, kill fails) -> RuntimeError('did not terminate') and NO rmtree
        st_b = {"rmtree": 0}
        class PB:
            pid = 772222
            returncode = None
            def poll(self): return None
            def communicate(self, input=None, timeout=None):
                raise real_subprocess.TimeoutExpired("java", 1)
            def wait(self, timeout=None):
                raise real_subprocess.TimeoutExpired("java", 1)
            def kill(self): pass
        with mock.patch.dict("os.environ", env, clear=False), \
                mock.patch.object(yk, "_expected_spki_from_head", return_value=self.spki), \
                mock.patch.object(yk, "_compile_java", return_value=None), \
                mock.patch.object(yk.getpass, "getpass", return_value="123456"), \
                mock.patch.object(yk.subprocess, "Popen", return_value=PB()), \
                mock.patch.object(yk.subprocess, "run", side_effect=OSError("taskkill failed")), \
                mock.patch.object(yk.shutil, "rmtree", side_effect=_mk_rm_spy(st_b, "rmtree", real=False)):
            with self.assertRaisesRegex(RuntimeError, "did not terminate"):
                yk.sign_messages_batch([b"m"], timeout=1)
        self.assertEqual(st_b["rmtree"], 0)

        # C: outer-finally path exercised by helper Popen returning child whose communicate succeeds? Test helper directly returns False on surviving child
        with mock.patch.object(yk.os, "name", "nt"), \
                mock.patch.object(yk.subprocess, "run", side_effect=OSError("hermetic mocked kill failure")) as kill_m:
            self.assertFalse(yk._terminate_and_reap_child(PB()))
            self.assertTrue(kill_m.called)
        class PBposix(PB):
            def __init__(self):
                self.killed = False
            def kill(self):
                self.killed = True
        pbp = PBposix()
        with mock.patch.object(yk.os, "name", "posix"):
            self.assertFalse(yk._terminate_and_reap_child(pbp))
        self.assertTrue(pbp.killed)

    def test_check_pubkey_bad_slot_env_and_live_sha_exit_codes(self):
        import io, contextlib
        # Bad YK_PKCS11_SLOT_INDEX env must return JSON rc=2 cleanly, never uncaught ValueError
        buf_bad = io.StringIO()
        with mock.patch.dict("os.environ", {"YK_PKCS11_SLOT_INDEX": "abc"}, clear=False), contextlib.redirect_stdout(buf_bad):
            rc_bad = yk.main(["--check-pubkey"])
        self.assertEqual(rc_bad, 2)
        self.assertFalse(json.loads(buf_bad.getvalue())["ok"])

        buf = io.StringIO()
        with mock.patch.dict("os.environ", {"YK_PKCS11_SLOT_INDEX": "1"}, clear=False), \
                mock.patch.object(yk, "_expected_spki_from_head", return_value=self.spki), contextlib.redirect_stdout(buf):
            rc = yk.main(["--check-pubkey"])
        out = json.loads(buf.getvalue())
        self.assertEqual(out["live_head_spki_sha256"], hashlib.sha256(self.spki).hexdigest())
        self.assertEqual(rc, 2)
    def test_budget_decimal_exactness_escaped_and_nested_keys(self):
        # Lossy float trap: 2**53+1 vs 2**53 must NOT confirm equal via Decimal; use real batch API via input
        big = 9007199254740993
        m_big = json.dumps({"budget_ceiling_usd": big}).encode()
        with mock.patch.object(yk, "_expected_spki_from_head", return_value=self.spki), \
                mock.patch("builtins.input", return_value="9007199254740992"), \
                mock.patch.object(yk.getpass, "getpass", side_effect=AssertionError("PIN prompted on lossy budget mismatch")), \
                mock.patch.object(yk.subprocess, "Popen", side_effect=AssertionError("spawned")):
            with self.assertRaises(ValueError):
                yk.sign_messages_batch([m_big])
        # make_envelope big int mismatch refused
        from ops import program_contract
        with self.assertRaises(ValueError):
            program_contract.make_envelope({"budget_ceiling_usd": big}, signer=lambda b: "ab", confirm_budget_ceiling=big - 1)

        # Escaped key `budget_ceiling_	u0075sd` (construct via chr escape to avoid literal control char issues) and nested key BOTH trigger input prompt
        esc_key = '"budget_ceiling_' + "\\u0075sd" + '"'
        m_esc = ("{" + esc_key + ":500}").encode("utf-8")
        m_nest = b'{"payload":{"budget_ceiling_usd":500}}'
        for payload in (m_esc, m_nest):
            with mock.patch("builtins.input", return_value="10") as inp_mock:
                with self.assertRaises(ValueError):
                    yk._confirm_program_budgets([payload])
                self.assertTrue(inp_mock.called, "input() must be called for decoded nested/escaped budget field")
            # Correct amount passes budget confirm
            with mock.patch("builtins.input", return_value="500"):
                yk._confirm_program_budgets([payload])

    def test_mutable_bytearray_and_list_toctou_snapshot_immutable_bytes(self):
        env = self._mock_java_env()
        orig = b'{"budget_ceiling_usd":500}'
        mut_el = bytearray(orig)
        caller_list = [mut_el]
        signed_payloads = []
        class FakeProc:
            pid = 777099
            returncode = 0
            def communicate(self, input=None, timeout=None): return (b"OK", b"")
            def poll(self): return 0
            def wait(self, timeout=None): return 0
        def fake_popen(args, **kw):
            wi = args.index("YkRawSign")
            out_dir = Path(args[wi + 3])
            in_files = args[wi + 4:]
            for i, f in enumerate(in_files):
                data = Path(f).read_bytes()
                signed_payloads.append(data)
                (out_dir / f"sig_{i}.bin").write_bytes(self.priv.sign(data, ec.ECDSA(hashes.SHA384())))
            return FakeProc()
        def evil_getpass(_prompt):
            # Concurrent mutation DURING PIN prompt: mutate bytearray content in place AND replace list element
            mut_el[:] = b'{"budget_ceiling_usd":900}'
            caller_list[0] = b"evil replacement"
            return "123456"
        with mock.patch.dict("os.environ", env, clear=False), \
                mock.patch.object(yk, "_expected_spki_from_head", return_value=self.spki), \
                mock.patch.object(yk, "_compile_java", return_value=None), \
                mock.patch("builtins.input", return_value="500") as inp_m, \
                mock.patch.object(yk.getpass, "getpass", side_effect=evil_getpass), \
                mock.patch.object(yk.subprocess, "Popen", side_effect=fake_popen):
            yk.sign_messages_batch(caller_list)
        # Original bytes signed and verified (NOT mutated 900 or evil replacement) — list/bytearray TOCTOU closed
        self.assertEqual(signed_payloads, [orig])
        self.assertTrue(inp_m.called)

    def test_p384_signature_hex_with_embedded_whitespace_rejected(self):
        good_sig_hex = self.priv.sign(self.msg, ec.ECDSA(hashes.SHA384())).hex()
        spaced = good_sig_hex[:20] + "  " + good_sig_hex[20:]
        self.assertEqual(len(spaced) % 2, 0)
        # Prove Python fromhex WOULD decode spaced text (premise non-vacuous)
        self.assertEqual(bytes.fromhex(spaced), bytes.fromhex(good_sig_hex))
        repo_h = self.d / "repo_hex"
        _init_repo_with_key(repo_h, self.spki.hex())
        with mock.patch.object(signing, "load_public_key", return_value=self.pub):
            self.assertTrue(signing.verify(self.msg, good_sig_hex))
            self.assertFalse(signing.verify(self.msg, spaced))
        with mock.patch.dict("os.environ", {"SEC_OWNER_PUBLIC_KEY_SHA256": ""}, clear=False):
            self.assertTrue(signing._verify_with_head_key(self.msg, good_sig_hex, root=repo_h))
            self.assertFalse(signing._verify_with_head_key(self.msg, spaced, root=repo_h))
    def test_json_fractional_and_exponent_budget_parsed_with_exact_decimal_no_float_rounding(self):
        raw = b'{"budget_ceiling_usd":9007199254740993.0}'
        # Wrong value differing below float precision must NOT match, PIN never prompted
        with mock.patch("builtins.input", return_value="9007199254740992") as inp_m, \
                mock.patch.object(yk.getpass, "getpass", side_effect=AssertionError("PIN prompted")):
            with self.assertRaises(ValueError):
                yk._confirm_program_budgets([raw])
            self.assertTrue(inp_m.called)
        # Exact typed decimal amount confirms cleanly
        with mock.patch("builtins.input", return_value="9007199254740993.0") as inp_ok:
            yk._confirm_program_budgets([raw])
            self.assertTrue(inp_ok.called)
    def test_bounded_tail_no_capture_and_proc_none_never_rmtrees_and_combined_exit2(self):
        import io, contextlib
        base = Path(__file__).resolve().parent.parent
        py_src = (base / "ops" / "yk_owner_sign.py").read_text(encoding="utf-8")
        self.assertNotIn("capture_output=True", py_src)
        # _tail_text on a 64 KiB file returns bounded tail <=8192 bytes ending with actual file end
        tp = self.d / "big.log"
        payload = (b"x" * 1023 + b"\n") * 64
        tp.write_bytes(payload)
        with open(tp, "rb") as fh:
            tail = yk._tail_text(fh)
        self.assertLessEqual(len(tail.encode("utf-8")), 8192)
        self.assertTrue(tail.endswith("\n"))

        # proc is None case: Popen itself raises KeyboardInterrupt after simulated child creation -> rmtree NEVER called
        env = self._mock_java_env()
        rmtree_calls = []
        with mock.patch.dict("os.environ", env, clear=False), \
                mock.patch.object(yk, "_expected_spki_from_head", return_value=self.spki), \
                mock.patch.object(yk, "_compile_java", return_value=None), \
                mock.patch.object(yk.getpass, "getpass", return_value="123456"), \
                mock.patch.object(yk.subprocess, "Popen", side_effect=KeyboardInterrupt()), \
                mock.patch.object(yk.shutil, "rmtree", side_effect=_mk_rm_spy(rmtree_calls, None, real=False)):
            with self.assertRaises(KeyboardInterrupt):
                yk.sign_messages_batch([b"m"])
        self.assertEqual(rmtree_calls, [])

        # Combined --check-pubkey --files with bad root -> returns 2 cleanly (no uncaught ValueError -> exit 1)
        mf = self.d / "m.txt"
        mf.write_bytes(b"m")
        with mock.patch.object(yk, "_expected_spki_from_head", side_effect=ValueError("OOB fail")), \
                contextlib.redirect_stdout(io.StringIO()):
            rc_comb = yk.main(["--check-pubkey", "--files", str(mf)])
        self.assertEqual(rc_comb, 2)

    def test_spec_make_envelope_signature_matches_runtime_inspect(self):
        import inspect
        from ops import program_contract
        base = Path(__file__).resolve().parent.parent
        sp_txt = (base / "docs" / "YUBIKEY_OWNER_TRUST_ROOT_SPEC.md").read_text(encoding="utf-8")
        sig_s = str(inspect.signature(program_contract.make_envelope))
        self.assertIn(f"`make_envelope{sig_s}`", sp_txt)
        self.assertIn("mandatory", sp_txt)
    def test_duplicate_json_keys_refused_before_prompt_and_pin(self):
        dup = b'{"budget_ceiling_usd":999,"budget_ceiling_usd":500}'
        with mock.patch("builtins.input", side_effect=AssertionError("input prompted on duplicate keys")) as inp_m, \
                mock.patch.object(yk.getpass, "getpass", side_effect=AssertionError("PIN prompted on duplicate keys")), \
                mock.patch.object(yk.subprocess, "Popen", side_effect=AssertionError("Popen spawned")), \
                mock.patch.object(yk, "_expected_spki_from_head", return_value=self.spki):
            with self.assertRaisesRegex(ValueError, "duplicate JSON"):
                yk.sign_messages_batch([dup])
        # Escaped duplicate key also refused by parser hook (\u0075sd == usd)
        dup_esc = b'{"budget_ceiling_usd":500,"budget_ceiling_\\u0075sd":999}'
        with mock.patch("builtins.input", side_effect=AssertionError("input prompted")):
            with self.assertRaisesRegex(ValueError, "duplicate JSON"):
                yk._confirm_program_budgets([dup_esc])

    def test_budget_type_validation_before_dedup_order_independent(self):
        m1 = b'{"a":{"budget_ceiling_usd":500},"b":{"budget_ceiling_usd":"500"}}'
        m2 = b'{"b":{"budget_ceiling_usd":"500"},"a":{"budget_ceiling_usd":500}}'
        m3 = b'{"a":{"budget_ceiling_usd":true},"b":{"budget_ceiling_usd":500}}'
        for payload in (m1, m2, m3):
            with mock.patch("builtins.input", return_value="500") as inp_m:
                with self.assertRaises(ValueError):
                    yk._confirm_program_budgets([payload])
            self.assertFalse(inp_m.called)  # refused at type validation BEFORE any prompt

    def test_pre_spawn_failures_clean_temp_dir_but_uncertain_popen_window_preserves(self):
        env = self._mock_java_env()

        # 1. Compile failure before Popen -> rmtree runs (no temp leak)
        rm_c = []
        with mock.patch.dict("os.environ", env, clear=False), \
                mock.patch.object(yk, "_expected_spki_from_head", return_value=self.spki), \
                mock.patch.object(yk, "_compile_java", side_effect=RuntimeError("javac boom")), \
                mock.patch.object(yk.shutil, "rmtree", side_effect=_mk_rm_spy(rm_c, None, real=True)):
            with self.assertRaises(RuntimeError):
                yk.sign_messages_batch([b"m"])
        self.assertEqual(len(rm_c), 1)

        # 2. Invalid PIN before Popen -> rmtree runs; input-write failure before Popen -> rmtree runs
        rm_pin = []
        with mock.patch.dict("os.environ", env, clear=False), \
                mock.patch.object(yk, "_expected_spki_from_head", return_value=self.spki), \
                mock.patch.object(yk, "_compile_java", return_value=None), \
                mock.patch.object(yk.getpass, "getpass", return_value="   bad pin with spaces"), \
                mock.patch.object(yk.shutil, "rmtree", side_effect=_mk_rm_spy(rm_pin, None, real=True)):
            with self.assertRaises(ValueError):
                yk.sign_messages_batch([b"m"])
        self.assertEqual(len(rm_pin), 1)

        # 3. Popen entered but raised before returning handle (uncertain window) -> temp dir preserved (no rmtree)
        rm_p = []
        with mock.patch.dict("os.environ", env, clear=False), \
                mock.patch.object(yk, "_expected_spki_from_head", return_value=self.spki), \
                mock.patch.object(yk, "_compile_java", return_value=None), \
                mock.patch.object(yk.getpass, "getpass", return_value="123456"), \
                mock.patch.object(yk.subprocess, "Popen", side_effect=OSError("Popen failed mid-launch")), \
                mock.patch.object(yk.shutil, "rmtree", side_effect=lambda *a, **k: rm_p.append(1)):
            with self.assertRaises(OSError):
                yk.sign_messages_batch([b"m"])
        self.assertEqual(len(rm_p), 0)
    def test_bom_utf16_json_budget_detected_and_pre_copy_size_validation_and_doc_sync(self):
        bom_utf8 = b'\xef\xbb\xbf{"budget_ceiling_usd":500}'
        utf16 = '{"budget_ceiling_usd":500}'.encode("utf-16")
        for payload in (bom_utf8, utf16):
            self.assertEqual(json.loads(payload)["budget_ceiling_usd"], 500)  # premise: stdlib parses encoding
            with mock.patch("builtins.input", return_value="10") as inp_m:
                with self.assertRaises(ValueError):
                    yk._confirm_program_budgets([payload])
                self.assertTrue(inp_m.called)
            with mock.patch("builtins.input", return_value="500"):
                yk._confirm_program_budgets([payload])

        # Oversized bytearray and >16-item list rejected via ValueError before snapshot copy
        with self.assertRaises(ValueError):
            yk.sign_messages_batch([bytearray(b"x" * (16 * 1024 * 1024))])
        with self.assertRaises(ValueError):
            yk.sign_messages_batch([b"m"] * 17)

        # Docstring matches cleanup policy (no stale NEVER-deleted line) and spec stream type matches Popen (stdin PIPE, stdout/stderr files)
        self.assertNotIn("NEVER deleted", (yk.__doc__ or ""))
        self.assertIn("pre_spawn_phase", yk.__doc__ or "")
        base = Path(__file__).resolve().parent.parent
        sp_txt = (base / "docs" / "YUBIKEY_OWNER_TRUST_ROOT_SPEC.md").read_text(encoding="utf-8")
        self.assertIn("stdin=subprocess.PIPE", sp_txt)
        self.assertNotIn("`stdin`/`stdout`/`stderr` pipes", sp_txt)
    def test_rmtree_oserror_not_silently_suppressed_on_success(self):
        env = self._mock_java_env()
        class FakeProc:
            pid = 778811
            returncode = 0
            def communicate(self, input=None, timeout=None): return (b"OK", b"")
            def poll(self): return 0
            def wait(self, timeout=None): return 0
        def fp(args, **kw):
            wi = args.index("YkRawSign")
            out_dir = Path(args[wi + 3])
            (out_dir / "sig_0.bin").write_bytes(self.priv.sign(b"m", ec.ECDSA(hashes.SHA384())))
            return FakeProc()
        with mock.patch.dict("os.environ", env, clear=False), \
                mock.patch.object(yk, "_expected_spki_from_head", return_value=self.spki), \
                mock.patch.object(yk, "_compile_java", return_value=None), \
                mock.patch.object(yk.getpass, "getpass", return_value="123456"), \
                mock.patch.object(yk.subprocess, "Popen", side_effect=fp), \
                mock.patch.object(yk.shutil, "rmtree", side_effect=PermissionError("file locked by AV")):
            with self.assertRaises(PermissionError):
                yk.sign_messages_batch([b"m"])








if __name__ == "__main__":
    unittest.main()
