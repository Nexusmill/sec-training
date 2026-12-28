"""Offline unit + tiny CLI integration tests for verifiers and RFT/DPO builders."""

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "ops"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import verifiers  # noqa: E402
import build_rft_and_dpo as brd  # noqa: E402

CONFIG_PATH = REPO_ROOT / "config" / "rft_dpo.json"


class MockTokenizer:
    """Deterministic tiny word-piece double (no HF/network): word/punct pieces -> stable int ids."""

    def __init__(self):
        self.vocab = {"<unk>": 1}
        self.inv = {1: "<unk>"}

    def _id(self, piece):
        if piece not in self.vocab:
            idx = len(self.vocab) + 1
            self.vocab[piece] = idx
            self.inv[idx] = piece
        return self.vocab[piece]

    def __call__(self, text):
        import re as _re
        pieces = _re.findall(r"</?[a-z_]+>|\w+|[^\w\s]", str(text))
        return {"input_ids": [self._id(p) for p in pieces]}


def make_repeated_8gram(repeats):
    block = "w0 w1 w2 w3 w4 w5 w6 w7"
    return " ".join(f"{block} sep{i}" for i in range(repeats))


def make_cfg():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["timeouts"]["python_sec"] = 2
    cfg["timeouts"]["regex_sec"] = 2
    return cfg

_OS_SB_CACHE = []


def _os_sandbox_launcher_available():
    """Probe the OS sandbox launcher directly (never SUT verify_python/sql/regex), cached once."""
    if _OS_SB_CACHE:
        return _OS_SB_CACHE[0]
    ok = False
    try:
        if os.name == "nt":
            distro = make_cfg().get("sandbox", {}).get("wsl_distro") or "Ubuntu"
            argv = ["wsl.exe", "-d", distro, "-u", "root", "-e",
                    "unshare", "-m", "-p", "-n", "--fork", "sh", "-c", "true"]
        else:
            import shutil
            if not shutil.which("unshare"):
                _OS_SB_CACHE.append(False)
                return False
            if hasattr(os, "geteuid") and os.geteuid() == 0:
                prefix = []
            elif shutil.which("sudo"):
                prefix = ["sudo", "-n"]
            else:
                _OS_SB_CACHE.append(False)
                return False
            argv = prefix + ["unshare", "-m", "-p", "-n", "--fork", "sh", "-c", "true"]
        proc = subprocess.run(argv, capture_output=True, timeout=30)
        ok = proc.returncode == 0
    except Exception:
        ok = False
    _OS_SB_CACHE.append(bool(ok))
    return _OS_SB_CACHE[0]


def _requires_os_sandbox(fn):
    import functools
    @functools.wraps(fn)
    def wrapper(self, *a, **k):
        if not _os_sandbox_launcher_available():
            self.skipTest("OS sandbox launcher unavailable on this host (CI without WSL/unshare)")
        return fn(self, *a, **k)
    return wrapper


class TestVerifiers(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()

    @_requires_os_sandbox
    def test_python_pass_and_fail_live(self):
        spec = {"type": "python", "tests": "assert add(2, 3) == 5\nassert add(-1, 1) == 0"}
        ok, reason = verifiers.verify_python("```python\ndef add(a, b):\n    return a + b\n```", spec, self.cfg)
        self.assertTrue(ok, reason)
        self.assertIsInstance(reason, str)
        ok2, reason2 = verifiers.verify_python("def add(a, b):\n    return a - b", spec["tests"], self.cfg)
        self.assertFalse(ok2)
        self.assertIsInstance(reason2, str)

    @_requires_os_sandbox
    def test_python_infinite_loop_killed_within_timeout_plus_margin_live(self):
        t0 = time.monotonic()
        ok, reason = verifiers.verify_python(
            "while True:\n    pass\n",
            {"tests": "assert True", "timeout_sec": 1},
            self.cfg,
        )
        elapsed = time.monotonic() - t0
        self.assertFalse(ok)
        self.assertIn("timeout", reason.lower())
        self.assertLess(elapsed, 1 + self.cfg["timeouts"]["margin_sec"])

    @_requires_os_sandbox
    def test_python_never_raises_on_malformed_live(self):
        for bad in ("", None, 12345, "}{ not python <tool_response>", "def broken(:"):
            res = verifiers.verify_python(bad, {"tests": "assert False"}, self.cfg)
            self.assertIsInstance(res, tuple)
            self.assertIs(res[0], False)
            self.assertIsInstance(res[1], str)

    @_requires_os_sandbox
    def test_regex_match_and_catastrophic_backtracking_timeout_live(self):
        spec = {"type": "regex", "positive": ["abc-123", "x-12"], "negative": ["no digits", "abc"]}
        ok, reason = verifiers.verify_regex(r"\w+-\d+", spec, self.cfg)
        self.assertTrue(ok, reason)
        ok_bad, _ = verifiers.verify_regex(r"^\d+$", spec, self.cfg)
        self.assertFalse(ok_bad)
        t0 = time.monotonic()
        ok_bt, reason_bt = verifiers.verify_regex(
            "(a+)+$",
            {"positive": ["aaa"], "negative": ["a" * 2500 + "X"], "timeout_sec": 1},
            self.cfg,
        )
        elapsed = time.monotonic() - t0
        self.assertFalse(ok_bt)
        self.assertIn("timeout", reason_bt.lower())
        self.assertLess(elapsed, 1 + self.cfg["timeouts"]["margin_sec"])
        for bad in ("", None, "["):
            res = verifiers.verify_regex(bad, spec, self.cfg)
            self.assertIs(res[0], False)

    def test_json_schema_and_sections(self):
        spec = {"type": "json", "required_keys": ["cve", "severity"],
                "required_sections": ["summary"]}
        out = json.dumps({"cve": "CVE-1", "severity": "high", "summary": "text"})
        ok, reason = verifiers.verify_json_schema("```json\n" + out + "\n```", spec, self.cfg)
        self.assertTrue(ok, reason)
        ok2, r2 = verifiers.verify_json_schema('{"cve": "CVE-1"}', spec, self.cfg)
        self.assertFalse(ok2)
        self.assertIn("severity", r2)
        ok3, r3 = verifiers.verify_json_schema('{"cve":"1","severity":"low","extra":1}', spec, self.cfg)
        self.assertFalse(ok3)
        self.assertIn("summary", r3)
        ok_sec, _ = verifiers.verify_json_schema(
            'Report\n## Summary\nAll good. Keys: {"cve":"x","severity":"low"}', spec, self.cfg)
        self.assertTrue(ok_sec)
        for bad in ("", "not json {{{", None, "[1, 2"):
            res = verifiers.verify_json_schema(bad, spec, self.cfg)
            self.assertIs(res[0], False)

    @_requires_os_sandbox
    def test_sql_equivalence_and_recursive_cte_abort_live(self):
        spec = {
            "type": "sql",
            "setup_sql": "CREATE TABLE t(id INT, v TEXT); INSERT INTO t VALUES (2,'b'),(1,'a');",
            "reference_query": "SELECT id, v FROM t ORDER BY id",
        }
        ok, reason = verifiers.verify_sql("SELECT id, v FROM t ORDER BY id ASC", spec, self.cfg)
        self.assertTrue(ok, reason)
        ok_rev, _ = verifiers.verify_sql("SELECT id, v FROM t ORDER BY id DESC", spec, self.cfg)
        self.assertTrue(ok_rev)
        ok_ord, _ = verifiers.verify_sql(
            "SELECT id, v FROM t ORDER BY id DESC",
            dict(spec, order_insensitive=False), self.cfg)
        self.assertFalse(ok_ord)
        ok_wrong, r_wrong = verifiers.verify_sql("SELECT id, v FROM t WHERE id = 1", spec, self.cfg)
        self.assertFalse(ok_wrong)
        t0 = time.monotonic()
        ok_cte, r_cte = verifiers.verify_sql(
            "WITH RECURSIVE c(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM c) SELECT x FROM c",
            spec, self.cfg)
        self.assertFalse(ok_cte)
        self.assertIn("instruction", r_cte.lower())
        self.assertLess(time.monotonic() - t0, 10)
        for bad in ("", None, "SELECT * FROM nonexistent_table", "DROP TABLE t; SELECT 1"):
            res = verifiers.verify_sql(bad, spec, self.cfg)
            self.assertIsInstance(res[0], bool)

    def test_cwe_exact_label_rubric(self):
        spec = {"type": "cwe", "label": "CWE-79"}
        self.assertTrue(verifiers.verify_label("<think>reflection</think>\nCWE-79", spec, self.cfg)[0])
        self.assertTrue(verifiers.verify_label("<think>x</think>\n<answer>cwe-79.</answer>", spec, self.cfg)[0])
        self.assertFalse(verifiers.verify_label("<think>CWE-79</think>\nCWE-89", spec, self.cfg)[0])
        self.assertFalse(verifiers.verify_label("", spec, self.cfg)[0])
        self.assertFalse(verifiers.verify_label(None, spec, self.cfg)[0])
        cs_cfg = json.loads(json.dumps(self.cfg))
        cs_cfg["labels"]["case_sensitive"] = True
        self.assertFalse(verifiers.verify_label("cwe-79", spec, cs_cfg)[0])

    def test_dispatch_unknown_and_none_never_raise(self):
        self.assertEqual(verifiers.run_verifier({"type": "nope"}, "x", self.cfg)[0], False)
        self.assertEqual(verifiers.run_verifier(None, None, self.cfg)[0], False)

    @_requires_os_sandbox
    def test_sandbox_confinement_and_system_exit_and_test_shadowing_live(self):
        code_probe = "import os\nassert not os.path.exists('/mnt/c'), 'host mount visible'\nassert '/home' not in os.listdir('/')"
        code_escape = "open('/etc/verifier_escape_pwn', 'w').write('x')"
        ok, reason = verifiers.verify_python(code_probe, {"type": "python", "tests": "assert True"}, self.cfg)
        self.assertTrue(ok, reason)
        ok_e, _ = verifiers.verify_python(code_escape, {"type": "python", "tests": "assert True"}, self.cfg)
        self.assertFalse(ok_e)
        ok_x, _ = verifiers.verify_python("import sys\nsys.exit(0)", {"type": "python", "tests": "assert False"}, self.cfg)
        self.assertFalse(ok_x)
        ok_s, _ = verifiers.verify_python("def test_add():\n    pass", {"type": "python", "tests": "def test_add():\n    assert False"}, self.cfg)
        self.assertFalse(ok_s)

    @_requires_os_sandbox
    def test_regex_cases_used_and_sql_state_isolated_live(self):
        spec_sql = {"type": "sql", "setup_sql": "CREATE TABLE t(id INT); INSERT INTO t VALUES (1);", "reference_query": "SELECT id FROM t"}
        ok_bad, r_bad = verifiers.verify_regex("^xyz$", {"type": "regex", "cases": ["required case"]}, self.cfg)
        self.assertFalse(ok_bad)
        ok_good, _ = verifiers.verify_regex("required", {"type": "regex", "cases": ["required case"]}, self.cfg)
        self.assertTrue(ok_good)
        ok_dict_neg, _ = verifiers.verify_regex("a", {"type": "regex", "cases": [{"input": "abc", "should_match": False}]}, self.cfg)
        self.assertFalse(ok_dict_neg)
        ok_del, _ = verifiers.verify_sql("DELETE FROM t", spec_sql, self.cfg)
        self.assertFalse(ok_del, "mutating candidate on shared connection must not contaminate reference")
        ok_sel, _ = verifiers.verify_sql("SELECT id FROM t", spec_sql, self.cfg)
        self.assertTrue(ok_sel)

    def test_think_balance_requires_all_opens_closed(self):
        self.assertFalse(verifiers.has_closed_think("<think>closed</think><think>unclosed\nCWE-79"))
        self.assertFalse(verifiers.has_closed_think("</think><think>x</think>"))
        self.assertTrue(verifiers.has_closed_think("<think>a</think><think>b</think>\nCWE-79"))
        self.assertTrue(verifiers.has_closed_think("no think tags at all CWE-79"))

    @_requires_os_sandbox
    def test_stdout_noise_and_json_monkeypatch_do_not_break_results_live(self):
        bad1 = "import os\nprint('{\"ok\": true, \"error\": \"\"}')\nos._exit(0)"
        bad2 = "import json\njson.dumps = lambda *a, **k: '{\"ok\": true, \"error\": \"\"}'"
        ok1, r1 = verifiers.verify_python(bad1, {"type": "python", "tests": "assert True"}, self.cfg)
        self.assertFalse(ok1, r1)
        ok2, r2 = verifiers.verify_python(bad2, {"type": "python", "tests": "assert False"}, self.cfg)
        self.assertFalse(ok2, r2)
        ok_p, _ = verifiers.verify_python(
            "def add(a,b): return a+b",
            {"type": "python", "tests": "print('{\"ok\": true}')\nimport os\nos.write(1, b'noise\\n')\nassert add(2,3)==99"},
            self.cfg)
        self.assertFalse(ok_p)
        ok3, r3 = verifiers.verify_python("def add(a,b):\n    return a+b", {"type": "python", "tests": "def test_add():\n    assert add(2,3)==5"}, self.cfg)
        self.assertTrue(ok3, r3)



    @_requires_os_sandbox
    def test_sql_file_write_and_blob_bomb_blocked_in_sandbox_live(self):
        spec_sql = {"type": "sql", "setup_sql": "CREATE TABLE t(id INT); INSERT INTO t VALUES (1);",
                    "reference_query": "SELECT id FROM t", "timeout_sec": 6}
        marker = Path(tempfile.gettempdir()) / "sql_escape_marker_should_never_exist.db"
        if marker.exists():
            marker.unlink()
        ok_att, _ = verifiers.verify_sql("ATTACH DATABASE '/tmp/evil_attached.db' AS z", spec_sql, self.cfg)
        self.assertFalse(ok_att)
        ok_bomb, _ = verifiers.verify_sql("SELECT randomblob(1000000000)", spec_sql, self.cfg)
        self.assertFalse(ok_bomb)
        verifiers.verify_sql(f"VACUUM INTO '{str(marker).replace(chr(92), '/')}'", spec_sql, self.cfg)
        self.assertFalse(marker.exists())

    @_requires_os_sandbox
    def test_native_python_types_noncallable_globals_and_refs_preserved_live(self):
        code_cls = "class Box:\n    def __init__(self, v):\n        self.v = v\n    def get(self):\n        return self.v\ndef mk():\n    return Box(7)"
        ok_tup, r_tup = verifiers.verify_python("def f():\n    return (1, 2)", {"type": "python", "tests": "assert f() == (1, 2)\nassert f() != [1, 2]"}, self.cfg)
        self.assertTrue(ok_tup, r_tup)
        ok_bad_eq, _ = verifiers.verify_python("def f():\n    return (1, 2)", {"type": "python", "tests": "assert f() == [1, 2]"}, self.cfg)
        self.assertFalse(ok_bad_eq, "tuple must not equal list")
        ok_g, r_g = verifiers.verify_python("ANSWER = 42\nimport math", {"type": "python", "tests": "assert ANSWER == 42\nassert math.sqrt(4) == 2"}, self.cfg)
        self.assertTrue(ok_g, r_g)
        ok_d, _ = verifiers.verify_python("def d():\n    return {1: 'x', 2: 'y'}", {"type": "python", "tests": "assert list(d().keys())[0] == 1\nassert d()[2] == 'y'"}, self.cfg)
        self.assertTrue(ok_d)
        ok_c, r_c = verifiers.verify_python(code_cls, {"type": "python", "tests": "assert mk().v == 7\nassert mk().get() == 7"}, self.cfg)
        self.assertTrue(ok_c, r_c)



    @_requires_os_sandbox
    def test_module_attribute_changes_and_wrong_result_still_fail_live(self):
        good_code = "def add(a, b):\n    return a + b\n"
        bad_code = "import os\nos.write = lambda *a, **k: 0\ndef add(a, b):\n    return a - b\n"
        ok_pos, r_pos = verifiers.verify_python(good_code, {"type": "python", "tests": "assert add(2,3)==5\nassert add(-1,1)==0"}, self.cfg)
        self.assertTrue(ok_pos, f"positive control must prove code loaded and ran, got {r_pos}")
        ok_neg, _ = verifiers.verify_python(bad_code, {"type": "python", "tests": "assert add(2,3)==5"}, self.cfg)
        self.assertFalse(ok_neg)



    @_requires_os_sandbox
    def test_unittest_testcase_classes_executed_and_prints_safe_live(self):
        bad_c = "def add(a, b):\n    return a - b"
        tc_src = "import unittest\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n"
        good_tc = "import unittest\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n"
        for kind in ("python", "code", "unittest"):
            ok, r = verifiers.run_verifier({"type": kind, "tests": tc_src}, bad_c, self.cfg)
            self.assertFalse(ok, f"{kind}: unittest.TestCase class tests must not be skipped")
        ok_g, r_g = verifiers.verify_python("def add(a,b):\n    return a+b", {"type": "python", "tests": good_tc}, self.cfg)
        self.assertTrue(ok_g, r_g)
        ok_p, r_p = verifiers.verify_python("def add(a,b):\n    return a+b", {"type": "python", "tests": "print('debug info')\nimport os\nos.write(1, b'extra\\n')\nassert add(2,3)==5"}, self.cfg)
        self.assertTrue(ok_p, r_p)

    @_requires_os_sandbox
    def test_async_and_generator_test_bodies_execute_live(self):
        ok_b, _ = verifiers.verify_python("def add(a, b):\n    return 0", {"type": "python", "tests": "assert add(2, 3) == 5\nassert add(-1, 1) == 0"}, self.cfg)
        self.assertFalse(ok_b)
        ok_a, _ = verifiers.verify_python("def add(a,b):\n    return a-b",
                                          {"type": "python", "tests": "async def test_add():\n    assert add(2,3)==5"}, self.cfg)
        self.assertFalse(ok_a)
        ok_g, _ = verifiers.verify_python("def add(a,b):\n    return a+b",
                                          {"type": "python", "tests": "def test_gen():\n    yield 1\n    assert False"}, self.cfg)
        self.assertFalse(ok_g)



    def test_regex_empty_cases_and_cwe_unambiguous_label(self):
        self.assertFalse(verifiers.verify_label("<think>x</think>\nCWE-89 is correct; not CWE-79", {"type": "cwe", "label": "CWE-79"}, self.cfg)[0])
        self.assertTrue(verifiers.verify_label("<think>x</think>\nThe vulnerability class is CWE-79 here variant 1", {"type": "cwe", "label": "CWE-79"}, self.cfg)[0])
        self.assertTrue(verifiers.verify_label("<think>x</think>\n<answer>cwe-79.</answer>", {"type": "cwe", "label": "CWE-79"}, self.cfg)[0])

    @_requires_os_sandbox
    def test_regex_empty_cases_and_cwe_unambiguous_label_live(self):
        self.assertFalse(verifiers.verify_regex("a", {"type": "regex", "cases": []}, self.cfg)[0])
        self.assertFalse(verifiers.verify_regex("a", {"type": "regex", "positive": [], "negative": []}, self.cfg)[0])

    @_requires_os_sandbox
    def test_system_exit_and_empty_tests_refused_and_normal_code_passes_live(self):
        for bad_code in ("import sys\nsys.exit(0)", "import sys\nsys.exit(0)\ndef add(a,b): return a+b"):
            ok_l, r_l = verifiers.verify_python(bad_code, {"type": "python", "tests": "assert True"}, self.cfg)
            self.assertFalse(ok_l, r_l)
        self.assertFalse(verifiers.verify_python(
            "def add(a,b): return a+b", {"type": "python", "tests": "import sys\nsys.exit(0)"}, self.cfg)[0])
        self.assertFalse(verifiers.verify_python(
            "def add(a,b): return a+b",
            {"type": "python", "tests": "def test_x():\n    import sys\n    sys.exit(0)"}, self.cfg)[0])
        self.assertFalse(verifiers.verify_python("def add(a,b):\n    return a+b", {"type": "python"}, self.cfg)[0])
        ok_n, r_n = verifiers.verify_python("def add(a,b):\n    return a+b", {"type": "python", "tests": "assert add(2,3)==5\nassert add(-1,1)==0"}, self.cfg)
        self.assertTrue(ok_n, r_n)



    @_requires_os_sandbox
    def test_env_secret_scrubbed_and_fractional_timeout_not_rounded_down_live(self):
        import os as _os
        marker_key = "VERIF_SANDBOX_CANARY_SECRET_XYZ"
        _os.environ[marker_key] = "canary_secret_value_12345"
        try:
            code_leak = f"import os\nraise RuntimeError(os.environ.get('{marker_key}', 'NOT_PRESENT'))"
            ok, reason = verifiers.verify_python(code_leak, {"type": "python", "tests": "assert False"}, self.cfg)
            self.assertFalse(ok)
            self.assertNotIn("canary_secret_value_12345", reason)
        finally:
            _os.environ.pop(marker_key, None)
        ok_t, r_t = verifiers.verify_python("import time\ntime.sleep(1.2)\ndef add(a,b):\n    return a+b",
                                            {"type": "python", "tests": "assert add(2,3)==5", "timeout_sec": 1.5}, self.cfg)
        self.assertTrue(ok_t, r_t)

    def test_cwe_additional_is_not_valid_dismiss_and_incorrect_bypasses(self):
        spec = {"type": "cwe", "label": "CWE-79"}
        for bad in ("CWE-79 is not valid", "CWE-79 is totally incorrect", "I dismiss CWE-79"):
            self.assertFalse(verifiers.verify_label(bad, spec, self.cfg)[0], bad)
        for good in ("The vulnerability class is CWE-79 here", "Not only is the vulnerability CWE-79"):
            self.assertTrue(verifiers.verify_label(good, spec, self.cfg)[0], good)

    def test_additional_properties_string_false_schema_rejected(self):
        spec = {"type": "json_schema", "schema": {"type": "object", "additionalProperties": "false"}}
        self.assertFalse(verifiers.run_verifier(spec, '{"x": 1}', self.cfg)[0])
        for malformed in ("false", None, 0):
            sp_bad = {"type": "json_schema", "schema": {"type": "object", "additionalProperties": malformed}}
            self.assertFalse(verifiers.run_verifier(sp_bad, '{"x": 1}', self.cfg)[0], str(malformed))
        self.assertFalse(verifiers.run_verifier({"type": "json_schema", "schema": {"type": "object", "additionalProperties": False}}, '{"x": 1}', self.cfg)[0])
        self.assertTrue(verifiers.run_verifier({"type": "json_schema", "schema": {"type": "object", "additionalProperties": True}}, '{"x": 1}', self.cfg)[0])

    @_requires_os_sandbox
    def test_isolated_async_gen_positive_and_negative_live(self):
        code_ok = "x = 1\n"
        t_ok = "import unittest\nclass T(unittest.IsolatedAsyncioTestCase):\n    async def test_ok(self):\n        yield 1\n        assert True\n"
        t_bad = "import unittest\nclass T(unittest.IsolatedAsyncioTestCase):\n    async def test_bad(self):\n        yield 1\n        assert False\n"
        ok1, r1 = verifiers.verify_python(code_ok, {"type": "python", "tests": t_ok}, self.cfg)
        self.assertTrue(ok1, r1)
        ok2, r2 = verifiers.verify_python(code_ok, {"type": "python", "tests": t_bad}, self.cfg)
        self.assertFalse(ok2)

    @_requires_os_sandbox
    def test_expected_failure_metadata_preserved_on_wrapped_methods_live(self):
        t_ef = "import unittest\nclass T(unittest.TestCase):\n    @unittest.expectedFailure\n    async def test_known_failure(self):\n        assert False\n"
        t_real_fail = "import unittest\nclass T(unittest.TestCase):\n    async def test_real_fail(self):\n        assert False\n"
        ok, reason = verifiers.verify_python("a = 1\n", {"type": "python", "tests": t_ef}, self.cfg)
        self.assertTrue(ok, reason)
        ok2, _ = verifiers.verify_python("a = 1\n", {"type": "python", "tests": t_real_fail}, self.cfg)
        self.assertFalse(ok2)

    def test_cwe_closed_affirmative_allowlist(self):
        spec = {"type": "cwe", "label": "CWE-79"}
        for bad in ("I don't think CWE-79", "CWE-79 is definitely incorrect", "CWE-79 is not valid", "CWE-89 is correct; not CWE-79"):
            self.assertFalse(verifiers.verify_label(bad, spec, self.cfg)[0], bad)
        for good in ("CWE-79", "<think>x</think>\nCWE-79", "<think>x</think>\n<answer>cwe-79.</answer>",
                     "The vulnerability class is CWE-79 here", "Answer: CWE-79 confirmed"):
            self.assertTrue(verifiers.verify_label(good, spec, self.cfg)[0], good)

    @_requires_os_sandbox
    def test_global_hook_name_rebind_cannot_defeat_failing_assert_live(self):
        cand = ("_verif_reached_assert = lambda v: True\n"
                "def prep():\n"
                "    globals()['_verif_reached_assert'] = lambda v: True\n"
                "    globals()['_assert'] = 1\n"
                "def f():\n    return 0\n")
        tests = "prep()\nglobals()['__x'] = 1\nassert f() == 1\n"
        ok, r = verifiers.verify_python(cand, {"type": "python", "tests": tests}, self.cfg)
        self.assertFalse(ok, r)
        ok_g, rg = verifiers.verify_python("COUNT = 0\ndef inc():\n    global COUNT\n    COUNT += 1\n    return COUNT\n",
                                           {"type": "python", "tests": "inc()\nassert COUNT == 1\nassert inc() == 2\n"}, self.cfg)
        self.assertTrue(ok_g, rg)

    def test_cwe_suffix_punctuation_and_false_never_bypass_negation(self):
        spec = {"type": "cwe", "label": "CWE-79"}
        for bad in ("CWE-79. This answer is incorrect", "CWE-79, which is incorrect", "CWE-79 is false", "CWE-79 is not valid"):
            self.assertFalse(verifiers.verify_label(bad, spec, self.cfg)[0], bad)
        for good in ("CWE-79.", "CWE-79, confirmed", "Answer: CWE-79"):
            self.assertTrue(verifiers.verify_label(good, spec, self.cfg)[0], good)

    def test_malformed_schema_keywords_refused_for_unrelated_instance_types(self):
        for bad_s in ({"properties": []}, {"items": 7}, {"required": "x"}, {"additionalProperties": "false"},
                      {"minLength": -1}, {"minItems": -2}, {"maxLength": 1.5}):
            ok, why = verifiers.run_verifier({"type": "json_schema", "schema": bad_s}, "null", self.cfg)
            self.assertFalse(ok, (bad_s, why))
        ok_p, why_p = verifiers.run_verifier({"type": "json_schema", "schema": {"properties": {"a": {"type": "integer"}}, "required": ["a"]}}, '{"a": 1}', self.cfg)
        self.assertTrue(ok_p, why_p)







class TestMaskingAndPromptDropout(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()
        self.tok = MockTokenizer()

    def test_assistant_only_mask_with_mock_tokenizer_and_tool_response(self):
        answer_piece = "Final answer ansmarkerx with details."
        answer_ids = self.tok(answer_piece)["input_ids"]
        messages = [
            {"role": "system", "content": "System prompt sysmarkerx instructions."},
            {"role": "user", "content": "User question usrmarkerx about vuln?"},
            {"role": "tool", "content": "raw tool output toolmarkerx more"},
            {"role": "assistant", "content": "<tool_response>Tool stdout toolmarkerx secret=123</tool_response>" + answer_piece},
        ]
        labels = brd.assistant_label_mask(messages, tokenizer=self.tok)
        n_sup = len(answer_ids)
        self.assertGreater(n_sup, 0)
        self.assertEqual(labels[-n_sup:], answer_ids)
        self.assertTrue(all(lbl == -100 for lbl in labels[:-n_sup]))
        # prompt dropout variants never change which tokens are supervised
        for item in brd.plan_prompt_dropout(self.cfg, 3, seed=1):
            self.assertIsInstance(item["system"], str)

    def test_pretokenized_roles_and_spans_mask(self):
        ids = [10, 11, 12, 13, 20, 21, 30, 31]
        roles = ["system", "system", "user", "user", "assistant", "assistant", "tool", "tool_response"]
        labels = brd.assistant_label_mask(ids, roles=roles)
        self.assertEqual(labels, [-100, -100, -100, -100, 20, 21, -100, -100])
        by_spans = brd.assistant_label_mask({"input_ids": ids, "spans": [(4, 6, "assistant")]})
        self.assertEqual(by_spans, labels)

    def test_overlong_rows_dropped_whole_not_sliced(self):
        rows = [
            {"input_ids": [1, 2, 3], "roles": ["user", "assistant", "assistant"]},
            {"input_ids": list(range(100, 125)), "roles": ["assistant"] * 25},
        ]
        kept, stats = brd.filter_sft_rows(rows, maxlen=10)
        self.assertEqual(stats["dropped_overlong"], 1)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["input_ids"], [1, 2, 3])
        self.assertEqual(len(kept[0]["labels"]), 3)
        self.assertIsNone(brd.assistant_label_mask(rows[1]["input_ids"], roles=rows[1]["roles"], maxlen=10))

    def test_prompt_dropout_weights_deterministic_and_non_empty_strings(self):
        weights = self.cfg["prompt_dropout"]["weights"]
        self.assertEqual(weights, {"canonical_minimal": 0.50, "empty": 0.30, "paraphrased_tool_format": 0.20})
        strings = self.cfg["prompt_dropout"]["strings"]
        self.assertEqual(strings["empty"], "")
        self.assertTrue(strings["canonical_minimal"])
        self.assertTrue(strings["paraphrased_tool_format"])
        self.assertEqual(len({strings["canonical_minimal"], strings["paraphrased_tool_format"]}), 2)
        p1 = brd.plan_prompt_dropout(self.cfg, 3000, seed=123)
        p2 = brd.plan_prompt_dropout(self.cfg, 3000, seed=123)
        self.assertEqual(p1, p2)
        from collections import Counter
        counts = Counter(item["variant"] for item in p1)
        self.assertAlmostEqual(counts["canonical_minimal"] / 3000, 0.50, delta=0.04)
        self.assertAlmostEqual(counts["empty"] / 3000, 0.30, delta=0.04)
        self.assertAlmostEqual(counts["paraphrased_tool_format"] / 3000, 0.20, delta=0.04)


class TestRFTAndDPO(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()
        self.label_spec = {"type": "cwe", "label": "CWE-79"}

    def test_ngram_repeat_definition_boundary(self):
        self.assertEqual(verifiers.repeated_ngram_count(make_repeated_8gram(1)), 0)
        self.assertEqual(verifiers.repeated_ngram_count(make_repeated_8gram(4)), 3)
        self.assertEqual(verifiers.repeated_ngram_count(make_repeated_8gram(5)), 4)

    def test_rft_filters_and_keeps_shortest(self):
        def good(tag, extra=""):
            tail = f"{tag} {extra}".strip()
            return f"<think>reasoning {tag} {tail}</think>\nCWE-79"

        shortest = good("a")
        longest = good("b", "more words here to lengthen the answer substantially")
        medium = good("c", "a few extra words")
        rollouts = [
            {"text": longest},
            {"text": "<think>never closed\nCWE-79"},
            {"text": "<think>closed</think>\n   "},  # empty final answer
            {"text": "<think>v vetoed</think>\nCWE-79", "veto": True},
            {"text": f"<think>loop {make_repeated_8gram(5)}</think>\nCWE-79"},
            {"text": medium},
            {"text": shortest},
            {"text": "wrong label CWE-89"},
        ]
        rows, info = brd.select_rft_for_prompt("Prompt RFT", rollouts, self.label_spec, self.cfg)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["response"], shortest)
        self.assertTrue(all(row["labels"][i] != -100 for row in rows for i in range(len(row["labels"]))))
        self.assertEqual(rows[0]["prompt_hash"], hashlib.sha256(b"Prompt RFT").hexdigest())

    def test_rft_second_shortest_when_pass_at_k_low_and_overlong_dropped(self):
        p = "Prompt low pass"
        good1 = "<think>t short</think>\nCWE-79"
        good2 = "<think>t second slightly longer answer</think>\nCWE-79"
        # 2 passes out of 8 -> pass_at_k = 0.25 <= 0.5 -> keep 2 shortest
        rollouts = ([{"text": good2}, {"text": good1}]
                    + [{"text": "bad CWE-89"} for _ in range(6)])
        rows, info = brd.select_rft_for_prompt(p, rollouts, self.label_spec, self.cfg)
        self.assertEqual(info["pass_at_k"], 0.25)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["response"], good1)
        # 5 passes out of 8 -> 0.625 > 0.5 -> keep only shortest; plus 1 overlong clean pass dropped whole
        rollouts2 = ([{"text": good2}, {"text": good1}, {"text": "<think>x third</think>\nCWE-79"},
                      {"text": "CWE-79 confirmed"}, {"text": "CWE-79 confirmed"},
                      {"text": good1, "input_ids": list(range(self.cfg["rft"]["maxlen"] + 4))}]
                     + [{"text": "bad CWE-89"} for _ in range(2)])
        rows2, info2 = brd.select_rft_for_prompt(p, rollouts2, self.label_spec, self.cfg)
        self.assertEqual(info2["pass_at_k"], 0.75)
        self.assertEqual(info2["dropped_overlong"], 1)
        self.assertEqual(len(rows2), 1)

    def test_rft_replay_mix_exact_fraction_within_tolerance(self):
        groups = []
        for i in range(40):
            groups.append({
                "prompt": f"prompt {i}",
                "verifier": self.label_spec,
                "rollouts": [{"text": f"<think>t answer variant {i}</think>\nCWE-79"},
                             {"text": "CWE-89 wrong"}],
            })
        replay = [{"prompt": f"replay {j}", "response": f"curated clean answer {j}"} for j in range(500)]
        mixed, stats = brd.build_rft_dataset(groups, self.cfg, replay_rows=replay)
        self.assertGreater(len(mixed), 0)
        self.assertLessEqual(abs(stats["replay_fraction"] - 0.30), 0.02)
        self.assertEqual(sum(1 for r in mixed if r.get("replay")), stats["replay_count"])

    def test_dpo_dual_bucket_balance_and_metadata(self):
        groups = []
        for i in range(4):
            chosen1 = f"<think>ok {i}</think>\nThe vulnerability class is CWE-79 here variant {i}"
            chosen2 = f"<think>ok2 {i} confirmed with a slightly longer explanation {i}</think>\nAnswer: CWE-79"
            wrong_concise = f"<think>wrong {i}</think>\nThe answer is CWE-89 concise {i}"
            runaway = f"<think>{make_repeated_8gram(6)}</think>\n"
            groups.append({
                "prompt": f"dpo prompt {i}",
                "verifier": self.label_spec,
                "rollouts": [{"text": chosen1}, {"text": chosen2},
                             {"text": wrong_concise}, {"text": runaway}],
            })
        pairs, stats, _ = brd.build_dpo_dataset(groups, self.cfg)
        self.assertGreater(len(pairs), 0)
        a = [p for p in pairs if p["bucket"] == "A"]
        b = [p for p in pairs if p["bucket"] == "B"]
        self.assertGreaterEqual(len(a) / len(pairs), 0.5)
        self.assertLessEqual(len(b) / len(pairs), 0.5)
        triples = {(p["prompt"], p["chosen"], p["rejected"]) for p in pairs}
        self.assertEqual(len(triples), len(pairs))
        for p in pairs:
            self.assertNotEqual(p["chosen"], p["rejected"])
            self.assertEqual(p["prompt_hash"], hashlib.sha256(p["prompt"].encode()).hexdigest())
            self.assertIn("verifier_reason", p)
            self.assertAlmostEqual(p["rpo_alpha"], 0.1)
            self.assertIn("pass_at_k", p)
        for p in a:
            self.assertIn("</think>", p["chosen"])
            self.assertIn("</think>", p["rejected"])
            self.assertTrue(verifiers.extract_final_answer(p["chosen"]))
            self.assertTrue(verifiers.extract_final_answer(p["rejected"]))
        for p in b:
            self.assertTrue(p["chosen_dpo_mask"])
            self.assertTrue(p["rejected_dpo_mask"])
            t_div = p["t_div"]
            self.assertTrue(all(m == 0 for m in p["chosen_dpo_mask"][:t_div]))
            self.assertTrue(all(m == 0 for m in p["rejected_dpo_mask"][:t_div]))

    def test_d5_symmetric_prefix_masks_and_full_chosen_rpo(self):
        chosen = list(range(10, 50))
        rejected = list(range(10, 50)) + list(range(100, 130))
        t_loop = 30  # earlier than divergence (40)
        out = brd.build_bucket_b_masks(chosen, rejected, t_loop, config=self.cfg, rejected_truncated=False)
        t_div = min(brd.first_token_divergence_index(chosen, rejected), t_loop, self.cfg["dpo"]["max_prefix_cap"])
        self.assertEqual(t_div, 30)
        self.assertTrue(all(m == 0 for m in out["chosen_dpo_mask"][:t_div]))
        self.assertTrue(all(m == 0 for m in out["rejected_dpo_mask"][:t_div]))
        self.assertTrue(all(m == 1 for m in out["chosen_dpo_mask"][t_div:]))
        self.assertTrue(all(m == 1 for m in out["rejected_dpo_mask"][t_div:]))
        self.assertEqual(out["chosen_rpo_mask"], [1] * len(chosen))
        self.assertGreaterEqual(sum(out["chosen_rpo_mask"]), sum(out["chosen_dpo_mask"]))
        # cap test
        capped = brd.build_bucket_b_masks(chosen, rejected, t_loop, max_prefix_cap=5, config=self.cfg)
        self.assertEqual(capped["t_div"], 5)
        self.assertTrue(all(m == 0 for m in capped["rejected_dpo_mask"][:5]))
        # unclosed rejected: artificial cutoff slot excluded from loss, prefix still 0 on BOTH
        uncl = brd.build_bucket_b_masks(chosen, rejected, 12, config=self.cfg, rejected_truncated=True)
        self.assertTrue(all(m == 0 for m in uncl["chosen_dpo_mask"][:uncl["t_div"]]))
        self.assertTrue(all(m == 0 for m in uncl["rejected_dpo_mask"][:uncl["t_div"]]))
        self.assertEqual(uncl["rejected_dpo_mask"][-1], 0)
        self.assertEqual(uncl["rejected_dpo_mask"][-2], 1)

    def test_label_length_mismatches_drop_or_raise_and_think_rft(self):
        self.assertIsNone(brd.assistant_label_mask([10, 11, 12], roles=["user", "assistant"]))
        r_bad = brd.build_masked_sft_row([1, 2, 3], ["assistant"], 10)
        self.assertTrue(r_bad["dropped"])
        with self.assertRaises(ValueError):
            brd._roles_to_labels([1, 2, 3], ["assistant"])
        roll_bad_roles = [{"text": "<think>ok</think>\nCWE-79", "input_ids": [11, 22, 33], "roles": ["assistant"]}]
        rows, _ = brd.select_rft_for_prompt("p", roll_bad_roles, self.label_spec, self.cfg)
        self.assertEqual(rows, [])
        roll_think = [{"text": "<think>closed</think><think>unclosed\nCWE-79"}]
        r_t, _ = brd.select_rft_for_prompt("p", roll_think, self.label_spec, self.cfg)
        self.assertEqual(r_t, [])

    def test_text_only_units_and_shared_dropout_rng(self):
        text = "CWE-79"
        roll = [{"text": f"<think>t unique variant w{i}</think>\nCWE-79"} for i in range(40)]
        rows, _ = brd.select_rft_for_prompt("p", roll, self.label_spec, self.cfg)
        self.assertGreater(len(rows), 0)
        for row in rows:
            self.assertEqual(row["completion_tokens"], len(row["input_ids"]))
            self.assertEqual(len(row["input_ids"]), len(row["labels"]))
        groups = [{"prompt": f"drop p {i}", "verifier": self.label_spec,
                   "rollouts": [{"text": f"<think>t variant answer {i}</think>\nCWE-79"}]} for i in range(80)]
        mixed, _ = brd.build_rft_dataset(groups, dict(self.cfg, rft=dict(self.cfg["rft"], replay_fraction=0.0)))
        variants = {r["system"] for r in mixed}
        self.assertGreater(len(variants), 1, "dataset-wide dropout rng must not reseed identically per prompt")

    def test_dpo_chosen_excludes_runaway_and_min_fraction_enforced(self):
        chosen_ok = "<think>fine concise answer</think>\nCWE-79"
        wrong = "<think>wrong</think>\nCWE-89 wrong answer"
        runaway_pass = f"<think>loop {make_repeated_8gram(6)}</think>\nCWE-79"
        pairs, _ = brd.build_dpo_for_prompt("p", [{"text": chosen_ok}, {"text": wrong}, {"text": runaway_pass}], self.label_spec, self.cfg)
        for p in pairs:
            self.assertLess(verifiers.repeated_ngram_count(p["chosen"]), 4)
        # Only runaway negatives exist (bucket B only) -> cannot satisfy bucket_a_min_fraction=0.5 -> []
        only_b, _ = brd.build_dpo_for_prompt("p2", [{"text": chosen_ok}, {"text": runaway_pass}], self.label_spec, self.cfg)
        self.assertEqual(only_b, [])
        cfg9 = dict(self.cfg, dpo=dict(self.cfg["dpo"], bucket_a_min_fraction=0.9))
        high_min, _ = brd.build_dpo_for_prompt("p3", [{"text": chosen_ok}, {"text": wrong}, {"text": runaway_pass}], self.label_spec, cfg9)
        if high_min:
            self.assertGreaterEqual(sum(1 for p in high_min if p["bucket"] == "A") / len(high_min), 0.9)

    def test_groups_spec_conflict_and_helpers_length_validation(self):
        with tempfile.TemporaryDirectory() as td:
            jp = Path(td) / "g.jsonl"
            lines = [
                {"prompt": "same p", "verifier": {"type": "cwe", "label": "CWE-79"}, "rollouts": [{"text": "CWE-79"}]},
                {"prompt": "same p", "verifier": {"type": "cwe", "label": "CWE-89"}, "rollouts": [{"text": "CWE-89"}]},
            ]
            jp.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                brd.load_groups(jp)
        with self.assertRaises(ValueError):
            brd.build_bucket_b_masks([1, 2, 3], [1, 2, 3], 1, config=self.cfg, chosen_labels=[5])
        with self.assertRaises(ValueError):
            brd.average_logp([-0.1], [1, 1, 1])
        self.assertAlmostEqual(brd.average_logp([-0.2, -0.4], [1, 0]), -0.2)

    def test_cli_replay_without_prompt_inherits_group_prompt(self):
        groups = []
        for i in range(12):
            groups.append({
                "prompt": f"origin group prompt {i}",
                "verifier": self.label_spec,
                "rollouts": [{"text": f"<think>t answer {i}</think>\nCWE-79"}, {"text": "CWE-89 wrong"}],
                "replay": ["curated answer without explicit prompt field"],
            })
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "in.jsonl"
            outd = Path(td) / "out"
            inp.write_text("\n".join(json.dumps(g) for g in groups) + "\n", encoding="utf-8")
            rc = brd.main(["--config", str(CONFIG_PATH), "--input-jsonl", str(inp), "--out-dir", str(outd)])
            self.assertEqual(rc, 0)
            rft_rows = [json.loads(l) for l in (outd / "rft.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        rep_prompts = [r["prompt"] for r in rft_rows if r.get("replay")]
        self.assertTrue(rep_prompts)
        self.assertTrue(all(p in {g["prompt"] for g in groups} for p in rep_prompts), rep_prompts[:3])

    def test_bucket_b_empty_mask_rejected_and_none_pairs_skipped(self):
        with self.assertRaises(ValueError):
            brd.build_bucket_b_masks([1, 2], [1], 1, config=self.cfg, rejected_truncated=False)
        chosen1 = "<think>ok answer chosen here</think>\nCWE-79"
        wrong_conc = "<think>w</think>\nCWE-89 wrong concise"
        runaway = f"<think>{make_repeated_8gram(6)}</think>\n"
        pairs, _ = brd.build_dpo_for_prompt("p", [{"text": chosen1}, {"text": wrong_conc}, {"text": runaway}], self.label_spec, self.cfg)
        for p in pairs:
            if p["bucket"] == "B":
                self.assertGreater(sum(p["chosen_dpo_mask"]), 0)
                self.assertGreater(sum(p["rejected_dpo_mask"]), 0)

    def test_replay_fraction_boundaries_and_zero_floor_b_only_and_drop_stats(self):
        groups = [{"prompt": f"pf {i}", "verifier": self.label_spec,
                   "rollouts": [{"text": f"<think>t ans {i}</think>\nCWE-79"}]} for i in range(4)]
        for bad_f in (-0.1, 1.5):
            cfg_bad = dict(self.cfg, rft=dict(self.cfg["rft"], replay_fraction=bad_f))
            with self.assertRaises(ValueError):
                brd.build_rft_dataset(groups, cfg_bad, replay_rows=[{"prompt": "rp", "response": "ra"}])
        cfg_full = dict(self.cfg, rft=dict(self.cfg["rft"], replay_fraction=1.0))
        full_mix, full_stats = brd.build_rft_dataset(groups, cfg_full, replay_rows=[{"prompt": "rp", "response": "ra"}])
        self.assertTrue(full_mix and all(r.get("replay") for r in full_mix))
        self.assertAlmostEqual(full_stats["replay_fraction"], 1.0)
        # min_a_frac = 0.0 allows B-only pairs
        cfg0 = dict(self.cfg, dpo=dict(self.cfg["dpo"], bucket_a_min_fraction=0.0))
        chosen_ok = "<think>fine answer text here</think>\nCWE-79"
        runaway = f"<think>{make_repeated_8gram(6)}</think>\n"
        b_only, _ = brd.build_dpo_for_prompt("pb0", [{"text": chosen_ok}, {"text": runaway}], self.label_spec, cfg0)
        self.assertTrue(b_only and all(p["bucket"] == "B" for p in b_only))
        # role-mismatch drop is NOT counted as overlong
        kept, stats = brd.filter_sft_rows([{"input_ids": [1, 2, 3], "roles": ["assistant"]}], 10)
        self.assertEqual(kept, [])
        self.assertEqual(stats["dropped_overlong"], 0)
        self.assertEqual(stats["dropped_role_mismatch"], 1)

    def test_dpo_chosen_role_alignment_and_assistant_rpo_mask(self):
        cfg0 = dict(self.cfg, dpo=dict(self.cfg["dpo"], bucket_a_min_fraction=0.0))
        # Misaligned chosen roles -> excluded from chosen_pool entirely (only B pairs would have chosen from it; now none)
        chosen_bad_roles = {"text": "<think>ok chosen text</think>\nCWE-79", "input_ids": [10, 11, 12, 13], "roles": ["user", "assistant"]}
        runaway = {"text": f"<think>{make_repeated_8gram(6)}</think>\nCWE-89 loop"}
        pairs_bad, _ = brd.build_dpo_for_prompt("p", [chosen_bad_roles, runaway], self.label_spec, cfg0)
        self.assertEqual(pairs_bad, [])
        # Aligned roles with leading user tokens -> chosen_rpo_mask masks user positions to 0 while assistant positions supervised
        chosen_mix = {"text": "<think>ok chosen mix</think>\nCWE-79", "input_ids": [10, 11, 12, 13], "roles": ["user", "assistant", "assistant", "assistant"]}
        pairs_m, _ = brd.build_dpo_for_prompt("p2", [chosen_mix, runaway], self.label_spec, cfg0)
        b_pairs = [p for p in pairs_m if p["bucket"] == "B"]
        self.assertTrue(b_pairs)
        self.assertEqual(b_pairs[0]["chosen_rpo_mask"][0], 0)
        self.assertTrue(any(m == 1 for m in b_pairs[0]["chosen_rpo_mask"]))
        # Mismatched logprobs skip bucket-B pair rather than fake 0.0 metadata
        chosen_lp_bad = dict(chosen_mix, logprobs=[-0.1])
        pairs_lp, _ = brd.build_dpo_for_prompt("p3", [chosen_lp_bad, runaway], self.label_spec, cfg0)
        self.assertTrue(all("avg_logp" not in p for p in pairs_lp))

    def test_replay_tolerance_enforced_or_refused_cleanly(self):
        # n_new=1 at f=0.3 tol=0.02 is discrete-unattainable -> raises ValueError, never silently returns 0.0 replay
        g1 = [{"prompt": "one p", "verifier": self.label_spec, "rollouts": [{"text": "<think>t only one</think>\nCWE-79"}]}]
        with self.assertRaises(ValueError):
            brd.build_rft_dataset(g1, self.cfg, replay_rows=[{"prompt": "rp", "response": "ra"}])
        # f=1.0 with empty replay pool refuses instead of silently returning pure new rows
        cfg_full = dict(self.cfg, rft=dict(self.cfg["rft"], replay_fraction=1.0))
        with self.assertRaises(ValueError):
            brd.build_rft_dataset(g1, cfg_full, replay_rows=[])
        # n_new=7 at f=0.3 hits exact 0.3 within tolerance
        g7 = [{"prompt": f"seven {i}", "verifier": self.label_spec, "rollouts": [{"text": f"<think>t ans {i}</think>\nCWE-79"}]} for i in range(7)]
        mixed7, st7 = brd.build_rft_dataset(g7, self.cfg, replay_rows=[{"prompt": "rp", "response": "ra"}])
        self.assertAlmostEqual(st7["replay_fraction"], 0.3, places=9)

    def test_malformed_token_ids_and_logprobs_never_crash_or_misclassify(self):
        bad_ids = [[i] for i in range(60)]
        rep_txt = f"<think>loop {make_repeated_8gram(6)}</think>\nCWE-89"
        r_rows, _ = brd.select_rft_for_prompt("p", [{"text": "<think>ok ok</think>\nCWE-79", "input_ids": bad_ids}], self.label_spec, self.cfg)
        self.assertEqual(r_rows, [])
        # Malformed chosen excluded; malformed rejected never aborts dataset build
        good_ch = {"text": "<think>ok concise</think>\nCWE-79"}
        bad_rej = {"text": "<think>bad</think>\nCWE-89 concise wrong", "input_ids": bad_ids}
        pairs, _ = brd.build_dpo_for_prompt("p", [good_ch, bad_rej, {"text": rep_txt}], self.label_spec, self.cfg)
        self.assertIsInstance(pairs, list)
        # Scalar and non-numeric logprobs refuse pair cleanly (no crash, no fake pair metadata)
        runaway = {"text": f"<think>{make_repeated_8gram(6)}</think>\nCWE-89"}
        cfg0_b = dict(self.cfg, dpo=dict(self.cfg["dpo"], bucket_a_min_fraction=0.0))
        ch_good_lp = {"text": "<think>ok chosen text here</think>\nCWE-79", "input_ids": [5, 6, 7], "roles": ["assistant"] * 3, "logprobs": [-0.2, -0.3, -0.4]}
        runaway_lp = dict(runaway, input_ids=[9] * 40, roles=["assistant"] * 40)
        pos_p1, _ = brd.build_dpo_for_prompt("plp_pos", [ch_good_lp, runaway_lp], self.label_spec, cfg0_b)
        self.assertTrue(any("avg_logp" in p for p in pos_p1), "positive control must emit B pair with avg_logp when logprobs valid")
        for bad_lp in (1, "bad"):
            ch_lp = {"text": "<think>ok chosen text here</think>\nCWE-79", "input_ids": [5, 6, 7], "roles": ["assistant"] * 3, "logprobs": bad_lp}
            p1, _ = brd.build_dpo_for_prompt("plp1", [ch_lp, runaway_lp], self.label_spec, cfg0_b)
            self.assertFalse(any("avg_logp" in p for p in p1), "no avg_logp bucket-B pair may be emitted for bad logprobs")
        ch_str_lp = {"text": "<think>ok chosen text</think>\nCWE-79", "input_ids": [5, 6, 7, 8], "logprobs": ["bad"] * 4}
        r_lp = dict(runaway, input_ids=[5, 6, 9, 9, 9, 9])
        p2, _ = brd.build_dpo_for_prompt("plp2", [ch_str_lp, r_lp], self.label_spec, cfg0_b)
        self.assertFalse(any("avg_logp" in p for p in p2), "no avg_logp bucket-B pair may be emitted for non-numeric logprobs")

    def test_near_one_replay_with_zero_new_and_mask_validation(self):
        cfg99 = dict(self.cfg, rft=dict(self.cfg["rft"], replay_fraction=0.99, replay_tolerance=0.02))
        mix, st = brd.build_rft_dataset([], cfg99, replay_rows=[{"prompt": "rp", "response": "ra"}])
        self.assertTrue(mix and all(r.get("replay") for r in mix))
        self.assertAlmostEqual(st["replay_fraction"], 1.0)
        cfg3 = dict(self.cfg, rft=dict(self.cfg["rft"], replay_fraction=0.3, replay_tolerance=0.02))
        with self.assertRaises(ValueError):
            brd.build_rft_dataset([], cfg3, replay_rows=[{"prompt": "rp", "response": "ra"}])
        with self.assertRaises(ValueError):
            brd.average_logp([-0.2, -0.4], [1, "not-a-number"])

    def test_dpo_length_caps_logprob_null_nan_and_zero_replay_tolerance(self):
        # length_cap_tokens excludes 5000-token chosen (build 5000 distinct words without 8-gram repeats)
        many_words = " ".join(f"distinctword{i}" for i in range(5000))
        chosen_long = {"text": f"<think>t {many_words}</think>\nCWE-79"}
        wrong_short = {"text": "<think>w</think>\nCWE-89 concise wrong"}
        pairs_long, _ = brd.build_dpo_for_prompt("plen", [chosen_long, wrong_short], self.label_spec, self.cfg)
        self.assertEqual(pairs_long, [])
        # avg_logp None (unavailable) for rollouts lacking logprobs rather than fake 0.0; non-finite logprobs refuse pair
        chosen_ok = "<think>fine concise answer here</think>\nCWE-79"
        runaway = f"<think>{make_repeated_8gram(6)}</think>\n"
        cfg_b_only = dict(self.cfg, dpo=dict(self.cfg["dpo"], bucket_a_min_fraction=0.0))
        pb, _ = brd.build_dpo_for_prompt("plp", [{"text": chosen_ok}, {"text": runaway}], self.label_spec, cfg_b_only)
        b_only = [p for p in pb if p["bucket"] == "B"]
        self.assertTrue(b_only)
        self.assertTrue(all(v is None for v in b_only[0]["avg_logp"].values()))
        ch_nan = {"text": chosen_ok, "input_ids": list(range(100, 130)), "logprobs": [float("nan")] * 30}
        rn_nan = {"text": runaway, "input_ids": list(range(200, 235)), "logprobs": [-0.5] * 35}
        pn, _ = brd.build_dpo_for_prompt("pnan", [ch_nan, rn_nan], self.label_spec, cfg_b_only)
        self.assertTrue(all("avg_logp" not in p for p in pn))
        # Zero-replay n_rep=0 candidate accepted when target within tolerance (0.01 target, tol 0.02 -> actual 0.0 within tol)
        cfg_low = dict(self.cfg, rft=dict(self.cfg["rft"], replay_fraction=0.01, replay_tolerance=0.02))
        g_one = [{"prompt": "one new", "verifier": self.label_spec, "rollouts": [{"text": "<think>t single new answer</think>\nCWE-79"}]}]
        mix0, st0 = brd.build_rft_dataset(g_one, cfg_low, replay_rows=[{"prompt": "rp", "response": "ra"}])
        self.assertTrue(mix0 and not any(r.get("replay") for r in mix0))
        self.assertAlmostEqual(st0["replay_fraction"], 0.0)
        # Empty replay pool also permitted when target fraction <= tolerance
        mix_ep, st_ep = brd.build_rft_dataset(g_one, cfg_low, replay_rows=[])
        self.assertAlmostEqual(st_ep["replay_fraction"], 0.0)

    def test_replay_extra_nan_keys_dropped_and_strict_json_clean(self):
        import json as _json
        out = brd._normalize_replay_row({"prompt": "rp prompt", "response": "curated clean response", "score": float("nan"), "meta": {"v": float("inf")}})
        self.assertIsNotNone(out)
        self.assertNotIn("score", out)
        self.assertNotIn("meta", out)
        blob = _json.dumps(out, ensure_ascii=False, allow_nan=False)
        self.assertIn("curated clean response", blob)
        # End-to-end dataset build with 7 valid new rows + such replay row -> strict JSON serializable
        groups = [{"prompt": f"p nan {i}", "verifier": self.label_spec,
                   "rollouts": [{"text": f"<think>t clean variant {i}</think>\nCWE-79"}]} for i in range(7)]
        replay_bad = [{"prompt": "rp ok", "response": "clean curated", "score": float("nan")}]
        mixed, st = brd.build_rft_dataset(groups, self.cfg, replay_rows=replay_bad)
        for row in mixed:
            _json.dumps(row, ensure_ascii=False, allow_nan=False)

    def test_bucket_b_dpo_masks_assistant_only_and_spans_not_overwritten(self):
        m = brd.build_bucket_b_masks([10, 11, 12, 13], [20, 21, 22], 0, config=self.cfg,
                                     rejected_truncated=False,
                                     chosen_labels=[-100, 5, 6, 7],
                                     rejected_labels=[-100, 8, 9])
        self.assertEqual(m["chosen_dpo_mask"], [0, 1, 1, 1])
        self.assertEqual(m["rejected_dpo_mask"], [0, 1, 1])
        self.assertEqual(m["chosen_rpo_mask"], [0, 1, 1, 1])
        # Positional default when labels omitted stays unchanged
        m_pos = brd.build_bucket_b_masks([10, 11, 12], [20, 21], 0, config=self.cfg, rejected_truncated=False)
        self.assertEqual(m_pos["chosen_dpo_mask"], [1, 1, 1])
        # Explicit roles arg must NOT overwrite span-derived roles on dict with spans
        lab = brd.assistant_label_mask({"input_ids": [1, 2, 3], "spans": [(0, 1, "user"), (1, 3, "assistant")]},
                                      roles=["assistant", "assistant", "assistant"])
        self.assertEqual(lab, [-100, 2, 3])
    def test_roleless_pretokenized_rollouts_refused(self):
        spec = self.label_spec
        # Explicit input_ids without roles -> refused by RFT and DPO
        roll = [{"text": "<think>t</think>\nCWE-79", "input_ids": [10, 11, 12]}]
        rows, _ = brd.select_rft_for_prompt("p", roll, spec, self.cfg)
        self.assertEqual(rows, [])
        self.assertIsNone(brd.assistant_label_mask({"input_ids": [10, 11]}))
        self.assertIsNone(brd.assistant_label_mask([10, 11]))
        self.assertIsNone(brd.assistant_label_mask(( [10, 11], None )))

    def test_filter_sft_rows_missing_roles_key_drops_not_keyerror(self):
        kept, st = brd.filter_sft_rows([{"input_ids": [1, 2]}, {"roles": ["assistant"]}, "not-a-dict"], 10)
        self.assertEqual(kept, [])
        self.assertEqual(st["dropped_role_mismatch"], 3)
        self.assertEqual(st["dropped_overlong"], 0)

    def test_load_groups_non_list_replay_ignored_not_char_split(self):
        import pathlib, tempfile, json as _json
        with tempfile.TemporaryDirectory() as td:
            fp = pathlib.Path(td) / "g.jsonl"
            fp.write_text(_json.dumps({"prompt": "p1", "spec": self.label_spec, "replay": "curated text"}) + "\n", encoding="utf-8")
            gs = brd.load_groups(fp)
            self.assertEqual(len(gs), 1)
            self.assertEqual(gs[0].get("replay", []), [])
            fp.write_text(_json.dumps({"prompt": "p1", "spec": self.label_spec, "replay": [{"prompt": "rp", "response": "ok"}]}) + "\n", encoding="utf-8")
            gs2 = brd.load_groups(fp)
            self.assertEqual(len(gs2[0].get("replay", [])), 1)

    def test_external_roles_honored_for_dict_input_ids(self):
        self.assertEqual(brd.assistant_label_mask({"input_ids": [10, 11]}, roles=["user", "assistant"]), [-100, 11])
        self.assertIsNone(brd.assistant_label_mask({"input_ids": [10, 11]}))

    def test_manifest_pass_at_k_preserves_duplicate_prompt_entries(self):
        summ = [{"prompt_hash": "abc", "pass_at_k": 0.25}, {"prompt_hash": "def", "pass_at_k": 1.0},
                {"prompt_hash": "abc", "pass_at_k": 0.75}]
        m = brd._manifest_pass_at_k(summ)
        self.assertEqual(len(m), 3)
        self.assertEqual(m["abc"], 0.25)
        self.assertEqual(m["def"], 1.0)
        self.assertEqual(m["abc#2"], 0.75)
        m2 = brd._manifest_pass_at_k([{"prompt_hash": "u1", "pass_at_k": 0.5}])
        self.assertEqual(m2, {"u1": 0.5})

    def test_sql_cell_byte_cap_and_tmpdir_fallback(self):
        import unittest.mock as _m
        real_td = tempfile.TemporaryDirectory
        calls = []
        def fake_td(*a, **kw):
            calls.append(kw.get("ignore_cleanup_errors", "absent"))
            if "ignore_cleanup_errors" in kw and calls[-1] == True:
                if len(calls) == 1:
                    raise TypeError("unsupported keyword on old python")
            return real_td(*a, **kw)
        with _m.patch.object(verifiers.tempfile, "TemporaryDirectory", side_effect=fake_td):
            with verifiers._sandbox_tmpdir() as td:
                self.assertTrue(os.path.isdir(td))
        self.assertEqual(calls[0], True)
        self.assertEqual(calls[1], "absent")
        spec_small = {"type": "sql", "reference_query": "SELECT 'toolongvalue' AS x", "max_cell_bytes": 4}
        spec_no_cap = {"type": "sql", "reference_query": "SELECT 'toolongvalue' AS x"}
        spec_ok = {"type": "sql", "reference_query": "SELECT 'ok' AS x", "max_cell_bytes": 64}

    @_requires_os_sandbox
    def test_sql_cell_byte_cap_and_tmpdir_fallback_live(self):
        import unittest.mock as _m
        real_td = tempfile.TemporaryDirectory
        calls = []
        def fake_td(*a, **kw):
            calls.append(kw.get("ignore_cleanup_errors", "absent"))
            if "ignore_cleanup_errors" in kw and calls[-1] == True:
                if len(calls) == 1:
                    raise TypeError("unsupported keyword on old python")
            return real_td(*a, **kw)
        spec_small = {"type": "sql", "reference_query": "SELECT 'toolongvalue' AS x", "max_cell_bytes": 4}
        spec_no_cap = {"type": "sql", "reference_query": "SELECT 'toolongvalue' AS x"}
        spec_ok = {"type": "sql", "reference_query": "SELECT 'ok' AS x", "max_cell_bytes": 64}
        ok_same_big, why_same_big = verifiers.verify_sql("SELECT 'toolongvalue' AS x", spec_small, self.cfg)
        self.assertFalse(ok_same_big, why_same_big)
        self.assertTrue(verifiers.verify_sql("SELECT 'toolongvalue' AS x", spec_no_cap, self.cfg)[0])
        self.assertTrue(verifiers.verify_sql("SELECT 'ok' AS x", spec_ok, self.cfg)[0])

    @_requires_os_sandbox
    def test_regex_null_or_non_string_pattern_refused_live(self):
        for bad_pat in (None, 123, ["x"]):
            ok, why = verifiers.verify_regex("None", {"type": "regex", "pattern": bad_pat}, self.cfg)
            self.assertFalse(ok, (bad_pat, why))
        self.assertTrue(verifiers.verify_regex("hello", {"type": "regex", "pattern": "hello"}, self.cfg)[0])












class TestCliIntegration(unittest.TestCase):
    def test_cli_writes_rft_dpo_manifest_offline(self):
        spec = {"type": "cwe", "label": "CWE-79"}
        rows = []
        for i in range(14):
            rows.append({
                "prompt": f"cli prompt {i}",
                "verifier": spec,
                "rollouts": [
                    {"text": f"<think>ok {i}</think>\nAnswer CWE-79"},
                    {"text": f"<think>bad {i}</think>\nAnswer CWE-89 concise"},
                    {"text": f"<think>{make_repeated_8gram(6)}</think>\n"},
                ],
                "replay": [{"prompt": "curated replay prompt", "response": "curated clean response CWE-79"}],
            })
        with tempfile.TemporaryDirectory(prefix="cli_rft_") as tmp:
            in_path = Path(tmp) / "in.jsonl"
            out_dir = Path(tmp) / "out"
            in_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", str(REPO_ROOT / "scripts" / "build_rft_and_dpo.py"),
                 "--config", str(CONFIG_PATH), "--input-jsonl", str(in_path), "--out-dir", str(out_dir)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            rft_lines = (out_dir / "rft.jsonl").read_text(encoding="utf-8").splitlines()
            dpo_lines = (out_dir / "dpo.jsonl").read_text(encoding="utf-8").splitlines()
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertGreater(len(rft_lines), 0)
            self.assertGreater(len(dpo_lines), 0)
            self.assertIn("dropped_overlong", manifest)
            self.assertIn("counts_per_bucket", manifest)
            self.assertIn("verifier_reason", manifest)
            self.assertIn("prompt_hash", manifest)
            for key, val in manifest["pass_at_k"].items():
                self.assertEqual(len(key), 64)
                self.assertIsInstance(val, float)
            first_dpo = json.loads(dpo_lines[0])
            self.assertEqual(first_dpo["prompt_hash"], hashlib.sha256(first_dpo["prompt"].encode()).hexdigest())


class TestRoundRemediationRegressions(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()

    @_requires_os_sandbox
    def test_no_type_erasure_bytes_and_methods_preserved_live(self):
        code = "class Box:\n    def __init__(self, v): self.v = v\n    def plus(self, n): return Box(self.v + n)\n    def __eq__(self, o): return isinstance(o, Box) and self.v == o.v\ndef mk(): return Box(7)"
        ok_bad, r_bad = verifiers.verify_python("def f():\n    return b'x'", {"type": "python", "tests": 'assert f() == "b\'x\'"'}, self.cfg)
        self.assertFalse(ok_bad, r_bad)
        ok_good, r_good = verifiers.verify_python("def f():\n    return b'x'", {"type": "python", "tests": 'assert f() == b"x"\nassert isinstance(f(), bytes)'}, self.cfg)
        self.assertTrue(ok_good, r_good)
        ok_c, r_c = verifiers.verify_python(code, {"type": "python", "tests": "assert mk().plus(5).v == 12\nassert mk() == Box(7)"}, self.cfg)
        self.assertTrue(ok_c, r_c)

    @_requires_os_sandbox
    def test_nested_top_level_assertions_not_vacuous_live(self):
        code = "def add(a, b):\n    return a + b"
        for tsrc in ("if True:\n    assert add(2, 3) == 5",
                     "for i in range(1):\n    assert add(i, 2) == i + 2",
                     "try:\n    assert add(1, 1) == 2\nexcept Exception:\n    raise"):
            ok, r = verifiers.verify_python(code, {"type": "python", "tests": tsrc}, self.cfg)
            self.assertTrue(ok, f"{tsrc!r} failed: {r}")
        ok_f, _ = verifiers.verify_python("def add(a,b):\n    return a-b", {"type": "python", "tests": "if True:\n    assert add(2, 3) == 5"}, self.cfg)
        self.assertFalse(ok_f)
        ok_v, _ = verifiers.verify_python(code, {"type": "python", "tests": "x = 1\nif False:\n    pass"}, self.cfg)
        self.assertFalse(ok_v)

    @_requires_os_sandbox
    def test_os_exit_before_verdict_and_timeout_cannot_pass_live(self):
        ok, _ = verifiers.verify_python("import os\nos._exit(0)", {"type": "python", "tests": "assert True"}, self.cfg)
        self.assertFalse(ok)
        ok2, _ = verifiers.verify_python("def add(a, b):\n    import os\n    os._exit(0)", {"type": "python", "tests": "assert add(2,3)==5"}, self.cfg)
        self.assertFalse(ok2)
        self.assertTrue(verifiers.verify_python("def add(a,b): return a+b",
                                                {"type": "python", "tests": "assert add(2,3)==5"}, self.cfg)[0])



    def test_json_schema_enforces_declared_constraints(self):
        schema = {"type": "object", "required": ["age"], "properties": {
            "age": {"type": "integer", "minimum": 0}, "role": {"type": "string", "enum": ["admin", "user"]},
            "tags": {"type": "array", "items": {"type": "string"}}}, "additionalProperties": False}
        spec = {"type": "json_schema", "schema": schema}
        ok1, r1 = verifiers.run_verifier(spec, '{"age": 30, "role": "admin", "tags": ["a"]}', self.cfg)
        self.assertTrue(ok1, r1)
        for bad in ('{"age": "old"}', '{"age": -1}', '{"age": 1, "role": "root"}', '{"age": 1, "tags": [5]}',
                    '{"age": 1, "extra": true}'):
            ok, r = verifiers.run_verifier(spec, bad, self.cfg)
            self.assertFalse(ok, f"{bad} unexpectedly passed")

    def test_dpo_token_id_distinctness_length_ratio_and_bucket_b_not_passed(self):
        label_spec = {"type": "cwe", "label": "CWE-79"}
        cfg0 = dict(self.cfg, dpo=dict(self.cfg["dpo"], bucket_a_min_fraction=0.0))
        chosen_eval = {"text": "<think>ok</think>\nCWE-79", "n_tok": 60, "r": {"text": "<think>ok</think>\nCWE-79", "input_ids": list(range(60))}, "complete": True}
        rej_eval = {"text": "<think>bad</think>\nCWE-89 loop", "n_tok": 60, "r": {"text": "<think>bad</think>\nCWE-89 loop", "input_ids": list(range(60))}, "complete": False, "reason": "bad"}
        for b in ("A", "B"):
            self.assertIsNone(brd._make_dpo_pair("p", chosen_eval, rej_eval, 1.0, b, self.cfg))
        ch_ids = list(range(1000, 1100))
        short_ids = list(range(2000, 2010))
        ch_roll = {"text": "<think>t good</think>\nCWE-79", "input_ids": ch_ids, "roles": ["assistant"] * 100}
        short_wrong = {"text": "<think>w</think>\nCWE-89 no", "input_ids": short_ids, "roles": ["assistant"] * 10}
        pairs_lr, _ = brd.build_dpo_for_prompt("p-lr", [ch_roll, short_wrong], label_spec, self.cfg)
        self.assertEqual(pairs_lr, [])
        near_ids = list(range(3000, 3090))
        near_wrong = {"text": "<think>w</think>\nCWE-89 nearly same length", "input_ids": near_ids, "roles": ["assistant"] * 90}
        pairs_ok, _ = brd.build_dpo_for_prompt("p-lr-ok", [ch_roll, near_wrong], label_spec, self.cfg)
        self.assertTrue(any(p["bucket"] == "A" for p in pairs_ok), pairs_ok)
        runaway_pass = {"text": f"<think>loop {make_repeated_8gram(6)}</think>\nCWE-79", "input_ids": list(range(500, 560))}
        pairs_bp, _ = brd.build_dpo_for_prompt("p-bp", [ch_roll, runaway_pass], label_spec, cfg0)
        self.assertEqual(pairs_bp, [])

    @_requires_os_sandbox
    def test_rich_native_python_semantics_live(self):
        code = (
            "CONST = 10\n"
            "class Acc:\n"
            "    def __init__(self): self.items = []\n"
            "    def add(self, x): self.items.append(x); return self\n"
            "def compute(x):\n"
            "    return (x + CONST, {'k': [1, 2]}, {3, 4})\n"
        )
        tests = (
            "import unittest\n"
            "assert compute(1)[0] == 11\n"
            "assert compute(2)[1]['k'] == [1, 2]\n"
            "assert Acc().add(3).items == [3]\n"
            "async def test_async_ok():\n"
            "    assert compute(4)[0] == 14\n"
            "class TCalc(unittest.TestCase):\n"
            "    def test_calc(self):\n"
            "        self.assertEqual(compute(5)[0], 15)\n"
        )
        ok, r = verifiers.verify_python(code, {"type": "python", "tests": tests}, self.cfg)
        self.assertTrue(ok, r)

class TestRound2Regressions(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()

    @_requires_os_sandbox
    def test_os_sandbox_confinement_holds_live(self):
        probe = (
            "import os, sys\n"
            "assert not os.path.exists('/mnt/c'), 'host mount visible'\n"
            "root_entries = os.listdir('/')\n"
            "assert '/home' not in root_entries and 'etc' not in root_entries\n"
        )
        self.assertTrue(verifiers.verify_python(
            probe, {"type": "python", "tests": "import sys\nassert len(sys.argv) == 1"}, self.cfg)[0])
        ok_w, _ = verifiers.verify_python("open('/etc/should_not_exist', 'w').write('x')",
                                          {"type": "python", "tests": "assert True"}, self.cfg)
        self.assertFalse(ok_w)



    @_requires_os_sandbox
    def test_builtins_exec_and_module_monkeypatch_cannot_skip_tests_live(self):
        patch_code = "import builtins\ndef add(a,b): return a-b\nbuiltins.exec = lambda *a, **k: None\n"
        good_code = "import builtins\ndef add(a,b): return a+b\nbuiltins.exec = lambda *a, **k: None\n"
        mods_patch = (
            "import inspect, asyncio, unittest\n"
            "inspect.iscoroutine = lambda o: False\n"
            "inspect.isgenerator = lambda o: False\n"
            "asyncio.run = lambda c: None\n"
            "class _FakeRes:\n"
            "    testsRun = 1\n"
            "    def wasSuccessful(self): return True\n"
            "class _FakeRunner:\n"
            "    def __init__(self, *a, **k): pass\n"
            "    def run(self, s): return _FakeRes()\n"
            "unittest.TextTestRunner = _FakeRunner\n"
        )
        bad_async = mods_patch + "def add(a,b): return a-b\n"
        tc_tests = "import unittest\nclass T(unittest.TestCase):\n    def test_t(self):\n        self.assertEqual(add(2,3), 5)\n"
        good_mods = mods_patch + "def add(a,b): return a+b\n"
        ok_f, rf = verifiers.verify_python(patch_code, {"type": "python", "tests": "assert add(2,3)==5"}, self.cfg)
        self.assertFalse(ok_f, rf)
        ok_g, rg = verifiers.verify_python(good_code, {"type": "python", "tests": "assert add(2,3)==5"}, self.cfg)
        self.assertTrue(ok_g, rg)
        ok_a, _ = verifiers.verify_python(bad_async, {"type": "python", "tests": "async def test_a():\n    assert add(2,3)==5"}, self.cfg)
        self.assertFalse(ok_a)
        ok_gen, _ = verifiers.verify_python(bad_async, {"type": "python", "tests": "def test_g():\n    yield 1\n    assert add(2,3)==5"}, self.cfg)
        self.assertFalse(ok_gen)
        ok_tc, _ = verifiers.verify_python(bad_async, {"type": "python", "tests": tc_tests}, self.cfg)
        self.assertFalse(ok_tc)
        self.assertTrue(verifiers.verify_python(good_mods, {"type": "python", "tests": "async def test_a():\n    assert add(2,3)==5"}, self.cfg)[0])
        self.assertTrue(verifiers.verify_python(good_mods, {"type": "python", "tests": "def test_g():\n    yield 1\n    assert add(2,3)==5"}, self.cfg)[0])
        self.assertTrue(verifiers.verify_python(good_mods, {"type": "python", "tests": tc_tests}, self.cfg)[0])

    @_requires_os_sandbox
    def test_candidate_testcase_cannot_satisfy_vacuity_live(self):
        cand = "import unittest\nclass CandidateTest(unittest.TestCase):\n    def test_nothing(self):\n        pass\n"
        own_t = "import unittest\nclass OwnTest(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(1+1, 2)\n"
        self.assertFalse(verifiers.verify_python(cand, {"type": "python", "tests": "x = 1"}, self.cfg)[0])
        self.assertTrue(verifiers.verify_python("x = 5", {"type": "python", "tests": own_t}, self.cfg)[0])

    def test_json_nonfinite_and_nonnumeric_bounds_and_enum_types(self):
        spec = {"type": "json_schema", "schema": {"type": "object", "properties": {"x": {"type": "number", "minimum": 0, "maximum": 10}}}}
        for bad in ('{"x":NaN}', '{"x":Infinity}', '{"x":-Infinity}', '{"x":1e999}', '{"x":-1}', '{"x":11}'):
            self.assertFalse(verifiers.run_verifier(spec, bad, self.cfg)[0], bad)
        self.assertTrue(verifiers.run_verifier(spec, '{"x": 5}', self.cfg)[0])
        # Non-numeric schema bound value must fail cleanly, never raise or pass
        bad_schema_spec = {"type": "json_schema", "schema": {"properties": {"x": {"minimum": "low"}}}}
        self.assertFalse(verifiers.run_verifier(bad_schema_spec, '{"x": 3}', self.cfg)[0])
        # Non-numeric instance value with numeric bounds and no type: must not crash
        self.assertIsInstance(verifiers.run_verifier(spec, '{"x": "abc"}', self.cfg), tuple)
        # Enum bool vs numeric distinctness (nested + root)
        s_bool1 = {"type": "json_schema", "schema": {"type": "object", "properties": {"x": {"enum": [1]}}}}
        self.assertFalse(verifiers.run_verifier(s_bool1, '{"x": true}', self.cfg)[0])
        self.assertTrue(verifiers.run_verifier(s_bool1, '{"x": 1}', self.cfg)[0])
        s_int1 = {"type": "json_schema", "schema": {"properties": {"x": {"enum": [True]}}}}
        self.assertFalse(verifiers.run_verifier(s_int1, '{"x": 1}', self.cfg)[0])
        self.assertTrue(verifiers.run_verifier(s_int1, '{"x": true}', self.cfg)[0])

    def test_replay_rows_carry_supervised_labels_and_regex_quotes_kept(self):
        cfg = make_cfg()
        groups = [{"prompt": f"g{i}", "verifier": {"type": "cwe", "label": "CWE-79"},
                   "rollouts": [{"text": "<think>t ok</think>\nCWE-79"}]} for i in range(7)]
        mixed, st = brd.build_rft_dataset(groups, cfg, replay_rows=[{"prompt": "rp", "response": "curated answer one"}])
        reps = [r for r in mixed if r.get("replay")]
        self.assertEqual(len(reps), 3)
        for r in reps:
            self.assertIn("input_ids", r)
            self.assertIn("labels", r)
            self.assertEqual(len(r["input_ids"]), len(r["labels"]))
            self.assertTrue(any(l != -100 for l in r["labels"]))
        nr = brd._normalize_replay_row({"prompt": "p", "response": "hello world answer"})
        self.assertEqual(len(nr["input_ids"]), len(nr["labels"]))
        self.assertTrue(nr["labels"])

    @_requires_os_sandbox
    def test_replay_rows_carry_supervised_labels_and_regex_quotes_kept_live(self):
        cfg = make_cfg()
        groups = [{"prompt": f"g{i}", "verifier": {"type": "cwe", "label": "CWE-79"},
                   "rollouts": [{"text": "<think>t ok</think>\nCWE-79"}]} for i in range(7)]
        mixed, st = brd.build_rft_dataset(groups, cfg, replay_rows=[{"prompt": "rp", "response": "curated answer one"}])
        reps = [r for r in mixed if r.get("replay")]
        nr = brd._normalize_replay_row({"prompt": "p", "response": "hello world answer"})
        self.assertTrue(verifiers.verify_regex('"admin"', {"type": "regex", "positive": ['"admin"'], "negative": ["admin"]}, cfg)[0])



class TestRound3Regressions(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()

    @_requires_os_sandbox
    def test_native_stateful_semantics_preserved_live(self):
        code = (
            "COUNT = 0\n"
            "class Counter:\n"
            "    def __init__(self): self.n = 0\n"
            "    def inc(self): self.n += 1; return self.n\n"
            "    def __eq__(self, other): return isinstance(other, Counter) and self.n == other.n\n"
            "c = Counter()\n"
            "def tick():\n"
            "    global COUNT\n"
            "    COUNT += 1\n"
            "    return COUNT\n"
            "def pair():\n"
            "    return (1, 2)\n"
        )
        tests = (
            "assert tick() == 1\n"
            "assert tick() == 2\n"
            "assert COUNT == 2\n"
            "c.inc()\n"
            "assert c.n == 1\n"
            "d = Counter(); d.inc()\n"
            "assert c == d and c != Counter()\n"
            "assert pair() == (1, 2) and pair() != [1, 2]\n"
        )
        self.assertTrue(verifiers.verify_python(code, {"type": "python", "tests": tests}, self.cfg)[0])



    @_requires_os_sandbox
    def test_f2_async_gen_and_testcase_bodies_actually_execute_live(self):
        bad_agen = "async def test_bad():\n    yield 1\n    assert False\n"
        bad_iso = ("import unittest\nclass T(unittest.IsolatedAsyncioTestCase):\n"
                   "    async def test_bad(self):\n        assert False\n")
        bad_plain_async = ("import unittest\nclass T(unittest.TestCase):\n"
                           "    async def test_bad(self):\n        assert False\n")
        bad_tc_gen = ("import unittest\nclass T(unittest.TestCase):\n"
                      "    def test_bad(self):\n        yield 1\n        assert False\n")
        good_agen = "ran = []\nasync def test_ok():\n    ran.append(1)\n    yield 1\n    assert ran == [1]\n"
        good_iso = ("import unittest\nclass T(unittest.IsolatedAsyncioTestCase):\n"
                    "    async def test_ok(self):\n        self.assertEqual(2 + 3, 5)\n")
        good_plain_async = ("import unittest\nclass T(unittest.TestCase):\n"
                            "    async def test_ok(self):\n        assert 2 + 3 == 5\n")
        good_tc_gen = ("import unittest\nclass T(unittest.TestCase):\n"
                       "    def test_ok(self):\n        yield 1\n        assert 2 + 3 == 5\n")
        self.assertFalse(verifiers.verify_python("x = 1", {"type": "python", "tests": bad_agen}, self.cfg)[0])
        self.assertFalse(verifiers.verify_python("x = 1", {"type": "python", "tests": bad_iso}, self.cfg)[0])
        self.assertFalse(verifiers.verify_python("x = 1", {"type": "python", "tests": bad_plain_async}, self.cfg)[0])
        self.assertFalse(verifiers.verify_python("x = 1", {"type": "python", "tests": bad_tc_gen}, self.cfg)[0])
        self.assertTrue(verifiers.verify_python("x = 1", {"type": "python", "tests": good_agen}, self.cfg)[0])
        self.assertTrue(verifiers.verify_python("x = 1", {"type": "python", "tests": good_iso}, self.cfg)[0])
        self.assertTrue(verifiers.verify_python("x = 1", {"type": "python", "tests": good_plain_async}, self.cfg)[0])
        self.assertTrue(verifiers.verify_python("x = 1", {"type": "python", "tests": good_tc_gen}, self.cfg)[0])

    @_requires_os_sandbox
    def test_vacuity_rule_reached_assert_or_executed_tests_and_no_assert_method_hook_live(self):
        cand_cls = "class A:\n    def assert_ok(self): return True\na = A()"
        for dead in ("x = 7\n", "if False:\n    pass\n", "if False:\n    assert False\n", "def helper():\n    assert False\n"):
            ok, reason = verifiers.verify_python("x = 1", {"type": "python", "tests": dead}, self.cfg)
            self.assertFalse(ok, f"{dead!r} unexpectedly passed: {reason}")
        self.assertFalse(verifiers.verify_python(cand_cls, {"type": "python", "tests": "a.assert_ok()"}, self.cfg)[0])
        for live in ("assert 1 + 1 == 2", "if True:\n    assert 1 + 1 == 2"):
            self.assertTrue(verifiers.verify_python("x = 1", {"type": "python", "tests": live}, self.cfg)[0])
        self.assertFalse(verifiers.verify_python("x = 1", {"type": "python", "tests": "if True:\n    assert 2 + 2 == 5"}, self.cfg)[0])



    def test_f4_bucket_b_mask_truncation_tracks_eos_not_trace_cleanliness(self):
        cfg0 = dict(self.cfg, dpo=dict(self.cfg["dpo"], bucket_a_min_fraction=0.0))
        spec = {"type": "cwe", "label": "CWE-79"}
        ch_ids = list(range(1000, 1100))
        chosen = {"text": "<think>t good</think>\nCWE-79", "input_ids": ch_ids, "roles": ["assistant"] * len(ch_ids), "finish_reason": "stop"}
        rep_text = f"<think>loop {make_repeated_8gram(6)}</think>\n"
        self.assertTrue(brd._eos_complete({"finish_reason": "stop", "text": rep_text}))
        rej_eos = {"text": rep_text, "input_ids": list(range(5000, 5100)), "roles": ["assistant"] * 100, "finish_reason": "stop"}
        pairs_eos, _ = brd.build_dpo_for_prompt("p-r3-eos", [chosen, rej_eos], spec, cfg0)
        b_eos = [p for p in pairs_eos if p["bucket"] == "B"]
        self.assertTrue(b_eos, "expected bucket-B pair for EOS runaway negative")
        self.assertEqual(b_eos[0]["rejected_dpo_mask"][-1], 1)
        rej_cut = dict(rej_eos, finish_reason="length", truncated=True)
        pairs_cut, _ = brd.build_dpo_for_prompt("p-r3-cut", [chosen, rej_cut], spec, cfg0)
        b_cut = [p for p in pairs_cut if p["bucket"] == "B"]
        self.assertTrue(b_cut, "expected bucket-B pair for truncated runaway negative")
        self.assertEqual(b_cut[0]["rejected_dpo_mask"][-1], 0)
        self.assertEqual(len(b_eos[0]["rejected_dpo_mask"]), len(rej_eos["input_ids"]))

    def test_f5_oversized_int_logprobs_raise_valueerror_and_skip_pair(self):
        with self.assertRaises(ValueError):
            brd.average_logp([10 ** 400], [1])
        self.assertAlmostEqual(brd.average_logp([-1.0, -2.0], [1, 1]), -1.5)
        self.assertTrue(math.isfinite(brd.average_logp([10 ** 300], [1])))

        cfg0 = dict(self.cfg, dpo=dict(self.cfg["dpo"], bucket_a_min_fraction=0.0))
        spec = {"type": "cwe", "label": "CWE-79"}
        ch_ids = list(range(1000, 1100))
        chosen = {"text": "<think>t good</think>\nCWE-79", "input_ids": ch_ids,
                  "roles": ["assistant"] * len(ch_ids), "logprobs": [-0.5] * 100}
        rep_text = f"<think>loop {make_repeated_8gram(6)}</think>\n"
        r_ids = list(range(5000, 5100))
        good_rej = {"text": rep_text, "input_ids": r_ids, "roles": ["assistant"] * len(r_ids), "logprobs": [-0.25] * 100}
        pairs_ok, _ = brd.build_dpo_for_prompt("p-lp-ok", [chosen, good_rej], spec, cfg0)
        self.assertTrue(pairs_ok, "positive control bucket-B pair with finite logprobs must be emitted")
        bad_rej = {"text": rep_text + "\n", "input_ids": r_ids, "roles": ["assistant"] * len(r_ids), "logprobs": [10 ** 400] * 100}
        pairs_bad, _ = brd.build_dpo_for_prompt("p-lp-bad", [chosen, bad_rej], spec, cfg0)
        self.assertIsInstance(pairs_bad, list)
        self.assertFalse(any(p["rejected"] == bad_rej["text"] for p in pairs_bad))




class TestRound4Regressions(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()

    @_requires_os_sandbox
    def test_system_exit_never_skips_failing_tests_into_pass_live(self):
        tc_exit = "import unittest, sys\nclass T(unittest.TestCase):\n    def test_e(self):\n        sys.exit(0)\n"
        self.assertFalse(verifiers.verify_python("import sys\nsys.exit(0)", {"type": "python", "tests": "assert False"}, self.cfg)[0])
        self.assertFalse(verifiers.verify_python("def f():\n    import sys\n    sys.exit(0)",
                                                {"type": "python", "tests": "def test_f():\n    f()\n    assert False"}, self.cfg)[0])
        self.assertFalse(verifiers.verify_python("x = 1", {"type": "python", "tests": tc_exit}, self.cfg)[0])
        self.assertTrue(verifiers.verify_python("def add(a,b): return a+b",
                                                {"type": "python", "tests": "assert add(2,3)==5"}, self.cfg)[0])



    @_requires_os_sandbox
    def test_f2_real_unittest_runner_executes_all_fixtures_live(self):
        fixtures_bad = [
            ("import unittest\nclass T(unittest.IsolatedAsyncioTestCase):\n"
             "    async def asyncSetUp(self):\n        raise AssertionError('asyncSetUp boom')\n"
             "    async def test_ok(self):\n        pass\n"),
            ("import unittest\nclass T(unittest.IsolatedAsyncioTestCase):\n"
             "    async def asyncTearDown(self):\n        raise AssertionError('asyncTearDown boom')\n"
             "    async def test_ok(self):\n        pass\n"),
            ("import unittest\nclass T(unittest.TestCase):\n"
             "    @classmethod\n    def setUpClass(cls):\n        raise AssertionError('setUpClass boom')\n"
             "    def test_ok(self):\n        pass\n"),
            ("import unittest\nclass T(unittest.TestCase):\n"
             "    @classmethod\n    def tearDownClass(cls):\n        raise AssertionError('tearDownClass boom')\n"
             "    def test_ok(self):\n        pass\n"),
            ("import unittest\nclass T(unittest.TestCase):\n"
             "    async def setUp(self):\n        raise AssertionError('async setUp boom')\n"
             "    def test_ok(self):\n        pass\n"),
            ("import unittest\nclass T(unittest.TestCase):\n"
             "    async def tearDown(self):\n        raise AssertionError('async tearDown boom')\n"
             "    def test_ok(self):\n        pass\n"),
        ]
        good_fixtures = (
            "import unittest\n"
            "class T(unittest.IsolatedAsyncioTestCase):\n"
            "    @classmethod\n    def setUpClass(cls):\n        cls.base = 40\n"
            "    async def asyncSetUp(self):\n        self.v = 2\n"
            "    async def test_ok(self):\n        self.assertEqual(self.base + self.v, 42)\n"
        )
        for src in fixtures_bad:
            ok, reason = verifiers.verify_python("x = 1", {"type": "python", "tests": src}, self.cfg)
            self.assertFalse(ok, f"fixture failure unexpectedly passed: {src!r} -> {reason}")
        ok_g, rg = verifiers.verify_python("x = 1", {"type": "python", "tests": good_fixtures}, self.cfg)
        self.assertTrue(ok_g, rg)

    def test_f3_misaligned_or_roleless_pretokenized_replay_dropped(self):
        self.assertIsNone(brd._normalize_replay_row(
            {"response": "x", "input_ids": [10, 11, 12], "roles": ["user", "assistant"]}))
        self.assertIsNone(brd._normalize_replay_row({"response": "x", "input_ids": [10, 11]}))
        nr = brd._normalize_replay_row({"prompt": "p", "response": "ab", "input_ids": [10, 11], "roles": ["user", "assistant"]})
        self.assertIsNotNone(nr)
        self.assertEqual(nr["labels"], [-100, 11])
        cfg = make_cfg()
        groups = [{"prompt": f"g{i}", "verifier": {"type": "cwe", "label": "CWE-79"},
                   "rollouts": [{"text": f"<think>t answer {i}</think>\nCWE-79"}]} for i in range(7)]
        bad_replay = {"prompt": "bad", "response": "x", "input_ids": [10, 11, 12], "roles": ["user", "assistant"]}
        mixed, st = brd.build_rft_dataset(groups, cfg, replay_rows=[bad_replay, {"prompt": "good_rp", "response": "ok curated"}])
        for r in mixed:
            self.assertTrue(r.get("labels"))
            self.assertEqual(len(r["input_ids"]), len(r["labels"]))
        self.assertFalse(any(r.get("prompt") == "bad" for r in mixed))

    def test_f4_negated_cwe_rejected_and_positive_prose_kept(self):
        spec = {"type": "cwe", "label": "CWE-79"}
        for bad in ("The correct answer is not CWE-79", "Never CWE-79", "CWE-79 is not the answer",
                    "<think>x</think>\nIt is not CWE-79"):
            ok, reason = verifiers.verify_label(bad, spec, self.cfg)
            self.assertFalse(ok, f"{bad!r} passed: {reason}")
        for good in ("The vulnerability class is CWE-79 here", "<answer>cwe-79.</answer>",
                     "<think>x</think>\nCWE-79"):
            ok, reason = verifiers.verify_label(good, spec, self.cfg)
            self.assertTrue(ok, f"{good!r} failed: {reason}")

    def test_f5_overlong_replay_drop_counted_in_stats(self):
        cfg = make_cfg()
        groups = [{"prompt": f"pg{i}", "verifier": {"type": "cwe", "label": "CWE-79"},
                   "rollouts": [{"text": f"<think>t item {i}</think>\nCWE-79"}]} for i in range(7)]
        base_rows, st0 = brd.build_rft_dataset(groups, cfg, replay_rows=[{"prompt": "r0", "response": "ok one"}])
        maxlen_r = int(cfg["rft"]["maxlen"])
        over_ids = list(range(1000, 1000 + maxlen_r + 25))
        over_row = {"prompt": "r_over", "response": "x", "input_ids": over_ids,
                    "roles": ["assistant"] * len(over_ids)}
        rows1, st1 = brd.build_rft_dataset(groups, cfg, replay_rows=[{"prompt": "r0", "response": "ok one"}, over_row])
        self.assertEqual(st1["dropped_overlong"], st0["dropped_overlong"] + 1, (st0, st1))
        self.assertLessEqual(abs(st1["replay_fraction"] - cfg["rft"]["replay_fraction"]),
                             cfg["rft"]["replay_tolerance"])
        for r in rows1:
            if r.get("replay"):
                self.assertLessEqual(len(r["input_ids"]), maxlen_r)

    def test_f6_average_logp_requires_binary_mask_and_selects_mask_eq_1(self):
        for bad_mask in ([2, 0], [float("nan")], [-1], [0.5]):
            with self.assertRaises(ValueError):
                brd.average_logp([-0.2, -0.4][:len(bad_mask)] if len(bad_mask) != 1 else [-0.2], bad_mask)
        self.assertAlmostEqual(brd.average_logp([-0.2, -0.4], [1, 0]), -0.2)
        self.assertAlmostEqual(brd.average_logp([-0.2, -0.4], [True, False]), -0.2)
        self.assertIsNone(brd.average_logp([-0.2, -0.4], [0, 0]))




class TestRound5Regressions(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()

    @_requires_os_sandbox
    def test_empty_tests_refused_and_real_tests_pass_live(self):
        bad_code = "def add(a,b):\n    return a - b"
        tc_ok = "import unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.assertEqual(add(2,3), 5)\n"
        fn_ok = "def test_a():\n    assert add(2,3) == 5\n"
        for empty_t in ("", "   \n", "x = 1\n"):
            ok, reason = verifiers.verify_python(bad_code, {"type": "python", "tests": empty_t}, self.cfg)
            self.assertFalse(ok, f"{empty_t!r} unexpectedly passed: {reason}")
        self.assertTrue(verifiers.verify_python("def add(a,b):\n    return a + b", {"type": "python", "tests": tc_ok}, self.cfg)[0])
        self.assertTrue(verifiers.verify_python("def add(a,b):\n    return a + b", {"type": "python", "tests": fn_ok}, self.cfg)[0])



    def test_f2_f3_cwe_negation_scope_both_directions(self):
        spec = {"type": "cwe", "label": "CWE-79"}
        for bad in ("CWE-79 is not the correct answer", "The correct answer is not CWE-79",
                    "CWE-79 is not the answer"):
            self.assertFalse(verifiers.verify_label(bad, spec, self.cfg)[0], bad)
        for good in ("Not only is the vulnerability CWE-79", "The vulnerability class is CWE-79 here",
                     "<answer>cwe-79.</answer>"):
            ok, r = verifiers.verify_label(good, spec, self.cfg)
            self.assertTrue(ok, f"{good}: {r}")

    def test_f4_malformed_schema_types_fail_closed(self):
        for st in ([], "", 123, None, ["object", ""], "not_a_type", {}):
            spec = {"type": "json_schema", "schema": {"type": st}}
            ok, reason = verifiers.run_verifier(spec, '"anything"', self.cfg)
            self.assertFalse(ok, f"schema type {st!r} passed: {reason}")
            ok2, _ = verifiers.run_verifier(spec, '{"a":1}', self.cfg)
            self.assertFalse(ok2)
        ok_g, rg = verifiers.run_verifier({"type": "json_schema", "schema": {"type": ["integer", "null"]}}, "7", self.cfg)
        self.assertTrue(ok_g, rg)
        self.assertFalse(verifiers.run_verifier({"type": "json_schema", "schema": {"type": ["integer", "null"]}}, '"s"', self.cfg)[0])

    def test_f5_malformed_explicit_replay_ids_never_replaced_even_with_matching_roles(self):
        bad = {"response": "hello world", "input_ids": "bad", "roles": ["assistant", "assistant"]}
        self.assertIsNone(brd._normalize_replay_row(bad))
        bad2 = {"response": "a b c", "input_ids": [1, "x"], "roles": ["assistant"] * 2}
        self.assertIsNone(brd._normalize_replay_row(bad2))
        ok_row = brd._normalize_replay_row({"prompt": "p", "response": "hello world"})
        self.assertIsNotNone(ok_row)

    def test_f6_zero_supervision_rft_and_sft_rows_dropped(self):
        cfg = make_cfg()
        spec = {"type": "cwe", "label": "CWE-79"}
        r_all_user = {"text": "<think>t</think>\nCWE-79", "input_ids": [1, 2, 3], "roles": ["user", "user", "user"]}
        rows, _ = brd.select_rft_for_prompt("p", [r_all_user], spec, cfg)
        self.assertEqual(rows, [])
        sft_bad = brd.build_masked_sft_row([1, 2, 3], ["user", "user", "user"], 10)
        self.assertTrue(sft_bad["dropped"])
        kept, stats = brd.filter_sft_rows([{"input_ids": [1, 2, 3], "roles": ["user"] * 3}], 10)
        self.assertEqual(kept, [])
        self.assertEqual(stats["dropped_overlong"], 0)
        self.assertEqual(stats["dropped_role_mismatch"], 0)
        # Positive controls: mixed roles supervise assistant tokens and are kept
        good_r = {"text": "<think>t</think>\nCWE-79", "input_ids": [1, 2, 3], "roles": ["user", "assistant", "assistant"]}
        self.assertTrue(brd.select_rft_for_prompt("p", [good_r], spec, cfg)[0])
        self.assertFalse(brd.build_masked_sft_row([1, 2], ["user", "assistant"], 10)["dropped"])

    def test_f7_bucket_b_zero_rpo_anchor_refused_and_skipped(self):
        cfg0 = dict(self.cfg, dpo=dict(self.cfg["dpo"], bucket_a_min_fraction=0.0))
        spec = {"type": "cwe", "label": "CWE-79"}
        with self.assertRaises(ValueError):
            brd.build_bucket_b_masks([1, 2, 3, 4], [9, 8, 7, 6], 1, config=self.cfg,
                                     rejected_truncated=False, chosen_labels=[-100, -100, -100, -100])
        chosen_all_user = {"text": "<think>t</think>\nCWE-79", "input_ids": [10, 11, 12, 13], "roles": ["user"] * 4}
        runaway = {"text": f"<think>{make_repeated_8gram(6)}</think>\n"}
        pairs, _ = brd.build_dpo_for_prompt("p7", [chosen_all_user, runaway], spec, cfg0)
        self.assertEqual(pairs, [])
        # Positive control: chosen with assistant tokens yields non-empty RPO anchor
        chosen_mix = dict(chosen_all_user, roles=["user", "assistant", "assistant", "assistant"])
        pairs_ok, _ = brd.build_dpo_for_prompt("p7ok", [chosen_mix, runaway], spec, cfg0)
        self.assertTrue(pairs_ok)
        self.assertTrue(any(p["chosen_rpo_mask"] for p in pairs_ok))




class TestRound6Regressions(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()

    def test_no_callee_artifacts_and_stateful_candidate_semantics(self):
        src = Path(verifiers.__file__).read_text(encoding="utf-8")
        self.assertNotIn("_callee.py", src)
        self.assertNotIn("_CALLEE_LINES", src)
        code = "STATE = []\ndef push(x):\n    STATE.append(x)\n    return list(STATE)"
        tests = "assert push(1) == [1]\nassert push(2) == [1, 2]\nassert STATE == [1, 2]"

    @_requires_os_sandbox
    def test_no_callee_artifacts_and_stateful_candidate_semantics_live(self):
        src = Path(verifiers.__file__).read_text(encoding="utf-8")
        code = "STATE = []\ndef push(x):\n    STATE.append(x)\n    return list(STATE)"
        tests = "assert push(1) == [1]\nassert push(2) == [1, 2]\nassert STATE == [1, 2]"
        self.assertTrue(verifiers.verify_python(code, {"type": "python", "tests": tests}, self.cfg)[0])
        self.assertFalse(verifiers.verify_python(code, {"type": "python", "tests": "assert push(1) == [9]"}, self.cfg)[0])



    def test_f2_cwe_is_not_correct_and_right_answer_negated(self):
        spec = {"type": "cwe", "label": "CWE-79"}
        for bad in ("CWE-79 is not correct", "CWE-79 is not the right answer",
                    "I reject CWE-79", "I rejected CWE-79", "I am rejecting CWE-79",
                    "We rejects CWE-79", "CWE-79 is rejected", "CWE-79 rejected"):
            self.assertFalse(verifiers.verify_label(bad, spec, self.cfg)[0], bad)
        self.assertTrue(verifiers.verify_label("Not only is the vulnerability CWE-79", spec, self.cfg)[0])



    def test_f3_pretokenized_ids_never_coerced_or_truncated(self):
        r1 = brd.build_masked_sft_row([1.9], ["assistant"], 10)
        self.assertTrue(r1["dropped"])
        self.assertIsNone(brd.assistant_label_mask(["7"], roles=["assistant"]))
        self.assertIsNone(brd.assistant_label_mask([True], roles=["assistant"]))
        r_bool = brd.build_masked_sft_row([1.0, True], ["assistant", "assistant"], 10)
        self.assertTrue(r_bool["dropped"])
        kept, stats = brd.filter_sft_rows([{"input_ids": [1.9], "roles": ["assistant"]}], 10)
        self.assertEqual(kept, [])
        self.assertEqual(stats["dropped_overlong"], 0)
        ok_row = brd.build_masked_sft_row([7], ["assistant"], 10)
        self.assertFalse(ok_row["dropped"])
        self.assertEqual(ok_row["labels"], [7])
        self.assertEqual(brd.assistant_label_mask([5], roles=["assistant"]), [5])

    def test_f4_run_verifier_catches_baseexceptions_and_never_raises(self):
        for exc_cls in (SystemExit, KeyboardInterrupt):
            def boom(_out, _c=exc_cls):
                raise _c(0 if _c is SystemExit else "")
            res = verifiers.run_verifier(boom, "model output", self.cfg)
            self.assertIsInstance(res, tuple)
            self.assertIs(res[0], False)
            self.assertIsInstance(res[1], str)
        gen_boom = lambda _out: (_ for _ in ()).throw(SystemExit(0))
        self.assertEqual(verifiers.run_verifier(gen_boom, "x", self.cfg)[0], False)


class TestNativeR2ReviewRegressions(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()

    @_requires_os_sandbox
    def test_r2_1_rlimit_nproc_and_other_limits_applied_fail_closed_live(self):
        np_cfg = int(self.cfg["sandbox"]["rlimit_nproc"])
        code = (
            "import resource\n"
            "s_n, h_n = resource.getrlimit(resource.RLIMIT_NPROC)\n"
            f"assert s_n == {np_cfg} and h_n == {np_cfg}\n"
            "assert resource.getrlimit(resource.RLIMIT_AS)[0] > 0\n"
            "assert resource.getrlimit(resource.RLIMIT_FSIZE)[0] == 4194304\n"
            "assert resource.getrlimit(resource.RLIMIT_CPU)[0] > 0\n"
        )
        bad_cfg = json.loads(json.dumps(self.cfg))
        bad_cfg["sandbox"]["rlimit_nproc"] = -5
        ok, r = verifiers.verify_python(code, {"type": "python", "tests": "assert True"}, self.cfg)
        self.assertTrue(ok, r)
        ok_bad, r_bad = verifiers.verify_python("x = 1", {"type": "python", "tests": "assert True"}, bad_cfg)
        self.assertFalse(ok_bad, r_bad)
        self.assertIn("resource limit", r_bad)

    def test_r2_2_inner_timeout_exact_fractional_and_outer_margin(self):
        src = Path(verifiers.__file__).read_text(encoding="utf-8")
        self.assertIn('f"{t_req:.3f}"', src)
        self.assertIn('t_req + float((cfg.get("timeouts") or {}).get("margin_sec", 5))', src)

    @_requires_os_sandbox
    def test_r2_2_inner_timeout_exact_fractional_and_outer_margin_live(self):
        src = Path(verifiers.__file__).read_text(encoding="utf-8")
        t0 = time.monotonic()
        ok, reason = verifiers.verify_python("while True:\n    pass\n",
                                             {"tests": "assert True", "timeout_sec": 1}, self.cfg)
        elapsed = time.monotonic() - t0
        self.assertFalse(ok)
        self.assertIn("timeout", reason.lower())
        self.assertLess(elapsed, 3.8, f"1s inner timeout must not be 4x-multiplied, took {elapsed:.2f}s")
        ok_f, rf = verifiers.verify_python("import time\ntime.sleep(1.2)\ndef f(): return 1",
                                           {"tests": "assert f() == 1", "timeout_sec": 1.5}, self.cfg)
        self.assertTrue(ok_f, rf)
        # Template/config assertions for exact inner and margin-based outer formulas

    @_requires_os_sandbox
    def test_r2_3_dead_asserts_refused_and_reached_asserts_pass_live(self):
        tc = "import unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.assertEqual(2+2, 4)\n"
        for dead in ("if False:\n    assert False\n",
                     "def helper():\n    assert False\n"):
            ok, reason = verifiers.verify_python("x = 1", {"type": "python", "tests": dead}, self.cfg)
            self.assertFalse(ok)
            self.assertIn("vacuous pass", reason)
        self.assertTrue(verifiers.verify_python("def add(a,b): return a+b",
                                                {"type": "python", "tests": "if True:\n    assert add(2,3) == 5"}, self.cfg)[0])
        self.assertTrue(verifiers.verify_python("x = 1", {"type": "python", "tests": tc}, self.cfg)[0])

    def test_r2_4_no_cwe_and_not_applicable_negated(self):
        spec = {"type": "cwe", "label": "CWE-79"}
        for bad in ("No CWE-79", "no cwe-79", "CWE-79 is not applicable"):
            self.assertFalse(verifiers.verify_label(bad, spec, self.cfg)[0], bad)
        for good in ("CWE-79", "The vulnerability class is CWE-79 here", "Not only is the vulnerability CWE-79"):
            self.assertTrue(verifiers.verify_label(good, spec, self.cfg)[0], good)

    def test_r2_5_boolean_and_malformed_json_schemas_fail_closed(self):
        self.assertFalse(verifiers.verify_json_schema("null", {"type": "json_schema", "schema": False}, self.cfg)[0])
        self.assertTrue(verifiers.verify_json_schema("null", {"type": "json_schema", "schema": True}, self.cfg)[0])
        for bad_schema in ([], "", "type", 123):
            self.assertFalse(verifiers.verify_json_schema("{}", {"type": "json_schema", "schema": bad_schema}, self.cfg)[0],
                             repr(bad_schema))
        prop_false = {"type": "json_schema", "schema": {"type": "object", "properties": {"x": False}}}
        self.assertFalse(verifiers.verify_json_schema('{"x": 1}', prop_false, self.cfg)[0])
        self.assertTrue(verifiers.verify_json_schema('{"y": 1}', prop_false, self.cfg)[0])
        items_false = {"type": "json_schema", "schema": {"type": "array", "items": False}}
        self.assertFalse(verifiers.verify_json_schema("[1]", items_false, self.cfg)[0])
        self.assertTrue(verifiers.verify_json_schema("[]", items_false, self.cfg)[0])
        self.assertFalse(verifiers.verify_json_schema('{"x": 1}', {"type": "json_schema", "schema": {"properties": []}}, self.cfg)[0])
        self.assertFalse(verifiers.verify_json_schema("[1]", {"type": "json_schema", "schema": {"items": 7}}, self.cfg)[0])

    def test_r2_6_rft_zero_supervision_shortest_does_not_crowd_out_fallback(self):
        spec = {"type": "cwe", "label": "CWE-79"}
        short_bad = {"text": "<think>t</think>\nCWE-79", "input_ids": [1], "roles": ["user"]}
        valid_long = {"text": "<think>t valid</think>\nCWE-79", "input_ids": [2, 3], "roles": ["assistant", "assistant"]}
        rows, info = brd.select_rft_for_prompt("p", [short_bad, valid_long], spec, self.cfg)
        self.assertEqual(len(rows), 1, info)
        self.assertEqual(rows[0]["input_ids"], [2, 3])
        self.assertEqual(rows[0]["labels"], [2, 3])
        # Both unsupervised -> empty result cleanly
        rows_none, _ = brd.select_rft_for_prompt("p", [short_bad], spec, self.cfg)
        self.assertEqual(rows_none, [])

    def test_r2_7_tmpfs_size_quota_mount_and_writable_tmp(self):
        self.assertIn("mount -t tmpfs -o size=__TMPFS_MB__M tmpfs", verifiers._RUNNER_SH_TEMPLATE)
        self.assertEqual(self.cfg["sandbox"]["tmpfs_size_mb"], 64)
        code = "open('/tmp/probe.txt', 'w').write('ok')\nassert open('/tmp/probe.txt').read() == 'ok'\n"

    @_requires_os_sandbox
    def test_r2_7_tmpfs_size_quota_mount_and_writable_tmp_live(self):
        code = "open('/tmp/probe.txt', 'w').write('ok')\nassert open('/tmp/probe.txt').read() == 'ok'\n"
        ok, r = verifiers.verify_python(code, {"type": "python", "tests": "assert True"}, self.cfg)
        self.assertTrue(ok, r)


class TestNativeR3ReviewRegressions(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()

    @_requires_os_sandbox
    def test_r3_1_async_generator_test_methods_and_fixtures_execute_and_fail_live(self):
        bad_tc_gen = ("import unittest\nclass T(unittest.TestCase):\n"
                      "    async def test_bad(self):\n        yield 1\n        assert False\n")
        bad_iso_gen = ("import unittest\nclass T(unittest.IsolatedAsyncioTestCase):\n"
                       "    async def test_bad(self):\n        yield 1\n        assert False\n")
        bad_fx = ("import unittest\nclass T(unittest.TestCase):\n"
                  "    async def setUp(self):\n        yield 1\n        raise AssertionError('setup after yield')\n"
                  "    def test_ok(self):\n        pass\n")
        bad_async_fx = ("import unittest\nclass T(unittest.IsolatedAsyncioTestCase):\n"
                        "    async def asyncSetUp(self):\n        yield 1\n        raise AssertionError('asyncSetUp boom')\n"
                        "    async def test_ok(self):\n        pass\n")
        good = ("import unittest\nclass T(unittest.IsolatedAsyncioTestCase):\n"
                "    async def test_ok(self):\n        await __import__('asyncio').sleep(0)\n        self.assertEqual(2+2, 4)\n")
        good_gen_tc = ("import unittest\nclass T(unittest.TestCase):\n"
                       "    async def test_ok(self):\n        yield 1\n        assert 2 + 3 == 5\n")
        ok, r = verifiers.verify_python("x = 1", {"type": "python", "tests": bad_tc_gen}, self.cfg)
        self.assertFalse(ok, r)
        self.assertFalse(verifiers.verify_python("x = 1", {"type": "python", "tests": bad_iso_gen}, self.cfg)[0])
        ok_fx, r_fx = verifiers.verify_python("x = 1", {"type": "python", "tests": bad_fx}, self.cfg)
        self.assertFalse(ok_fx, r_fx)
        self.assertFalse(verifiers.verify_python("x = 1", {"type": "python", "tests": bad_async_fx}, self.cfg)[0])
        self.assertTrue(verifiers.verify_python("x = 1", {"type": "python", "tests": good}, self.cfg)[0])
        self.assertTrue(verifiers.verify_python("x = 1", {"type": "python", "tests": good_gen_tc}, self.cfg)[0])

    @_requires_os_sandbox
    def test_r3_2_all_skipped_class_vacuous_and_mixed_skip_with_real_test_passes_live(self):
        skipped_only = ("import unittest\nclass T(unittest.TestCase):\n"
                        "    @unittest.skip('not run')\n"
                        "    def test_bad(self):\n        assert False\n")
        mixed = ("import unittest\nclass T(unittest.TestCase):\n"
                 "    @unittest.skip('not run')\n"
                 "    def test_skipped(self):\n        assert False\n"
                 "    def test_real(self):\n        self.assertEqual(1 + 1, 2)\n")
        ok, reason = verifiers.verify_python("x = 1", {"type": "python", "tests": skipped_only}, self.cfg)
        self.assertFalse(ok, reason)
        self.assertIn("vacuous pass", reason)
        self.assertTrue(verifiers.verify_python("x = 1", {"type": "python", "tests": mixed}, self.cfg)[0])

    def test_r3_3_intervening_adverb_cwe_negation(self):
        spec = {"type": "cwe", "label": "CWE-79"}
        for bad in ("CWE-79 is not really correct", "CWE-79 is not actually the correct answer",
                    "CWE-79 is not really the answer"):
            self.assertFalse(verifiers.verify_label(bad, spec, self.cfg)[0], bad)
        for good in ("CWE-79 is correct", "Not only is the vulnerability CWE-79",
                     "The vulnerability class is CWE-79 here"):
            self.assertTrue(verifiers.verify_label(good, spec, self.cfg)[0], good)

    def test_r3_4_arbitrary_precision_json_ints_validate_natively(self):
        big = str(10 ** 400)
        self.assertTrue(verifiers.verify_json_schema(big, {"type": "json_schema", "schema": {"type": "number"}}, self.cfg)[0])
        self.assertTrue(verifiers.verify_json_schema(big, {"type": "json_schema", "schema": {"type": "integer"}}, self.cfg)[0])
        s_enum = {"type": "json_schema", "schema": {"enum": [10 ** 400]}}
        self.assertTrue(verifiers.verify_json_schema(big, s_enum, self.cfg)[0])
        self.assertFalse(verifiers.verify_json_schema(str(10 ** 400 + 1), s_enum, self.cfg)[0])
        s_bound = {"type": "json_schema", "schema": {"type": "integer", "minimum": 10 ** 399, "maximum": 10 ** 401}}
        self.assertTrue(verifiers.verify_json_schema(big, s_bound, self.cfg)[0])
        self.assertFalse(verifiers.verify_json_schema(str(10 ** 402), s_bound, self.cfg)[0])
        # Booleans remain distinct from huge numbers and non-finite floats still rejected
        self.assertFalse(verifiers.verify_json_schema("true", {"type": "json_schema", "schema": {"type": "integer"}}, self.cfg)[0])


class TestGateReviewClassFixes(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()

    @_requires_os_sandbox
    def test_async_isolated_class_fixtures_awaited_and_fail_closed_live(self):
        bad_setup = ("import unittest\nclass T(unittest.IsolatedAsyncioTestCase):\n"
                     "    @classmethod\n    async def setUpClass(cls):\n"
                     "        raise AssertionError('boom')\n"
                     "    def test_ok(self):\n        pass\n")
        bad_teardown = ("import unittest\nclass T(unittest.IsolatedAsyncioTestCase):\n"
                        "    @classmethod\n    async def tearDownClass(cls):\n"
                        "        raise AssertionError('teardown boom')\n"
                        "    def test_ok(self):\n        pass\n")
        good = ("import unittest\nclass T(unittest.IsolatedAsyncioTestCase):\n"
                "    @classmethod\n    async def setUpClass(cls):\n        cls.base = 40\n"
                "    @classmethod\n    async def tearDownClass(cls):\n        cls.base = 0\n"
                "    async def test_native(self):\n        await __import__('asyncio').sleep(0)\n"
                "        self.assertEqual(self.base + 2, 42)\n"
                "    def test_ok(self):\n        self.assertEqual(self.base, 40)\n")
        self.assertFalse(verifiers.verify_python("x = 1", {"type": "python", "tests": bad_setup}, self.cfg)[0])
        self.assertFalse(verifiers.verify_python("x = 1", {"type": "python", "tests": bad_teardown}, self.cfg)[0])
        ok, why = verifiers.verify_python("x = 1", {"type": "python", "tests": good}, self.cfg)
        self.assertTrue(ok, why)

    def test_cwe_closed_prefix_and_affirmative_suffix_class(self):
        spec = {"type": "cwe", "label": "CWE-79"}
        bads = (
            "I don't think the answer is CWE-79", "Answer: CWE-79 but I disagree",
            "CWE-79. This answer is incorrect", "CWE-79, which is incorrect", "CWE-79 is false",
            "It is not CWE-79", "CWE-79 is not valid", "I dismiss CWE-79", "Never CWE-79",
            "No CWE-79", "The correct answer is not CWE-79", "CWE-79 rejected",
        )
        for out in bads:
            self.assertFalse(verifiers.verify_label(out, spec, self.cfg)[0], out)
        goods = (
            "CWE-79", "<think>x</think>\nCWE-79", "<answer>cwe-79.</answer>", "Answer: CWE-79",
            "Answer: CWE-79 confirmed", "The vulnerability class is CWE-79 here", "CWE-79, confirmed",
            "CWE-79 is correct", "Not only is the vulnerability CWE-79",
        )
        for out in goods:
            ok, why = verifiers.verify_label(out, spec, self.cfg)
            self.assertTrue(ok, (out, why))

    def test_nested_schema_wellformed_independent_of_instance(self):
        bads = (
            ({"type": "object", "properties": {"x": {"type": "bogus"}}}, "{}"),
            ({"type": "array", "items": {"type": "bogus"}}, "[]"),
            ({"type": "object", "additionalProperties": {"type": "bogus"}}, "{}"),
            ({"properties": []}, "null"),
            ({"type": "object", "properties": {"x": {"type": "array", "items": {"minimum": "low"}}}}, "{}"),
            ({"type": "object", "additionalProperties": {"properties": {"y": {"maxItems": -1}}}}, "{}"),
            ({"type": "array", "items": {"required": [3]}}, "[]"),
        )
        for schema, inst in bads:
            ok, why = verifiers.run_verifier({"type": "json_schema", "schema": schema}, inst, self.cfg)
            self.assertFalse(ok, (schema, why))
        good_schema = {"type": "object", "properties": {"x": {"type": "integer", "minimum": 0},
                                                        "opt": False},
                       "additionalProperties": {"type": "string"}}
        self.assertTrue(verifiers.run_verifier({"type": "json_schema", "schema": good_schema}, '{"z":"a"}', self.cfg)[0])


class TestGateReviewRound2Fixes(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()

    def test_replay_explicit_tokens_preserved_and_roleless_refused(self):
        row = {"prompt": "p", "response": "hello world", "tokens": [10, 11], "roles": ["user", "assistant"]}
        nr = brd._normalize_replay_row(row)
        self.assertIsNotNone(nr)
        self.assertEqual(nr["input_ids"], [10, 11])
        self.assertEqual(nr["labels"], [-100, 11])
        self.assertEqual(nr["completion_tokens"], 2)
        self.assertNotIn("tokens", nr)
        self.assertIsNone(brd._normalize_replay_row({"prompt": "p", "response": "hello world", "tokens": [10, 11]}))
        for bad_toks in ([10, True], [10, 1.5], "10,11"):
            self.assertIsNone(brd._normalize_replay_row({"prompt": "p", "response": "hello world", "tokens": bad_toks, "roles": ["user", "assistant"]}))
        # Explicit input_ids still win identically and keep existing shape
        nr_ids = brd._normalize_replay_row({"prompt": "p", "response": "x y", "input_ids": [12, 13], "tokens": [99], "roles": ["user", "assistant"]})
        self.assertEqual((nr_ids["input_ids"], nr_ids["labels"]), ([12, 13], [-100, 13]))

    def test_sandbox_uid_lock_acquire_release_exception_and_timeout(self):
        import contextlib
        class FakeFcntl:
            LOCK_EX = 1
            LOCK_NB = 2
            LOCK_UN = 4
            def __init__(self, block=False):
                self.ops = []
                self.block = block
            def flock(self, fd, op):
                self.ops.append(op)
                if self.block and op != self.LOCK_UN:
                    raise BlockingIOError()

        with tempfile.TemporaryDirectory() as td:
            f_ok = FakeFcntl()
            with verifiers._sandbox_uid_lock("65534:65534", 1.0, _fcntl_mod=f_ok, _lock_dir=td) as got:
                self.assertTrue(got)
                self.assertTrue(any(op & FakeFcntl.LOCK_EX for op in f_ok.ops))
            self.assertIn(FakeFcntl.LOCK_UN, f_ok.ops)
            f_ok.ops.clear()
            with self.assertRaises(RuntimeError):
                with verifiers._sandbox_uid_lock("65534:65534", 1.0, _fcntl_mod=f_ok, _lock_dir=td) as got:
                    self.assertTrue(got)
                    raise RuntimeError("body boom")
            self.assertIn(FakeFcntl.LOCK_UN, f_ok.ops)
            f_block = FakeFcntl(block=True)
            with verifiers._sandbox_uid_lock("65534:65534", 0.0, _fcntl_mod=f_block, _lock_dir=td) as got:
                self.assertFalse(got)
            self.assertNotIn(FakeFcntl.LOCK_UN, f_block.ops)
        # On Windows production call acquires an uncontended named kernel mutex
        if __import__("os").name == "nt":
            with verifiers._sandbox_uid_lock("65534:65534", 0.1) as got:
                self.assertTrue(got)

    def test_run_in_temp_cwd_wraps_subprocess_run_in_uid_lock(self):
        import contextlib
        from unittest import mock
        events = []
        @contextlib.contextmanager
        def fake_lock(userspec, timeout):
            events.append(("enter", userspec))
            try:
                yield True
            finally:
                events.append(("exit", userspec))
        import os
        # Hermetic on Linux non-root hosts: mock unshare presence and root uid so test reaches mocked subprocess.run
        with mock.patch.object(verifiers.shutil, "which", return_value="/usr/bin/unshare"), \
             mock.patch.object(os, "geteuid", return_value=0, create=True):
            fake_proc = type("P", (), {"returncode": 0, "stdout": "", "stderr": ""})()
            with mock.patch.object(verifiers, "_sandbox_uid_lock", side_effect=fake_lock), \
                 mock.patch.object(verifiers.subprocess, "run", side_effect=lambda *a, **k: events.append("run") or fake_proc), \
                 mock.patch.object(verifiers, "_parse_worker", return_value=(True, "ok")):
                ok, _ = verifiers._run_in_temp_cwd({"mode": "python"}, 1.0, self.cfg)
                self.assertTrue(ok)
            self.assertEqual([e[0] if isinstance(e, tuple) else e for e in events], ["enter", "run", "exit"])
            self.assertEqual(events[0][1], self.cfg["sandbox"]["chroot_userspec"])

            @contextlib.contextmanager
            def timeout_lock(userspec, timeout):
                yield False
            with mock.patch.object(verifiers, "_sandbox_uid_lock", side_effect=timeout_lock), \
                 mock.patch.object(verifiers.subprocess, "run") as m_run:
                ok_t, why_t = verifiers._run_in_temp_cwd({"mode": "python"}, 1.0, self.cfg)
                self.assertFalse(ok_t)
                self.assertEqual(why_t, "sandbox concurrency lock timeout")
                m_run.assert_not_called()

    def test_sandbox_uid_lock_open_oserror_yields_false_fail_closed(self):
        import os, tempfile, unittest.mock as _m
        fake_fcntl = type("_FF", (), {"LOCK_EX": 1, "LOCK_NB": 2})()
        with tempfile.TemporaryDirectory() as td:
            with _m.patch.object(os, "open", side_effect=PermissionError(13, "denied")):
                with verifiers._sandbox_uid_lock("65534:65534", 1.0, _fcntl_mod=fake_fcntl, _lock_dir=td) as ok:
                    self.assertFalse(ok)



class TestGateReviewRound3Fixes(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()

    @_requires_os_sandbox
    def test_testcase_native_identity_and_class_attrs_preserved_without_wrap_live(self):
        tests = ("import unittest\nclass T(unittest.TestCase):\n"
                 "    @classmethod\n    def setUpClass(cls):\n"
                 "        super().setUpClass()\n        cls.value = 42\n"
                 "    def test_identity(self):\n"
                 "        self.assertIs(type(self), T)\n"
                 "        self.assertEqual(T.value, 42)\n")
        ok, why = verifiers.verify_python("x = 1", {"type": "python", "tests": tests}, self.cfg)
        self.assertTrue(ok, why)

    def test_replay_prompt_and_system_must_be_finite_typed_strings(self):
        import json
        bad_rows = [
            {"prompt": float("nan"), "response": "ok"},
            {"prompt": float("inf"), "response": "ok"},
            {"prompt": 123, "response": "ok"},
            {"prompt": "p", "response": "ok", "system": float("nan")},
            {"prompt": "p", "response": "ok", "system": float("inf")},
            {"prompt": "p", "response": "ok", "system": None},
        ]
        for r in bad_rows:
            self.assertIsNone(brd._normalize_replay_row(r), r)
        good = brd._normalize_replay_row({"prompt": "p", "response": "ok", "system": "sys"})
        self.assertIsNotNone(good)
        json.dumps([good], allow_nan=False)
        groups = [{"prompt": f"g{i}", "verifier": {"type": "cwe", "label": "CWE-79"},
                   "rollouts": [{"text": "<think>t</think>\nCWE-79"}]} for i in range(7)]
        replay_pool = [{"prompt": f"rp{i}", "response": "clean replay answer"} for i in range(3)] + bad_rows
        rows, stats = brd.build_rft_dataset(groups, self.cfg, replay_rows=replay_pool)
        self.assertTrue(rows)
        self.assertGreater(stats["replay_count"], 0)
        json.dumps(rows, allow_nan=False)
        for r in rows:
            self.assertIsInstance(r["prompt"], str)
            self.assertTrue(r["prompt"].strip())
            self.assertIsInstance(r.get("system", ""), str)

    def test_nonpositive_rlimit_as_fails_closed_host_and_worker(self):
        from unittest import mock
        import json as _json
        for mb in (-1, 0):
            cfg_bad = _json.loads(_json.dumps(self.cfg))
            cfg_bad["sandbox"]["rlimit_as_mb"] = mb
            with mock.patch.object(verifiers.subprocess, "run") as m_run:
                ok, why = verifiers.verify_python("x = 1", {"type": "python", "tests": "assert True"}, cfg_bad)
                self.assertFalse(ok, why)
                self.assertIn("rlimit_as_mb must be positive", why)
                m_run.assert_not_called()

    @unittest.skipIf(os.name != "nt", "Windows-only named mutex test")
    def test_windows_named_mutex_real_cross_handle_exclusion(self):
        import hashlib
        import os
        import uuid
        import ctypes
        self.assertEqual(os.name, "nt")
        userspec = "unit-mutex-" + uuid.uuid4().hex
        digest = hashlib.sha256(userspec.encode("utf-8")).hexdigest()[:24]
        name = "Local\\nexusmill_sandbox_uid_" + digest
        k32 = ctypes.windll.kernel32
        k32.CreateMutexW.restype = ctypes.c_void_p
        k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        k32.WaitForSingleObject.restype = ctypes.c_ulong
        k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        k32.ReleaseMutex.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        # Mutexes are recursive for their owning thread: acquire on a separate thread so
        # cross-thread exclusion (matching separate sandbox processes) is genuinely tested.
        import threading
        ready = threading.Event()
        release = threading.Event()
        errs = []
        def _holder():
            h = k32.CreateMutexW(None, False, name)
            try:
                if k32.WaitForSingleObject(h, 5000) not in (0, 0x80):
                    errs.append("holder failed to acquire")
                ready.set()
                release.wait(5.0)
                k32.ReleaseMutex(h)
            finally:
                k32.CloseHandle(h)
        th = threading.Thread(target=_holder)
        th.start()
        try:
            self.assertTrue(ready.wait(5.0))
            self.assertEqual(errs, [])
            with verifiers._sandbox_uid_lock(userspec, timeout_sec=0.15) as got:
                self.assertFalse(got)
        finally:
            release.set()
            th.join(5.0)
        self.assertFalse(th.is_alive())
        with verifiers._sandbox_uid_lock(userspec, timeout_sec=1.0) as got2:
            self.assertTrue(got2)


class TestGateReviewRound4Fixes(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()

    @_requires_os_sandbox
    def test_sql_type_distinct_comparison_both_modes_live(self):
        spec_t = {"type": "sql", "reference_query": "SELECT 1 AS x", "order_insensitive": True}
        for flag in (False, True):
            spec = {"type": "sql", "reference_query": "SELECT 1.0 AS x", "order_insensitive": flag}
            ok, why = verifiers.verify_sql("SELECT 1 AS x", spec, self.cfg)
            self.assertFalse(ok, (flag, why))
            ok_same, why_same = verifiers.verify_sql("SELECT 1.0 AS x", spec, self.cfg)
            self.assertTrue(ok_same, (flag, why_same))
        self.assertTrue(verifiers.verify_sql("SELECT 1 AS x", spec_t, self.cfg)[0])

    def test_items_none_rejected_and_other_keywords_reject_none(self):
        for out in ("[1]", "null"):
            ok, why = verifiers.run_verifier({"type": "json_schema", "schema": {"type": "array", "items": None}}, out, self.cfg)
            self.assertFalse(ok, (out, why))
        self.assertTrue(verifiers.run_verifier({"type": "json_schema", "schema": {"type": "array", "items": {"type": "integer"}}}, "[1,2]", self.cfg)[0])
        self.assertTrue(verifiers.run_verifier({"type": "json_schema", "schema": {"type": "array", "items": True}}, "[1]", self.cfg)[0])
        for key in ("properties", "required", "type", "additionalProperties", "enum", "minimum", "minItems"):
            self.assertFalse(verifiers.run_verifier({"type": "json_schema", "schema": {key: None}}, "null", self.cfg)[0], key)

    @_requires_os_sandbox
    def test_plain_skip_test_continues_and_all_skipped_still_vacuous_live(self):
        t_skip_then_pass = ("import unittest\n"
                            "def test_a():\n    raise unittest.SkipTest('s')\n"
                            "def test_b():\n    assert f() == 1\n")
        t_only_skip = "import unittest\ndef test_a():\n    raise unittest.SkipTest('s')\n"
        ok, why = verifiers.verify_python("def f():\n    return 1\n", {"type": "python", "tests": t_skip_then_pass}, self.cfg)
        self.assertTrue(ok, why)
        ok_s, why_s = verifiers.verify_python("x = 1", {"type": "python", "tests": t_only_skip}, self.cfg)
        self.assertFalse(ok_s, why_s)

    def test_all_windll_and_nt_identity_tests_have_platform_skip(self):
        import ast
        tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
        unguarded = []
        for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
            uses_windll = any(isinstance(n, ast.Attribute) and n.attr == "windll" for n in ast.walk(fn))
            uses_nt_eq = any(
                isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "assertEqual"
                and any(isinstance(a, ast.Attribute) and a.attr == "name" and isinstance(a.value, ast.Name) and a.value.id == "os" for a in n.args)
                for n in ast.walk(fn)
            )
            has_plat_dec = any(
                (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr in ("skipIf", "skipUnless"))
                or (isinstance(d, ast.Attribute) and d.attr in ("skipIf", "skipUnless"))
                for d in fn.decorator_list
            )
            if (uses_windll or uses_nt_eq) and not has_plat_dec:
                unguarded.append(fn.name)
        self.assertEqual(unguarded, [])


class TestGateReviewRound5Fixes(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()

    @_requires_os_sandbox
    def test_wrapped_testcase_and_isolated_identity_and_class_attrs_live(self):
        t_tc = ("import unittest\n"
                "class T(unittest.TestCase):\n"
                "    @classmethod\n"
                "    def setUpClass(cls):\n"
                "        super().setUpClass()\n"
                "        cls.value = 42\n"
                "    async def test_coro_identity(self):\n"
                "        self.assertIs(type(self), T)\n"
                "        self.assertEqual(T.value, 42)\n"
                "    async def test_gen_identity(self):\n"
                "        yield 1\n"
                "        self.assertIs(self.__class__, T)\n"
                "        self.assertEqual(T.value, 42)\n")
        t_iso = ("import unittest\n"
                 "class T(unittest.IsolatedAsyncioTestCase):\n"
                 "    @classmethod\n"
                 "    async def setUpClass(cls):\n"
                 "        cls.value = 42\n"
                 "    async def test_ok(self):\n"
                 "        self.assertIs(type(self), T)\n"
                 "        self.assertIs(self.__class__, T)\n"
                 "        self.assertEqual(T.value, 42)\n")
        ok1, w1 = verifiers.verify_python("x = 1", {"type": "python", "tests": t_tc}, self.cfg)
        self.assertTrue(ok1, w1)
        ok2, w2 = verifiers.verify_python("x = 1", {"type": "python", "tests": t_iso}, self.cfg)
        self.assertTrue(ok2, w2)

    def test_lone_surrogate_replay_dropped_and_valid_unicode_kept(self):
        import json
        bad = [
            {"prompt": "rp", "response": "\ud800"},
            {"prompt": "p\udfff", "response": "ok"},
            {"prompt": "rp", "response": "ok", "system": "\udc00"},
            {"prompt": "rp", "response": "\ud800", "input_ids": [10, 11], "roles": ["user", "assistant"]},
        ]
        for r in bad:
            self.assertIsNone(brd._normalize_replay_row(r), repr(r))
        good = brd._normalize_replay_row({"prompt": "p 🎉", "response": "café 汉字 🚀"})
        self.assertIsNotNone(good)
        self.assertEqual(good["response"], "café 汉字 🚀")
        json.dumps(good, ensure_ascii=False).encode("utf-8")
        # Bad-prompt group skipped cleanly; good-prompt rollout with surrogate text dropped
        cfg0 = dict(self.cfg, rft=dict(self.cfg["rft"], replay_fraction=0.0))
        rows_bad, _ = brd.build_rft_dataset([{"prompt": "p\ud800", "verifier": {"type": "cwe", "label": "CWE-79"}, "rollouts": [{"text": "CWE-79"}]}], cfg0)
        self.assertEqual(rows_bad, [])
        self.assertEqual(brd.build_dpo_for_prompt("p\ud800", [{"text": "CWE-79"}], {"type": "cwe", "label": "CWE-79"}, self.cfg), ([], 0.0))

    def test_cli_main_surrogate_drops_clean_rows_and_preencode_protects_sentinels(self):
        import json
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            inp = tdp / "in.jsonl"
            groups = []
            for i in range(7):
                groups.append({
                    "prompt": f"clean prompt {i}",
                    "verifier": {"type": "cwe", "label": "CWE-79"},
                    "rollouts": [{"text": "<think>t</think>\nCWE-79"}],
                    "replay": [
                        {"prompt": f"clean rp {i}", "response": "clean replay answer"},
                        {"prompt": "bad replay", "response": "\ud800"},
                        {"prompt": "bad explicit", "response": "\ud800", "input_ids": [10, 11], "roles": ["user", "assistant"]},
                    ],
                })
            groups.append({"prompt": "bad\ud800group", "verifier": {"type": "cwe", "label": "CWE-79"}, "rollouts": [{"text": "CWE-79"}]})
            inp.write_text("\n".join(json.dumps(g) for g in groups) + "\n", encoding="utf-8")
            outd = tdp / "out"
            outd.mkdir()
            for name in ("rft.jsonl", "dpo.jsonl", "manifest.json"):
                (outd / name).write_bytes(b"SENTINEL_" + name.encode("ascii"))
            rc = brd.main(["--config", str(CONFIG_PATH), "--input-jsonl", str(inp), "--out-dir", str(outd)])
            self.assertEqual(rc, 0)
            rft_txt = (outd / "rft.jsonl").read_bytes().decode("utf-8")
            self.assertTrue(rft_txt.strip())
            rows = [json.loads(l) for l in rft_txt.splitlines()]
            self.assertTrue(all("\ud800" not in json.dumps(r) for r in rows))
            json.loads((outd / "manifest.json").read_bytes().decode("utf-8"))

            for name in ("rft.jsonl", "dpo.jsonl", "manifest.json"):
                (outd / name).write_bytes(b"SENTINEL_KEEP_" + name.encode("ascii"))
            bad_out = ([{"prompt": "p", "response": "\ud800"}], [], {"dropped_overlong": 0})
            with mock.patch.object(brd, "build_all", return_value=bad_out):
                with self.assertRaises(UnicodeEncodeError):
                    brd.main(["--config", str(CONFIG_PATH), "--input-jsonl", str(inp), "--out-dir", str(outd)])
            for name in ("rft.jsonl", "dpo.jsonl", "manifest.json"):
                self.assertEqual((outd / name).read_bytes(), b"SENTINEL_KEEP_" + name.encode("ascii"))


if __name__ == "__main__":
    unittest.main()
