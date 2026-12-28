"""Minimum supported host runtime: Python 3.11+ (stdlib sqlite3 setlimit + explicit cell byte cap; TemporaryDirectory cleanup fallback for older runtimes).
Deterministic programmatic verifiers for code, regex, JSON, SQL and CWE labels.

Pure stdlib. Every verifier returns (passed: bool, reason: str) and never raises on
malformed, empty or adversarial model output. Code and regex evaluations run in an
OS-sandboxed worker inside a Linux chroot plus mount/PID/network namespaces (via WSL2 root on Windows,
root or passwordless sudo on Linux) with hard inner/outer timeouts. Fails closed if sandbox is unavailable.

Threat-model scope: the Linux chroot and mount/PID/network namespaces confine untrusted
model-generated code at the OS level, and python verification runs the candidate and the
benchmark unit tests natively together in ONE Python process with normal Python semantics.
It is NOT a cryptographic or same-process anti-tamper boundary against adversarial in-process
code (e.g. sys._getframe or raw file-descriptor manipulation); candidate and test SystemExit
is treated as failure and normal stdout/stderr noise is kept away from the result record.
"""

import contextlib
import errno
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_CONFIG_FILE = Path(__file__).resolve().parent.parent / "config" / "rft_dpo.json"
_cached_config = None

_WORKER_SRC = r"""import ast as _ast
import asyncio as _asyncio
import inspect as _inspect
import io as _io
import json as _json
import os as _os
import re as _re
import sqlite3 as _sqlite3
import sys as _sys
import types as _types
import unittest as _unittest

_DUMPS = _json.dumps
_LOADS = _json.loads
_RES_FD = _os.dup(1)
_CORO_T = _types.CoroutineType
_GEN_T = _types.GeneratorType
_AGEN_T = _types.AsyncGeneratorType
_TC_BASE = _unittest.TestCase
_ISO_ASYNC_TC = getattr(_unittest, "IsolatedAsyncioTestCase", None)
_ARUN = _asyncio.run
_EXEC = exec
_COMPILE = compile
_ISCORO = _inspect.iscoroutinefunction
_ISGENFUNC = _inspect.isgeneratorfunction
_ISASYNCGEN = _inspect.isasyncgenfunction
_UT_LOADER = _unittest.TestLoader
_UT_RUNNER = _unittest.TextTestRunner




def _emit(ok, err="", _w=_os.write, _fd=_RES_FD, _d=_DUMPS):
    # Writes the single verdict record to the pre-duped result descriptor; normal
    # candidate/test stdout and stderr are redirected away from this descriptor.
    blob = (_d({"ok": bool(ok), "error": str(err)[:400]}) + "\n").encode("utf-8")
    mv = memoryview(blob)
    while mv:
        n = _w(_fd, mv)
        if not n:
            break
        mv = mv[n:]


async def _adrain_gen(ag):
    async for _ in ag:
        pass


def _drive_sync(ret, _isinst=isinstance, _coro_t=_CORO_T, _gen_t=_GEN_T,
                _agen_t=_AGEN_T, _arun=_ARUN):
    # Drives coroutines to completion, exhausts sync generators and drains async
    # generators so code after yield runs and exceptions propagate.
    if _isinst(ret, _coro_t):
        return _arun(ret)
    if _isinst(ret, _gen_t):
        for _ in ret:
            pass
    elif _isinst(ret, _agen_t):
        _arun(_adrain_gen(ret))
    return None


def _run_test_result(ret):
    return _drive_sync(ret)


def _run_python_tests(code, tests):
    # Runs candidate code and trusted benchmark tests natively in this sandboxed process.
    # Candidate and tests share real Python module state. SystemExit from candidate or tests
    # is a failure, never a pass. Vacuity refusal uses sys.settrace line events on tests.py
    # assert statement line numbers — zero counter/hook names are injected into tns globals().
    # Scope: standard benchmark unit-test execution under host OS sandbox confinement; this
    # does NOT attempt to defend against in-process sys._getframe or raw fd tampering.
    if not str(tests or "").strip():
        return False, "empty python tests specification (refusing vacuous pass)"
    try:
        tree = _ast.parse(tests, filename="tests.py")
    except SyntaxError as exc:
        return False, "tests syntax error: %s" % exc.msg
    assert_linenos = {n.lineno for n in _ast.walk(tree) if isinstance(n, _ast.Assert)}
    _code_tests = _COMPILE(tree, "tests.py", "exec")

    dn = _os.open(_os.devnull, _os.O_WRONLY)
    _os.dup2(dn, 1)
    _os.dup2(dn, 2)
    if dn > 2:
        _os.close(dn)
    _sys.stdout = _io.StringIO()
    _sys.stderr = _io.StringIO()

    ns = {"__name__": "candidate"}
    try:
        _EXEC(_COMPILE(code, "solution.py", "exec"), ns)
    except SystemExit as exc:
        return False, "candidate raised SystemExit (refused as pass): %s" % str(exc.code)[:80]
    except BaseException as exc:
        return False, "candidate raised %s" % type(exc).__name__

    tns = ns
    prior_tns = dict(tns)
    n_exec = 0
    n_assert_hit = [0]
    _settrace = _sys.settrace
    _gettrace = _sys.gettrace

    def _trace(frame, event, arg):
        if event == "line" and frame.f_code.co_filename == "tests.py" and frame.f_lineno in assert_linenos:
            n_assert_hit[0] += 1
        return _trace

    def _run_traced(fn):
        prev = _gettrace()
        _settrace(_trace)
        try:
            return fn()
        finally:
            _settrace(prev)

    try:
        _run_traced(lambda: _EXEC(_code_tests, tns))
    except SystemExit as exc:
        return False, "tests raised SystemExit (refused as pass): %s" % str(exc.code)[:80]
    except BaseException as exc:
        return False, "tests module raised %s: %s" % (type(exc).__name__, str(exc)[:200])

    try:
        for name, val in list(tns.items()):
            if (name.startswith("test_") and callable(val) and not isinstance(val, type)
                    and (name not in prior_tns or prior_tns[name] is not val)):
                try:
                    _run_traced(lambda val=val: _run_test_result(val()))
                    n_exec += 1
                except _unittest.SkipTest:
                    continue
    except SystemExit as exc:
        return False, "test function raised SystemExit (refused as pass): %s" % str(exc.code)[:80]
    except BaseException as exc:
        return False, "test function failed: %s: %s" % (type(exc).__name__, str(exc)[:200])

    try:
        tc_classes = [val for name, val in list(tns.items())
                      if isinstance(val, type) and issubclass(val, _TC_BASE) and val is not _TC_BASE
                      and (name not in prior_tns or prior_tns[name] is not val)]
        def _needs_wrap(fn, _is_iso):
            return bool(_ISGENFUNC(fn) or _ISASYNCGEN(fn) or (not _is_iso and _ISCORO(fn)))

        def _copy_skip(wrap_fn, orig_fn):
            for sk in ("__unittest_skip__", "__unittest_skip_why__", "__unittest_expecting_failure__"):
                if hasattr(orig_fn, sk):
                    setattr(wrap_fn, sk, getattr(orig_fn, sk))
            wrap_fn.__name__ = getattr(orig_fn, "__name__", wrap_fn.__name__)
            wrap_fn.__doc__ = getattr(orig_fn, "__doc__", None)
            return wrap_fn

        for cls in tc_classes:
            is_iso = bool(_ISO_ASYNC_TC is not None and issubclass(cls, _ISO_ASYNC_TC))
            sub = cls
            _saved = []
            def _set_wrapped(attr_name, val):
                _saved.append((attr_name, attr_name in cls.__dict__, cls.__dict__.get(attr_name)))
                setattr(sub, attr_name, val)
            for mname in dir(cls):
                if not mname.startswith("test_"):
                    continue
                raw_m = getattr(cls, mname, None)
                orig_fn = getattr(raw_m, "__func__", raw_m)
                if callable(orig_fn) and _needs_wrap(orig_fn, is_iso):
                    if is_iso and _ISASYNCGEN(orig_fn):
                        async def _m_wrap_iso_agen(self, _orig=orig_fn):
                            async for _ in _orig(self):
                                pass
                        _set_wrapped(mname, _copy_skip(_m_wrap_iso_agen, orig_fn))
                    else:
                        def _m_wrap(self, _orig=orig_fn, _drive=_drive_sync):
                            return _drive(_orig(self))
                        _set_wrapped(mname, _copy_skip(_m_wrap, orig_fn))
            for fm in ("setUp", "tearDown", "asyncSetUp", "asyncTearDown"):
                raw_fm = getattr(cls, fm, None)
                orig_f = getattr(raw_fm, "__func__", raw_fm)
                if callable(orig_f) and _needs_wrap(orig_f, is_iso):
                    if is_iso and _ISASYNCGEN(orig_f):
                        async def _fx_wrap_iso_agen(self, _orig=orig_f):
                            async for _ in _orig(self):
                                pass
                        _set_wrapped(fm, _copy_skip(_fx_wrap_iso_agen, orig_f))
                    else:
                        def _fx_wrap(self, _orig=orig_f, _drive=_drive_sync):
                            return _drive(_orig(self))
                        _set_wrapped(fm, _copy_skip(_fx_wrap, orig_f))
            for cfm in ("setUpClass", "tearDownClass"):
                raw_cm = getattr(cls, cfm, None)
                orig_cf = getattr(raw_cm, "__func__", raw_cm)
                if raw_cm is not None and callable(orig_cf) and _needs_wrap(orig_cf, False):
                    def _cm_wrap(klass, _orig=orig_cf, _drive=_drive_sync):
                        return _drive(_orig(klass))
                    _set_wrapped(cfm, classmethod(_cm_wrap))
            try:
                suite = _UT_LOADER().loadTestsFromTestCase(sub)
                res = _run_traced(lambda: _UT_RUNNER(stream=_io.StringIO(), verbosity=0).run(suite))
            finally:
                for _an, _had_own, _oval in reversed(_saved):
                    if _had_own:
                        setattr(cls, _an, _oval)
                    else:
                        delattr(cls, _an)
            n_skipped = len(getattr(res, "skipped", ()) or ())
            n_exec += max(0, int(getattr(res, "testsRun", 0) or 0) - n_skipped)
            if not res.wasSuccessful():
                details = list(getattr(res, "failures", ())) + list(getattr(res, "errors", ()))
                tail = details[0][1].strip().splitlines()[-1] if details and details[0][1] else "unittest failure"
                return False, str(tail)[:300]
    except SystemExit as exc:
        return False, "unittest raised SystemExit (refused as pass): %s" % str(exc.code)[:80]
    except BaseException as exc:
        return False, "unittest runner raised %s: %s" % (type(exc).__name__, str(exc)[:200])

    if n_exec == 0 and n_assert_hit[0] == 0:
        return False, "tests executed zero test functions/cases and zero reached assertions (refusing vacuous pass)"
    return True, ""


def _run_sql_mode(payload):
    setup = payload.get("setup") or ""
    step = int(payload.get("step") or 1000)
    limit = int(payload.get("limit") or 300000)
    max_cell = int(payload.get("max_cell_bytes") or 33554432)
    conns = []
    deny_codes = {getattr(_sqlite3, n) for n in ("SQLITE_ATTACH", "SQLITE_DETACH", "SQLITE_VACUUM") if hasattr(_sqlite3, n)}

    def _build(is_cand):
        st = {"n": 0}

        def _prog():
            st["n"] += step
            return 1 if st["n"] > limit else 0

        c = _sqlite3.connect(":memory:")
        conns.append(c)
        c.set_progress_handler(_prog, step)
        if hasattr(c, "setlimit") and hasattr(_sqlite3, "SQLITE_LIMIT_LENGTH"):
            c.setlimit(_sqlite3.SQLITE_LIMIT_LENGTH, max_cell)
        if isinstance(setup, list):
            for stmt in setup:
                c.executescript(stmt)
        elif setup:
            c.executescript(setup)
        if is_cand:
            def _auth(action, a1, a2, dbname, src):
                if action in deny_codes:
                    return _sqlite3.SQLITE_DENY
                return _sqlite3.SQLITE_OK
            c.set_authorizer(_auth)
        return c

    try:
        cc = _build(True)
        cr = _build(False)
        cand_rows = [tuple(r) for r in cc.execute(payload["cand"]).fetchall()]
        ref_rows = [tuple(r) for r in cr.execute(payload["ref"]).fetchall()]

        def _cells_within_limit(rows):
            for _row in rows:
                for _cell in _row:
                    _b = _cell if isinstance(_cell, (bytes, bytearray)) else str(_cell).encode("utf-8", "replace")
                    if len(_b) > max_cell:
                        return False
            return True

        if not _cells_within_limit(cand_rows):
            return False, "candidate result cell exceeds max_cell_bytes limit"
        if payload.get("order_insensitive", True):
            same = sorted(repr(r) for r in cand_rows) == sorted(repr(r) for r in ref_rows)
        else:
            same = [repr(r) for r in cand_rows] == [repr(r) for r in ref_rows]
        if same:
            return True, "ok"
        return False, "row mismatch: got %d rows, expected %d rows" % (len(cand_rows), len(ref_rows))
    finally:
        for _c in conns:
            try:
                _c.close()
            except Exception:
                pass


def _main():
    payload = _LOADS(_sys.stdin.read())
    try:
        import resource
        _as = int(payload.get("rlimit_as_bytes") or 0)
        if _as <= 0:
            raise ValueError("rlimit_as_bytes must be positive")
        resource.setrlimit(resource.RLIMIT_AS, (_as, _as))
        resource.setrlimit(resource.RLIMIT_FSIZE, (4194304, 4194304))
        _np = int(payload.get("rlimit_nproc") or 0)
        if _np <= 0:
            raise ValueError("rlimit_nproc must be positive")
        resource.setrlimit(resource.RLIMIT_NPROC, (_np, _np))
        _budget = float(payload.get("budget_sec") or 10)
        _cpu = max(1, int(_budget) + (0 if _budget == int(_budget) else 1))
        resource.setrlimit(resource.RLIMIT_CPU, (_cpu, _cpu))
    except BaseException as exc:
        _emit(False, "resource limit setup failed closed: " + type(exc).__name__)
        return
    mode = payload.get("mode")
    if mode == "python":
        _t_str = str(payload.get("tests") or "")
        if not _t_str.strip():
            _emit(False, "empty python tests specification (refusing vacuous pass)")
            return
        try:
            ok, err = _run_python_tests(payload.get("code") or "", _t_str)
        except SystemExit as exc:
            ok, err = False, "python SystemExit refused as pass: %s" % str(exc.code)[:80]
        except BaseException as exc:
            ok, err = False, "python execution exception: " + type(exc).__name__
        _emit(ok, err)
    elif mode == "sql":
        try:
            ok, msg = _run_sql_mode(payload)
        except BaseException as exc:
            _emit(False, "sql instruction limit exceeded" if "interrupt" in str(exc).lower() else ("sql error: " + str(exc)[:200]))
            return
        _emit(ok, "" if ok else msg)
    elif mode == "regex":
        if not payload.get("positive") and not payload.get("negative"):
            _emit(False, "empty regex case set (refusing vacuous pass)")
            return
        flags = _re.IGNORECASE if payload.get("ignore_case") else 0
        pat = _re.compile(payload["pattern"], flags)
        matcher = _re.fullmatch if payload.get("fullmatch") else _re.search
        for s in payload.get("positive", []):
            if matcher(pat, s) is None:
                _emit(False, "positive case did not match")
                return
        for s in payload.get("negative", []):
            if matcher(pat, s) is not None:
                _emit(False, "negative case matched")
                return
        _emit(True, "")
    else:
        _emit(False, "unknown worker mode")


if __name__ == "__main__":
    try:
        _main()
    except SystemExit as _se:
        _emit(False, "system exit refused as pass: " + str(_se.code))
        _sys.exit(3)
    except BaseException as _exc:
        _emit(False, type(_exc).__name__ + ": " + str(_exc)[:300])
"""


def load_default_config():
    global _cached_config
    if _cached_config is None:
        _cached_config = json.loads(_CONFIG_FILE.read_text(encoding="utf-8"))
    return _cached_config


def _cfg(config):
    return config if isinstance(config, dict) else load_default_config()


def _extract_fenced(text):
    t = str(text or "").strip()
    blocks = re.findall(r"```[^\n`]*\n(.*?)```", t, re.S)
    if blocks:
        return blocks[0].strip()
    return t


def extract_final_answer(text):
    """Return the final-answer segment after the last </think> (or <answer> body)."""
    t = str(text or "")
    if "</think>" in t:
        t = t.rsplit("</think>", 1)[1]
    answers = re.findall(r"<answer>(.*?)</answer>", t, re.S)
    if answers:
        t = answers[-1]
    return t.strip()


def has_closed_think(text):
    """True when every <think> opens with a matching later </think> and depth never goes negative."""
    t = str(text or "")
    depth = 0
    for m in re.finditer(r"</?think>", t):
        if m.group(0) == "<think>":
            depth += 1
        else:
            depth -= 1
            if depth < 0:
                return False
    return depth == 0




def repeated_ngram_count(text_or_tokens, n=8):
    """Count repeated n-gram occurrences beyond each n-gram's first occurrence.

    Uses word tokens for strings (or sequence items directly when given a list of
    tokens). One distinct 8-gram appearing R separated times contributes R - 1 repeats,
    so max_repeated_8grams=3 allows up to 3 repeats (4 occurrences) and rejects >=4
    repeats (5 occurrences).
    """
    try:
        seq = list(text_or_tokens) if isinstance(text_or_tokens, (list, tuple)) else str(text_or_tokens or "").split()
        if n <= 0 or len(seq) < n:
            return 0
        counts = {}
        for i in range(len(seq) - n + 1):
            gram = tuple(seq[i:i + n])
            counts[gram] = counts.get(gram, 0) + 1
        return sum(c - 1 for c in counts.values() if c > 1)
    except Exception:
        return 0


def loop_onset_token_index(tokens, n=8, max_repeats=3):
    """Token index where cumulative repeated n-grams first exceed max_repeats (else len)."""
    try:
        seq = list(tokens)
        seen = {}
        extra = 0
        for i in range(max(0, len(seq) - n + 1)):
            gram = tuple(seq[i:i + n])
            seen[gram] = seen.get(gram, 0) + 1
            if seen[gram] > 1:
                extra += 1
                if extra > max_repeats:
                    return i
        return len(seq)
    except Exception:
        return 0


def _parse_worker(proc):
    if proc.returncode != 0:
        return False, "execution failed: sandbox worker exit code %s" % proc.returncode
    lines = (proc.stdout or "").strip().splitlines()
    if len(lines) == 1:
        try:
            obj = json.loads(lines[0])
            if isinstance(obj, dict) and obj.get("ok") is True:
                return True, "ok"
            return False, str((obj or {}).get("error") or "assertion failed")
        except Exception:
            pass
    err_out = (proc.stderr or "").strip()
    tail = err_out.splitlines()[-1][:200] if err_out else "exit code %s" % proc.returncode
    return False, "execution failed (expected one result record): %s" % tail




_RUNNER_SH_TEMPLATE = """#!/bin/sh
set -eu
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd /
ROOT=$(mktemp -d /tmp/vroot.XXXXXX)
cleanup() {
  umount -Rl "$ROOT" 2>/dev/null || true
  rm -rf "$ROOT" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
chmod 755 "$ROOT"
mount --make-rprivate /
mkdir -p "$ROOT/usr" "$ROOT/lib" "$ROOT/tmp" "$ROOT/dev"
cp "$DIR/worker.py" "$ROOT/_worker.py"
chmod 444 "$ROOT/_worker.py"
mount --bind /usr "$ROOT/usr"
mount -o remount,bind,ro "$ROOT/usr"
mount --bind /lib "$ROOT/lib"
mount -o remount,bind,ro "$ROOT/lib"
if [ -d /lib64 ]; then mkdir -p "$ROOT/lib64"; mount --bind /lib64 "$ROOT/lib64"; mount -o remount,bind,ro "$ROOT/lib64"; fi
: > "$ROOT/dev/null"
mount --bind /dev/null "$ROOT/dev/null"
mount -t tmpfs -o size=__TMPFS_MB__M tmpfs "$ROOT/tmp"
chmod 1777 "$ROOT/tmp"
timeout -k __GRACE__ __TIMEOUT__ chroot --userspec=__USERSPEC__ "$ROOT" __PYBIN__ -I -B /_worker.py
"""


def _win_to_wsl_path(win_path):
    p = str(Path(win_path).resolve()).replace("\\", "/")
    if len(p) >= 2 and p[1] == ":":
        return "/mnt/" + p[0].lower() + p[2:]
    return p


def _sandbox_env():
    if os.name == "nt":
        return {"SystemRoot": os.environ.get("SystemRoot", "C:\\Windows"),
                "PATH": os.environ.get("PATH", "C:\\Windows\\System32"),
                "LANG": "C.UTF-8"}
    return {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": "/tmp"}


@contextlib.contextmanager
def _sandbox_uid_lock(userspec, timeout_sec, _fcntl_mod=None, _lock_dir=None):
    """Serialize sandboxes sharing chroot_userspec so per-UID RLIMIT_NPROC is isolated.

    Yields True when held (or on no-op platforms), False on bounded lock-wait timeout.
    Cross-process fcntl.flock serializes multiprocessing workers and separate processes.
    """
    digest = hashlib.sha256(str(userspec or "65534:65534").encode("utf-8")).hexdigest()[:24]
    if _fcntl_mod is not None:
        fcntl = _fcntl_mod
    elif os.name == "nt":
        import ctypes as _ct
        _k32 = _ct.windll.kernel32
        _k32.CreateMutexW.restype = _ct.c_void_p
        _k32.CreateMutexW.argtypes = [_ct.c_void_p, _ct.c_bool, _ct.c_wchar_p]
        _k32.WaitForSingleObject.restype = _ct.c_ulong
        _k32.WaitForSingleObject.argtypes = [_ct.c_void_p, _ct.c_ulong]
        _k32.ReleaseMutex.argtypes = [_ct.c_void_p]
        _k32.CloseHandle.argtypes = [_ct.c_void_p]
        _h = _k32.CreateMutexW(None, False, "Local\\nexusmill_sandbox_uid_" + digest)
        if not _h:
            yield False
            return
        _acq = False
        try:
            _w = _k32.WaitForSingleObject(_h, int(max(0.0, float(timeout_sec)) * 1000))
            if _w not in (0, 0x80):
                yield False
                return
            _acq = True
            yield True
        finally:
            if _acq:
                _k32.ReleaseMutex(_h)
            _k32.CloseHandle(_h)
        return
    else:
        try:
            import fcntl as fcntl  # lazy: only needed on POSIX sandbox hosts
        except ImportError:
            yield True
            return
    if _lock_dir is not None:
        lock_dir = Path(_lock_dir)
    else:
        # Private per-effective-UID 0700 directory prevents other local users from pre-creating
        # symlinks or opening/holding the shared UID lock file in a world-writable temp dir.
        base_tmp = Path(tempfile.gettempdir())
        lock_dir = base_tmp / ("nexusmill_verif_locks_%s" % (os.getuid() if hasattr(os, "getuid") else 0))
        if lock_dir.is_symlink():
            raise ValueError("refusing symlinked lock directory")
        if not lock_dir.exists():
            try:
                os.mkdir(str(lock_dir), 0o700)
            except FileExistsError:
                pass
        if os.name != "nt":
            import stat as _stat_m
            _std = os.lstat(str(lock_dir))
            if not _stat_m.S_ISDIR(_std.st_mode) or _std.st_uid != os.geteuid():
                raise ValueError("unsafe lock directory owner or type")
            os.chmod(str(lock_dir), 0o700)
    lock_path = lock_dir / ("nexusmill_sandbox_uid_%s.lock" % digest)
    _flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        _flags |= os.O_NOFOLLOW
    try:
        fd = os.open(str(lock_path), _flags, 0o600)
    except OSError:
        yield False
        return
    if os.name != "nt":
        import stat as _stat_m
        _stf = os.fstat(fd)
        if _stf.st_uid != os.geteuid() or not _stat_m.S_ISREG(_stf.st_mode):
            os.close(fd)
            raise ValueError("unsafe lock file owner or type")
    locked = False
    try:
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError as exc:
                if not isinstance(exc, (BlockingIOError, InterruptedError)) and exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    yield False
                    return
                time.sleep(min(0.05, remaining))
        yield True
    finally:
        try:
            if locked:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _sandbox_tmpdir():
    """TemporaryDirectory preferring ignore_cleanup_errors, falling back cleanly on older Python."""
    try:
        return tempfile.TemporaryDirectory(prefix="verif_run_", ignore_cleanup_errors=True)
    except TypeError:
        return tempfile.TemporaryDirectory(prefix="verif_run_")


def _run_in_temp_cwd(payload, timeout_sec, config=None):
    """Execute worker payload inside OS-isolated sandbox (user chroot + mount/PID/network namespaces).

    Model code NEVER executes directly on the host OS. Requires Linux namespaces (native on
    Linux with root or passwordless sudo, or WSL2 root on Windows). Fails closed when the
    sandbox runtime is unavailable; outer wall timeout kills the wrapper while inner Linux
    timeout kills the chrooted command group and trap cleanup unmounts private mounts.
    """
    cfg = _cfg(config)
    scfg = cfg.get("sandbox", {}) if isinstance(cfg.get("sandbox", {}), dict) else {}
    py_bin = shlex.quote(str(scfg.get("python_path") or "/usr/bin/python3"))
    userspec_raw = str(scfg.get("chroot_userspec") or "65534:65534")
    userspec = shlex.quote(userspec_raw)
    t_req = float(timeout_sec)
    timeout_val = f"{t_req:.3f}"
    grace_val = int(scfg.get("kill_grace_sec", 2))
    rlimit_as_bytes = int(scfg.get("rlimit_as_mb", 1024)) * 1024 * 1024
    if rlimit_as_bytes <= 0:
        return False, "rlimit_as_mb must be positive"
    rlimit_nproc = int(scfg.get("rlimit_nproc", 32))
    payload_s = dict(payload)
    payload_s["rlimit_as_bytes"] = rlimit_as_bytes
    payload_s["rlimit_nproc"] = rlimit_nproc
    payload_s["budget_sec"] = t_req
    tmpfs_mb = max(16, min(512, int(scfg.get("tmpfs_size_mb", 64))))
    sh_body = (_RUNNER_SH_TEMPLATE.replace("__GRACE__", str(grace_val))
               .replace("__TIMEOUT__", str(timeout_val))
               .replace("__USERSPEC__", userspec)
               .replace("__PYBIN__", py_bin)
               .replace("__TMPFS_MB__", str(tmpfs_mb)))
    try:
        with _sandbox_tmpdir() as tmp:
            tdp = Path(tmp)
            (tdp / "worker.py").write_text(_WORKER_SRC, encoding="utf-8")
            runner_p = tdp / "runner.sh"
            runner_p.write_text(sh_body, encoding="utf-8", newline="\n")
            if os.name == "nt":
                distro = str(scfg.get("wsl_distro") or "Ubuntu")
                wsl_runner = _win_to_wsl_path(runner_p)
                cmd = ["wsl.exe", "-d", distro, "-u", "root", "-e", "unshare", "-m", "-p", "-n", "--fork", "sh", wsl_runner]
            else:
                if not shutil.which("unshare"):
                    return False, "OS sandbox unavailable (unshare missing); refusing unsandboxed model execution"
                if hasattr(os, "geteuid") and os.geteuid() == 0:
                    prefix = []
                elif shutil.which("sudo"):
                    prefix = ["sudo", "-n"]
                else:
                    return False, "OS sandbox unavailable (root or passwordless sudo required for mount sandbox); refusing unsandboxed model execution"
                cmd = prefix + ["unshare", "-m", "-p", "-n", "--fork", "sh", str(runner_p)]
            outer_timeout = t_req + float((cfg.get("timeouts") or {}).get("margin_sec", 5))
            try:
                with _sandbox_uid_lock(userspec_raw, outer_timeout) as _uid_locked:
                    if not _uid_locked:
                        return False, "sandbox concurrency lock timeout"
                    proc = subprocess.run(
                        cmd,
                        env=_sandbox_env(),
                        input=json.dumps(payload_s),
                        capture_output=True,
                        text=True,
                        timeout=outer_timeout,
                    )
            except subprocess.TimeoutExpired:
                return False, "timeout after %ss (sandbox outer wall timeout)" % timeout_sec
            except Exception as exc:
                return False, "sandbox subprocess error: %s" % type(exc).__name__
            if proc.returncode == 124:
                return False, "timeout after %ss" % timeout_sec
            if proc.returncode == 137:
                return False, "sandbox process exited 137 (SIGKILL; timeout or OOM/resource kill) under %ss limit" % timeout_sec
            return _parse_worker(proc)
    except Exception as exc:
        return False, "sandbox setup exception: %s" % type(exc).__name__




def verify_python(output, spec=None, config=None):
    """Verify python candidate against benchmark unit tests in ONE OS-sandboxed worker process.

    Candidate and tests run natively together inside a chroot + mount/PID/network namespace
    sandbox (host OS confinement, hard wall timeout, RLIMIT_AS), preserving normal stateful
    Python semantics. SystemExit is refused as a pass and stdout/stderr noise is captured.
    This is OS-sandboxed test execution, not cryptographic proof against in-process
    adversarial frame inspection or raw file-descriptor manipulation.
    """
    try:
        cfg = _cfg(config)
        tcfg = spec if isinstance(spec, dict) else {}
        tests = tcfg.get("tests", tcfg.get("unit_tests", spec if isinstance(spec, str) else "")) or ""
        code = _extract_fenced(output)
        if not code.strip():
            return False, "empty code"
        if not str(tests or "").strip():
            return False, "empty python tests specification (refusing vacuous pass)"
        timeout = tcfg.get("timeout_sec") or cfg["timeouts"]["python_sec"]
        ok, reason = _run_in_temp_cwd({"mode": "python", "code": code, "tests": tests}, timeout, cfg)
        return bool(ok), reason
    except Exception as exc:
        return False, "verifier exception: %s" % type(exc).__name__


def _clean_pattern_text(text):
    return _extract_fenced(text)


def verify_regex(output, spec, config=None):
    """Verify regex task: candidate regex vs positive/negative/cases, or output vs spec pattern.

    Regex compilation and matching run inside the bounded OS sandbox with a hard timeout
    (guards catastrophic backtracking like `(a+)+$`) plus config length caps.
    """
    try:
        cfg = _cfg(config)
        rcfg = cfg["regex"]
        if not isinstance(spec, dict):
            return False, "invalid regex spec"
        timeout = spec.get("timeout_sec") or cfg["timeouts"]["regex_sec"]
        if "positive" in spec or "negative" in spec or "cases" in spec:
            pattern = _clean_pattern_text(output)
            if not pattern:
                return False, "empty pattern"
            positives = [str(x) for x in spec.get("positive", [])]
            negatives = [str(x) for x in spec.get("negative", [])]
            raw_cases = spec.get("cases") or []
            if not isinstance(raw_cases, (list, tuple)):
                return False, "regex cases must be a list"
            for case in raw_cases:
                if isinstance(case, str):
                    positives.append(case)
                elif isinstance(case, dict):
                    ctext = str(case.get("input", case.get("text", "")))
                    cmatch = bool(case.get("should_match", case.get("expected", case.get("match", True))))
                    (positives if cmatch else negatives).append(ctext)
                elif isinstance(case, (list, tuple)) and len(case) >= 2:
                    (positives if case[1] else negatives).append(str(case[0]))
                else:
                    return False, "unsupported regex case entry shape"
            if not positives and not negatives:
                return False, "regex case set is empty (refusing vacuous regex pass)"
            if len(pattern) > int(rcfg["max_pattern_chars"]):
                return False, "pattern exceeds max_pattern_chars"
            if any(len(s) > int(rcfg["max_input_chars"]) for s in positives + negatives):
                return False, "input exceeds max_input_chars"
            payload = {
                "mode": "regex",
                "pattern": pattern,
                "positive": positives,
                "negative": negatives,
                "ignore_case": bool(spec.get("ignore_case", False)),
                "fullmatch": bool(spec.get("fullmatch", False)),
            }
            return _run_in_temp_cwd(payload, timeout, cfg)
        raw_pattern = spec.get("pattern", "") if isinstance(spec, dict) else None
        if not isinstance(raw_pattern, str):
            return False, "missing or invalid pattern"
        pattern = raw_pattern
        if not pattern:
            return False, "missing pattern"
        if len(pattern) > int(rcfg["max_pattern_chars"]) or len(str(output or "")) > int(rcfg["max_input_chars"]):
            return False, "pattern or input exceeds limit"
        should_match = bool(spec.get("should_match", True))
        text = str(output or "")
        payload = {
            "mode": "regex",
            "pattern": pattern,
            "positive": [text] if should_match else [],
            "negative": [] if should_match else [text],
            "ignore_case": bool(spec.get("ignore_case", False)),
            "fullmatch": bool(spec.get("fullmatch", False)),
        }
        return _run_in_temp_cwd(payload, timeout, cfg)
    except Exception as exc:
        return False, "verifier exception: %s" % type(exc).__name__




def _reject_json_const(name):
    raise ValueError("non-standard JSON constant rejected: " + str(name))


def _parse_json_float(text):
    val = float(text)
    if not math.isfinite(val):
        raise ValueError("non-finite JSON number rejected")
    return val


def _strict_json_loads(text):
    return json.loads(text, parse_constant=_reject_json_const, parse_float=_parse_json_float)


def _extract_json_obj(text):
    t = str(text or "").strip()
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", t, re.S)
    candidates = ([fenced[0].strip()] if fenced else []) + [t]
    for cand in candidates:
        try:
            return _strict_json_loads(cand)
        except Exception:
            pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        i, j = t.find(open_c), t.rfind(close_c)
        if i != -1 and j > i:
            try:
                return _strict_json_loads(t[i:j + 1])
            except Exception:
                pass
    raise ValueError("no valid JSON found")


def _is_finite_number(v):
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    if isinstance(v, float):
        return math.isfinite(v)
    return False


def _json_type_match(val, t):
    if t == "object":
        return isinstance(val, dict)
    if t == "array":
        return isinstance(val, list)
    if t == "string":
        return isinstance(val, str)
    if t == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if t == "number":
        return _is_finite_number(val)
    if t == "boolean":
        return isinstance(val, bool)
    if t == "null":
        return val is None
    return False


def _json_eq(a, b):
    """Type-aware JSON equality: booleans are never equal to numbers (True != 1)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) or isinstance(b, (int, float)):
        return _is_finite_number(a) and _is_finite_number(b) and a == b
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    if isinstance(a, list) or isinstance(b, list):
        return (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)
                and all(_json_eq(x, y) for x, y in zip(a, b)))
    if isinstance(a, dict) or isinstance(b, dict):
        return (isinstance(a, dict) and isinstance(b, dict) and set(a.keys()) == set(b.keys())
                and all(_json_eq(a[k], b[k]) for k in a))
    return False


def _valid_bound(v):
    return _is_finite_number(v)


def _valid_nonneg_int(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


_SCHEMA_ALLOWED_TYPES = frozenset(("object", "array", "string", "integer", "number", "boolean", "null"))


def _check_schema_wellformed(schema, path="$"):
    """Static, instance-independent shape check for the supported JSON Schema subset."""
    if isinstance(schema, bool):
        return None
    if not isinstance(schema, dict):
        return "%s: schema must be an object or boolean" % path
    if "required" in schema and (not isinstance(schema["required"], list)
                                 or any(not isinstance(x, str) for x in schema["required"])):
        return "%s: schema required must be a list of strings" % path
    if "properties" in schema:
        props = schema["properties"]
        if not isinstance(props, dict):
            return "%s: schema properties must be an object" % path
        for k, sub in props.items():
            err = _check_schema_wellformed(sub, "%s.properties.%s" % (path, k))
            if err:
                return err
    if "items" in schema:
        items = schema["items"]
        if not isinstance(items, (bool, dict)):
            return "%s: schema items must be an object or boolean" % path
        if isinstance(items, dict):
            err = _check_schema_wellformed(items, path + ".items")
            if err:
                return err
    if "additionalProperties" in schema:
        addl = schema["additionalProperties"]
        if not isinstance(addl, (bool, dict)):
            return "%s: malformed additionalProperties schema (expected boolean or object)" % path
        if isinstance(addl, dict):
            err = _check_schema_wellformed(addl, path + ".additionalProperties")
            if err:
                return err
    if "enum" in schema and not isinstance(schema["enum"], list):
        return "%s: schema enum must be a list" % path
    if "type" in schema:
        stype = schema["type"]
        if isinstance(stype, str):
            types = [stype]
        elif isinstance(stype, (list, tuple)):
            types = list(stype)
        else:
            return "%s: schema type must be a string or non-empty list of type strings" % path
        if not types or any(not isinstance(t, str) or t not in _SCHEMA_ALLOWED_TYPES for t in types):
            return "%s: schema type contains empty or unsupported type value" % path
    for bkey in ("minimum", "maximum"):
        if bkey in schema and not _valid_bound(schema[bkey]):
            return "%s: invalid numeric schema bound %s" % (path, bkey)
    for lkey in ("minItems", "maxItems", "minLength", "maxLength"):
        if lkey in schema and not _valid_nonneg_int(schema[lkey]):
            return "%s: invalid %s bound" % (path, lkey)
    return None


def _validate_json_value(val, schema, path="$"):
    """Validate a practical JSON Schema subset (type/properties/required/additionalProperties/items/enum/bounds)."""
    if schema is True:
        return None
    if schema is False:
        return "%s: rejected by false schema" % path
    if not isinstance(schema, dict):
        return "%s: schema must be an object or boolean" % path
    if not schema:
        return None
    if "required" in schema and (not isinstance(schema["required"], list) or any(not isinstance(x, str) for x in schema["required"])):
        return "%s: schema required must be a list of strings" % path
    if "properties" in schema and not isinstance(schema["properties"], dict):
        return "%s: schema properties must be an object" % path
    if "additionalProperties" in schema and not isinstance(schema["additionalProperties"], (bool, dict)):
        return "%s: malformed additionalProperties schema (expected boolean or object)" % path
    if "items" in schema and not isinstance(schema["items"], (dict, bool)):
        return "%s: schema items must be an object or boolean" % path
    for _lk in ("minItems", "maxItems", "minLength", "maxLength"):
        if _lk in schema and not _valid_nonneg_int(schema[_lk]):
            return "%s: invalid %s bound" % (path, _lk)
    if "enum" in schema:
        if not isinstance(schema["enum"], list):
            return "%s: schema enum must be a list" % path
        if not any(_json_eq(val, item) for item in schema["enum"]):
            return "%s: value not in enum" % path
    if "type" in schema:
        stype = schema.get("type")
        allowed_types = ("object", "array", "string", "integer", "number", "boolean", "null")
        if isinstance(stype, str):
            types = [stype]
        elif isinstance(stype, (list, tuple)):
            types = list(stype)
        else:
            return "%s: schema type must be a string or non-empty list of type strings" % path
        if not types or any(not isinstance(t, str) or t not in allowed_types for t in types):
            return "%s: schema type contains empty or unsupported type value" % path
        if not any(_json_type_match(val, t) for t in types):
            return "%s: expected type %s" % (path, stype)
    if isinstance(val, dict):
        req_list = schema.get("required", []) or []
        if not isinstance(req_list, list):
            return "%s: schema required must be a list" % path
        for req in req_list:
            if not isinstance(req, str):
                return "%s: schema required entry must be string" % path
            if req not in val:
                return "%s: missing required key: %s" % (path, req)
        if "properties" in schema and not isinstance(schema["properties"], dict):
            return "%s: schema properties must be an object" % path
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        for k, sub in props.items():
            if k in val:
                err = _validate_json_value(val[k], sub, "%s.%s" % (path, k))
                if err:
                    return err
        addl = schema.get("additionalProperties", True)
        if not isinstance(addl, (bool, dict)):
            return "%s: malformed additionalProperties schema (expected boolean or object)" % path
        extras = [k for k in val if k not in props]
        if addl is False and extras:
            return "%s: additional property not allowed: %s" % (path, extras[0])
        if isinstance(addl, dict):
            for k in extras:
                err = _validate_json_value(val[k], addl, "%s.%s" % (path, k))
                if err:
                    return err
    if isinstance(val, list):
        items = schema.get("items")
        if "items" in schema and not isinstance(items, (dict, bool)):
            return "%s: schema items must be an object or boolean" % path
        if isinstance(items, (dict, bool)):
            for i, item in enumerate(val):
                err = _validate_json_value(item, items, "%s[%d]" % (path, i))
                if err:
                    return err
        if "minItems" in schema:
            if not _valid_nonneg_int(schema["minItems"]):
                return "%s: invalid minItems bound" % path
            if len(val) < schema["minItems"]:
                return "%s: fewer than minItems" % path
        if "maxItems" in schema:
            if not _valid_nonneg_int(schema["maxItems"]):
                return "%s: invalid maxItems bound" % path
            if len(val) > schema["maxItems"]:
                return "%s: more than maxItems" % path
    for bkey in ("minimum", "maximum"):
        if bkey in schema and not _valid_bound(schema[bkey]):
            return "%s: invalid numeric schema bound %s" % (path, bkey)
    if _is_finite_number(val):
        if "minimum" in schema and val < schema["minimum"]:
            return "%s: below minimum %s" % (path, schema["minimum"])
        if "maximum" in schema and val > schema["maximum"]:
            return "%s: above maximum %s" % (path, schema["maximum"])
    if isinstance(val, str):
        if "minLength" in schema:
            if not _valid_nonneg_int(schema["minLength"]):
                return "%s: invalid minLength" % path
            if len(val) < schema["minLength"]:
                return "%s: shorter than minLength" % path
        if "maxLength" in schema:
            if not _valid_nonneg_int(schema["maxLength"]):
                return "%s: invalid maxLength" % path
            if len(val) > schema["maxLength"]:
                return "%s: longer than maxLength" % path
    return None


def verify_json_schema(output, spec, config=None):
    """Verify JSON parse, JSON Schema constraints, required keys and named report sections."""
    try:
        if not isinstance(spec, dict):
            return False, "invalid json spec"
        obj = _extract_json_obj(output)
        if "schema" in spec and spec["schema"] is not None:
            raw_schema = spec["schema"]
            if not isinstance(raw_schema, (dict, bool)):
                return False, "invalid schema: expected object or boolean"
            schema = raw_schema
        else:
            schema = {}
        werr = _check_schema_wellformed(schema)
        if werr:
            return False, werr
        if isinstance(schema, dict) and schema.get("type") == "object" and not isinstance(obj, dict):
            return False, "expected JSON object"
        if schema is False or isinstance(schema, dict):
            serr = _validate_json_value(obj, schema)
            if serr:
                return False, serr
        default_req = schema.get("required", []) if isinstance(schema, dict) else []
        required = spec.get("required_keys", default_req) or []
        if required and not isinstance(obj, dict):
            return False, "required keys need a JSON object"
        for key in required:
            if key not in obj:
                return False, "missing required key: %s" % key
        raw_text = str(output or "")
        for section in spec.get("required_sections", []) or []:
            in_obj = isinstance(obj, dict) and section in obj
            in_text = re.search(r"(?im)^#{1,6}\s*" + re.escape(section) + r"\s*$", raw_text) is not None
            if not (in_obj or in_text):
                return False, "missing required section: %s" % section
        return True, "ok"
    except Exception as exc:
        return False, "json/schema error: %s" % str(exc)[:120]

def verify_sql(output, spec, config=None):
    """Verify SQL result equivalence inside the OS sandbox worker (chroot + namespaces + rlimits).

    Candidate SQL never executes on a host sqlite connection: runs inside the confined sandbox
    with separate candidate/reference in-memory DBs, SQLITE_LIMIT_LENGTH blob cap, ATTACH/DETACH/
    VACUUM authorizer denial, instruction progress cap and inner+outer wall timeouts.
    """
    try:
        cfg = _cfg(config)
        scfg = cfg["sql"]
        if not isinstance(spec, dict):
            return False, "invalid sql spec"
        cand = _extract_fenced(output)
        ref = spec.get("reference_query") or spec.get("reference_sql") or ""
        if not cand.strip() or not ref.strip():
            return False, "empty candidate or reference SQL"
        limit = int(spec.get("max_instructions") or scfg["max_instructions"])
        step = int(scfg["progress_step"])
        timeout = float(spec.get("timeout_sec") or cfg["timeouts"].get("sql_sec", 10))
        max_cell = int((spec.get("max_cell_bytes") if isinstance(spec, dict) else None) or scfg.get("max_cell_bytes") or scfg.get("max_blob_bytes") or 33554432)
        payload = {
            "mode": "sql",
            "cand": cand,
            "ref": ref,
            "setup": spec.get("setup_sql", ""),
            "limit": limit,
            "step": step,
            "max_cell_bytes": max_cell,
            "order_insensitive": bool(spec.get("order_insensitive", scfg["order_insensitive"])),
        }
        return _run_in_temp_cwd(payload, timeout, cfg)
    except Exception as exc:
        return False, "sql verifier exception: %s" % type(exc).__name__






def _normalize_label(value, case_sensitive):
    s = " ".join(str(value or "").strip().strip("`'\"*").rstrip(".").split())
    return s if case_sensitive else s.casefold()


def verify_label(output, spec, config=None):
    """Exact CWE/classification rubric match on the final answer segment."""
    try:
        cfg = _cfg(config)
        case_sensitive = bool(cfg["labels"]["case_sensitive"])
        if isinstance(spec, str):
            expected = spec
        elif isinstance(spec, dict):
            expected = spec.get("label") or spec.get("expected") or spec.get("cwe") or ""
            case_sensitive = bool(spec.get("case_sensitive", case_sensitive))
        else:
            expected = ""
        if not str(expected).strip():
            return False, "missing expected label"
        segment = extract_final_answer(output)
        lines = [ln.strip() for ln in segment.splitlines() if ln.strip()]
        got = lines[-1] if lines else ""
        exp_norm = _normalize_label(expected, case_sensitive)
        if re.fullmatch(r"(?i)cwe-\d+", str(expected).strip()):
            found = re.findall(r"(?i)\bCWE-\d+\b", segment)
            uniq_cwes = {x.lower() for x in found}
            if len(uniq_cwes) != 1:
                return False, "final answer segment must contain one unambiguous CWE identifier (found %d distinct)" % len(uniq_cwes)
            got = found[0]
            _lead_exact = frozenset((
                "", "answer", "answer is", "label", "cwe", "the vulnerability class is",
                "vulnerability class is", "the class is", "class is", "it is", "this is",
                "correct answer", "the correct answer is", "correct answer is", "the answer is",
                "vulnerability", "not only is the vulnerability",
            ))
            _after_re = re.compile(r"(?i)(?:[,.]\s*)?(?:|confirmed|here|is correct|is the answer|variant \d+|here variant \d+)")
            for m in re.finditer(r"(?i)\bCWE-\d+\b", segment):
                before_c = segment[:m.start()].strip().lower().rstrip(":").strip()
                after_c = segment[m.end():].strip()
                before_ok = before_c in _lead_exact
                after_ok = _after_re.fullmatch(after_c) is not None
                if not (before_ok and after_ok):
                    return False, "expected CWE identifier not in an affirmative answer context"
        if _normalize_label(got, case_sensitive) == exp_norm:
            return True, "label match"
        return False, "expected %s, got %s" % (expected, got or "<empty>")
    except Exception as exc:
        return False, "label verifier exception: %s" % type(exc).__name__


def run_verifier(spec, output, config=None):
    """Dispatch by spec['type'] (python|regex|json|sql|label/cwe). Never raises."""
    try:
        if callable(spec):
            res = spec(output)
            if isinstance(res, tuple):
                return bool(res[0]), str(res[1])
            return bool(res), "custom verifier"
        kind = str((spec or {}).get("type") or (spec or {}).get("kind") or (spec or {}).get("verifier") or "").lower()
        if kind in ("python", "code", "unittest"):
            return verify_python(output, spec, config)
        if kind == "regex":
            return verify_regex(output, spec, config)
        if kind in ("json", "schema", "json_schema", "sections"):
            return verify_json_schema(output, spec, config)
        if kind == "sql":
            return verify_sql(output, spec, config)
        if kind in ("label", "cwe", "classification"):
            return verify_label(output, spec, config)
        return False, "unknown verifier type: %s" % kind
    except BaseException as exc:
        return False, "dispatch exception: %s" % type(exc).__name__
