"""dev_160 evaluation metrics, gate decisions, tracks, calibration and prompt selection.

Pure stdlib statistics (log-space lgamma exact binomial McNemar, no scipy). All tunables are
read from config/dev160.json (G47/G50). Self-test:
    python -m ops.dev160_eval --selftest
"""
import json
import math
import random
import time
import threading
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_MEM_COUNTER = {}


def load_config(path=None):
    p = Path(path) if path else ROOT / "config" / "dev160.json"
    return json.loads(p.read_text(encoding="utf-8"))


def pass_at_1(recs):
    return sum(1 for r in recs if r.get("passed") is True) / len(recs) if recs else 0.0


def _answer_is_empty(ans):
    return (not isinstance(ans, str)) or (not ans.strip())


def is_runaway(rec, cap):
    ans = rec.get("answer")
    empty = _answer_is_empty(ans)
    return int(rec.get("tokens", 0)) >= cap or empty


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    return (xs[(n - 1) // 2] + xs[n // 2]) / 2.0 if n else 0.0


def _pct(xs, q):
    xs = sorted(xs)
    return xs[max(0, min(len(xs) - 1, math.ceil(q * len(xs)) - 1))] if xs else 0.0


def compute_metrics(recs, cfg):
    """pass@1, runaway (tokens >= screening cap OR empty answer), veto rate, median/p95 tokens."""
    cap = int(cfg["max_tokens_screening_cap"])
    n = len(recs) or 1
    toks = [int(r.get("tokens", 0)) for r in recs]
    return {
        "n": len(recs),
        "pass1": pass_at_1(recs),
        "runaway_rate": sum(1 for r in recs if is_runaway(r, cap)) / n,
        "veto_failure": sum(1 for r in recs if r.get("veto") is True) / n,
        "median_tokens": _median(toks),
        "p95_tokens": _pct(toks, 0.95),
    }


def _binom_pmf(n, k):
    # Log-space lgamma form: never overflows on math.comb(n, k) or underflows 0.5**n at large n
    if k < 0 or k > n or n < 0:
        return 0.0
    log_p = (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) - n * math.log(2.0)
    return math.exp(log_p)


def mcnemar_exact(b, c):
    """Exact McNemar on discordant counts (b = cand pass/base fail = candidate wins, c = base pass/cand fail).
    p_cand_greater (alias greater, and one_sided) = P(X >= b) under Bin(b+c, .5): candidate-IMPROVEMENT tail.
    p_cand_less (alias less) = P(X <= b): candidate-REGRESSION tail. two_sided uses exact probability ordering."""
    n = b + c
    if n == 0:
        return {"one_sided": 1.0, "p_cand_greater": 1.0, "p_cand_less": 1.0,
                "greater": 1.0, "less": 1.0, "two_sided": 1.0, "b": b, "c": c}
    pmfs = [_binom_pmf(n, k) for k in range(n + 1)]
    p_ge = min(1.0, sum(pmfs[b:]))
    p_le = min(1.0, sum(pmfs[:b + 1]))
    p_obs = pmfs[b]
    two = min(1.0, sum(p for p in pmfs if p <= p_obs * (1 + 1e-12)))
    return {"one_sided": p_ge, "p_cand_greater": p_ge, "p_cand_less": p_le,
            "greater": p_ge, "less": p_le, "two_sided": two, "b": b, "c": c}




def paired_mcnemar(cand_pass, base_pass):
    c_l, b_l = list(cand_pass), list(base_pass)
    if len(c_l) != len(b_l):
        raise ValueError(f"paired_mcnemar requires equal-length sequences (got {len(c_l)} and {len(b_l)})")
    if not (_is_binary_seq(c_l) and _is_binary_seq(b_l)):
        raise ValueError("paired_mcnemar accepts ONLY binary 0/1 numeric non-boolean outcomes (fractional avg@4 must use bootstrap/permutation)")
    b = c = 0
    for x, y in zip(c_l, b_l):
        if x == 1 and y == 0:
            b += 1
        elif y == 1 and x == 0:
            c += 1
    return mcnemar_exact(b, c)


def _is_binary_seq(vals):
    return bool(vals) and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v in (0, 1) for v in vals)


def mcnemar_exact_pvalue(cand, base=None, alternative="two_sided"):
    """Direction-explicit exact McNemar p-value for BINARY 0/1 paired outcomes ONLY (fractional avg@4 raises ValueError).
    alternative='greater'/'one_sided' = candidate-better tail P(X>=b); 'less' = candidate-worse tail P(X<=b); 'two_sided' exact."""
    if base is None:
        raise ValueError("mcnemar_exact_pvalue requires paired binary sequences (cand, base); "
                         "continuous avg@4 scores must use paired_bootstrap_ci / paired_permutation_pvalue")
    cand_l, base_l = list(cand), list(base)
    if len(cand_l) != len(base_l) or not _is_binary_seq(cand_l) or not _is_binary_seq(base_l):
        raise ValueError("McNemar exact test accepts ONLY non-empty, equal-length binary 0/1 outcomes")
    b = sum(1 for x, y in zip(cand_l, base_l) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(cand_l, base_l) if x == 0 and y == 1)
    res = mcnemar_exact(b, c)
    alt = str(alternative).lower().replace("-", "_")
    if alt in ("two_sided", "two"):
        return res["two_sided"]
    if alt in ("one_sided", "one", "greater", "gt"):
        return res["p_cand_greater"]
    if alt in ("less", "lt"):
        return res["p_cand_less"]
    raise ValueError(f"unsupported McNemar alternative: {alternative}")




def _parse_alpha01(v, name="alpha"):
    """Parse significance/CI alpha strictly into open interval (0, 1); raises ValueError on bool/str/NaN/Inf/out-of-range."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{name} must be numeric in (0, 1), got {v!r}")
    try:
        a = float(v)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be numeric in (0, 1), got {v!r}")
    if not (math.isfinite(a) and 0.0 < a < 1.0):
        raise ValueError(f"{name} must be strictly between 0 and 1, got {v!r}")
    return a


def _valid_pos_int(v):
    """Total predicate: finite non-boolean numeric integer >= 1 (never raises on NaN/Inf/10**1000)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        fv = float(v)
    except (OverflowError, ValueError, TypeError):
        return False
    return math.isfinite(fv) and fv >= 1.0 and fv.is_integer()


def _valid_rate01(v):
    """True iff v is a finite real non-boolean numeric in closed domain [0.0, 1.0]."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        fv = float(v)
    except Exception:
        return False
    return math.isfinite(fv) and 0.0 <= fv <= 1.0


def _valid_nonneg(v):
    """True iff v is finite non-boolean numeric >= 0 (for token counts / latencies)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        fv = float(v)
    except Exception:
        return False
    return math.isfinite(fv) and fv >= 0.0


def gate_decision(cand, base, cfg):
    """Pass/fail with explicit reasons comparing candidate vs baseline metrics (never raises on missing keys)."""
    req = ("pass1", "runaway_rate", "veto_failure", "p95_tokens")
    missing = [f"{side}.{k}" for side, d in (("cand", cand), ("base", base))
               for k in req if not isinstance(d, dict) or k not in d]
    if missing:
        return {"pass": False, "reasons": [f"FAIL missing required metric keys: {', '.join(missing)}"]}
    if not (_valid_rate01(cand["runaway_rate"]) and _valid_rate01(base["runaway_rate"])):
        return {"pass": False, "reasons": ["FAIL runaway_rate must be finite numeric in [0, 1]"]}
    if not all(_valid_rate01(d[k]) for d in (cand, base) for k in ("pass1", "veto_failure")):
        return {"pass": False, "reasons": ["FAIL pass1 and veto_failure must be finite numeric in [0, 1]"]}
    if not all(_valid_nonneg(d["p95_tokens"]) for d in (cand, base)):
        return {"pass": False, "reasons": ["FAIL p95_tokens must be finite non-negative numeric"]}
    for side, d in (("cand", cand), ("base", base)):
        if "n" in d:
            nv = d["n"]
            if isinstance(nv, bool) or not isinstance(nv, int) or nv < 1:
                return {"pass": False, "reasons": [f"FAIL {side}.n must be a positive integer observation count"]}
    if not isinstance(cfg, dict):
        return {"pass": False, "reasons": ["FAIL gate config cfg must be a mapping"]}
    tol = cfg.get("gate", {})
    if not isinstance(tol, dict) or not all(_valid_nonneg(tol.get(k, 0.0)) for k in ("pass1_tolerance", "runaway_tolerance", "veto_tolerance", "p95_tokens_tolerance")):
        return {"pass": False, "reasons": ["FAIL gate tolerances must be finite non-boolean numeric >= 0"]}
    reasons = []
    checks = [
        ("pass1", cand["pass1"] >= base["pass1"] - tol.get("pass1_tolerance", 0.0),
         f"pass1 cand={cand['pass1']:.4f} base={base['pass1']:.4f}"),
        ("runaway", cand["runaway_rate"] <= base["runaway_rate"] + tol.get("runaway_tolerance", 0.0),
         f"runaway cand={cand['runaway_rate']:.4f} base={base['runaway_rate']:.4f}"),
        ("veto", cand["veto_failure"] <= base["veto_failure"] + tol.get("veto_tolerance", 0.0),
         f"veto cand={cand['veto_failure']:.4f} base={base['veto_failure']:.4f}"),
        ("p95_tokens", cand["p95_tokens"] <= base["p95_tokens"] + tol.get("p95_tokens_tolerance", 0.0),
         f"p95 cand={cand['p95_tokens']} base={base['p95_tokens']}"),
    ]
    ok_all = True
    for name, ok, msg in checks:
        ok_all = ok_all and ok
        reasons.append(f"{'OK' if ok else 'FAIL'} {name}: {msg}")
    return {"pass": ok_all, "reasons": reasons}


def calibration_check(dev_per_stratum, legacy_per_stratum, cfg):
    cal_c = cfg.get("calibration", {}) if isinstance(cfg, dict) else {}
    raw_ts = cal_c.get("per_stratum_tol_pp") if isinstance(cal_c, dict) else None
    raw_to = cal_c.get("overall_tol_pp") if isinstance(cal_c, dict) else None
    if not (_valid_nonneg(raw_ts) and _valid_nonneg(raw_to)) or not isinstance(dev_per_stratum, dict) or not isinstance(legacy_per_stratum, dict):
        return {"pass": False, "strata": {}, "overall": {"dev_pp": 0.0, "legacy_pp": 0.0, "delta_pp": 0.0, "ok": False},
                "miscalibration_report": ["FAIL calibration tolerances must be finite non-boolean >= 0 and mappings must be dicts"]}
    tol_s = float(raw_ts)
    tol_o = float(raw_to)
    all_rates = list(dev_per_stratum.values()) + list(legacy_per_stratum.values())
    if (not legacy_per_stratum or not dev_per_stratum
            or set(dev_per_stratum) != set(legacy_per_stratum)
            or not all(_valid_rate01(v) for v in all_rates)):
        return {"pass": False, "strata": {}, "overall": {"dev_pp": 0.0, "legacy_pp": 0.0, "delta_pp": 0.0, "ok": False},
                "miscalibration_report": ["FAIL calibration requires non-empty dev and legacy mappings with identical strata keys and finite rates in [0, 1]"]}
    strata = {}
    fails = []
    for s in sorted(set(legacy_per_stratum) | set(dev_per_stratum)):
        d = float(dev_per_stratum.get(s, 0.0)) * 100
        l = float(legacy_per_stratum.get(s, 0.0)) * 100
        delta = d - l
        ok = abs(delta) <= tol_s
        strata[s] = {"dev_pp": round(d, 3), "legacy_pp": round(l, 3), "delta_pp": round(delta, 3), "ok": ok}
        if not ok:
            fails.append(f"stratum {s} delta {delta:+.2f}pp exceeds +/-{tol_s}pp")
    keys = sorted(legacy_per_stratum)
    d_over = sum(float(dev_per_stratum.get(k, 0.0)) for k in keys) / len(keys) * 100
    l_over = sum(float(legacy_per_stratum.get(k, 0.0)) for k in keys) / len(keys) * 100
    odelta = d_over - l_over
    o_ok = abs(odelta) <= tol_o
    if not o_ok:
        fails.append(f"overall mean delta {odelta:+.2f}pp exceeds +/-{tol_o}pp")
    return {"pass": not fails and o_ok, "strata": strata,
            "overall": {"dev_pp": round(d_over, 3), "legacy_pp": round(l_over, 3),
                        "delta_pp": round(odelta, 3), "ok": o_ok},
            "miscalibration_report": fails}


def ngram_loop(text, n, min_repeats):
    toks = str(text or "").lower().split()
    if len(toks) < n:
        return False
    counts = {}
    for i in range(len(toks) - n + 1):
        g = " ".join(toks[i:i + n])
        counts[g] = counts.get(g, 0) + 1
    return max(counts.values(), default=0) >= min_repeats


def track_metrics(recs, track_name, cfg):
    """One metric track's audit; tracks never mix max_tokens/budget settings."""
    spec = cfg["eval_tracks"][track_name]
    cap = int(spec["max_tokens"])
    n = len(recs) or 1
    out = {"track": track_name, "max_tokens": cap, "reasoning_budget": spec.get("reasoning_budget"),
           "pass1": pass_at_1(recs), "median_tokens": _median([int(r.get("tokens", 0)) for r in recs])}
    if track_name == "routine_unbudgeted":
        g4 = int(spec["gt4k_threshold_tokens"])
        g8 = int(spec["gte8k_threshold_tokens"])
        nsz = int(cfg["loop_detection"]["ngram_size"])
        mrep = int(cfg["loop_detection"]["min_repeats"])
        out["gt4k_rate"] = sum(1 for r in recs if int(r.get("tokens", 0)) > g4) / n
        out["gte8k_hit_rate"] = sum(1 for r in recs if int(r.get("tokens", 0)) >= g8) / n
        out["empty_final_rate"] = sum(1 for r in recs if _answer_is_empty(r.get("answer"))) / n
        out["ngram_loop_rate"] = sum(1 for r in recs if ngram_loop(r.get("text", ""), nsz, mrep)) / n
    else:
        out["runaway_rate"] = sum(1 for r in recs if int(r.get("tokens", 0)) >= cap or _answer_is_empty(r.get("answer"))) / n
    return out


def all_tracks(recs_by_track, cfg):
    return {t: track_metrics(recs_by_track.get(t, []), t, cfg) for t in cfg["eval_tracks"]}


def avg_at_k(items_rollouts, cfg):
    """items_rollouts: list per item of K rollout records ({'passed','tokens','answer'}).
    Mean pass@1 averaged over items plus runaway rate at screening cap."""
    k = int(cfg["avg_at_k"])
    cap = int(cfg["max_tokens_screening_cap"])
    n = len(items_rollouts) or 1
    per_item = []
    runs = 0
    total = 0
    for rolls in items_rollouts:
        r = list(rolls)[:k]
        total += len(r)
        per_item.append(sum(1 for x in r if x.get("passed") is True) / len(r) if r else 0.0)
        runs += sum(1 for x in r if is_runaway(x, cap))
    mean_pass = sum(per_item) / n
    return {"k": k, "temp": cfg["avg_temp"], "n_items": len(items_rollouts), "n_rollouts": total,
            "mean_pass1": mean_pass, "runaway_rate": runs / total if total else 0.0}


def paired_bootstrap_ci(deltas, n_resamples=None, seed=None, cfg=None, ci_alpha=None):
    """Paired bootstrap over per-item avg@4 deltas (fraction units).

    Returns dict with point mean_delta (+ mean_delta_pp) and 95% CI [lo, hi] (also ci_pp).
    Deterministic under fixed seed. Accepts legacy (deltas, cfg_dict) positional call.
    """
    if isinstance(n_resamples, dict) and cfg is None:
        cfg, n_resamples = n_resamples, None
    _raw_bcfg = cfg.get("bootstrap") if isinstance(cfg, dict) else None
    bcfg = _raw_bcfg if isinstance(_raw_bcfg, dict) else {}
    raw_B = n_resamples if n_resamples is not None else bcfg.get("n_resamples", 10000)
    if not _valid_pos_int(raw_B):
        raise ValueError(f"n_resamples must be a positive finite integer, got {raw_B!r}")
    B = int(raw_B)
    alpha = _parse_alpha01(ci_alpha if ci_alpha is not None else bcfg.get("ci_alpha", 0.05), "ci_alpha")
    lo_idx_tmp = int(alpha / 2 * B)
    hi_idx_tmp = min(B - 1, max(0, int((1 - alpha / 2) * B)))
    if B < 2 or (B * alpha / 2.0) < 1.0 or lo_idx_tmp >= hi_idx_tmp:
        raise ValueError(f"n_resamples B={B} too small to resolve alpha/2={alpha / 2:.4f} bootstrap tail (require B*alpha/2 >= 1 and distinct order-statistic indices)")
    rng = random.Random(int(seed if seed is not None else bcfg.get("seed", 0)))
    try:
        vals = [float(d) for d in deltas]
    except (TypeError, ValueError, OverflowError):
        raise ValueError("deltas must contain only finite numeric values")
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("deltas must all be finite (no NaN or infinity)")
    n = len(vals)
    if not n:
        return {"mean_delta": 0.0, "mean_delta_pp": 0.0, "lo": 0.0, "hi": 0.0, "ci": (0.0, 0.0),
                "lo_pp": 0.0, "hi_pp": 0.0, "ci_pp": (0.0, 0.0), "n_resamples": B}
    mean_d = sum(vals) / n
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    lo = means[min(B - 1, max(0, int(alpha / 2 * B)))]
    hi = means[min(B - 1, max(0, int((1 - alpha / 2) * B)))]
    return {"mean_delta": mean_d, "mean_delta_pp": mean_d * 100.0, "lo": lo, "hi": hi,
            "ci": (lo, hi), "lo_pp": lo * 100.0, "hi_pp": hi * 100.0,
            "ci_pp": (lo * 100.0, hi * 100.0), "n_resamples": B}


def paired_permutation_pvalue(deltas, n_permutations=10000, seed=0, alternative="two_sided"):
    """Direction-explicit paired sign-flip permutation p-value (stdlib only):
    greater/one_sided tests deltas > 0 (P(M_perm >= obs)); less tests deltas < 0 (P(M_perm <= obs)); two_sided |M_perm|>=|obs|."""
    if not _valid_pos_int(n_permutations):
        raise ValueError(f"n_permutations must be a positive finite integer, got {n_permutations!r}")
    P_n = int(n_permutations)
    alt = str(alternative).lower().replace("-", "_")
    if alt not in ("two_sided", "two", "greater", "one_sided", "one", "less"):
        raise ValueError(f"unsupported permutation alternative: {alternative}")
    try:
        vals = [float(d) for d in deltas]
    except (TypeError, ValueError, OverflowError):
        raise ValueError("deltas must contain only finite numeric values")
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("deltas must all be finite (no NaN or infinity)")
    n = len(vals)
    if not n:
        return 1.0
    rng = random.Random(seed)
    obs = sum(vals) / n
    count = 0
    for _ in range(P_n):
        m = sum(v if rng.random() < 0.5 else -v for v in vals) / n
        if alt in ("two_sided", "two"):
            if abs(m) >= abs(obs):
                count += 1
        elif alt in ("greater", "one_sided", "one"):
            if m >= obs:
                count += 1
        else:
            if m <= obs:
                count += 1
    return (count + 1) / (P_n + 1)




class ComparisonBudget:
    """Atomic persistent selection-comparison budget (winner's-curse cap per stage tag).
    - No configured path -> uses shared module-level _MEM_COUNTER guarded by process-wide threading.RLock (all instances share state).
    - File path -> read-fresh/check/increment + atomic os.replace temp write executed INSIDE an OS cross-process file lock
      (msvcrt.locking on Windows / fcntl.flock on POSIX) plus an in-process RLock (thread-safe AND process-safe; reloads fresh
      inside lock every call so stale in-memory state can never bypass the cap)."""
    _THREAD_LOCK = threading.RLock()

    def __init__(self, cfg, path=None):
        self.max = int(cfg["max_selection_comparisons"])
        try:
            self.lock_timeout_s = float(cfg.get("comparison_lock_timeout_s", 5.0))
            self.lock_poll_s = float(cfg.get("comparison_lock_poll_s", 0.05))
        except (TypeError, ValueError, OverflowError):
            raise ValueError("comparison lock timeout and poll interval must be finite numeric values")
        if not (math.isfinite(self.lock_timeout_s) and self.lock_timeout_s >= 0.0):
            raise ValueError(f"comparison_lock_timeout_s must be finite and >= 0, got {self.lock_timeout_s!r}")
        if not (math.isfinite(self.lock_poll_s) and self.lock_poll_s > 0.0):
            raise ValueError(f"comparison_lock_poll_s must be finite and > 0, got {self.lock_poll_s!r}")
        raw = path if path is not None else cfg.get("comparison_counter_path")
        self.path = ((Path(raw) if Path(raw).is_absolute() else (ROOT / Path(raw)))
                     if (raw is not None and str(raw).strip()) else None)
        if self.path is not None:
            self.path = self.path.resolve()
        self._data = self._load() if self.path is not None else _MEM_COUNTER

    @staticmethod
    def _check_data(data):
        if not isinstance(data, dict):
            raise ValueError("comparison budget counter JSON must be an object mapping stage tags to non-negative integers")
        for k, v in data.items():
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"comparison budget counter has invalid negative or non-integer count for {k!r}: {v!r}")

    def _load(self):
        if self.path is not None and self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._check_data(data)
            return data
        return {}

    def _atomic_write(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)

    def _save(self):
        if self.path is not None:
            self._atomic_write(self._data or {})

    def _acquire_os_lock(self, lf):
        fd = lf.fileno()
        deadline = time.monotonic() + self.lock_timeout_s
        is_nt = (os.name == "nt")
        if is_nt:
            import msvcrt
            lock_const, fn = msvcrt.LK_NBLCK, msvcrt.locking
        else:
            import fcntl
            lock_const, fn = (fcntl.LOCK_EX | fcntl.LOCK_NB), (lambda fd_v, flags: fcntl.flock(fd_v, flags))
        first = True
        while True:
            # Never attempt reacquisition once deadline has expired
            if not first and time.monotonic() >= deadline:
                raise TimeoutError("comparison budget lock acquisition timed out (fail closed)")
            first = False
            try:
                if is_nt:
                    lf.seek(0)
                    fn(fd, lock_const, 1)
                else:
                    fn(fd, lock_const)
                return True
            except OSError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("comparison budget lock acquisition timed out (fail closed)")
                # Sleep until the target monotonic instant so early OS sleep wakeups cannot trigger a post-deadline retry
                wake_target = min(deadline, time.monotonic() + self.lock_poll_s)
                while True:
                    rem_s = wake_target - time.monotonic()
                    if rem_s <= 0:
                        break
                    time.sleep(rem_s)

    def _release_os_lock(self, lf):
        try:
            fd = lf.fileno()
            if os.name == "nt":
                import msvcrt
                lf.seek(0)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass

    def allow(self, stage_tag):
        tag = str(stage_tag)
        if self.path is None:
            with self._THREAD_LOCK:
                cur = int(_MEM_COUNTER.get(tag, 0))
                if cur >= self.max:
                    self._data = _MEM_COUNTER
                    return False
                _MEM_COUNTER[tag] = cur + 1
                self._data = _MEM_COUNTER
                return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_file_p = str(self.path) + ".lock"
        with self._THREAD_LOCK:
            lf = open(lock_file_p, "a+b")
            locked = False
            try:
                self._acquire_os_lock(lf)
                locked = True
                data = self._load()  # FRESH read from disk INSIDE both locks (never stale self._data)
                cur = int(data.get(tag, 0))
                if cur >= self.max:
                    self._data = data
                    return False
                data[tag] = cur + 1
                self._atomic_write(data)
                self._data = data
                return True
            finally:
                try:
                    if locked:
                        self._release_os_lock(lf)
                finally:
                    lf.close()




def absolute_2pct_on_624(fail_or_runaway_count, n):
    """Absolute <2% check is ONLY certified by the caller on the full 624 battery."""
    return (isinstance(n, int) and not isinstance(n, bool) and n == 624
            and isinstance(fail_or_runaway_count, int) and not isinstance(fail_or_runaway_count, bool)
            and 0 <= fail_or_runaway_count <= 12)


def promotion_gate(cand, base, cfg, budget=None, stage_tag="dev160", n_resamples=None):
    """dev_160 promotion gate; returns {'pass', 'reasons', ...}, never raises on missing keys.

    Statistical branch (spec Helium v3.2):
      - binary 0/1 paired outcomes ONLY -> exact McNemar one-sided p < alpha
      - continuous avg@4 item-mean deltas -> paired bootstrap 95% CI lower bound > 0 pp AND
        delta >= min avg4_delta_pp, OR paired permutation p < permutation_alpha (positive mean)
      McNemar is NEVER applied to fractional avg@4 means.
    Runaway branch: relative reduction >= 50% vs control AND observed dev runaway <= 6%.
    """
    if not isinstance(cfg, dict):
        return {"pass": False, "reasons": ["FAIL cfg must be a mapping"]}
    if "promotion" in cfg and not isinstance(cfg["promotion"], dict):
        return {"pass": False, "reasons": [f"FAIL promotion config must be a mapping, got {type(cfg['promotion']).__name__}"]}
    if "bootstrap" in cfg and not isinstance(cfg["bootstrap"], dict):
        return {"pass": False, "reasons": [f"FAIL bootstrap config must be a mapping, got {type(cfg['bootstrap']).__name__}"]}
    pr = cfg["promotion"] if "promotion" in cfg else {}
    bs = cfg["bootstrap"] if "bootstrap" in cfg else {}
    reasons = []
    # Validate required metric keys and usable paired/scalar inputs BEFORE charging any persistent comparison budget
    missing = [f"{side}.runaway_rate" for side, d in (("cand", cand), ("base", base))
               if not isinstance(d, dict) or "runaway_rate" not in d]
    if missing:
        return {"pass": False, "reasons": [f"FAIL missing required metric keys: {', '.join(missing)}"]}
    if not (_valid_rate01(cand["runaway_rate"]) and _valid_rate01(base["runaway_rate"])):
        return {"pass": False, "reasons": ["FAIL runaway_rate must be finite numeric in [0, 1]"]}

    cand_items = cand.get("item_scores") if isinstance(cand, dict) else None
    base_items = base.get("item_scores") if isinstance(base, dict) else None
    if cand_items is None and base_items is None:
        cand_items = cand.get("avg4_scores") if isinstance(cand, dict) else None
        base_items = base.get("avg4_scores") if isinstance(base, dict) else None
    if cand_items is None and base_items is None:
        cand_items = cand.get("pass") if isinstance(cand, dict) else None
        base_items = base.get("pass") if isinstance(base, dict) else None

    try:
        raw_thr = {k: pr.get(k, dflt) for k, dflt in (
            ("mcnemar_alpha", 0.05), ("avg4_delta_pp", 4.0), ("bootstrap_ci_lower_gt", 0.0),
            ("permutation_alpha", 0.05), ("runaway_rel_reduction", 0.5), ("dev_runaway_max_rate", 0.06))}
        if any(isinstance(v, bool) for v in raw_thr.values()):
            raise ValueError("boolean promotion threshold rejected (must be real numeric)")
        cfg_nums = {k: float(v) for k, v in raw_thr.items()}
        if not all(math.isfinite(v) for v in cfg_nums.values()):
            raise ValueError("non-finite threshold")
        for ak in ("mcnemar_alpha", "permutation_alpha"):
            if not (0.0 < cfg_nums[ak] < 1.0):
                raise ValueError(f"{ak} must be strictly in (0, 1), got {cfg_nums[ak]}")
        _parse_alpha01(bs.get("ci_alpha", 0.05), "bootstrap.ci_alpha")
        # Semantic domain checks so thresholds cannot invert regression/runaway comparisons
        if cfg_nums["avg4_delta_pp"] < 0.0 or cfg_nums["bootstrap_ci_lower_gt"] < 0.0:
            raise ValueError("avg4_delta_pp and bootstrap_ci_lower_gt must be >= 0")
        if not (0.0 < cfg_nums["runaway_rel_reduction"] <= 1.0):
            raise ValueError("runaway_rel_reduction must be in (0, 1]")
        if not _valid_rate01(cfg_nums["dev_runaway_max_rate"]):
            raise ValueError("dev_runaway_max_rate must be in [0, 1]")
        seed_cfg = int(bs.get("seed", 0))
    except (TypeError, ValueError, OverflowError) as e:
        return {"pass": False, "reasons": [f"FAIL invalid promotion numeric config parameter: {e}"]}
    alpha = cfg_nums["mcnemar_alpha"]
    did_paired = False
    mc = None
    stat_mcn = False
    if isinstance(cand_items, list) and isinstance(base_items, list) and len(cand_items) == len(base_items) and cand_items:
        # Convert and validate paired deltas BEFORE budget charge so malformed ["bad"] lists never consume allowance then raise
        if not all(_valid_rate01(v) for v in (list(cand_items) + list(base_items))):
            return {"pass": False, "reasons": ["FAIL paired outcome scores must all be finite numeric in [0, 1]"]}
        try:
            deltas = [float(x) - float(y) for x, y in zip(cand_items, base_items)]
        except (TypeError, ValueError):
            return {"pass": False, "reasons": ["FAIL non-numeric paired outcome values"]}
        if not all(math.isfinite(d) for d in deltas):
            return {"pass": False, "reasons": ["FAIL non-finite paired deltas"]}
        eff_B = n_resamples if n_resamples is not None else bs.get("n_resamples", 10000)
        eff_P = pr.get("permutation_n", 10000)
        for nm, rv in (("n_resamples", eff_B), ("permutation_n", eff_P)):
            if not _valid_pos_int(rv):
                return {"pass": False, "reasons": [f"FAIL {nm} must be a positive finite integer"]}
        binary = _is_binary_seq(cand_items) and _is_binary_seq(base_items)
        try:
            boot = paired_bootstrap_ci(deltas, n_resamples=n_resamples, cfg=cfg)
        except (ValueError, TypeError, OverflowError) as _be:
            return {"pass": False, "reasons": [f"FAIL bootstrap resampling configuration invalid: {_be}"]}
        n_perm = int(pr.get("permutation_n", 10000))
        seed_p = seed_cfg
        perm_p = paired_permutation_pvalue(deltas, n_permutations=n_perm, seed=seed_p, alternative="greater")
        avg_delta_pp = boot["mean_delta_pp"]
        if binary:
            b_wins = sum(1 for x, y in zip(cand_items, base_items) if x == 1 and y == 0)
            c_wins = sum(1 for x, y in zip(cand_items, base_items) if x == 0 and y == 1)
            mc = mcnemar_exact(b_wins, c_wins)
            # Candidate-improvement tail PLUS explicit direction guard b_wins > c_wins (regression can never pass)
            stat_mcn = (b_wins > c_wins) and (mc["p_cand_greater"] < alpha)
        stat_avg = (avg_delta_pp >= cfg_nums["avg4_delta_pp"]
                    and boot["lo_pp"] > cfg_nums["bootstrap_ci_lower_gt"])
        perm_alpha = cfg_nums["permutation_alpha"]
        stat_perm = avg_delta_pp > 0 and perm_p < perm_alpha
        # Binary inputs MUST pass exact McNemar (stat_avg/stat_perm cannot substitute); continuous avg@4 uses bootstrap/permutation
        stat_ok = stat_mcn if binary else (stat_avg or stat_perm)
        reasons.append(f"{'OK' if stat_mcn else 'SKIP/FAIL'} mcnemar_binary={'yes' if binary else 'no'} p={mc['one_sided'] if mc else None}")
        reasons.append(f"{'OK' if stat_avg else 'FAIL'} avg4 delta={avg_delta_pp:+.2f}pp ci_lower={boot['lo_pp']:.2f}pp")
        reasons.append(f"{'OK' if stat_perm else 'FAIL'} permutation p={perm_p:.6f} < {perm_alpha}")
        ci_out = (round(boot["lo_pp"], 3), round(boot["hi_pp"], 3))
        did_paired = True
    else:
        # scalar summary fallback (no per-item paired vector supplied -> only runaway + missing stat noted)
        if "avg4_pass1" not in cand or "avg4_pass1" not in base:
            return {"pass": False, "reasons": ["FAIL missing required paired outcomes or avg4_pass1/item_scores"]}
        stat_ok = False
        if not (_valid_rate01(cand["avg4_pass1"]) and _valid_rate01(base["avg4_pass1"])):
            return {"pass": False, "reasons": ["FAIL avg4_pass1 must be finite numeric in [0, 1]"]}
        avg_delta_pp = (float(cand["avg4_pass1"]) - float(base["avg4_pass1"])) * 100.0
        perm_p = 1.0
        ci_out = None
        reasons.append("FAIL no paired per-item outcomes supplied for statistical comparison")

    rel = ((float(base["runaway_rate"]) - float(cand["runaway_rate"])) / float(base["runaway_rate"])
           if float(base["runaway_rate"]) else 0.0)
    need_red = cfg_nums["runaway_rel_reduction"]
    ok_red = float(base["runaway_rate"]) > 0 and rel >= need_red - 1e-12
    ok_abs = float(cand["runaway_rate"]) <= cfg_nums["dev_runaway_max_rate"] + 1e-12
    reasons.append(f"{'OK' if ok_red else 'FAIL'} runaway relative reduction={rel:.3f} >= {need_red}")
    reasons.append(f"{'OK' if ok_abs else 'FAIL'} dev runaway rate={cand['runaway_rate']:.4f} <= {cfg_nums['dev_runaway_max_rate']}")
    out = {"pass": bool(stat_ok and ok_red and ok_abs), "reasons": reasons,
           "mcnemar": mc, "avg4_delta_pp": avg_delta_pp, "bootstrap_ci_pp": ci_out,
           "permutation_p": perm_p, "runaway_rel_reduction": rel,
           "note": "absolute <2% is not certified on N=160; only the caller on full 624 (absolute_2pct_on_624)"}
    # Absolute LAST step: every validation, conversion and statistical computation already succeeded into `out` above
    if did_paired and budget is not None and not budget.allow(stage_tag):
        return {"pass": False, "reasons": [f"FAIL selection comparison budget exceeded for stage {stage_tag}"]}
    return out


def _score_of(entry):
    if isinstance(entry, bool):
        raise ValueError("boolean prompt score rejected")
    if isinstance(entry, (int, float)):
        raw_s, raw_p = entry, 0
    elif isinstance(entry, dict):
        raw_s = None
        for sk in ("avg4", "pass1", "avg4_pass1"):
            if sk in entry and entry[sk] is not None:
                raw_s = entry[sk]
                break
        if raw_s is None:
            raise ValueError("score mapping lacks a recognized non-null score key (avg4/pass1/avg4_pass1)")
        raw_p = entry.get("p95_tokens", 0)
    else:
        raise ValueError(f"unsupported score entry type: {type(entry).__name__}")
    if not _valid_rate01(raw_s) or not _valid_nonneg(raw_p):
        raise ValueError("score or p95_tokens fails raw-type domain validation")
    return float(raw_s), float(raw_p)


def select_prompt(scores, cfg, candidates=None):
    """scores: {name: {'pass1'|'avg4_pass1': frac, 'p95_tokens': n} or float}. candidates: {name: text|None}.
    Winner only if margin over runner-up >= selection_margin_pp else 'empty'; tie-break lower p95 tokens.
    Null candidates are never selected. Returns {'selected', 'prompt', 'margin_pp', 'reason'}."""
    if not isinstance(cfg, dict):
        return {"selected": "empty", "prompt": "", "margin_pp": 0.0,
                "reason": "FAIL cfg must be a mapping -> minimal/empty prompt"}
    texts = dict(cfg.get("system_prompt_candidates") or {})
    if candidates:
        texts.update(candidates)
    texts.setdefault("empty", "")
    valid = {}
    for k, v in scores.items():
        if k not in texts or texts[k] is None or v is None:
            continue
        try:
            sc_v, p95_v = _score_of(v)
        except Exception:
            continue
        if _valid_rate01(sc_v) and _valid_nonneg(p95_v):
            valid[k] = (sc_v, p95_v)
    raw_mgn = cfg.get("selection_margin_pp") if isinstance(cfg, dict) else None
    if not _valid_nonneg(raw_mgn):
        return {"selected": "empty", "prompt": texts.get("empty") or "", "margin_pp": 0.0,
                "reason": "FAIL invalid selection_margin_pp (must be finite non-boolean >= 0) -> minimal/empty prompt"}
    margin_need = float(raw_mgn)
    if not valid:
        return {"selected": "empty", "prompt": texts.get("empty") or "", "margin_pp": 0.0,
                "reason": "no valid candidates; minimal/empty prompt"}
    ranked = sorted(valid.items(), key=lambda kv: (-kv[1][0], kv[1][1]))
    top_name, (top_s, _) = ranked[0]
    if len(ranked) < 2:
        # Never fabricate a 0.0 runner-up: a single non-empty score has no measured margin -> fallback to minimal/empty prompt
        return {"selected": "empty", "prompt": texts.get("empty") or "", "margin_pp": 0.0,
                "reason": "fewer than two scored candidates; runner-up margin unmeasured -> minimal/empty prompt"}
    runner = ranked[1][1][0]
    margin_pp = (top_s - runner) * 100
    if margin_pp >= margin_need - 1e-9:
        return {"selected": top_name, "prompt": texts[top_name], "margin_pp": round(margin_pp, 3),
                "reason": f"margin {margin_pp:.2f}pp >= {margin_need}pp"}
    return {"selected": "empty", "prompt": texts.get("empty") or "", "margin_pp": round(margin_pp, 3),
            "reason": f"margin {margin_pp:.2f}pp < {margin_need}pp; select minimal/empty prompt"}


def select_system_prompt(candidate_scores, cfg=None, candidates=None):
    """3-candidate {empty, h4_hel_prim, h5_c5prompt} selector (avg@4 mean pass@1 + optional p95_tokens)."""
    return select_prompt(candidate_scores, (load_config() if cfg is None else cfg), candidates=candidates)


def _selftest():
    cfg = load_config()
    fails = []
    n = 0

    def ck(cond, msg):
        nonlocal n
        n += 1
        if not cond:
            fails.append(msg)
    recs = [{"passed": True, "tokens": 100, "answer": "a"},
            {"passed": False, "tokens": 8192, "answer": "b", "veto": True},
            {"passed": False, "tokens": 50, "answer": "   "},
            {"passed": True, "tokens": 9000, "answer": "ok"}]
    m = compute_metrics(recs, cfg)
    ck(abs(m["pass1"] - 0.5) < 1e-9, "pass1")
    ck(abs(m["runaway_rate"] - 0.75) < 1e-9, "runaway tokens>=8192 OR empty answer")
    ck(abs(m["veto_failure"] - 0.25) < 1e-9, "veto rate")
    ck(m["p95_tokens"] == 9000, "p95 tokens")
    mc = mcnemar_exact(0, 5)
    ck(abs(mc["p_cand_less"] - 1 / 32) < 1e-12 and abs(mc["one_sided"] - 1.0) < 1e-12 and abs(mc["two_sided"] - 2 / 32) < 1e-12, "mcnemar exact direction b0 c5 (one_sided=improvement tail=1.0)")
    pm = paired_mcnemar([1] * 20, [0] * 20)
    ck(abs(pm["one_sided"] - 0.5 ** 20) < 1e-15, "paired mcnemar b20")
    g = gate_decision({"pass1": 0.6, "runaway_rate": 0.02, "veto_failure": 0, "p95_tokens": 500},
                      {"pass1": 0.5, "runaway_rate": 0.1, "veto_failure": 0.01, "p95_tokens": 900}, cfg)
    g2 = gate_decision({"pass1": 0.4, "runaway_rate": 0.3, "veto_failure": 0.2, "p95_tokens": 9999},
                       {"pass1": 0.5, "runaway_rate": 0.1, "veto_failure": 0.01, "p95_tokens": 900}, cfg)
    ck(g["pass"] and not g2["pass"] and len(g2["reasons"]) == 4 and any("FAIL" in r for r in g2["reasons"]), "gate reasons")
    cal = calibration_check({s: 0.5 for s in "ABCDEFGH"}, {s: 0.52 for s in "ABCDEFGH"}, cfg)
    cal_bad = calibration_check(dict({s: 0.5 for s in "ABCDEFGH"}, C=0.2), {s: 0.5 for s in "ABCDEFGH"}, cfg)
    ck(cal["pass"] and not cal_bad["pass"] and cal_bad["miscalibration_report"], "calibration pass/report")
    loop_txt = " ".join(["alpha beta gamma delta epsilon zeta eta theta"] * 4)
    ck(ngram_loop(loop_txt, 8, 4) and not ngram_loop("one two three four five six seven eight", 8, 4), "ngram loop")
    rt = [{"passed": True, "tokens": 5000, "answer": "x", "text": loop_txt},
          {"passed": False, "tokens": 8192, "answer": "", "text": "clean text here"}]
    tracks = all_tracks({"routine_unbudgeted": rt, "promotion_unbudgeted": rt, "user_budget_2048": rt}, cfg)
    ck(tracks["routine_unbudgeted"]["max_tokens"] == 8192 and tracks["promotion_unbudgeted"]["max_tokens"] == 16384
       and tracks["user_budget_2048"]["reasoning_budget"] == 2048, "three tracks separate caps/budgets")
    ck(tracks["routine_unbudgeted"]["ngram_loop_rate"] == 0.5 and tracks["routine_unbudgeted"]["gt4k_rate"] == 1.0
       and tracks["routine_unbudgeted"]["gte8k_hit_rate"] == 0.5 and tracks["routine_unbudgeted"]["empty_final_rate"] == 0.5,
       "routine track rates")
    rolls = [[{"passed": True, "tokens": 100, "answer": "a"}] * 4 for _ in range(160)]
    a4 = avg_at_k(rolls, cfg)
    ck(a4["n_rollouts"] == 640 and a4["mean_pass1"] == 1.0 and abs(a4["temp"] - 0.7) < 1e-9, "avg@4 640 rollouts")
    cand = {"pass": [1] * 40 + [0] * 120, "runaway_rate": 0.02, "avg4_pass1": 0.6}
    base = {"pass": [0] * 40 + [1] * 5 + [0] * 115, "runaway_rate": 0.06, "avg4_pass1": 0.3}
    pg = promotion_gate(cand, base, cfg)
    ck(pg["pass"] and pg["mcnemar"]["one_sided"] < 0.05, "promotion gate pass branch")
    cand_bad = {"pass": [1] * 40 + [0] * 120, "runaway_rate": 0.05, "avg4_pass1": 0.6}
    pg_bad = promotion_gate(cand_bad, base, cfg)
    ck(not pg_bad["pass"] and pg_bad["mcnemar"]["one_sided"] < 0.05, "promotion gate fails on runaway reduction/abs")
    ck(not absolute_2pct_on_624(12, 160) and absolute_2pct_on_624(12, 624) and not absolute_2pct_on_624(13, 624),
       "absolute 2% only on 624")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        b = ComparisonBudget(cfg, path=str(Path(tmp) / "cnt.json"))
        oks = [b.allow("s1") for _ in range(12)]
        ck(all(oks) and not b.allow("s1") and b.allow("s2"), "comparison budget 12 per stage tag")
        b2 = ComparisonBudget(cfg, path=str(Path(tmp) / "cnt.json"))
        ck(not b2.allow("s1"), "comparison budget persists across instances")
    sc = {"empty": {"pass1": 0.50, "p95_tokens": 900}, "h4_hel_prim": {"pass1": 0.60, "p95_tokens": 800},
          "h5_c5prompt": {"pass1": 0.57, "p95_tokens": 700}}
    sp = select_prompt(sc, cfg, {"h4_hel_prim": "H4", "h5_c5prompt": "H5"})
    sp_null = select_prompt(sc, cfg, {"empty": "", "h4_hel_prim": None, "h5_c5prompt": None})
    sp_tie = select_prompt({"empty": {"pass1": 0.5, "p95_tokens": 900},
                            "h4_hel_prim": {"pass1": 0.5, "p95_tokens": 500}}, cfg, {"h4_hel_prim": "H4"})
    sp_small = select_prompt({"empty": {"pass1": 0.5}, "h4_hel_prim": {"pass1": 0.52}}, cfg, {"h4_hel_prim": "H4"})
    ck(sp["selected"] == "h4_hel_prim" and sp["prompt"] == "H4", "selection margin winner")
    ck(sp_null["selected"] == "empty" and sp_small["selected"] == "empty", "null never selected / small margin -> empty")
    ck(sp_tie["selected"] == "empty", "tie-break lower p95 tokens but margin 0 -> empty fallback")
    print(f"dev160_eval selftest: {n - len(fails)}/{n} checks passed")
    for f in fails:
        print("FAIL:", f)
    return 1 if fails else 0


def main(argv=None):
    import sys
    if "--selftest" in list(sys.argv[1:] if argv is None else argv):
        return _selftest()
    print("usage: python -m ops.dev160_eval --selftest")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
