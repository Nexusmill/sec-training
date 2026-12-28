"""RFT / STaR filter, dual-bucket anti-loop DPO builder and assistant-only masks.

Pure stdlib. CLI:
    python scripts/build_rft_and_dpo.py --config config/rft_dpo.json \
        --input-jsonl rollouts.jsonl --out-dir out/

Repeated 8-gram metric is `verifiers.repeated_ngram_count`: extra occurrences beyond
each distinct 8-word ngram's first occurrence (so max=3 allows 3 repeats, rejects >=4).
Overlong rows (len(input_ids) > maxlen) are dropped whole and counted in dropped_overlong.
"""

import argparse
import hashlib
import json
import math
import random
import re
import sys
import zlib
from collections import Counter
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "ops"))
import verifiers  # noqa: E402

DEFAULT_CONFIG_PATH = _REPO_ROOT / "config" / "rft_dpo.json"
_LABEL_IGNORE = -100


def load_config(path=None):
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def prompt_sha256(prompt):
    return hashlib.sha256(str(prompt).encode("utf-8")).hexdigest()


def first_token_divergence_index(chosen_ids, rejected_ids):
    """Index of first differing token (or length of common prefix when one is a prefix)."""
    limit = min(len(chosen_ids), len(rejected_ids))
    for i in range(limit):
        if chosen_ids[i] != rejected_ids[i]:
            return i
    return limit


def average_logp(logprobs, mask):
    """Length-normalized average logp over mask==1 positions, or None when unavailable/uncomputable.

    Returns None when logprobs is None or mask selects zero positions (never fabricates 0.0 logp).
    Raises ValueError on non-sequence input, length mismatch, non-numeric or non-finite values.
    """
    if logprobs is None:
        return None
    if not isinstance(logprobs, (list, tuple)) or not isinstance(mask, (list, tuple)):
        raise ValueError("logprobs and mask must be sequences")
    if len(logprobs) != len(mask):
        raise ValueError(f"average_logp length mismatch: {len(logprobs)} != {len(mask)}")
    for x in logprobs:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError(f"non-numeric or non-finite logprob element {x!r}")
        try:
            fx = float(x)
        except (OverflowError, ValueError, TypeError):
            raise ValueError(f"non-numeric or non-finite logprob element {x!r}") from None
        if not math.isfinite(fx):
            raise ValueError(f"non-numeric or non-finite logprob element {x!r}")
    for m in mask:
        if not isinstance(m, (int, float)) or m not in (0, 1):
            raise ValueError(f"non-binary or non-finite mask element {m!r}")
    vals = [float(lp) for lp, m in zip(logprobs, mask) if m == 1]
    if not vals:
        return None
    try:
        avg = math.fsum(vals) / len(vals)
    except OverflowError:
        raise ValueError("average_logp sum overflowed finite float range") from None
    if not math.isfinite(avg):
        raise ValueError("average_logp non-finite result")
    return avg










def build_bucket_b_masks(chosen_ids, rejected_ids, t_loop_onset, max_prefix_cap=None,
                         config=None, rejected_truncated=True, chosen_labels=None, rejected_labels=None):
    """Helium D5 symmetric-prefix DPO masks + full-chosen RPO NLL anchor mask.

    Positions [0..t_div-1] are always prefix-masked (0). When label arrays are supplied
    (assistant-only labels where non-assistant tokens are -100), DPO supervision positions
    are ALSO restricted to non--100 supervised positions so user/tool tokens are never
    supervised by DPO. chosen_rpo_mask supervises all non--100 chosen positions (full chosen).
    Raises ValueError on label length mismatch or any all-zero mask.
    """
    cfg = (config or verifiers.load_default_config())["dpo"]
    cap = int(max_prefix_cap if max_prefix_cap is not None else cfg["max_prefix_cap"])
    n_c, n_r = len(chosen_ids), len(rejected_ids)
    if chosen_labels is not None and len(chosen_labels) != n_c:
        raise ValueError(f"chosen_labels length {len(chosen_labels)} != chosen_ids length {n_c}")
    if rejected_labels is not None and len(rejected_labels) != n_r:
        raise ValueError(f"rejected_labels length {len(rejected_labels)} != rejected_ids length {n_r}")
    t_div = min(first_token_divergence_index(chosen_ids, rejected_ids), int(t_loop_onset), cap)
    t_div = max(0, min(t_div, n_c, n_r))
    if chosen_labels is None:
        chosen_dpo_mask = [0] * t_div + [1] * (n_c - t_div)
    else:
        chosen_dpo_mask = [1 if (i >= t_div and chosen_labels[i] != _LABEL_IGNORE) else 0 for i in range(n_c)]
    if rejected_labels is None:
        rejected_dpo_mask = [0] * t_div + [1] * (n_r - t_div)
    else:
        rejected_dpo_mask = [1 if (i >= t_div and rejected_labels[i] != _LABEL_IGNORE) else 0 for i in range(n_r)]
    if rejected_truncated and rejected_dpo_mask:
        rejected_dpo_mask[-1] = 0
    if not any(chosen_dpo_mask) or not any(rejected_dpo_mask):
        raise ValueError("bucket-B masks would leave a side with zero supervised DPO tokens (refused)")
    if chosen_labels is not None:
        chosen_rpo_mask = [0 if lbl == _LABEL_IGNORE else 1 for lbl in chosen_labels]
    else:
        chosen_rpo_mask = [1] * n_c
    if not any(chosen_rpo_mask):
        raise ValueError("bucket-B RPO anchor mask would have zero supervised tokens (refused)")
    return {
        "chosen_dpo_mask": chosen_dpo_mask,
        "rejected_dpo_mask": rejected_dpo_mask,
        "chosen_rpo_mask": chosen_rpo_mask,
        "t_div": t_div,
    }








def _encode_text(text, tokenizer):
    if tokenizer is None:
        return [ord(c) for c in text]
    out = tokenizer(text)
    if isinstance(out, dict):
        return list(out["input_ids"])
    if hasattr(out, "input_ids"):
        return list(out.input_ids)
    return list(out)


def _expand_spans(n_tokens, spans):
    roles = ["user"] * n_tokens
    for sp in spans:
        if isinstance(sp, dict):
            s, e, r = sp["start"], sp["end"], sp["role"]
        else:
            s, e, r = sp[0], sp[1], sp[2]
        for i in range(max(0, s), min(n_tokens, e)):
            roles[i] = r
    return roles


def _roles_to_labels(input_ids, token_roles, assistant_role="assistant"):
    if len(input_ids) != len(token_roles):
        raise ValueError(f"input_ids length {len(input_ids)} != token_roles length {len(token_roles)}")
    if any(isinstance(tid, bool) or not isinstance(tid, int) for tid in input_ids):
        raise ValueError("token IDs must be non-boolean integers")
    return [tid if role == assistant_role else _LABEL_IGNORE
            for tid, role in zip(input_ids, token_roles)]




def assistant_label_mask(segments_or_ids, roles=None, tokenizer=None,
                         assistant_role="assistant", maxlen=None):
    """Return per-token labels (or None for whole-row drop when overlong or roles length mismatched)."""
    input_ids, token_roles = [], []
    if isinstance(segments_or_ids, tuple) and len(segments_or_ids) == 2:
        input_ids = list(segments_or_ids[0])
        token_roles = list(segments_or_ids[1]) if segments_or_ids[1] is not None else []
    elif isinstance(segments_or_ids, dict):
        if "input_ids" in segments_or_ids:
            input_ids = list(segments_or_ids["input_ids"])
            if "roles" in segments_or_ids:
                token_roles = list(segments_or_ids["roles"])
            elif "spans" in segments_or_ids:
                token_roles = _expand_spans(len(input_ids), segments_or_ids["spans"])
            elif roles is not None:
                token_roles = list(roles)
            else:
                # Explicit dict input_ids with neither roles, spans nor external roles has no role evidence -> drop row
                return None
        elif "messages" in segments_or_ids:
            return assistant_label_mask(segments_or_ids["messages"], roles, tokenizer, assistant_role, maxlen)
        else:
            input_ids = []
            token_roles = []
    elif isinstance(segments_or_ids, list) and segments_or_ids and isinstance(segments_or_ids[0], dict):
        for seg in segments_or_ids:
            seg_role = seg.get("role", "user")
            if "input_ids" in seg:
                seg_ids = list(seg["input_ids"])
                input_ids.extend(seg_ids)
                token_roles.extend([seg_role] * len(seg_ids))
            else:
                content = str(seg.get("content", ""))
                parts = re.split(r"(<tool_response>.*?</tool_response>)", content, flags=re.S)
                for part in parts:
                    if not part:
                        continue
                    p_role = "tool_response" if part.startswith("<tool_response>") else seg_role
                    p_ids = _encode_text(part, tokenizer)
                    input_ids.extend(p_ids)
                    token_roles.extend([p_role] * len(p_ids))
    else:
        input_ids = list(segments_or_ids or [])
        if roles is None:
            return None
        token_roles = list(roles)
    if roles is not None and isinstance(segments_or_ids, dict) and "input_ids" in segments_or_ids and "roles" not in segments_or_ids and "spans" not in segments_or_ids:
        token_roles = list(roles)
    if len(token_roles) != len(input_ids):
        return None
    if maxlen is not None and len(input_ids) > int(maxlen):
        return None
    try:
        return _roles_to_labels(input_ids, token_roles, assistant_role)
    except ValueError:
        return None




def build_masked_sft_row(input_ids, roles, maxlen):
    """Build pre-tokenized {input_ids, labels} row or drop whole row with explicit drop_reason."""
    ids = list(input_ids)
    rlist = list(roles) if roles is not None else []
    if maxlen is not None and len(ids) > int(maxlen):
        return {"input_ids": [], "labels": [], "dropped": True, "drop_reason": "overlong", "original_length": len(ids)}
    if len(rlist) != len(ids):
        return {"input_ids": [], "labels": [], "dropped": True, "drop_reason": "role_mismatch", "original_length": len(ids)}
    if any(isinstance(tid, bool) or not isinstance(tid, int) for tid in ids):
        return {"input_ids": [], "labels": [], "dropped": True, "drop_reason": "invalid_token_ids", "original_length": len(ids)}
    labels = _roles_to_labels(ids, rlist)
    if not any(l != _LABEL_IGNORE for l in labels):
        return {"input_ids": [], "labels": [], "dropped": True, "drop_reason": "zero_supervision", "original_length": len(ids)}
    return {"input_ids": ids, "labels": labels, "dropped": False}






def filter_sft_rows(rows, maxlen):
    """Apply assistant-only masking and drop overlong/misaligned rows whole; accurate drop-reason stats."""
    kept = []
    dropped_overlong = 0
    dropped_role_mismatch = 0
    for row in rows:
        if not isinstance(row, dict) or "input_ids" not in row or "roles" not in row:
            dropped_role_mismatch += 1
            continue
        out = build_masked_sft_row(row.get("input_ids") or [], row.get("roles"), maxlen)
        if out["dropped"]:
            if out.get("drop_reason") == "role_mismatch":
                dropped_role_mismatch += 1
            elif out.get("drop_reason") == "overlong":
                dropped_overlong += 1
        else:
            kept.append(out)
    return kept, {"dropped_overlong": dropped_overlong, "dropped_role_mismatch": dropped_role_mismatch}




def sample_system_prompt(config, rng=None):
    """Seeded deterministic system-prompt dropout sample -> (variant_name, system_text)."""
    rng = rng or random.Random(int(config["prompt_dropout"].get("seed", config["rft"].get("seed", 0))))
    weights = config["prompt_dropout"]["weights"]
    strings = config["prompt_dropout"]["strings"]
    total = sum(float(w) for w in weights.values())
    draw = rng.random() * total
    acc = 0.0
    chosen_key = next(iter(weights))
    for key, w in weights.items():
        acc += float(w)
        if draw < acc:
            chosen_key = key
            break
    return chosen_key, strings[chosen_key]


def plan_prompt_dropout(config, n, seed=None):
    """Deterministic prompt-dropout plan of n entries [{variant, system}] from config weights."""
    base_seed = int(config["rft"].get("seed", 0)) if seed is None else int(seed)
    rng = random.Random(base_seed)
    return [{"variant": k, "system": s} for k, s in (sample_system_prompt(config, rng) for _ in range(int(n)))]


def _rollout_text(r):
    if isinstance(r, str):
        return r
    return str(r.get("text") or r.get("completion") or r.get("response") or r.get("output") or "")


def _has_lone_surrogate(value):
    return isinstance(value, str) and any(0xD800 <= ord(ch) <= 0xDFFF for ch in value)


def _word_ids(text):
    """Deterministic word-token integer IDs for text-only rollouts (word units consistent with 8-gram checks)."""
    s = str(text)
    if _has_lone_surrogate(s):
        raise ValueError("lone surrogate cannot encode as UTF-8")
    return [zlib.crc32(w.encode("utf-8")) & 0x7FFFFFFF for w in s.split()]


def _rollout_ids(r):
    if isinstance(r, dict) and r.get("input_ids") is not None:
        ids = r.get("input_ids")
        if not isinstance(ids, list):
            raise ValueError("rollout input_ids must be a list of integers")
        if not all(isinstance(x, int) and not isinstance(x, bool) for x in ids):
            raise ValueError("input_ids must contain only non-boolean integers")
        return list(ids)
    if isinstance(r, dict) and r.get("tokens") is not None:
        toks = r.get("tokens")
        if not isinstance(toks, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in toks):
            raise ValueError("rollout tokens must be a list of non-boolean integers")
        return list(toks)
    return _word_ids(_rollout_text(r))








def _token_count(r, text):
    return len(_rollout_ids(r))








def _row_overlong(r, text, maxlen):
    return len(_rollout_ids(r)) > int(maxlen)








def _is_vetoed(r):
    return bool(isinstance(r, dict) and (r.get("veto") or r.get("vetoed") or r.get("veto_flags")))


def _eos_complete(r):
    if not isinstance(r, dict):
        return True
    if r.get("truncated") or r.get("eos") is False:
        return False
    return r.get("finish_reason", "stop") in ("stop", "eos", None)


def _trace_clean_complete(text, r):
    return (verifiers.has_closed_think(text)
            and bool(verifiers.extract_final_answer(text))
            and _eos_complete(r))


def _rollout_roles(r, text):
    if isinstance(r, dict) and r.get("roles") is not None:
        if not isinstance(r["roles"], list):
            raise ValueError("rollout roles must be a list of strings")
        return list(r["roles"])
    # Explicit pretokenized IDs without role evidence are never manufactured as all-assistant.
    if isinstance(r, dict) and (r.get("input_ids") is not None or r.get("tokens") is not None):
        raise ValueError("pretokenized rollout lacks explicit roles; refusing to fabricate assistant ownership")
    return ["assistant"] * len(_rollout_ids(r))








def select_rft_for_prompt(prompt, rollouts, verifier_spec, config, rng=None):
    """Filter clean verified passes for one prompt; malformed token-ID shapes drop whole row cleanly."""
    cfg_r = config["rft"]
    maxlen = cfg_r["maxlen"]
    evaluated = []
    n_pass = 0
    dropped_overlong = 0
    reason_counts = Counter()
    for idx, r in enumerate(rollouts or []):
        text = _rollout_text(r)
        if _has_lone_surrogate(text):
            continue
        passed, reason = verifiers.run_verifier(verifier_spec, text, config)
        reason_counts[reason] += 1
        try:
            ids_r = _rollout_ids(r)
            ids_ok = True
        except ValueError:
            ids_r = []
            ids_ok = False
        n_tok = len(ids_r)
        is_overlong = (n_tok > int(maxlen)) if ids_ok else False
        if is_overlong:
            dropped_overlong += 1
        try:
            _rl = _rollout_roles(r, text)
        except ValueError:
            _rl = None
        roles_ok = ids_ok and (_rl is not None and len(_rl) == len(ids_r))
        base_clean = (ids_ok and passed and not is_overlong and roles_ok and not _is_vetoed(r)
                      and _trace_clean_complete(text, r)
                      and verifiers.repeated_ngram_count(ids_r, n=8) <= int(cfg_r["max_repeated_8grams"]))
        labels_r = assistant_label_mask({"input_ids": ids_r, "roles": _rl}) if base_clean else None
        sup_ok = labels_r is not None and any(l != _LABEL_IGNORE for l in labels_r)
        clean = base_clean and sup_ok
        if passed:
            n_pass += 1
        evaluated.append({"idx": idx, "r": r, "text": text, "passed": passed,
                          "reason": reason, "n_tok": n_tok, "clean": clean, "ids": ids_r,
                          "labels": labels_r})
    k = len(rollouts or [])
    pass_at_k = (n_pass / k) if k else 0.0
    clean_passes = sorted([e for e in evaluated if e["clean"]], key=lambda e: (e["n_tok"], e["idx"]))
    chosen = []
    if clean_passes:
        chosen.append(clean_passes[0])
        if (pass_at_k <= float(cfg_r["pass_at_k_threshold"])
                and cfg_r.get("keep_second_on_low_pass", True) and len(clean_passes) > 1):
            chosen.append(clean_passes[1])
    rng = rng if rng is not None else random.Random(int(cfg_r.get("seed", 0)))
    rows = []
    for e in chosen:
        _, sys_prompt = sample_system_prompt(config, rng)
        row = {
            "prompt": prompt,
            "system": sys_prompt,
            "response": e["text"],
            "prompt_hash": prompt_sha256(prompt),
            "pass_at_k": pass_at_k,
            "completion_tokens": e["n_tok"],
            "verifier_reason": e["reason"],
            "replay": False,
        }
        ids = e["ids"]
        labels = e.get("labels")
        if labels is None or not any(l != _LABEL_IGNORE for l in labels):
            continue
        row["input_ids"] = ids
        row["labels"] = labels
        rows.append(row)
    info = {
        "prompt_hash": prompt_sha256(prompt),
        "pass_at_k": pass_at_k,
        "k": k,
        "n_pass": n_pass,
        "dropped_overlong": dropped_overlong,
        "verifier_reason": chosen[0]["reason"] if chosen else (evaluated[0]["reason"] if evaluated else "no rollouts"),
        "reason_counts": dict(reason_counts),
    }
    return rows, info






def _normalize_replay_row(row, prompt_default=""):
    if isinstance(row, str):
        out = {"prompt": prompt_default, "response": row, "replay": True}
    else:
        out = dict(row)
        out["replay"] = True
        if not out.get("prompt"):
            out["prompt"] = prompt_default
        if "response" not in out and "completion" in out:
            out["response"] = out["completion"]
    out["response"] = str(out.get("response") or "")
    if not isinstance(out.get("prompt"), str) or not out["prompt"].strip() or _has_lone_surrogate(out["prompt"]):
        return None
    if _has_lone_surrogate(out["response"]):
        return None
    if "system" in out and (not isinstance(out["system"], str) or _has_lone_surrogate(out["system"])):
        return None
    has_explicit_ids = isinstance(row, dict) and (row.get("input_ids") is not None or row.get("tokens") is not None)
    try:
        ids = _rollout_ids(out) if has_explicit_ids else _word_ids(out["response"])
    except (ValueError, UnicodeEncodeError):
        return None
    roles = out.get("roles")
    if roles is not None:
        if not isinstance(roles, list) or len(roles) != len(ids):
            return None
        labels = assistant_label_mask({"input_ids": ids, "roles": roles})
        if labels is None or not any(l != _LABEL_IGNORE for l in labels):
            return None
    elif has_explicit_ids:
        return None
    else:
        labels = list(ids)
    if labels is None or not labels:
        return None
    out["input_ids"] = ids
    out["labels"] = labels
    out.setdefault("system", "")
    out["completion_tokens"] = len(ids)
    # Allowlist output fields so arbitrary input keys (e.g. non-finite NaN extras) never reach strict JSON serialization
    out = {k: out[k] for k in ("prompt", "response", "replay", "input_ids", "labels", "system", "completion_tokens") if k in out}
    return out




def build_rft_dataset(groups, config, replay_rows=None):
    """Run RFT selection across groups and mix curated replay rows to config fraction within replay_tolerance.

    Searches integer n_rep including 0 (valid zero-replay mixes when target <= tolerance), and for
    zero new rows considers both all-replay (1.0) and zero-replay (0.0) candidates. Verifies final
    abs(actual_frac - fraction) <= replay_tolerance or raises ValueError on genuinely unattainable mixes.
    """
    cfg_r = config["rft"]
    fraction = float(cfg_r["replay_fraction"])
    if not (0.0 <= fraction <= 1.0):
        raise ValueError(f"rft.replay_fraction must be in [0, 1], got {fraction!r}")
    tol = float(cfg_r.get("replay_tolerance", 0.02))
    new_rows = []
    replay_pool = []
    for x in (replay_rows or []):
        nr = _normalize_replay_row(x)
        if nr is not None:
            replay_pool.append(nr)
    prompt_summaries = []
    total_dropped = 0
    reason_totals = Counter()
    drop_rng = random.Random(int(cfg_r.get("seed", 0)))
    for g in groups:
        if _has_lone_surrogate(g.get("prompt")):
            continue
        prompt = str(g.get("prompt", ""))
        r_rows, info = select_rft_for_prompt(prompt, g.get("rollouts", []), g.get("verifier", {}), config, rng=drop_rng)
        new_rows.extend(r_rows)
        total_dropped += info["dropped_overlong"]
        reason_totals.update(info["reason_counts"])
        prompt_summaries.append({k: v for k, v in info.items() if k != "reason_counts"})
        for rp in g.get("replay") or []:
            nr = _normalize_replay_row(rp, prompt)
            if nr is not None:
                replay_pool.append(nr)
    maxlen_r = int(cfg_r.get("maxlen") or 0)
    kept_pool = []
    for rp in replay_pool:
        if maxlen_r > 0 and len(rp.get("input_ids") or []) > maxlen_r:
            total_dropped += 1
            continue
        if rp.get("labels"):
            kept_pool.append(rp)
    replay_pool = kept_pool
    new_rows_out = new_rows
    n_rep = 0
    if fraction >= 1.0:
        if not replay_pool:
            raise ValueError("replay_fraction=1.0 requires a non-empty replay pool")
        n_rep = max(1, len(new_rows))
        new_rows_out = []
    elif not new_rows:
        # Zero new rows: choose all-replay (actual 1.0) vs zero-replay (actual 0.0) by closer target
        if fraction > 0.5 and replay_pool:
            n_rep = max(1, len(replay_pool))
            new_rows_out = []
        else:
            n_rep = 0
    elif fraction > 0.0 and replay_pool:
        cont = (fraction / (1.0 - fraction)) * len(new_rows)
        lo_c = max(0, int(cont) - 3)
        hi_c = max(lo_c, int(cont) + 4)
        cands = list(range(lo_c, hi_c + 1)) + [max(0, int(round(cont))), 0]
        best = None
        best_err = None
        for nr in sorted(set(cands)):
            err = abs((nr / (len(new_rows) + nr)) - fraction)
            if best_err is None or err < best_err - 1e-12 or (abs(err - best_err) <= 1e-12 and nr < best):
                best = nr
                best_err = err
        n_rep = best
    else:
        n_rep = 0
    if n_rep > 0 and not replay_pool:
        n_rep = 0
    if n_rep == 0 and fraction >= 1.0:
        raise ValueError("replay_fraction=1.0 unattainable without replay pool")
    mixed_replay = [dict(replay_pool[i % len(replay_pool)], replay=True) for i in range(n_rep)] if n_rep > 0 and replay_pool else []
    if n_rep == 0 and fraction >= 1.0:
        raise ValueError("replay_fraction=1.0 unattainable")
    total = len(new_rows_out) + len(mixed_replay)
    actual_frac = (len(mixed_replay) / total) if total else 0.0
    if fraction == 1.0 and (not mixed_replay or actual_frac != 1.0):
        raise ValueError("replay_fraction=1.0 requested but mix is not all-replay")
    if abs(actual_frac - fraction) > tol:
        raise ValueError(f"replay_fraction target {fraction} with tolerance {tol} is unattainable on this batch "
                         f"(best achievable actual={actual_frac:.4f} with new={len(new_rows_out)}, replay={len(mixed_replay)})")
    combined = new_rows_out + mixed_replay
    rng = random.Random(int(cfg_r.get("seed", 0)) + 1)
    rng.shuffle(combined)
    n_rep_actual = sum(1 for x in combined if x.get("replay"))
    stats = {
        "dropped_overlong": total_dropped,
        "replay_count": n_rep_actual,
        "rft_new_count": len(new_rows_out),
        "replay_fraction": actual_frac,
        "prompt_summaries": prompt_summaries,
        "reason_counts": dict(reason_totals),
    }
    return combined, stats








def _is_runaway_negative(text, r, n_tok, dcfg, rcfg):
    try:
        ids_r = _rollout_ids(r)
    except ValueError:
        return True
    if verifiers.repeated_ngram_count(ids_r, n=8) >= int(dcfg["runaway_min_repeated_8grams"]):
        return True
    if not verifiers.extract_final_answer(text):
        return True
    return n_tok >= int(dcfg["runaway_min_tokens"])




def _make_dpo_pair(prompt, chosen_eval, rej_eval, pass_at_k, bucket, config):
    dcfg = config["dpo"]
    c, rj = chosen_eval["r"], rej_eval["r"]
    pair = {
        "prompt": prompt,
        "chosen": chosen_eval["text"],
        "rejected": rej_eval["text"],
        "bucket": bucket,
        "prompt_hash": prompt_sha256(prompt),
        "pass_at_k": pass_at_k,
        "verifier_reason": rej_eval["reason"],
        "chosen_tokens": chosen_eval["n_tok"],
        "rejected_tokens": rej_eval["n_tok"],
        "rpo_alpha": dcfg["rpo_alpha"],
    }
    try:
        c_ids = _rollout_ids(c)
        r_ids = _rollout_ids(rj)
    except ValueError:
        return None
    if c_ids == r_ids:
        return None
    if bucket == "A":
        ratio = float(dcfg["length_match_ratio"])
        if abs(len(r_ids) - len(c_ids)) / max(1, len(c_ids)) > ratio:
            return None
    if bucket == "B":
        rcfg = config["rft"]
        t_loop = verifiers.loop_onset_token_index(r_ids, n=8, max_repeats=int(rcfg["max_repeated_8grams"]))
        c_roles = _rollout_roles(c, chosen_eval["text"])
        r_roles = _rollout_roles(rj, rej_eval["text"])
        if len(c_roles) != len(c_ids) or len(r_roles) != len(r_ids):
            return None
        try:
            chosen_labels = _roles_to_labels(c_ids, c_roles)
            rejected_labels = _roles_to_labels(r_ids, r_roles)
            masks = build_bucket_b_masks(
                c_ids, r_ids, t_loop,
                max_prefix_cap=int(dcfg["max_prefix_cap"]),
                config=config,
                rejected_truncated=not _eos_complete(rj),
                chosen_labels=chosen_labels,
                rejected_labels=rejected_labels,
            )
            lp_c = c.get("logprobs") if isinstance(c, dict) else None
            lp_r = rj.get("logprobs") if isinstance(rj, dict) else None
            pair["avg_logp"] = {
                "chosen_dpo": average_logp(lp_c, masks["chosen_dpo_mask"]),
                "rejected_dpo": average_logp(lp_r, masks["rejected_dpo_mask"]),
                "chosen_rpo": average_logp(lp_c, masks["chosen_rpo_mask"]),
            }
        except (TypeError, ValueError, OverflowError):
            return None
        pair.update(masks)
    return pair




def build_dpo_for_prompt(prompt, rollouts, verifier_spec, config):
    """Build dual-bucket DPO pairs from distinct same-prompt rollouts.

    Rollouts with roles misaligned to token IDs are excluded on BOTH chosen and rejected sides.
    chosen_pool excludes runaway responses. Bucket-B RPO masks receive explicit assistant-only
    chosen_labels derived from roles. Honors bucket_a_min_fraction (0.0 permits B-only output).
    """
    if _has_lone_surrogate(prompt):
        return [], 0.0
    dcfg = config["dpo"]
    rcfg = config["rft"]
    ev = []
    n_pass = 0
    for idx, r in enumerate(rollouts or []):
        text = _rollout_text(r)
        if _has_lone_surrogate(text):
            continue
        passed, reason = verifiers.run_verifier(verifier_spec, text, config)
        try:
            ids_r = _rollout_ids(r)
            ids_ok = True
        except ValueError:
            ids_r = []
            ids_ok = False
        n_tok = len(ids_r)
        complete = _trace_clean_complete(text, r)
        runaway = _is_runaway_negative(text, r, n_tok, dcfg, rcfg)
        try:
            _rl = _rollout_roles(r, text)
        except ValueError:
            _rl = None
        roles_ok = ids_ok and (_rl is not None and len(_rl) == len(ids_r))
        if passed:
            n_pass += 1
        ev.append({"idx": idx, "r": r, "text": text, "passed": passed, "reason": reason,
                   "n_tok": n_tok, "complete": complete, "runaway": runaway, "roles_ok": roles_ok, "ids": ids_r})
    k = len(rollouts or [])
    pass_at_k = (n_pass / k) if k else 0.0
    max_len_cap = int(dcfg.get("length_cap_tokens") or 10**9)
    concise_cap = int(dcfg.get("concise_max_tokens") or 10**9)
    chosen_pool = sorted([e for e in ev if e["passed"] and e["complete"] and e["roles_ok"]
                          and "assistant" in _rollout_roles(e["r"], e["text"]) and not e["runaway"] and not _is_vetoed(e["r"]) and e["n_tok"] <= max_len_cap],
                         key=lambda e: (e["n_tok"], e["idx"]))
    if not chosen_pool:
        return [], pass_at_k
    ratio = float(dcfg["length_match_ratio"])
    a_pairs = []
    seen_a = set()
    for ce in chosen_pool:
        rej_cands = [e for e in ev if (not e["passed"]) and e["complete"] and e["roles_ok"] and not e["runaway"]
                     and e["n_tok"] <= concise_cap and e["n_tok"] <= max_len_cap and e["text"] != ce["text"]
                     and e["ids"] != ce["ids"]
                     and abs(e["n_tok"] - ce["n_tok"]) / max(1, ce["n_tok"]) <= ratio]
        rej_cands.sort(key=lambda e: (abs(e["n_tok"] - ce["n_tok"]), e["idx"]))
        for re_ in rej_cands:
            key = (ce["text"], re_["text"])
            if key not in seen_a:
                _ap_new = _make_dpo_pair(prompt, ce, re_, pass_at_k, "A", config)
                if _ap_new is not None:
                    seen_a.add(key)
                    a_pairs.append(_ap_new)
                    break
    b_pairs = []
    seen_b = set()
    for ce in chosen_pool:
        for re_ in [e for e in ev if e["runaway"] and not e["passed"] and e["roles_ok"] and e["text"] != ce["text"] and e["ids"] != ce["ids"]]:
            key = (ce["text"], re_["text"])
            if key not in seen_b:
                _bp_new = _make_dpo_pair(prompt, ce, re_, pass_at_k, "B", config)
                if _bp_new is not None:
                    seen_b.add(key)
                    b_pairs.append(_bp_new)
    min_a_frac = max(0.0, min(1.0, float(dcfg.get("bucket_a_min_fraction", 0.5))))
    a_avail, b_avail = len(a_pairs), len(b_pairs)
    if a_avail == 0 and min_a_frac > 0.0:
        return [], pass_at_k
    if min_a_frac >= 1.0:
        na, nb = a_avail, 0
    elif min_a_frac <= 0.0:
        na, nb = a_avail, b_avail
    else:
        max_na_for_b = min(a_avail, int(b_avail * min_a_frac / (1.0 - min_a_frac))) if b_avail else a_avail
        na = max(1, max_na_for_b)
        nb = min(b_avail, int(na * (1.0 - min_a_frac) / min_a_frac))
        if min_a_frac <= 0.5 and b_avail and na > b_avail:
            na = b_avail
    pairs = a_pairs[:na] + b_pairs[:nb]
    unique = []
    seen_triple = set()
    for p in pairs:
        t = (p["prompt"], p["chosen"], p["rejected"])
        if t not in seen_triple and p["chosen"] != p["rejected"]:
            seen_triple.add(t)
            unique.append(p)
    return unique, pass_at_k






def build_dpo_dataset(groups, config):
    all_pairs = []
    prompt_summaries = []
    reason_totals = Counter()
    for g in groups:
        if _has_lone_surrogate(g.get("prompt")):
            continue
        prompt = str(g.get("prompt", ""))
        pairs, pass_at_k = build_dpo_for_prompt(prompt, g.get("rollouts", []), g.get("verifier", {}), config)
        all_pairs.extend(pairs)
        prompt_summaries.append({
            "prompt_hash": prompt_sha256(prompt),
            "pass_at_k": pass_at_k,
            "pair_count": len(pairs),
        })
        for p in pairs:
            reason_totals[p["verifier_reason"]] += 1
    a_count = sum(1 for p in all_pairs if p["bucket"] == "A")
    b_count = sum(1 for p in all_pairs if p["bucket"] == "B")
    stats = {"bucket_a_count": a_count, "bucket_b_count": b_count, "reason_counts": dict(reason_totals)}
    return all_pairs, stats, prompt_summaries


def _manifest_pass_at_k(summaries):
    """Build manifest pass_at_k map preserving every summary entry even when prompts repeat."""
    out, seen = {}, {}
    for s in summaries:
        h = s["prompt_hash"]
        if h not in out:
            out[h] = s["pass_at_k"]
        else:
            n = seen.get(h, 1) + 1
            seen[h] = n
            out["%s#%d" % (h, n)] = s["pass_at_k"]
    return out


def build_all(groups, config, replay_rows=None):
    rft_rows, rft_stats = build_rft_dataset(groups, config, replay_rows=replay_rows)
    dpo_rows, dpo_stats, dpo_summaries = build_dpo_dataset(groups, config)
    manifest = {
        "prompt_hash": rft_stats["prompt_summaries"][0]["prompt_hash"] if rft_stats["prompt_summaries"] else None,
        "pass_at_k": _manifest_pass_at_k(rft_stats["prompt_summaries"]),
        "rft_count": len(rft_rows),
        "rft_new_count": rft_stats["rft_new_count"],
        "replay_count": rft_stats["replay_count"],
        "replay_fraction": rft_stats["replay_fraction"],
        "dpo_count": len(dpo_rows),
        "bucket_a_count": dpo_stats["bucket_a_count"],
        "bucket_b_count": dpo_stats["bucket_b_count"],
        "counts_per_bucket": {"A": dpo_stats["bucket_a_count"], "B": dpo_stats["bucket_b_count"]},
        "dropped_overlong": rft_stats["dropped_overlong"],
        "verifier_reason": {"rft": rft_stats["reason_counts"], "dpo": dpo_stats["reason_counts"]},
        "prompts": rft_stats["prompt_summaries"],
        "dpo_prompts": dpo_summaries,
    }
    return rft_rows, dpo_rows, manifest


def _normalize_rollout(raw):
    if isinstance(raw, str):
        return {"text": raw}
    if isinstance(raw, dict):
        out = dict(raw)
        if "text" not in out:
            out["text"] = _rollout_text(out)
        return out
    return {"text": str(raw)}


def load_groups(input_jsonl):
    """Load JSONL of grouped prompts ({prompt, verifier, rollouts}) or flat rollout rows.

    Rows sharing a prompt must agree on non-empty verifier specs; conflicting specs raise
    ValueError rather than silently evaluating all rollouts against the first row's spec.
    """
    groups_by_prompt = {}
    order = []
    for line in Path(input_jsonl).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        prompt = str(row.get("prompt", ""))
        spec = row.get("verifier") or row.get("verifier_spec") or {}
        if prompt not in groups_by_prompt:
            groups_by_prompt[prompt] = {"prompt": prompt, "verifier": spec, "rollouts": []}
            order.append(prompt)
        g = groups_by_prompt[prompt]
        old_can = json.dumps(g["verifier"], sort_keys=True)
        new_can = json.dumps(spec, sort_keys=True)
        if old_can != new_can:
            if not g["verifier"] and spec:
                g["verifier"] = spec
            elif g["verifier"] and spec:
                raise ValueError(f"conflicting verifier specs for prompt {prompt[:60]!r}: refusing silent overwrite")
        if isinstance(row.get("rollouts"), list):
            g["rollouts"].extend(_normalize_rollout(r) for r in row["rollouts"])
        else:
            r = {k: v for k, v in row.items() if k not in ("verifier", "verifier_spec", "rollouts")}
            g["rollouts"].append(_normalize_rollout(r))
        if row.get("replay"):
            if isinstance(row.get("replay"), list):
                g.setdefault("replay", []).extend(row["replay"])
    return [groups_by_prompt[p] for p in order]




def main(argv=None):
    parser = argparse.ArgumentParser(description="Build RFT and anti-loop DPO datasets offline.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    groups = load_groups(args.input_jsonl)
    replay_pool = []
    for g in groups:
        for rp in g.pop("replay", []) or []:
            if isinstance(rp, dict):
                item = dict(rp)
                if not item.get("prompt"):
                    item["prompt"] = str(g.get("prompt", ""))
            else:
                item = {"prompt": str(g.get("prompt", "")), "response": str(rp)}
            replay_pool.append(item)
    rft_rows, dpo_rows, manifest = build_all(groups, config, replay_rows=replay_pool or None)
    rft_bytes = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rft_rows).encode("utf-8")
    dpo_bytes = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in dpo_rows).encode("utf-8")
    manifest_bytes = json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rft.jsonl").write_bytes(rft_bytes)
    (out_dir / "dpo.jsonl").write_bytes(dpo_bytes)
    (out_dir / "manifest.json").write_bytes(manifest_bytes)
    print(json.dumps({"rft": len(rft_rows), "dpo": len(dpo_rows),
                      "dropped_overlong": manifest["dropped_overlong"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
