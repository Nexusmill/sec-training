"""RLVR GRPO reward and policy-gradient helpers (Helium Stage 3 / v3.1).

Every reward coefficient and threshold is read from the config dict passed by the
caller (config/rlvr_grpo.json); nothing tunable is defined at module level. The
verifier result is injected by the caller as ``verifier_pass`` so this module does
not depend on any particular verifier implementation.
"""

import math
from collections import Counter

try:
    import torch
except ModuleNotFoundError as _exc:
    if _exc.name != "torch":
        raise
    torch = None


def select_difficulty_band(prompts, config):
    band = config["difficulty_band"]
    lower = band["lower"]
    upper = band["upper"]
    return [p for p in prompts if lower < p["pass_rate"] < upper]


def filter_zero_variance_groups(groups, config):
    if not config["drop_zero_variance"]:
        return list(groups)
    kept = []
    for group in groups:
        vals = list(group)
        if not vals:
            continue
        first = vals[0]
        if any(v != first for v in vals[1:]):
            kept.append(group)
    return kept


def detect_ngram_loop(text, config):
    reward_cfg = config["reward"]
    n = int(reward_cfg["ngram_size"])
    limit = int(reward_cfg["ngram_loop_repeats"])
    tokens = (text or "").split()
    if n <= 0 or len(tokens) < n:
        return False
    counts = Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    return any(count >= limit for count in counts.values())


def format_ok(trace):
    return bool(trace.get("think_closed")) and bool((trace.get("final_answer") or "").strip())


def composite_reward(trace, verifier_pass, config):
    reward_cfg = config["reward"]
    closed = bool(trace.get("think_closed"))
    final_text = trace.get("final_answer") or ""
    final_nonempty = bool(final_text.strip())
    if (not closed) or (not final_nonempty) or detect_ngram_loop(trace.get("text", ""), config):
        return float(reward_cfg["hard_floor"])

    fmt = 1.0 if format_ok(trace) else 0.0
    tok = trace.get("token_count", 0)
    is_pass = verifier_pass is True or (
        isinstance(verifier_pass, int) and not isinstance(verifier_pass, bool)
        and verifier_pass == 1
    )
    if not is_pass:
        raw = (reward_cfg["format_bonus"] * fmt
               - reward_cfg["wrong_len_penalty"] * max(
                   0.0, (tok - reward_cfg["wrong_len_threshold"]) / reward_cfg["wrong_len_scale"]))
        return float(max(reward_cfg["wrong_floor"], raw))

    raw = (1.0 + reward_cfg["format_bonus"] * fmt
           - reward_cfg["pass_len_penalty"] * max(
               0.0, (tok - reward_cfg["pass_len_threshold"]) / reward_cfg["pass_len_scale"]))
    return float(max(reward_cfg["pass_floor"], raw))


def kl_guard(mean_kl_per_token, config):
    max_kl = config["max_kl_per_token"]
    finite = (
        isinstance(mean_kl_per_token, (int, float)) and not isinstance(mean_kl_per_token, bool)
        and isinstance(max_kl, (int, float)) and not isinstance(max_kl, bool)
        and math.isfinite(mean_kl_per_token) and math.isfinite(max_kl)
    )
    over = True if not finite else bool(mean_kl_per_token > max_kl)
    return {
        "should_stop": over,
        "abort": over,
        "mean_kl_per_token": float(mean_kl_per_token),
        "max_kl_per_token": float(max_kl),
    }


def grpo_advantage(rewards, epsilon):
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True, unbiased=False)
    return (rewards - mean) / (std + epsilon)


def _clipped_surrogate_terms(logprobs, old_logprobs, advantages, clip_eps):
    if torch is None:
        raise RuntimeError("torch optional dependency is required for policy-loss helpers")
    ratio = torch.exp(logprobs - old_logprobs)
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    return torch.minimum(ratio * advantages, clipped * advantages)


def clipped_surrogate_loss(logprobs, old_logprobs, advantages, clip_eps, kl_coef, kl_div):
    if torch is None:
        raise RuntimeError("torch optional dependency is required for policy-loss helpers")
    surrogate = _clipped_surrogate_terms(logprobs, old_logprobs, advantages, clip_eps)
    kl_term = kl_div.mean() if torch.is_tensor(kl_div) else kl_div
    return -surrogate.mean() + kl_coef * kl_term


def _align_seq_or_token_1d(t, token_shape):
    """Align rank-1 vector for token_shape [B,T]: length B ALWAYS means per-sequence [B,1] (established
    contract, including B==T); length T (only when L != B) means per-token vector [T] broadcast across batch."""
    if t.dim() == 1 and len(token_shape) == 2:
        if t.numel() == token_shape[0]:
            return t.unsqueeze(-1)
    return t




def masked_policy_loss(logits, labels, assistant_mask, advantages, old_logprobs,
                       clip_eps, kl_coef, kl_div):
    """Assistant-masked PPO surrogate + KL loss with broadcast-safe pre-sanitization.

    Rank-1 vectors of length B always align per sequence as [B,1] (including B==T);
    length T vectors when L != B align as [T] token vectors across rows. Rule is identical for tensor and array-like inputs. Sanitizes broadcasted
    old_logprobs and advantages via torch.where before surrogate arithmetic so masked NaNs
    never poison forward loss or backward gradients. Tensor KL and mask share common-shape units.
    """
    if torch is None:
        raise RuntimeError("torch optional dependency is required for policy-loss helpers")
    mask_bool = assistant_mask.bool()
    safe_labels = torch.where(mask_bool, labels, torch.zeros_like(labels))
    log_probs = torch.log_softmax(logits, dim=-1)
    token_logprobs = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    token_shape = token_logprobs.shape

    old_t = torch.as_tensor(old_logprobs, dtype=token_logprobs.dtype, device=token_logprobs.device)
    old_t = _align_seq_or_token_1d(old_t, token_shape)
    old_b = torch.broadcast_to(old_t, token_shape)
    mask_b = torch.broadcast_to(mask_bool, token_shape)
    safe_old_b = torch.where(mask_b, old_b, torch.zeros_like(old_b))

    adv_t = torch.as_tensor(advantages, dtype=token_logprobs.dtype, device=token_logprobs.device)
    adv_t = _align_seq_or_token_1d(adv_t, token_shape)
    adv_b = torch.broadcast_to(adv_t, token_shape)
    safe_adv_b = torch.where(mask_b, adv_b, torch.zeros_like(adv_b))

    safe_token_lp = torch.where(mask_b, token_logprobs, torch.zeros_like(token_logprobs))
    raw_terms = -_clipped_surrogate_terms(safe_token_lp, safe_old_b, safe_adv_b, clip_eps)
    token_terms = torch.where(mask_b, raw_terms, torch.zeros_like(raw_terms))
    mask = mask_b.to(dtype=token_terms.dtype)
    count = mask.sum().clamp(min=1)
    masked_mean = token_terms.sum() / count

    if torch.is_tensor(kl_div) and kl_div.dim() > 0:
        kl_vals = kl_div.to(dtype=token_terms.dtype)
        kl_common_shape = torch.broadcast_shapes(mask_bool.shape, kl_vals.shape)
        kl_mask_c = torch.broadcast_to(mask_bool, kl_common_shape)
        kl_vals_c = torch.broadcast_to(kl_vals, kl_common_shape)
        kl_masked = torch.where(kl_mask_c, kl_vals_c, torch.zeros_like(kl_vals_c))
        kl_count = kl_mask_c.to(dtype=kl_masked.dtype).sum().clamp(min=1)
        kl_term = kl_masked.sum() / kl_count
    else:
        kl_term = kl_div
    return masked_mean + kl_coef * kl_term






