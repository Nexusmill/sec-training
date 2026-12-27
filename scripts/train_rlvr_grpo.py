"""Config-driven RLVR GRPO stage wiring (Helium Stage 3 / v3.1).

This module delivers the pipeline code only. It loads config/rlvr_grpo.json and
wires reward, difficulty-band filtering, KL guard and assistant-only loss masking,
and enforces the 16GB long-context VRAM config gate. It never launches training,
teacher, or GPU batch runs: training launch is a separate gated run requiring owner
GO. The verifier is injected by the caller (no ops/verifiers.py import).
"""

import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ops import rlvr_rewards  # noqa: E402


def load_config(path=None):
    config_path = pathlib.Path(path) if path is not None else (
        REPO_ROOT / "config" / "rlvr_grpo.json")
    with open(config_path, encoding="utf-8") as handle:
        return json.load(handle)


def validate_config(config):
    band = config["difficulty_band"]
    lower, upper = band["lower"], band["upper"]
    if not (0.0 <= lower < upper <= 1.0):
        raise ValueError(f"invalid difficulty_band: lower={lower}, upper={upper}")
    if int(config["group_size"]) < 2:
        raise ValueError("group_size must be >= 2")
    reward_cfg = config["reward"]
    for key in ("hard_floor", "wrong_floor", "pass_floor", "format_bonus",
                "wrong_len_penalty", "pass_len_penalty"):
        if not isinstance(reward_cfg[key], (int, float)):
            raise ValueError(f"reward.{key} must be numeric")
    for key in ("wrong_len_threshold", "wrong_len_scale",
                "pass_len_threshold", "pass_len_scale"):
        if reward_cfg[key] <= 0:
            raise ValueError(f"reward.{key} must be > 0")
    if reward_cfg["ngram_size"] <= 0 or reward_cfg["ngram_loop_repeats"] < 1:
        raise ValueError("ngram loop settings must be positive")
    if config["max_kl_per_token"] <= 0 or config["kl_coef"] < 0:
        raise ValueError("KL settings out of range")
    if not (0.0 < config["clip_eps"] < 1.0) or config["advantage_epsilon"] <= 0:
        raise ValueError("clip_eps must be in (0, 1) and advantage_epsilon > 0")
    if int(config["max_seq"]) <= 0:
        raise ValueError("max_seq must be positive")
    ref = config["reference_actor"]
    if ref.get("dtype") != "bf16" or not ref.get("freeze_reference", True):
        raise ValueError("reference_actor must use frozen bf16 reference")
    return config


def check_vram_safety(config, vram_gb, requested_max_seq):
    max_seq_ceiling = config["max_seq"]
    chunked_ce = bool(config["chunked_ce"])
    if vram_gb <= 16 and requested_max_seq > max_seq_ceiling and not chunked_ce:
        return {
            "allowed": False,
            "reason": ("local 16GB long-context RLVR refused above max_seq safe ceiling "
                       f"({requested_max_seq} > {max_seq_ceiling}) unless chunked_ce is enabled"),
        }
    return {
        "allowed": True,
        "reason": "within configured max_seq safe ceiling or chunked_ce enabled",
    }


def build_pipeline(config, verifier=None):
    return {
        "difficulty_band": config["difficulty_band"],
        "group_size": config["group_size"],
        "verifier": verifier,
        "reward_fn": lambda trace, verifier_pass: rlvr_rewards.composite_reward(
            trace, verifier_pass, config),
        "kl_guard": lambda mean_kl_per_token: rlvr_rewards.kl_guard(
            mean_kl_per_token, config),
        "kl_coef": config["kl_coef"],
        "max_kl_per_token": config["max_kl_per_token"],
        "clip_eps": config["clip_eps"],
        "advantage_epsilon": config["advantage_epsilon"],
        "assistant_mask_loss": rlvr_rewards.masked_policy_loss,
        "select_difficulty_band": rlvr_rewards.select_difficulty_band,
        "filter_zero_variance_groups": rlvr_rewards.filter_zero_variance_groups,
    }


def should_stop_training(mean_kl_per_token, config):
    return bool(rlvr_rewards.kl_guard(mean_kl_per_token, config)["should_stop"])


def build_dry_run_plan(config, vram_gb=None, requested_max_seq=None):
    validate_config(config)
    req_seq = config["max_seq"] if requested_max_seq is None else requested_max_seq
    vram = 16.0 if vram_gb is None else vram_gb
    return {
        "stage": "rlvr_grpo",
        "training_launch": "gated_separate_run_requires_owner_go",
        "difficulty_band": config["difficulty_band"],
        "group_size": config["group_size"],
        "reward": config["reward"],
        "kl_coef": config["kl_coef"],
        "max_kl_per_token": config["max_kl_per_token"],
        "clip_eps": config["clip_eps"],
        "advantage_epsilon": config["advantage_epsilon"],
        "max_seq": config["max_seq"],
        "chunked_ce": config["chunked_ce"],
        "drop_zero_variance": config["drop_zero_variance"],
        "reference_actor": config["reference_actor"],
        "lora_enabled": config["lora_enabled"],
        "bf16": config["bf16"],
        "vram_safety": check_vram_safety(config, vram, req_seq),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate RLVR GRPO config and print plan (no training).")
    parser.add_argument("config_path", nargs="?", default=None)
    parser.add_argument("--config", dest="config_opt", default=None)
    parser.add_argument("--dry-run-plan", action="store_true")
    parser.add_argument("--validate-config", action="store_true")
    parser.add_argument("--vram-gb", type=float, default=None)
    parser.add_argument("--requested-max-seq", type=int, default=None)
    args = parser.parse_args(argv)
    config = load_config(args.config_opt or args.config_path)
    plan = build_dry_run_plan(config, args.vram_gb, args.requested_max_seq)
    print(json.dumps(plan, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
