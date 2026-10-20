from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

DEFAULT_ENV_CONFIG: dict[str, Any] = {
    "tier_cost": [1.80, 0.67, 0.22],
    "tier_latency_ms": [2.0, 6.0, 15.0],
    "slo_latency_ms": 50.0,
    "cost_weight": 0.85,
    "latency_weight": 0.0112,
    "label_cost_weight": 0.85,
    "label_latency_weight": 0.0112,
    "promote_prob": 0.309,
    "demote_prob": 0.673,
    "size_norm_scale": 16.0,
}


@lru_cache(maxsize=1)
def get_cached_env_config(config_path: str = "confige/env_config.yaml") -> dict[str, Any]:
    """Loads environment configuration once and caches result in memory."""
    try:
        from src.utils.yaml_func import load_yaml
        loaded = load_yaml(config_path)
        merged = DEFAULT_ENV_CONFIG.copy()
        merged.update(loaded)
        return merged
    except Exception:
        return DEFAULT_ENV_CONFIG


def cost_aware_optimal_tier(state: Any, config: dict[str, Any] | None = None) -> int:
    """
    Selects the cheapest tier that satisfies the latency/SLO model.
    HOT (0) is the fallback when no tier is feasible.
    """
    if config is None:
        config = DEFAULT_ENV_CONFIG

    if isinstance(state, dict):
        arrival_rate = float(state.get("arrival_rate", 0.0))
        io_size = float(state.get("io_size", 0.0))
    else:
        arrival_rate = float(state[0]) if len(state) > 0 else 0.0
        io_size = float(state[2]) if len(state) > 2 else 0.0

    tier_cost = config.get("tier_cost", DEFAULT_ENV_CONFIG["tier_cost"])
    tier_latency_ms = config.get("tier_latency_ms", DEFAULT_ENV_CONFIG["tier_latency_ms"])
    slo_latency_ms = float(config.get("slo_latency_ms", DEFAULT_ENV_CONFIG["slo_latency_ms"]))
    label_cost_weight = float(
        config.get("label_cost_weight", config.get("cost_weight", DEFAULT_ENV_CONFIG["cost_weight"]))
    )
    label_latency_weight = float(
        config.get("label_latency_weight", config.get("latency_weight", DEFAULT_ENV_CONFIG["latency_weight"]))
    )
    scale = float(config.get("size_norm_scale", DEFAULT_ENV_CONFIG["size_norm_scale"]))

    scaled_size = io_size * scale
    freq_norm = np.log1p(arrival_rate) / 10.0

    best_tier = 0
    min_joint_cost = float("inf")

    for tier_idx, (cost_rate, base_lat) in enumerate(zip(tier_cost, tier_latency_ms)):
        estimated_latency = float(base_lat) * (1.0 + freq_norm)
        if estimated_latency > slo_latency_ms:
            continue

        joint_cost = (
            label_cost_weight * scaled_size * float(cost_rate)
            + label_latency_weight * estimated_latency
        )

        if joint_cost < min_joint_cost:
            min_joint_cost = joint_cost
            best_tier = tier_idx

    return best_tier


def recommended_tier_from_state(
    state: Any,
    config_path: str = "confige/env_config.yaml",
    config: dict[str, Any] | None = None,
) -> int:
    """Return the canonical cost/SLO tier label.

    Callers that already have an environment configuration must pass it. This
    prevents training and evaluation from silently using different economics.
    """
    if config is None:
        config = get_cached_env_config(config_path)
    return cost_aware_optimal_tier(state, config)


def target_action_from_transition(
    current_tier: int,
    target_tier: int,
    config: dict[str, Any] | None = None,
) -> int:
    """
    Maps current tier and recommended target tier to the 4-action space:
    0: NOOP
    1: Direct HOT (Tier 0)
    2: Direct WARM (Tier 1)
    3: Direct COLD (Tier 2)

    PROMOTE/DEMOTE were removed: in tiering_env.py they resolved to the exact
    same target_tier (and therefore the exact same reward/next-state) as the
    corresponding direct-placement action, so Q-learning had no signal to
    ever distinguish them from one another. Every non-NOOP transition is now
    expressed the same way, as a direct placement into the target tier.
    """
    current_tier = int(np.clip(round(float(current_tier)), 0, 2))
    target_tier = int(np.clip(round(float(target_tier)), 0, 2))

    if current_tier == target_tier:
        return 0  # NOOP
    return target_tier + 1  # Direct target-tier assignment


def compute_target_action(
    current_tier: int,
    state: Any,
    config: dict[str, Any] | None = None,
) -> int:
    """Computes full target action (0..5) directly from feature state and current tier location."""
    if config is None:
        config = get_cached_env_config()
    recommended = cost_aware_optimal_tier(state, config)
    return target_action_from_transition(current_tier, recommended, config)


def macro_scores(class_pairs: list[tuple[int, int]], num_classes: int = 3) -> dict[str, float]:
    """Computes accuracy, macro precision, recall, and F1 score with zero-division safety."""
    if not class_pairs:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_score": 0.0}

    y_true, y_pred = zip(*class_pairs)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / len(class_pairs)

    labels = list(range(num_classes))

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0.0,
    )

    return {
        "accuracy": float(round(accuracy, 4)),
        "precision": float(round(precision, 4)),
        "recall": float(round(recall, 4)),
        "f1_score": float(round(f1, 4)),
    }
