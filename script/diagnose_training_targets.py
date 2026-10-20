"""Inspect target-tier coverage in ordered training prefixes and the full tensor."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.tensor_dataset import load_tensor
from src.utils.yaml_func import load_yaml


def recommended_tiers_vectorized(states: torch.Tensor, env_config: dict) -> np.ndarray:
    """Vectorized canonical cost/SLO label matching train.py logic."""
    values = states.numpy()
    frequency = values[:, 0:1].astype(np.float32)
    size_norm = values[:, 2:3].astype(np.float32)

    tier_cost = np.asarray(env_config.get("tier_cost", [1.80, 0.67, 0.22]), dtype=np.float32)
    tier_latency = np.asarray(env_config.get("tier_latency_ms", [5.0, 15.0, 25.0]), dtype=np.float32)
    slo_latency = float(env_config.get("slo_latency_ms", 50.0))
    cost_weight = float(env_config.get("label_cost_weight", env_config.get("cost_weight", 0.85)))
    latency_weight = float(env_config.get("label_latency_weight", env_config.get("latency_weight", 0.0112)))
    scale = float(env_config.get("size_norm_scale", 16.0))

    freq_norm = np.log1p(frequency) / 10.0
    scaled_size = size_norm * scale

    estimated_latency = (1.0 + freq_norm) * tier_latency.reshape(1, -1)
    joint_cost = (
        cost_weight * scaled_size * tier_cost.reshape(1, -1)
        + latency_weight * estimated_latency
    )
    joint_cost = np.where(estimated_latency <= slo_latency, joint_cost, np.inf)

    targets = np.argmin(joint_cost, axis=1).astype(np.int64)
    any_feasible = (estimated_latency <= slo_latency).any(axis=1)
    return np.where(any_feasible, targets, 0)


def report(name: str, states: torch.Tensor, env_config: dict) -> dict[str, int]:
    targets = recommended_tiers_vectorized(states, env_config)
    current = np.clip(np.rint(states[:, 4].numpy()), 0, 2).astype(np.int64)

    # 4-action scheme: 0=NOOP, 1..3=direct HOT/WARM/COLD placement.
    # PROMOTE/DEMOTE were removed — they resolved to the exact same
    # target_tier/reward/next-state as the corresponding direct action.
    actions = np.where(current == targets, 0, targets + 1)

    print(f"\n{name}: rows={len(states):,}")
    print(f"  current tiers HOT/WARM/COLD: {np.bincount(current, minlength=3).tolist()}")
    print(f"  target tiers  HOT/WARM/COLD: {np.bincount(targets, minlength=3).tolist()}")

    counts = np.bincount(actions, minlength=4).tolist()
    print(f"  target actions NOOP/HOT/WARM/COLD: {counts}")
    total = sum(counts)
    percentages = [round((x / total) * 100, 2) if total > 0 else 0.0 for x in counts]
    print(f"  target actions percentage NOOP/HOT/WARM/COLD: {percentages}")

    print(
        f"  current -> target matrix: {[[int(((current == c) & (targets == t)).sum()) for t in range(3)] for c in range(3)]}"
    )

    return {
        "rows": len(states),
        "cold_targets": int((targets == 2).sum()),
        "cold_actions": int((actions == 3).sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/process_data/train_features.pt")
    parser.add_argument("--prefix", type=int, default=100000)
    parser.add_argument("--chunk", type=int, default=100000)
    args = parser.parse_args()

    env_config = load_yaml("confige/env_config.yaml")
    full = load_tensor(args.train)
    prefix = full[: min(args.prefix, len(full))]

    print(f"Training file: {Path(args.train)}")
    print(f"Full tensor shape: {tuple(full.shape)}")

    target_index_path = Path(args.train).with_suffix(".target_actions.json")
    if target_index_path.exists():
        with target_index_path.open("r", encoding="utf-8") as handle:
            cached = json.load(handle)
        print(f"Found cached target index: {target_index_path} (rows={cached.get('rows')})")

    prefix_result = report(f"Ordered prefix 0:{len(prefix):,}", prefix, env_config)
    full_result = report("Full training tensor", full, env_config)

    print("\nFirst ordered chunks containing COLD targets:")
    first_cold_target = None
    for start in range(0, len(full), args.chunk):
        chunk = full[start : start + args.chunk]
        result = report(f"Chunk {start:,}:{start + len(chunk):,}", chunk, env_config)
        if first_cold_target is None and result["cold_targets"] > 0:
            first_cold_target = start
            print(f"  FIRST COLD target appears in chunk starting at row {start:,}")

    if prefix_result["cold_targets"] == 0:
        print(
            f"\nCONCLUSION: the first {len(prefix):,} ordered rows contain no target-COLD rows. "
            "This is a distribution/time-order issue, not a missing COLD class in the full file."
        )
    if full_result["cold_targets"] == 0:
        print("CONCLUSION: the full training file contains no target-COLD rows.")
    elif first_cold_target is not None:
        print(f"The full file contains COLD targets; first detected chunk starts at {first_cold_target:,}.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())