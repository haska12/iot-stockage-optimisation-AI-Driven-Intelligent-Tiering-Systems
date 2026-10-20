#!/usr/bin/env python3
"""
GPU Multi-Tier 4-Action Target Balancing Optimization.

Uses log-uniform hyperparameter search and quadratic penalization for any 
action allocation falling below the minimum threshold (default 8.0%) to prevent
replay buffer policy starvation during DRQN training.

Usage:
     & D:\anaconda3\envs\DRQNAenv_v2\python.exe script/tune_full_actions.py --max_time_sec 900 --min_pct 8.0 --penalty_scale 3.0
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.tensor_dataset import load_tensor
from src.utils.yaml_func import load_yaml


def evaluate_cuda_4action_multitier(
    states_gpu: torch.Tensor,
    scale: float,
    cost_w: float,
    lat_w: float,
    tier_cost_gpu: torch.Tensor,
    tier_lat_gpu: torch.Tensor,
    cost_mults: torch.Tensor,
    lat_mults: torch.Tensor,
    slo_lat: float,
) -> tuple[list[int], list[float]]:
    """Compute 4-action distribution (0: NOOP, 1: HOT, 2: WARM, 3: COLD) on GPU."""
    freq = states_gpu[:, 0:1]
    raw_size = states_gpu[:, 2:3]
    current = torch.clamp(torch.round(states_gpu[:, 4]), 0, 2).to(torch.int64)

    scaled_size = raw_size * scale

    effective_tier_cost = tier_cost_gpu * cost_mults
    effective_tier_lat = tier_lat_gpu * lat_mults

    estimated_latency = (1.0 + freq) * effective_tier_lat.unsqueeze(0)
    joint_cost = (
        cost_w * scaled_size * effective_tier_cost.unsqueeze(0)
        + lat_w * freq * estimated_latency
    )
    # Penalize latency exceeding SLO
    joint_cost = torch.where(estimated_latency <= slo_lat, joint_cost, torch.inf)
    targets = torch.argmin(joint_cost, dim=1)

    # 4-Action Mapping:
    # Action 0: NOOP (current tier is optimal)
    # Action 1: Target HOT (0)
    # Action 2: Target WARM (1)
    # Action 3: Target COLD (2)
    actions = torch.where(current == targets, 0, targets + 1)

    counts = torch.bincount(actions, minlength=4).to(torch.float32)
    pcts = torch.round((counts / states_gpu.shape[0]) * 100.0, decimals=2)
    return counts.cpu().to(torch.int64).tolist(), pcts.cpu().tolist()


def calculate_penalized_mae(
    pcts: list[float], 
    target_pct: float = 25.0, 
    min_thresh: float = 8.0, 
    penalty_scale: float = 3.0
) -> tuple[float, float]:
    """Computes baseline MAE against 25.0% uniform target plus quadratic penalty for allocations under min_thresh."""
    base_mae = float(sum(abs(p - target_pct) for p in pcts) / 4.0)
    penalty = float(sum(((min_thresh - p) ** 2) * penalty_scale for p in pcts if p < min_thresh))
    total_score = base_mae + penalty
    return total_score, base_mae


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune env_config parameters for 4-action balance.")
    parser.add_argument("--train", default="data/process_data/train_features.pt", help="Path to training tensor")
    parser.add_argument("--max_time_sec", type=float, default=900.0, help="Max search time in seconds")
    parser.add_argument("--target_mae", type=float, default=5.0, help="Target Mean Absolute Error percentage")
    parser.add_argument("--min_pct", type=float, default=8.0, help="Minimum allowed target % per action")
    parser.add_argument("--penalty_scale", type=float, default=3.0, help="Quadratic penalty multiplier")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using Compute Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    env_config = load_yaml("confige/env_config.yaml")
    print(f"Loading dataset ({args.train})...")
    full_tensor = load_tensor(args.train)
    states_gpu = full_tensor.to(device=device, dtype=torch.float32)
    print(f"Loaded {len(states_gpu):,} rows into memory.\n")

    tier_cost_gpu = torch.tensor(env_config.get("tier_cost", [1.80, 0.67, 0.22]), device=device, dtype=torch.float32)
    tier_lat_gpu = torch.tensor(env_config.get("tier_latency_ms", [2.0, 6.0, 15.0]), device=device, dtype=torch.float32)
    slo_lat = float(env_config.get("slo_latency_ms", 50.0))

    start_time = time.time()
    best_result = None
    best_score = float("inf")
    best_mae = float("inf")
    iterations = 0
    last_heartbeat = start_time

    scale_choices = [2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0]
    g_search = torch.Generator(device=device).manual_seed(303)

    max_lat_mults = (slo_lat * 0.95) / tier_lat_gpu

    print(f"Starting 4-Action GPU Search (Target: 25.0%/action, Min Thresh >= {args.min_pct}%)...")
    print("-" * 95)

    while True:
        elapsed = time.time() - start_time
        if elapsed >= args.max_time_sec or (best_mae <= args.target_mae and all(p >= args.min_pct for p in best_result["pcts"] if best_result)):
            break

        iterations += 1

        idx = int(torch.randint(0, len(scale_choices), (1,), device=device, generator=g_search).item())
        scale = scale_choices[idx]

        # Log-uniform sampling for cost and latency weights
        log_cost = torch.empty(1, device=device).uniform_(-2.0, 1.7, generator=g_search)
        log_lat  = torch.empty(1, device=device).uniform_(-2.0, 1.0, generator=g_search)
        cost_w = float((10 ** log_cost).item())
        lat_w  = float((10 ** log_lat).item())

        # Asymmetric tier cost multipliers
        c0 = torch.empty(1, device=device).uniform_(0.5, 5.0, generator=g_search)
        c1 = torch.empty(1, device=device).uniform_(0.2, 3.0, generator=g_search)
        c2 = torch.empty(1, device=device).uniform_(0.001, 0.3, generator=g_search)
        cost_mults = torch.cat([c0, c1, c2])

        lat_rand = torch.empty(3, device=device).uniform_(0.05, 1.0, generator=g_search)
        lat_mults = lat_rand * max_lat_mults

        # 2. Compute final effective tier costs/latencies and enforce strict physical ordering
        eff_cost, _ = torch.sort(tier_cost_gpu * cost_mults, descending=True)  # HOT > WARM > COLD
        eff_lat, _  = torch.sort(tier_lat_gpu * lat_mults, descending=False)   # HOT < WARM < COLD

        # 3. Re-derive multipliers from strictly ordered effective values
        cost_mults = eff_cost / tier_cost_gpu
        lat_mults  = eff_lat / tier_lat_gpu

        #lat_rand = torch.empty(3, device=device).uniform_(0.05, 1.0, generator=g_search)
        #lat_mults = lat_rand * max_lat_mults

        counts, pcts = evaluate_cuda_4action_multitier(
            states_gpu, scale, cost_w, lat_w, tier_cost_gpu, tier_lat_gpu,
            cost_mults, lat_mults, slo_lat
        )

        score, base_mae = calculate_penalized_mae(
            pcts, target_pct=25.0, min_thresh=args.min_pct, penalty_scale=args.penalty_scale
        )

        if score < best_score:
            best_score = score
            best_mae = base_mae
            best_result = {
                "scale": round(scale, 1),
                "cost_w": round(cost_w, 4),
                "lat_w": round(lat_w, 4),
                "cost_mults": [round(x, 4) for x in cost_mults.cpu().tolist()],
                "lat_mults": [round(x, 4) for x in lat_mults.cpu().tolist()],
                "counts": counts,
                "pcts": pcts,
                "mae": round(base_mae, 2),
                "score": round(score, 2),
                "elapsed": round(time.time() - start_time, 2),
                "iteration": iterations,
            }
            p = best_result["pcts"]
            print(
                f"Iter {iterations:>6} ({best_result['elapsed']:>5.1f}s) | "
                f"Score: {score:>5.2f} (MAE: {base_mae:>5.2f}%) | "
                f"Actions % (NOOP/HOT/WARM/COLD): "
                f"[{p[0]:>5.2f}, {p[1]:>5.2f}, {p[2]:>5.2f}, {p[3]:>5.2f}]"
            )

        if time.time() - last_heartbeat > 15.0:
            print(f"  ... [Status] {iterations:,} combinations evaluated ({iterations / elapsed:.1f} iter/sec). Best Score: {best_score:.2f} (MAE: {best_mae:.2f}%)")
            last_heartbeat = time.time()

    print("\n" + "=" * 95)
    print("SOFT-PENALIZED 4-ACTION GPU SEARCH SUMMARY")
    print("=" * 95)
    print(f"Total Iterations Evaluated : {iterations:,}")
    print(f"Total GPU Search Time      : {time.time() - start_time:.2f} seconds")

    if best_result:
        print(f"Best Achieved Score        : {best_result['score']:.2f} (Base MAE: {best_result['mae']:.2f}%)")

        base_tc = env_config.get("tier_cost", [1.80, 0.67, 0.22])
        base_tl = env_config.get("tier_latency_ms", [2.0, 6.0, 15.0])
        adj_tc = [round(b * m, 4) for b, m in zip(base_tc, best_result['cost_mults'])]
        adj_tl = [round(b * m, 4) for b, m in zip(base_tl, best_result['lat_mults'])]

        print("\n" + "=" * 95)
        print("OPTIMAL CONFIGURATION FOR `confige/env_config.yaml`:")
        print("=" * 95)
        print(f"size_norm_scale: {best_result['scale']}")
        print(f"label_cost_weight: {best_result['cost_w']}")
        print(f"label_latency_weight: {best_result['lat_w']}")
        print(f"cost_weight: {round(best_result['cost_w'] * 0.75, 4)}")
        print(f"latency_weight: {best_result['lat_w']}")
        print(f"tier_cost: {adj_tc}")
        print(f"tier_latency_ms: {adj_tl}")

        print(f"\nExact 4-Action Breakdown across {len(states_gpu):,} rows:")
        action_names = ["NOOP", "HOT", "WARM", "COLD"]
        for name, cnt, pct in zip(action_names, best_result['counts'], best_result['pcts']):
            diff = pct - 25.0
            sign = "+" if diff >= 0 else ""
            print(f"  - {name:<6}: {cnt:>10,} rows ({pct:>5.2f}% | diff from 25.00%: {sign}{diff:.2f}%)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())