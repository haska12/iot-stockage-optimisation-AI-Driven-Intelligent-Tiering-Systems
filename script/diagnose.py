"""Read-only diagnostics for the storage-tiering training pipeline.

This script does not train, save checkpoints, append metrics, or contact
MLflow/Mongo.  It answers the pre-run checklist questions that must be true
before a DRQN result can be trusted.

Example:

     & D:\anaconda3\envs\DRQNAenv_v2\python.exe script/diagnose.py --limit 2000
     & D:\anaconda3\envs\DRQNAenv_v2\python.exe script/diagnose.py --checkpoint checkpoints/drqn.pt
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent.factory import build_agent
from src.data.tensor_dataset import SequenceTensorDataset, load_tensor
from src.environment.tiering_env import StorageTieringEnv
from src.utils.classification_metrics import macro_scores, recommended_tier_from_state
from src.utils.yaml_func import load_merged_agent_config, load_yaml

TIER_NAMES = ("HOT", "WARM", "COLD")
EXPLICIT_ACTIONS = (1, 2, 3)


def target_action_for_state(row: torch.Tensor | np.ndarray) -> tuple[int, int, int]:
    """Return observed tier, recommended tier, and valid one-step target action."""
    values = row.detach().cpu().numpy() if hasattr(row, "detach") else np.asarray(row)
    current_tier = int(np.clip(round(float(values[4])), 0, 2))
    recommended_tier = recommended_tier_from_state(values)
    if current_tier == recommended_tier:
        action = 0
    else:
        action = recommended_tier + 1  # Explicit HOT/WARM/COLD placement
    return current_tier, recommended_tier, action


def print_target_action_diagnosis(states: torch.Tensor, env_config: dict) -> None:
    target_actions: Counter = Counter()
    by_current_tier: dict[int, Counter] = {tier: Counter() for tier in range(3)}
    tier_pairs: Counter = Counter()
    invalid_targets = 0
    for row in states:
        current_tier, recommended_tier, action = target_action_for_state(row)
        target_actions[action] += 1
        by_current_tier[current_tier][action] += 1
        tier_pairs[(current_tier, recommended_tier)] += 1
        env = StorageTieringEnv(env_config)
        env.reset(seed=42)
        env.current_tier = current_tier
        if not bool(env.get_action_mask()[action]):
            invalid_targets += 1

    action_names = {0: "NO-OP", 1: "HOT", 2: "WARM", 3: "COLD", 4: "PROMOTE", 5: "DEMOTE"}
    formatted = ", ".join(
        f"{action_names[action]}={count}" for action, count in sorted(target_actions.items())
    )
    print(f"target one-step actions: {formatted}")
    for tier in range(3):
        current = ", ".join(
            f"{action_names[action]}={count}" for action, count in sorted(by_current_tier[tier].items())
        )
        print(f"  from {tier_name(tier)}: {current or 'none'}")
    print("observed tier -> recommended tier:")
    for current_tier in range(3):
        row = ", ".join(
            f"{tier_name(target)}={tier_pairs[(current_tier, target)]}"
            for target in range(3)
        )
        print(f"  {tier_name(current_tier)} -> {row}")
    print(f"invalid target actions under environment mask: {invalid_targets}")
    if target_actions[3] == 0:
        print("FAIL: no explicit COLD targets exist; COLD cannot be learned from the target mapping.")
    else:
        print(f"COLD placement opportunities: {target_actions[3]} explicit COLD targets")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only DRQN diagnostic checklist.")
    parser.add_argument("--train", default="data/process_data/train_features.pt")
    parser.add_argument("--val", default="data/process_data/val_features.pt")
    parser.add_argument("--model", default="drqn", choices=("drqn", "dqn", "double_dqn", "pure_lstm"))
    parser.add_argument("--checkpoint", type=Path, help="Optional checkpoint to diagnose; no checkpoint is written.")
    parser.add_argument("--limit", type=int, default=2000, help="Maximum validation rows to score.")
    parser.add_argument(
        "--sampling",
        choices=("train", "head"),
        default="train",
        help="'train' reproduces train.py's spread-out validation sample (default); 'head' uses earliest rows.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tier_name(tier: int) -> str:
    return TIER_NAMES[tier] if 0 <= tier < len(TIER_NAMES) else f"UNKNOWN({tier})"


def summary(values: torch.Tensor) -> str:
    return (
        f"min={values.amin(dim=0).tolist()}\n"
        f"max={values.amax(dim=0).tolist()}\n"
        f"mean={values.mean(dim=0).tolist()}\n"
        f"std={values.std(dim=0).tolist()}"
    )


def print_counts(title: str, counts: Counter) -> None:
    formatted = ", ".join(f"{tier_name(k)}={counts.get(k, 0)}" for k in range(3))
    print(f"{title}: {formatted}")


def score_policy(
    states: torch.Tensor,
    env_config: dict,
    choose_action: Callable[[int, np.ndarray, StorageTieringEnv], int],
) -> dict:
    """Run a policy through the real environment without mutating repository state."""
    env = StorageTieringEnv(env_config)
    env.reset(seed=42)
    tiers: list[int] = []
    actions: list[int] = []
    rewards: list[float] = []
    violations = 0
    invalid_or_redundant = 0

    for index, row in enumerate(states):
        sequence = row.detach().cpu().numpy()
        state = sequence[-1] if sequence.ndim > 1 else sequence
        # Classification diagnostics treat each validation row independently.
        # Restore the row's observed physical tier before applying its action;
        # otherwise every NO-OP is incorrectly measured as HOT from reset().
        env.reset(seed=42 + index)
        env._state_buffer[-1] = state
        env.current_tier = int(np.clip(round(float(state[4])), 0, env.tier_count - 1))
        action = int(choose_action(index, sequence, env))
        mask = env.get_action_mask()
        if not 0 <= action < len(mask) or not bool(mask[action]):
            invalid_or_redundant += 1
        _, reward, terminated, truncated, info = env.step(action)
        actions.append(action)
        tiers.append(int(info["tier"]))
        rewards.append(float(reward))
        violations += int(bool(info["slo_violation"]))

    labels = [recommended_tier_from_state(row[-1] if row.ndim > 1 else row) for row in states]
    class_metrics = macro_scores(list(zip(labels, tiers)))
    return {
        "actions": Counter(actions),
        "tiers": Counter(tiers),
        "accuracy": class_metrics["accuracy"],
        "precision": class_metrics["precision"],
        "recall": class_metrics["recall"],
        "f1_score": class_metrics["f1_score"],
        "avg_reward": float(np.mean(rewards)) if rewards else 0.0,
        "slo_compliance": 1.0 - violations / max(1, len(states)),
        "invalid_or_redundant": invalid_or_redundant,
    }


def score_stateful_reward_oracle(states: torch.Tensor, env_config: dict, seed: int) -> dict:
    """Greedy one-step reward oracle under the real sequential env state.

    Unlike the reset-per-row check, this preserves current tier, occupancy and
    migration cost across the validation timeline.  It exposes whether a
    static recommended-tier label is actually compatible with the RL reward
    objective once the previous placement matters.
    """
    env = StorageTieringEnv(env_config)
    env.reset(seed=seed)
    actions: list[int] = []
    tiers: list[int] = []
    rewards: list[float] = []
    violations = 0

    for index, row in enumerate(states):
        state = row.detach().cpu().numpy()
        saved_tier = env.current_tier
        saved_occupancy = env.tier_occupancies.copy()
        saved_step = env._current_step
        saved_buffer = env._state_buffer.copy()
        candidates: list[tuple[float, int]] = []
        for action in np.flatnonzero(env.get_action_mask()).tolist():
            env._state_buffer[-1] = state
            _, reward, _, _, _ = env.step(action)
            candidates.append((float(reward), action))
            env.current_tier = saved_tier
            env.tier_occupancies = saved_occupancy.copy()
            env._current_step = saved_step
            env._state_buffer = saved_buffer.copy()

        _, action = max(candidates)
        env._state_buffer[-1] = state
        _, reward, terminated, truncated, info = env.step(action)
        actions.append(action)
        tiers.append(int(info["tier"]))
        rewards.append(float(reward))
        violations += int(bool(info["slo_violation"]))
        if terminated or truncated:
            env.reset(seed=seed + index + 1)

    labels = [recommended_tier_from_state(row) for row in states]
    class_metrics = macro_scores(list(zip(labels, tiers)))
    return {
        "actions": Counter(actions),
        "tiers": Counter(tiers),
        "accuracy": sum(label == tier for label, tier in zip(labels, tiers)) / max(1, len(states)),
        "precision": class_metrics["precision"],
        "recall": class_metrics["recall"],
        "f1_score": class_metrics["f1_score"],
        "avg_reward": float(np.mean(rewards)) if rewards else 0.0,
        "slo_compliance": 1.0 - violations / max(1, len(states)),
        "invalid_or_redundant": 0,
    }


def cold_band_consistency_check(states: torch.Tensor, env_config: dict, seed: int) -> dict:
    """Measure whether labels select COLD for SLO-violating rows."""
    env = StorageTieringEnv(env_config)
    env.reset(seed=seed)
    cold_labeled = 0
    cold_labeled_zero_freq = 0
    cold_labeled_conflicting = 0
    for row in states:
        state = row.detach().cpu().numpy()
        label = recommended_tier_from_state(row)
        if label != 2:  # not COLD
            continue
        cold_labeled += 1
        frequency = float(state[0])
        if frequency == 0.0:
            cold_labeled_zero_freq += 1
            continue
        env._state_buffer[-1] = state
        _, _, _, _, info = env.step(3)  # explicit COLD action
        if info["slo_violation"]:
            cold_labeled_conflicting += 1
    return {
        "cold_labeled": cold_labeled,
        "cold_labeled_zero_freq": cold_labeled_zero_freq,
        "cold_labeled_conflicting": cold_labeled_conflicting,
        "conflicting_share_of_cold": (cold_labeled_conflicting / cold_labeled) if cold_labeled else 0.0,
    }


def print_policy(name: str, result: dict) -> None:
    print(f"\n{name}")
    print("  raw actions:", dict(sorted(result["actions"].items())))
    print_counts("  physical tiers", result["tiers"])
    print(
        f"  accuracy={result['accuracy']:.4f}  avg_reward={result['avg_reward']:.5f}  "
        f"macro_f1={result.get('f1_score', 0.0):.4f}  "
        f"slo_compliance={result['slo_compliance']:.4f}  "
        f"invalid/redundant_actions={result['invalid_or_redundant']}"
    )


def training_validation_sample(states: torch.Tensor, evaluation_limit: int, block: int = 200) -> torch.Tensor:
    """Reproduce train.py's representative-sampling behaviour exactly.

    train.py first builds a 4,000-row set of contiguous blocks spread over the
    full timeline, then evaluate_states() scores its first 2,000 rows.  The
    diagnostic needs this same selection; using only the earliest validation
    records can produce a very different workload mix and misleading baseline.
    """
    candidate_size = max(4000, evaluation_limit)
    if len(states) <= candidate_size:
        return states[:evaluation_limit]
    blocks = max(1, candidate_size // block)
    starts = torch.linspace(0, len(states) - block, steps=blocks).long()
    candidates = torch.cat([states[start : start + block] for start in starts], dim=0)
    return candidates[:evaluation_limit]


def main() -> int:
    args = parse_args()
    if args.limit < 1:
        raise ValueError("--limit must be positive")
    set_seed(args.seed)

    config = load_merged_agent_config(args.model)
    env_config = load_yaml("confige/env_config.yaml")
    sequence_length = int(config["sequence_length"])
    train = load_tensor(args.train)
    val_all = load_tensor(args.val)
    val = training_validation_sample(val_all, args.limit) if args.sampling == "train" else val_all[: args.limit]

    print("=== 1. Input and sequence integrity ===")
    print(
        f"train shape={tuple(train.shape)}; full validation shape={tuple(val_all.shape)}; "
        f"evaluated validation shape={tuple(val.shape)}; sampling={args.sampling}"
    )
    print(f"configured sequence_length={sequence_length}; feature_dim={train.shape[1]}")
    print("train feature summary:\n" + summary(train))
    if not torch.isfinite(train).all() or not torch.isfinite(val).all():
        print("FAIL: non-finite values present")
    else:
        print("PASS: all input values are finite")
    try:
        dataset = SequenceTensorDataset(train, sequence_length)
        seq, next_row = dataset[0]
        shifted = torch.equal(seq[1:], train[1:sequence_length]) and torch.equal(next_row, train[sequence_length])
        print(f"sliding-window sample shape={tuple(seq.shape)}; next-row shape={tuple(next_row.shape)}")
        print("PASS" if shifted else "FAIL", "source sliding windows are contiguous")
        if seq.shape != (sequence_length, train.shape[1]):
            print("FAIL: expected replay sequence shape is not produced by dataset")
        else:
            print("CHECK: training replay must preserve this shape; current DRQN replay can be inspected after filling it.")
    except ValueError as exc:
        print(f"FAIL: cannot create sequence dataset: {exc}")

    print("\n=== 2. Ground-truth label distribution ===")
    labels = [recommended_tier_from_state(row) for row in val]
    label_counts = Counter(labels)
    print_counts("recommended tiers", label_counts)
    majority = max(label_counts.values()) / len(labels)
    print(f"majority-tier accuracy baseline={majority:.4f}")
    print_target_action_diagnosis(val, env_config)

    print("\n=== 3. Label-to-environment reward alignment ===")
    reward_optimal: list[int] = []
    for row in val:
        candidates = []
        for action in EXPLICIT_ACTIONS:
            env = StorageTieringEnv(env_config)
            env.reset(seed=args.seed)
            env._state_buffer[-1] = row.detach().cpu().numpy()
            _, reward, _, _, info = env.step(action)
            candidates.append((float(reward), int(info["tier"])))
        reward_optimal.append(max(candidates)[1])
    reward_counts = Counter(reward_optimal)
    agreement = sum(a == b for a, b in zip(labels, reward_optimal)) / len(labels)
    print_counts("one-step reward-optimal tiers", reward_counts)
    print(f"label/reward-optimal agreement={agreement:.4f}")
    if agreement < 0.95:
        print("FAIL: evaluation labels and environment reward disagree; do not interpret accuracy as RL quality.")
    else:
        print("PASS: labels and one-step environment reward largely agree")
    stateful_oracle = score_stateful_reward_oracle(val, env_config, args.seed)
    print_policy("Stateful greedy-reward oracle (all valid actions)", stateful_oracle)
    if stateful_oracle["accuracy"] < 0.95:
        print(
            "WARNING: static labels and the sequential reward objective diverge once migration/current tier is preserved. "
            "Use this oracle when judging whether a label-based target is attainable."
        )

    print("\n=== 3b. COLD-label / COLD-reward band consistency ===")
    cold_check = cold_band_consistency_check(val, env_config, args.seed)
    print(
        f"COLD-labeled rows: {cold_check['cold_labeled']} "
        f"(zero-frequency: {cold_check['cold_labeled_zero_freq']}, "
        f"nonzero-frequency: {cold_check['cold_labeled'] - cold_check['cold_labeled_zero_freq']})"
    )
    print(
        f"Of the nonzero-frequency COLD labels, {cold_check['cold_labeled_conflicting']} "
        f"({cold_check['conflicting_share_of_cold']:.2%} of all COLD labels) are flagged as an SLO "
        "violation by the environment's own COLD-action reward."
    )
    if cold_check["conflicting_share_of_cold"] > 0.05:
        print(
            "WARNING: the configured label objective selects COLD for rows that violate the simulator's SLO. "
            "Adjust tier latency/SLO settings or label weights before tuning the agent."
        )
    else:
        print("PASS: this specific label/reward mismatch is not material on this sample.")

    print("\n=== 4. Baseline policy comparison ===")
    for action, name in zip(EXPLICIT_ACTIONS, ("Always HOT", "Always WARM", "Always COLD")):
        print_policy(name, score_policy(val, env_config, lambda _i, _s, _e, a=action: a))
    rng = random.Random(args.seed)
    print_policy("Random explicit tier", score_policy(val, env_config, lambda _i, _s, _e: rng.choice(EXPLICIT_ACTIONS)))

    print("\n=== 5. Action-mask sanity check ===")
    for initial_tier in range(3):
        env = StorageTieringEnv(env_config)
        env.reset(seed=args.seed)
        env.current_tier = initial_tier
        print(f"at {tier_name(initial_tier)} valid action mask={env.get_action_mask().tolist()} (actions 0..5)")

    if args.checkpoint:
        print("\n=== 6. Checkpoint policy diagnostic ===")
        if not args.checkpoint.is_file():
            print(f"FAIL: checkpoint not found: {args.checkpoint}")
            return 2
        agent = build_agent(args.model, config, env_config)
        agent.load(args.checkpoint)
        checkpoint_sequences = torch.stack(
            [val[index : index + sequence_length] for index in range(len(val) - sequence_length + 1)]
        )

        def checkpoint_action(_index: int, state: np.ndarray, _env: StorageTieringEnv) -> int:
            if args.model == "drqn":
                action, _, _ = agent.act(state, hidden=None, action_mask=_env.get_action_mask())
            else:
                action, _, _ = agent.act(state, hidden=None)
            return action

        print_policy("Checkpoint policy", score_policy(checkpoint_sequences, env_config, checkpoint_action))
        print("Note: raw action 0 is NO-OP; judge collapse using the physical-tier histogram.")
    else:
        print("\n=== 6. Checkpoint policy diagnostic ===")
        print("SKIPPED: pass --checkpoint checkpoints/drqn.pt to inspect a saved policy.")

    print("\nNo files were written. This script does not train, update replay, save checkpoints, log MLflow, or append metrics.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())