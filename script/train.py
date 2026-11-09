from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tqdm import trange

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent.factory import MODEL_CHOICES, build_agent
from src.data.tensor_dataset import load_tensor
from src.storage.mongo_client import MongoLogger
from src.tracking.mlflow_client import MLflowTracker
from src.tracking.model_registry import ModelRegistryManager
from src.utils.classification_metrics import macro_scores
from src.utils.metrics import append_metric, register_model
from src.utils.model_ids import make_model_id
from src.utils.yaml_func import load_merged_agent_config, load_yaml


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=None)
    parser.add_argument("--val", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--train-limit", "--limit", dest="train_limit", type=int, default=0,
        help="Maximum ordered training rows (0 = use the full training tensor).",
    )
    parser.add_argument(
        "--val-limit", type=int, default=None,
        help="Maximum validation rows sampled across the full tensor "
        "(omitted = configured validation_limit; 0 = use every row).",
    )
    parser.add_argument("--model", choices=MODEL_CHOICES, default="drqn")
    parser.add_argument(
        "--model-id",
        default=None,
        help="Model ID and save name. Defaults to an architecture/timestamp ID.",
    )
    parser.add_argument(
        "--save-destination",
        choices=("Local Only", "MLflow Only", "Both"),
        default="Local Only",
        help="Where to save the final model. Metrics are always written locally.",
    )
    parser.add_argument("--no-mongo", action="store_true")
    parser.add_argument(
        "--no-mlflow", action="store_true",
        help="Disable MLflow. Overrides --save-destination and uses Local Only.",
    )
    parser.add_argument(
        "--accuracy-threshold", type=float, default=None,
        help="Accuracy threshold from 0.0 to 1.0 (defaults to the model configuration).",
    )
    parser.add_argument("--pretrain-epochs", type=int, default=None)
    parser.add_argument("--min-td-epochs", type=int, default=3)
    parser.add_argument("--confirm-epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--replay-refresh-size", type=int, default=None)
    parser.add_argument(
        "--no-promote",
        action="store_true",
        help="Register the trained model in MLflow but skip promotion.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed Python, NumPy, and PyTorch.")
    parser.add_argument("--min-slo-compliance", type=float, default=0.90)
    parser.add_argument(
        "--min-accuracy-improvement",
        type=float,
        default=-0.10,
        help="Allowed accuracy margin over majority baseline for imbalanced evaluation.",
    )
    parser.add_argument(
        "--min-f1-improvement",
        type=float,
        default=0.02,
        help="Required strict macro-F1 improvement over majority-tier baseline.",
    )
    parser.add_argument("--init-epsilon", type=float, default=1.0, help="Initial exploration rate.")
    parser.add_argument("--min-epsilon", type=float, default=0.05, help="Minimum exploration rate target.")
    parser.add_argument(
        "--init-bc-weight",
        type=float,
        default=None,
        help="Initial behavior-clone loss weight. Defaults to the model config's behavior_clone_weight.",
    )
    parser.add_argument(
        "--min-bc-weight",
        type=float,
        default=0.20,
        help="Minimum behavior-clone loss weight reached by the final epoch.",
    )
    return parser.parse_args()


def recommended_tiers_vectorized(states: torch.Tensor, env_config: dict) -> np.ndarray:
    """Vectorized canonical cost/SLO label used by DRQN stages."""
    values = states.numpy()
    frequency = values[:, 0:1].astype(np.float32)
    size_norm = values[:, 2:3].astype(np.float32)

    tier_cost = np.asarray(env_config.get("tier_cost", [1.80, 0.67, 0.22]), dtype=np.float32)
    tier_latency = np.asarray(env_config.get("tier_latency_ms", [5.0, 15.0, 25.0]), dtype=np.float32)
    slo_latency = float(env_config.get("slo_latency_ms", 50.0))
    cost_weight = float(env_config.get("label_cost_weight", env_config.get("cost_weight", 1.931)))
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


def build_target_action_indices(states: torch.Tensor, env_config: dict) -> dict[int, list[int]]:
    """4-action target labels: 0=NOOP, 1..3=direct HOT/WARM/COLD placement."""
    recommended_tiers = recommended_tiers_vectorized(states, env_config)
    current_tiers = np.clip(np.rint(states[:, 4].numpy()), 0, 2).astype(np.int64)

    target_actions = np.where(
        current_tiers == recommended_tiers,
        0,
        recommended_tiers + 1,
    )

    return {
        action: np.flatnonzero(target_actions == action).tolist()
        for action in range(4)
    }


def main() -> int:
    args = parse_args()
    if args.train_limit < 0:
        raise ValueError("--train-limit must be zero (all rows) or a positive integer")
    if args.val_limit is not None and args.val_limit < 0:
        raise ValueError("--val-limit must be zero (all rows) or a positive integer")
    if args.min_td_epochs < 0:
        raise ValueError("--min-td-epochs must be zero or a positive integer")
    if args.confirm_epochs < 1:
        raise ValueError("--confirm-epochs must be at least 1")
    if args.patience < 1:
        raise ValueError("--patience must be at least 1")
    if not 0.0 <= args.min_slo_compliance <= 1.0:
        raise ValueError("--min-slo-compliance must be between 0 and 1")
    if args.accuracy_threshold is not None and not 0.0 <= args.accuracy_threshold <= 1.0:
        raise ValueError("--accuracy-threshold must be between 0 and 1")

    model_id = args.model_id or make_model_id(args.model)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", model_id):
        raise ValueError("--model-id may contain only letters, numbers, '.', '_' and '-'")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    agent_config = load_merged_agent_config(args.model)
    args.train = args.train or agent_config.get("train_path", "data/process_data/train_features.pt")
    args.val = args.val or agent_config.get("validation_path", "data/process_data/val_features.pt")
    args.max_steps = args.max_steps or agent_config.get("steps_per_epoch", 1000)
    args.epochs = args.epochs or agent_config.get("epochs", 1)
    args.train_limit = args.train_limit or None
    if args.val_limit is None:
        args.val_limit = int(agent_config.get("validation_limit", 0))
    args.val_limit = args.val_limit or None
    args.accuracy_threshold = (
        args.accuracy_threshold
        if args.accuracy_threshold is not None
        else float(agent_config.get("accuracy_threshold", 0.91))
    )
    pretrain_epochs = (
        args.pretrain_epochs
        if args.pretrain_epochs is not None
        else int(agent_config.get("pretrain_epochs", 8))
    )
    replay_refresh_size = (
        args.replay_refresh_size
        if args.replay_refresh_size is not None
        else int(agent_config.get("replay_refresh_size", 10000))
    )
    if pretrain_epochs < 0:
        raise ValueError("--pretrain-epochs must be zero or a positive integer")
    if replay_refresh_size < 2000:
        raise ValueError("--replay-refresh-size must be at least 2000")
    save_destination = "Local Only" if args.no_mlflow else args.save_destination
    steps_per_epoch = max(1, args.max_steps)
    refresh_request = max(2000, replay_refresh_size, steps_per_epoch)
    agent_config["replay_size"] = max(int(agent_config.get("replay_size", 50000)), 5 * refresh_request)
    agent_config["exploration_epsilon"] = args.init_epsilon
    agent_config["min_epsilon"] = args.min_epsilon
    agent_config["pretrain_epochs"] = pretrain_epochs
    if args.init_bc_weight is None:
        args.init_bc_weight = float(agent_config.get("behavior_clone_weight", 0.5))
    env_config = load_yaml("confige/env_config.yaml")
    try:
        mlflow_config = load_yaml("confige/mlflow_config.yaml")
    except FileNotFoundError:
        mlflow_config = {}

    agent_config = {**agent_config, "seed": args.seed}
    cpu_threads = int(agent_config.get("cpu_threads", min(20, os.cpu_count() or 1)))
    torch.set_num_threads(max(1, cpu_threads))
    print(f"PyTorch CPU threads: {torch.get_num_threads()}")
    agent = build_agent(args.model, agent_config, env_config)
    seq_len = int(agent_config["sequence_length"])
    batch_size = int(agent_config["batch_size"])

    train_states = load_tensor(args.train, limit=args.train_limit, mode="normal", seed=args.seed)
    print(f"Train tensor shape (ordered sequence mode): {train_states.size()}")

    target_index_path = Path(args.train).with_suffix(".target_actions.json")
    train_stat = Path(args.train).stat()
    target_cache_signature = hashlib.sha256(
        json.dumps(env_config, sort_keys=True, default=str).encode("utf-8")
        + f"|{train_stat.st_size}|{train_stat.st_mtime_ns}|canonical_v4_per_volume".encode("utf-8")
    ).hexdigest()
    target_action_indices = None

    if target_index_path.exists():
        with target_index_path.open("r", encoding="utf-8") as handle:
            cached_targets = json.load(handle)
        if (
            int(cached_targets.get("rows", -1)) == len(train_states)
            and cached_targets.get("signature") == target_cache_signature
        ):
            target_action_indices = {
                int(action): list(indices) for action, indices in cached_targets["indices"].items()
            }
            print(f"Loaded target-action index: {target_index_path}")

    if target_action_indices is None:
        target_action_indices = build_target_action_indices(train_states, env_config)
        with target_index_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "rows": len(train_states),
                    "signature": target_cache_signature,
                    "indices": target_action_indices,
                },
                handle,
            )
        print(f"Saved target-action index: {target_index_path}")

    missing_target_actions = [
        action for action in range(4) if not target_action_indices.get(action)
    ]
    if missing_target_actions:
        print(f"Warning: Actions missing in dataset: {missing_target_actions}")

    action_counts = {action: len(target_action_indices.get(action, [])) for action in range(4)}
    print(f"Training target-action distribution: {action_counts}")

    if hasattr(agent, "set_bc_class_weights"):
        agent.set_bc_class_weights(action_counts)
        print(f"BC class weights (from global target distribution): {agent.bc_class_weights.tolist()}")

    candidate_pool: dict[int, torch.Tensor] = {}
    for action in range(4):
        candidates = np.asarray(target_action_indices.get(action, []), dtype=np.int64)
        candidates = candidates[
            (candidates >= seq_len - 1) & (candidates + 1 < len(train_states))
        ]
        candidate_pool[action] = torch.from_numpy(candidates)

    total_samples = sum(action_counts.values())
    if total_samples > 0:
        action_percentages = [round((action_counts[a] / total_samples) * 100, 2) for a in range(4)]
    else:
        action_percentages = [0.0] * 4

    action_names = ["NOOP", "HOT", "WARM", "COLD"]
    formatted_percentages = {name: f"{pct}%" for name, pct in zip(action_names, action_percentages)}

    print(f"Target actions percentage (NOOP/HOT/WARM/COLD): {formatted_percentages}")
    if missing_target_actions:
        print(
            "WARNING: ordered training prefix has no target actions "
            f"{missing_target_actions}; increase --train-limit or use a source split "
            "covering the full timeline before training."
        )
        if args.model == "drqn":
            raise ValueError(
                "DRQN training requires all action targets to be present. "
                f"Missing actions: {missing_target_actions}. "
                "Increase --train-limit or verify label formulas until the dataset contains all target actions."
            )

    best_selection = (float("-inf"), float("-inf"))
    best_epoch: int | None = None
    checkpoint = Path("checkpoints") / f"{model_id}.pt"
    final_model_path = Path("models") / f"{model_id}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    final_model_path.parent.mkdir(parents=True, exist_ok=True)

    validation_pool = load_tensor(args.val, mode="normal", limit=None, seed=args.seed)
    total_val_rows = len(validation_pool)

    if args.val_limit is None or args.val_limit >= total_val_rows:
        selection_states = validation_pool
    else:
        chunk_size = max(1000, seq_len * 16)
        num_chunks = max(1, args.val_limit // chunk_size)
        stride = max(chunk_size, total_val_rows // num_chunks)

        selected_indices = []
        for i in range(num_chunks):
            start = min(i * stride, total_val_rows - chunk_size)
            if start < 0:
                start = 0
            end = min(start + chunk_size, total_val_rows)
            selected_indices.extend(range(start, end))
            if len(selected_indices) >= args.val_limit:
                break

        selection_states = validation_pool[torch.tensor(selected_indices[:args.val_limit], dtype=torch.long)]
    del validation_pool

    print(f"Validation tensor shape (contiguous sequence mode): {selection_states.size()}")

    observed_tier_ids = selection_states[:, -1].long()
    observed_distribution = torch.bincount(observed_tier_ids, minlength=3)
    validation_labels = recommended_tiers_vectorized(selection_states, env_config).tolist()
    target_distribution = torch.bincount(torch.tensor(validation_labels), minlength=3)
    print(f"Validation observed-tier distribution: {observed_distribution}")
    print(f"Validation target-tier distribution:   {target_distribution}")

    majority_baseline = max(Counter(validation_labels).values()) / max(1, len(validation_labels))
    majority_tier = Counter(validation_labels).most_common(1)[0][0]
    majority_macro_f1 = macro_scores([(label, majority_tier) for label in validation_labels])["f1_score"]
    required_accuracy = max(args.accuracy_threshold, majority_baseline + args.min_accuracy_improvement)
    required_f1 = majority_macro_f1 + args.min_f1_improvement
    print(
        f"Checkpoint accuracy gate: target threshold >= {args.accuracy_threshold:.4f} "
        f"(effective required >= {required_accuracy:.4f}, baseline={majority_baseline:.4f}); "
        f"macro-F1 baseline {majority_macro_f1:.4f} by {args.min_f1_improvement:.4f} "
        f"(required > {required_f1:.4f})"
    )

    tracker = MLflowTracker(
        mlflow_config,
        enabled=save_destination in ("MLflow Only", "Both"),
    )
    if save_destination == "MLflow Only" and not tracker.is_active:
        raise RuntimeError("MLflow Only was requested, but MLflow is unavailable.")
    if save_destination == "Both" and not tracker.is_active:
        print("MLflow is unavailable; continuing with the local final model and metrics.")
    registry = ModelRegistryManager(tracker)

    refresh_chunk = min(
        len(train_states),
        refresh_request,
    )

    total_start_time = time.time()
    best_fallback = (float("-inf"), float("-inf"))
    fallback_epoch: int | None = None
    stagnant_epochs = 0
    f1_history: list[float] = []
    best_smoothed_f1 = float("-inf")
    target_hits = 0
    min_stop_epoch = pretrain_epochs + args.min_td_epochs
    completed_epochs = 0
    if min_stop_epoch >= args.epochs:
        print(
            "Early stopping cannot trigger because epochs must be greater than "
            "pretrain epochs + min TD epochs."
        )

    with tracker.start_run(
        agent_type=args.model,
        dataset_split="train",
        run_name=model_id,
        tags={"model_id": model_id},
    ) as run:
        run.log_params({
            **agent_config,
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "accuracy_threshold": args.accuracy_threshold,
            "model_id": model_id,
            "train_limit": args.train_limit if args.train_limit is not None else "all",
            "val_limit": args.val_limit if args.val_limit is not None else "all",
            "save_destination": save_destination,
            "min_td_epochs": args.min_td_epochs,
            "confirm_epochs": args.confirm_epochs,
            "patience": args.patience,
            "replay_refresh_size": refresh_request,
        })

        for epoch in range(1, args.epochs + 1):
            epoch_start_time = time.time()
            pretrain_only = epoch <= pretrain_epochs
            if epoch == pretrain_epochs + 1 and hasattr(agent, "target_model"):
                agent.target_model.load_state_dict(agent.model.state_dict())
                print("Synchronized target network after BC pre-training")

            if args.epochs > 1:
                decay = (args.init_epsilon - args.min_epsilon) * ((epoch - 1) / (args.epochs - 1))
                current_eps = max(args.min_epsilon, args.init_epsilon - decay)
            else:
                current_eps = args.min_epsilon

            agent_config["exploration_epsilon"] = current_eps
            for attr in ["exploration_epsilon", "epsilon"]:
                if hasattr(agent, attr):
                    setattr(agent, attr, current_eps)

            if args.epochs > 1:
                bc_decay = (args.init_bc_weight - args.min_bc_weight) * ((epoch - 1) / (args.epochs - 1))
                current_bc_weight = max(args.min_bc_weight, args.init_bc_weight - bc_decay)
            else:
                current_bc_weight = args.min_bc_weight
            if hasattr(agent, "behavior_clone_weight"):
                agent.behavior_clone_weight = current_bc_weight

            refresh_per_action = max(1, refresh_chunk // 4)
            refresh_sequences: list[tuple[np.ndarray, np.ndarray, int]] = []
            for target_action in range(4):
                candidate_tensor = candidate_pool[target_action]
                if len(candidate_tensor) > 0:
                    sampled = candidate_tensor[torch.randint(len(candidate_tensor), (refresh_per_action,))]
                    for end_index in sampled.tolist():
                        start_index = end_index - seq_len + 1
                        refresh_sequences.append(
                            (
                                train_states[start_index : end_index + 1].numpy(),
                                train_states[start_index + 1 : end_index + 2].numpy(),
                                target_action,
                            )
                        )
            if hasattr(agent, "remember_from_sequences"):
                agent.remember_from_sequences(refresh_sequences)
            else:
                agent.remember_from_states(train_states, seq_len)

            if hasattr(agent, "last_auxiliary_counts"):
                aux_counts = getattr(agent, "last_auxiliary_counts")
                print(f"auxiliary target pool: {dict(sorted(aux_counts.items()))}")

            phase = (
                "supervised sequence training"
                if args.model == "pure_lstm"
                else ("BC pre-training" if pretrain_only else "TD + BC")
            )
            print(f"phase={phase}")
            print(f"exploration_epsilon={current_eps:.4f}")
            print(f"behavior_clone_weight={current_bc_weight:.4f}")

            last_loss = None
            for _ in trange(steps_per_epoch, desc=f"epoch {epoch}/{args.epochs}"):
                last_loss = agent.train_batch(batch_size, pretrain_only=pretrain_only)

            metrics = agent.evaluate_states(selection_states, seq_len)

            accuracy = float(metrics.get("accuracy", 0.0))
            precision = float(metrics.get("precision", 0.0))
            recall = float(metrics.get("recall", 0.0))
            f1_score = float(metrics.get("f1_score", 0.0))
            balanced_acc = float(metrics.get("balanced_accuracy", recall))
            slo_compliance = 1.0 - float(metrics.get("slo_violation_rate", 0.0))

            metrics.update(
                {
                    "model_id": model_id,
                    "architecture": args.model,
                    "train_limit": args.train_limit,
                    "val_limit": args.val_limit,
                    "save_destination": save_destination,
                    "epoch": epoch,
                    "step": getattr(agent, "train_steps", 0),
                    "loss": last_loss,
                    "accuracy": accuracy,
                    "balanced_accuracy": balanced_acc,
                    "precision": precision,
                    "recall": recall,
                    "f1_score": f1_score,
                    "slo_compliance_rate": slo_compliance,
                    **getattr(agent, "last_loss_components", {}),
                }
            )

            selection = (f1_score, float(metrics.get("average_reward", float("-inf"))))

            eligible = (
                slo_compliance >= args.min_slo_compliance
                and accuracy >= required_accuracy
                and f1_score > required_f1
            )

            if eligible and selection > best_selection:
                best_selection = selection
                best_epoch = epoch
                agent.save(checkpoint)
                print(f"Saved eligible best checkpoint from epoch {epoch}: acc={accuracy:.4f}, f1={f1_score:.4f}, reward={selection[1]:.5f}")
            elif not eligible:
                reasons = []
                if slo_compliance < args.min_slo_compliance:
                    reasons.append(f"SLO compliance {slo_compliance:.4f} < {args.min_slo_compliance:.4f}")
                if accuracy < required_accuracy:
                    reasons.append(f"accuracy {accuracy:.4f} < required {required_accuracy:.4f} (threshold: {args.accuracy_threshold:.4f})")
                if f1_score <= required_f1:
                    reasons.append(f"macro-F1 {f1_score:.4f} <= required {required_f1:.4f}")
                print("Checkpoint rejected: " + "; ".join(reasons))

            if best_epoch is None and selection > best_fallback:
                best_fallback = selection
                fallback_epoch = epoch
                agent.save(checkpoint)

            f1_history.append(f1_score)
            smoothed_f1 = float(np.mean(f1_history[-3:]))
            if smoothed_f1 > best_smoothed_f1 + 1e-3:
                best_smoothed_f1 = smoothed_f1
                stagnant_epochs = 0
            elif epoch > pretrain_epochs:
                stagnant_epochs += 1
            target_hits = target_hits + 1 if eligible and accuracy >= args.accuracy_threshold else 0
            can_stop = epoch >= min_stop_epoch
            stop_reason = None
            if can_stop and target_hits >= args.confirm_epochs:
                stop_reason = (
                    f"Accuracy >= {args.accuracy_threshold} for {args.confirm_epochs} "
                    f"consecutive epochs (Acc={accuracy:.4f})"
                )
            elif can_stop and stagnant_epochs >= args.patience:
                stop_reason = f"No smoothed-F1 improvement for {args.patience} TD epochs"
            if stop_reason:
                metrics["early_stopped"] = True
                metrics["stop_reason"] = stop_reason
            metric_path = append_metric("train", model_id, metrics)
            
            if last_loss is not None:
                print(
                    f"epoch={epoch} step={getattr(agent, 'train_steps', 0)} loss={last_loss:.5f} "
                    f"val_reward={metrics.get('average_reward', 0.0):.5f} accuracy={accuracy:.4f} "
                    f"precision={precision:.4f} recall={recall:.4f} f1_score={f1_score:.4f} "
                    f"slo_compliance={slo_compliance:.4f}"
                )

            tier_names = ("HOT", "WARM", "COLD")
            action_names = ("NOOP", "HOT", "WARM", "COLD")
            action_pct = metrics.get("action_pct", {})
            tier_pct = metrics.get("tier_pct", {})
            occ_pct = metrics.get("predicted_tier_occupancy_pct", [0.0, 0.0, 0.0])
            action_pct_str = ", ".join(f"{action_names[a]}={p:.1f}%" for a, p in sorted(action_pct.items()))
            tier_pct_str = ", ".join(f"{tier_names[t]}={p:.1f}%" for t, p in sorted(tier_pct.items()))
            occ_pct_str = ", ".join(f"{tier_names[t]}={p:.1f}%" for t, p in enumerate(occ_pct))
            print(f"epoch={epoch} action%: {action_pct_str}")
            print(f"epoch={epoch} predicted-tier%: {tier_pct_str}")
            print(f"epoch={epoch} tier-occupancy%: {occ_pct_str}")

            print(f"Saved train metrics: {metric_path}")

            epoch_elapsed = time.time() - epoch_start_time
            mins, secs = divmod(epoch_elapsed, 60)
            print(f"[Epoch {epoch}/{args.epochs}] Time: {int(mins)}m {secs:.2f}s ({epoch_elapsed:.2f}s)")

            run.log_episode_metrics(
                episode=epoch,
                loss=last_loss,
                reward=metrics.get("average_reward", 0.0),
                slo_violations=metrics.get("slo_violations", 0),
                storage_cost=metrics.get("total_storage_cost", 0.0),
                accuracy=accuracy,
                precision=precision,
                recall=recall,
                f1_score=f1_score,
                slo_compliance_rate=slo_compliance,
            )
            completed_epochs = epoch

            if not args.no_mongo:
                try:
                    MongoLogger(load_yaml("confige/mongodb_config.yaml")).insert_metric(
                        {"phase": "train", "model": args.model, **metrics}
                    )
                except Exception as exc:
                    print(f"Mongo train metric skipped: {exc}")
            if stop_reason:
                print(f"Early stopping after epoch {epoch}: {stop_reason}")
                break

        total_elapsed = time.time() - total_start_time
        total_mins, total_secs = divmod(total_elapsed, 60)
        print(f"Total Training Time: {int(total_mins)}m {total_secs:.2f}s")

        selected_epoch = best_epoch if best_epoch is not None else fallback_epoch
        if selected_epoch is not None:
            agent.load(checkpoint)
            print(f"Reloaded selected checkpoint from epoch {selected_epoch}.")
        else:
            raise RuntimeError("Training completed without producing a model checkpoint.")

        shutil.copy2(checkpoint, final_model_path)
        final_metrics = agent.evaluate_states(selection_states, seq_len)
        final_metrics.update(
            {
                "model_id": model_id,
                "architecture": args.model,
                "train_limit": args.train_limit,
                "val_limit": args.val_limit,
                "epoch": completed_epochs,
                "step": getattr(agent, "train_steps", 0),
                "accuracy": float(final_metrics.get("accuracy", 0.0)),
                "precision": float(final_metrics.get("precision", 0.0)),
                "recall": float(final_metrics.get("recall", 0.0)),
                "f1_score": float(final_metrics.get("f1_score", 0.0)),
                "slo_compliance_rate": 1.0 - float(final_metrics.get("slo_violation_rate", 0.0)),
                "checkpoint": None,
                "model_path": str(final_model_path),
                "selected_epoch": selected_epoch,
                "best_epoch": selected_epoch,
                "best_is_eligible": best_epoch is not None,
                "save_destination": save_destination,
            }
        )

        final_metric_path = append_metric("train_final", model_id, final_metrics)
        print(f"Saved final train metrics: {final_metric_path}")

        run.log_metrics(
            {
                "final_average_reward": float(final_metrics.get("average_reward", 0.0)),
                "final_slo_compliance_rate": float(final_metrics.get("slo_compliance_rate", 0.0)),
                "final_total_storage_cost": float(final_metrics.get("total_storage_cost", 0.0)),
                "best_f1_score": float(best_selection[0] if best_epoch is not None else best_fallback[0]),
                "best_reward": float(best_selection[1] if best_epoch is not None else best_fallback[1]),
            }
        )

        if tracker.is_active:
            run.log_pytorch_model(agent.model, final_model_path, artifact_path="model")
            version = registry.register_model(args.model, artifact_path="model")
            if version is not None and not args.no_promote:
                registry.validate_and_promote(args.model, version, final_metrics)
        else:
            version = None

        if save_destination == "MLflow Only" and version is not None:
            final_model_path.unlink(missing_ok=True)
            final_saved_path = "MLflow_Registry"
        else:
            final_saved_path = str(final_model_path)
            if save_destination == "MLflow Only":
                print("MLflow registration did not complete; retaining the local final model.")

        register_model({
            "model_id": model_id,
            "architecture": args.model,
            "checkpoint": str(checkpoint),
            "model_path": final_saved_path,
            "save_destination": save_destination,
            "learning_rate": float(agent_config.get("learning_rate", 0.0)),
            "batch_size": batch_size,
            "hidden_dim": int(agent_config.get("hidden_dim", 0)),
            "epochs": completed_epochs,
            "training_time": time.time() - total_start_time,
            "accuracy": float(final_metrics.get("accuracy", 0.0)),
            "precision": float(final_metrics.get("precision", 0.0)),
            "recall": float(final_metrics.get("recall", 0.0)),
            "f1_score": float(final_metrics.get("f1_score", 0.0)),
            "slo_compliance": float(final_metrics.get("slo_compliance_rate", 0.0)),
        })

        if not args.no_mongo:
            try:
                mongo = MongoLogger(load_yaml("confige/mongodb_config.yaml"))
                mongo.insert_metric({"phase": "train_final", "model": args.model, **final_metrics})
                if selected_epoch is not None:
                    mongo.store_checkpoint(
                        checkpoint,
                        {
                            "model": args.model,
                            "best_f1_score": best_selection[0] if best_epoch is not None else best_fallback[0],
                            "best_reward": best_selection[1] if best_epoch is not None else best_fallback[1],
                            "steps": getattr(agent, "train_steps", 0),
                        },
                    )
            except Exception as exc:
                print(f"Mongo checkpoint skipped: {exc}")
        if checkpoint.exists():
            checkpoint.unlink()

    print(f"Saved final model: {final_saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
