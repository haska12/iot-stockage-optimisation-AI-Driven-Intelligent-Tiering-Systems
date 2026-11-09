from __future__ import annotations

import json
import ast
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterator, Dict, List

import numpy as np
import torch
import shutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent.factory import MODEL_CHOICES, build_agent
from src.environment.tiering_env import StorageTieringEnv
from src.utils.classification_metrics import macro_scores, recommended_tier_from_state
from src.utils.metrics import (
    append_metric, register_model, list_registered_models, load_config,
    print_debug_confusion_matrix, METRICS_DIR, REGISTRY_PATH, CONFIG_DIR,
    select_best_online_runs,
)
from src.utils.yaml_func import load_yaml, load_merged_agent_config
from src.tracking import MLflowTracker, ModelRegistryManager


def sanitize_for_arrow(d: dict[str, Any]) -> dict[str, Any]:
    """Converts PyTorch Tensors, NumPy scalars, and NumPy arrays to standard 
    Python primitives to prevent Streamlit PyArrow dataframe rendering issues."""
    out = {}
    for k, v in d.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.item() if v.numel() == 1 else v.detach().cpu().tolist()
        elif isinstance(v, np.generic):
            out[k] = v.item()
        elif isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (list, tuple)):
            out[k] = np.asarray(v).tolist() if len(v) and not isinstance(v[0], (dict, str)) else list(v)
        elif isinstance(v, (float, int, str, bool)) or v is None:
            out[k] = v
        else:
            out[k] = str(v)
    return out


def _as_mapping(value: Any) -> dict[str, Any]:
    """Normalize nested metrics that may be dicts or serialized legacy values."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(value)
            except (ValueError, SyntaxError, TypeError):
                continue
            if isinstance(parsed, dict):
                return parsed
    return {}


def recommended_tiers_vectorized(states: torch.Tensor, env_config: dict) -> np.ndarray:
    """Vectorized calculation of target storage tiers using env_config parameters."""
    values = states.numpy() if isinstance(states, torch.Tensor) else np.asarray(states)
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
    """Generates class indices for NOOP(0), HOT(1), WARM(2), COLD(3)."""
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


LABEL_VERSION = "canonical_v3"   # must match train.py so both use the same cached labels


def sample_contiguous_chunks(states: torch.Tensor, limit: int | None, seq_len: int) -> torch.Tensor:
    """Pick `limit` rows as contiguous chunks spread over the whole tensor.

    Same logic as train.py. Taking only the first N rows gives one unrepresentative
    slice; chunks keep the sequences ordered (the LSTM needs that) while covering
    the full timeline.
    """
    total = len(states)
    if limit is None or limit <= 0 or limit >= total:
        return states
    chunk_size = min(total, max(1000, seq_len * 16))
    num_chunks = max(1, limit // chunk_size)
    stride = max(chunk_size, total // num_chunks)

    selected: list[int] = []
    for i in range(num_chunks):
        start = max(0, min(i * stride, total - chunk_size))
        selected.extend(range(start, min(start + chunk_size, total)))
        if len(selected) >= limit:
            break
    return states[torch.tensor(selected[:limit], dtype=torch.long)]


def sample_evaluation_windows(
    states: torch.Tensor, seq_len: int, limit: int | None
) -> torch.Tensor:
    """Sample contiguous sequence windows evenly across a chronological tensor."""
    if states.ndim != 2:
        raise ValueError(f"Expected a 2D state tensor, got shape {tuple(states.shape)}")
    if seq_len < 1:
        raise ValueError("Sequence length must be positive")

    window_count = len(states) - seq_len + 1
    if window_count < 1:
        raise ValueError(
            f"Not enough test rows ({len(states)}) for sequence length {seq_len}"
        )
    if limit is None or limit >= window_count:
        return states
    if limit < 1:
        raise ValueError("Evaluation limit must be positive or None")

    starts = torch.linspace(0, window_count - 1, steps=limit).round().long()
    offsets = torch.arange(seq_len)
    return states[starts[:, None] + offsets[None, :]]


def load_saved_agent(record: dict[str, Any]):
    agent_config = load_merged_agent_config(record["architecture"])
    env_config = load_yaml("confige/env_config.yaml")
    if record.get("hidden_dim"):  # same override evaluate_offline applies; must match the trained model
        agent_config["hidden_dim"] = int(record["hidden_dim"])

    load_path = record.get("model_path")
    if not load_path or not Path(load_path).exists():
        load_path = record.get("checkpoint")

    agent = build_agent(record["architecture"], agent_config, env_config)
    agent.load(load_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent.device = device
    agent.model.to(device)
    if hasattr(agent, "target_model"):
        agent.target_model.to(device)

    return agent, agent_config, env_config


def train_live(
    architecture: str,
    model_id: str,
    train_path: str,
    val_path: str,
    learning_rate: float,
    batch_size: int,
    hidden_dim: int,
    epochs: int,
    steps_per_epoch: int,
    row_limit: int | None,
    val_data_limit: int = 90000,
    accuracy_threshold: float | None = None,
    min_slo_compliance: float = 0.90,
    min_accuracy_improvement: float = -0.10,
    min_f1_improvement: float = 0.02,
    init_bc_weight: float = 0.85,
    min_bc_weight: float = 0.50,
    init_epsilon: float = 0.20,
    min_epsilon: float = 0.05,
    pretrain_epochs: int = 8,
    patience: int = 10,
    save_destination: str = "Local Only",
    seed: int = 42,
    min_td_epochs: int = 3,          # TD epochs that must run before ANY early stop
    confirm_epochs: int = 3,         # consecutive epochs above the accuracy target to stop
    replay_refresh_size: int = 10000,  # fresh sequences added to the replay/BC pool per epoch
) -> Iterator[dict[str, Any]]:
    from src.data.tensor_dataset import load_tensor

    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    agent_config = load_merged_agent_config(architecture)
    env_config = load_yaml("confige/env_config.yaml")
    
    mlflow_cfg_path = Path("confige/mlflow_config.yaml")
    mlflow_config = load_yaml(str(mlflow_cfg_path)) if mlflow_cfg_path.exists() else {}

    agent_config.update({
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "hidden_dim": hidden_dim,
        "init_bc_weight": init_bc_weight,
        "min_bc_weight": min_bc_weight,
        "init_epsilon": init_epsilon,
        "min_epsilon": min_epsilon,
        "pretrain_epochs": pretrain_epochs,
    })
    # The BC pool is capped at replay_size // 10 per action, so make sure it can hold
    # several epochs of fresh samples instead of re-using the same few thousand.
    refresh_request = max(2000, int(replay_refresh_size), int(steps_per_epoch))
    agent_config["replay_size"] = max(int(agent_config.get("replay_size", 50000)), 5 * refresh_request)

    agent = build_agent(architecture, agent_config, env_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if hasattr(agent, "model"):
        agent.model.to(device)

    seq_len = int(agent_config.get("sequence_length", 12))

    # 1. Load Data Tensors matching train.py
    train_states = load_tensor(train_path, limit=row_limit, mode="normal", seed=seed)
    # Validation: contiguous chunks spread over the whole file (same as train.py)
    val_pool = load_tensor(val_path, limit=None, mode="normal", seed=seed)
    val_states = sample_contiguous_chunks(val_pool, val_data_limit, seq_len)
    del val_pool

    # 2. Build or load target action index
    target_index_path = Path(train_path).with_suffix(".target_actions.json")
    target_action_indices = None

    if target_index_path.exists():
        try:
            with target_index_path.open("r", encoding="utf-8") as handle:
                cached_targets = json.load(handle)
            if (
                int(cached_targets.get("rows", -1)) == len(train_states)
                and cached_targets.get("label_version") == LABEL_VERSION
            ):
                target_action_indices = {
                    int(action): list(indices) for action, indices in cached_targets["indices"].items()
                }
        except Exception:
            target_action_indices = None

    if target_action_indices is None:
        target_action_indices = build_target_action_indices(train_states, env_config)
        try:
            with target_index_path.open("w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "rows": len(train_states),
                        "label_version": LABEL_VERSION,
                        "indices": target_action_indices,
                    },
                    handle,
                )
        except Exception:
            pass

    action_counts = {action: len(target_action_indices.get(action, [])) for action in range(4)}
    if hasattr(agent, "set_bc_class_weights"):
        agent.set_bc_class_weights(action_counts)

    # 3. Validation Baseline Setup
    validation_labels = recommended_tiers_vectorized(val_states, env_config).tolist()
    majority_baseline = max(Counter(validation_labels).values()) / max(1, len(validation_labels))
    majority_tier = Counter(validation_labels).most_common(1)[0][0]
    majority_macro_f1 = macro_scores([(label, majority_tier) for label in validation_labels])["f1_score"]

    acc_target = accuracy_threshold if accuracy_threshold is not None else 0.91
    required_accuracy = max(acc_target, majority_baseline + min_accuracy_improvement)
    required_f1 = majority_macro_f1 + min_f1_improvement

    checkpoint_path = Path("checkpoints") / f"{model_id}.pt"
    final_model_path = Path("models") / f"{model_id}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    final_model_path.parent.mkdir(parents=True, exist_ok=True)

    enable_mlflow = save_destination in ["MLflow Only", "Both"]
    tracker = MLflowTracker(mlflow_config, enabled=enable_mlflow)

    start_time = time.perf_counter()

    # Yield Epoch 0 Initialization for UI Feedback
    yield sanitize_for_arrow({
        "model_id": model_id,
        "architecture": architecture,
        "epoch": 0,
        "status": "Initialized & Baseline Evaluated",
        "loss": 0.0,
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1_score": 0.0,          
        "slo_compliance": 1.0,
        "average_reward": 0.0,
        "confusion_matrix": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        "training_time": time.perf_counter() - start_time,
        "epoch_duration": 0.0,
        "early_stopped": False,
    })

    best_selection = (float("-inf"), float("-inf"))   # best ELIGIBLE epoch (strict gate)
    best_fallback = (float("-inf"), float("-inf"))    # best epoch overall (used only if none eligible)
    best_epoch: int | None = None
    fallback_epoch: int | None = None
    stagnant_epochs = 0
    min_delta = 1e-3

    refresh_chunk = min(len(train_states), refresh_request)

    # Valid end-indices per target action, computed ONCE (was a Python list
    # comprehension over millions of indices on every epoch).
    candidate_pool: dict[int, torch.Tensor] = {}
    for _a in range(4):
        _arr = np.asarray(target_action_indices.get(_a, []), dtype=np.int64)
        _arr = _arr[(_arr >= seq_len - 1) & (_arr + 1 < len(train_states))]
        candidate_pool[_a] = torch.from_numpy(_arr)

    # Stop rules: never stop before pretraining + a few TD epochs have run.
    min_stop_epoch = pretrain_epochs + min_td_epochs
    target_hits = 0
    f1_history: list[float] = []
    best_smoothed_f1 = float("-inf")

    with tracker.start_run(agent_type=architecture, dataset_split="train", run_name=model_id):
        tracker.log_params({
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "hidden_dim": hidden_dim,
            "epochs": epochs,
            "steps_per_epoch": steps_per_epoch,
            "row_limit": row_limit,
            "val_data_limit": val_data_limit,
            "init_bc_weight": init_bc_weight,
            "pretrain_epochs": pretrain_epochs,
            "min_td_epochs": min_td_epochs,
            "confirm_epochs": confirm_epochs,
            "patience": patience,
            "replay_refresh_size": refresh_request,
            "replay_size": agent_config["replay_size"],
            "min_slo_compliance": min_slo_compliance,
            "required_accuracy": required_accuracy,
            "required_f1": required_f1,
        })

        for epoch in range(1, epochs + 1):
            epoch_start_time = time.perf_counter()

            # Target model sync after pretraining epochs
            if epoch == pretrain_epochs + 1 and architecture == "drqn" and hasattr(agent, "target_model"):
                agent.target_model.load_state_dict(agent.model.state_dict())

            # Linear Decay calculation
            if epochs > 1:
                decay = (init_epsilon - min_epsilon) * ((epoch - 1) / (epochs - 1))
                current_eps = max(min_epsilon, init_epsilon - decay)

                bc_decay = (init_bc_weight - min_bc_weight) * ((epoch - 1) / (epochs - 1))
                current_bc_weight = max(min_bc_weight, init_bc_weight - bc_decay)
            else:
                current_eps = min_epsilon
                current_bc_weight = min_bc_weight

            if hasattr(agent, "behavior_clone_weight"):
                agent.behavior_clone_weight = current_bc_weight
            for attr in ["exploration_epsilon", "epsilon"]:
                if hasattr(agent, attr):
                    setattr(agent, attr, current_eps)

            pretrain_only = epoch <= pretrain_epochs

            # Class-balanced replay buffer population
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
            elif hasattr(agent, "remember_from_states"):
                agent.remember_from_states(train_states, seq_len)

            # Training Steps execution
            last_loss = None
            for _ in range(steps_per_epoch):
                loss_val = agent.train_batch(batch_size, pretrain_only=pretrain_only)
                if loss_val is not None:
                    last_loss = loss_val

            # Metrics Evaluation
            metrics = agent.evaluate_states(val_states, seq_len)
            current_accuracy = float(metrics.get("accuracy", 0.0))
            current_f1 = float(metrics.get("f1_score", 0.0))
            current_slo = 1.0 - float(metrics.get("slo_violation_rate", 0.0)) if "slo_violation_rate" in metrics else float(metrics.get("slo_compliance", 1.0))
            current_reward = float(metrics.get("average_reward", float("-inf")))
            epoch_duration = time.perf_counter() - epoch_start_time

            metrics.update({
                "model_id": model_id,
                "architecture": architecture,
                "epoch": epoch,
                "status": f"Completed Epoch {epoch}/{epochs}",
                "loss": float(last_loss) if isinstance(last_loss, torch.Tensor) else float(last_loss or 0.0),
                "accuracy": current_accuracy,
                "precision": float(metrics.get("precision", 0.0)),
                "recall": float(metrics.get("recall", 0.0)),
                "f1_score": current_f1,
                "slo_compliance": current_slo,
                "average_reward": current_reward,
                "confusion_matrix": metrics.get("confusion_matrix", [[0, 0, 0], [0, 0, 0], [0, 0, 0]]),
                "training_time": time.perf_counter() - start_time,
                "epoch_duration": epoch_duration,
                "checkpoint": str(checkpoint_path),
                "train_phase": (
                    "Supervised sequence training"
                    if architecture == "pure_lstm"
                    else ("BC pretrain" if pretrain_only else "TD + BC")
                ),
                "early_stopped": False,
            })

            selection = (current_f1, current_reward)
            eligible = (
                current_slo >= min_slo_compliance
                and current_accuracy >= required_accuracy
                and current_f1 > required_f1
            )

            # Same rule as train.py: only an eligible epoch becomes the "best" checkpoint
            if eligible and selection > best_selection:
                best_selection = selection
                best_epoch = epoch
                agent.save(checkpoint_path)
                metrics["status"] = f"Completed Epoch {epoch}/{epochs} | saved eligible best"
            elif not eligible:
                reasons = []
                if current_slo < min_slo_compliance:
                    reasons.append(f"SLO {current_slo:.4f} < {min_slo_compliance:.4f}")
                if current_accuracy < required_accuracy:
                    reasons.append(f"accuracy {current_accuracy:.4f} < required {required_accuracy:.4f}")
                if current_f1 <= required_f1:
                    reasons.append(f"macro-F1 {current_f1:.4f} <= required {required_f1:.4f}")
                metrics["status"] = f"Completed Epoch {epoch}/{epochs} | rejected: " + "; ".join(reasons)
                metrics["reject_reasons"] = "; ".join(reasons)

            # Fallback: if nothing has passed the strict gate yet, still keep the best-so-far
            # model so a checkpoint/final model always exists.
            if best_epoch is None and selection > best_fallback:
                best_fallback = selection
                fallback_epoch = epoch
                agent.save(checkpoint_path)

            # Patience tracks a 3-epoch moving average of F1 (one lucky epoch cannot reset it)
            # and only counts after the pretraining epochs.
            f1_history.append(current_f1)
            smoothed_f1 = float(np.mean(f1_history[-3:]))
            if smoothed_f1 > best_smoothed_f1 + min_delta:
                best_smoothed_f1 = smoothed_f1
                stagnant_epochs = 0
            elif epoch > pretrain_epochs:
                stagnant_epochs += 1

            # Accuracy target must hold for `confirm_epochs` epochs in a row
            target_hits = target_hits + 1 if (eligible and current_accuracy >= acc_target) else 0

            clean_metrics = sanitize_for_arrow(metrics)

            append_metric("train", model_id, clean_metrics)
            tracker.log_metrics({
                "loss": clean_metrics["loss"],
                "accuracy": current_accuracy,
                "precision": clean_metrics.get("precision", 0.0),
                "recall": clean_metrics.get("recall", 0.0),
                "f1_score": current_f1,
                "slo_compliance": current_slo,
                "average_reward": current_reward,
                "epoch_duration": epoch_duration,
            }, step=epoch)

            can_stop = epoch >= min_stop_epoch   # pretraining + min_td_epochs must be done

            if can_stop and target_hits >= confirm_epochs:
                clean_metrics["early_stopped"] = True
                clean_metrics["stop_reason"] = (
                    f"Accuracy >= {acc_target} for {confirm_epochs} consecutive epochs "
                    f"(Acc={current_accuracy:.4f})"
                )
                yield clean_metrics
                break

            if can_stop and stagnant_epochs >= patience:
                clean_metrics["early_stopped"] = True
                clean_metrics["stop_reason"] = f"No smoothed-F1 improvement for {patience} TD epochs"
                yield clean_metrics
                break

            yield clean_metrics

        if checkpoint_path.exists():
            agent.load(checkpoint_path)
            shutil.copy(checkpoint_path, final_model_path)
            try:
                checkpoint_path.unlink()  
            except OSError as exc:
                pass  

        final_metrics = agent.evaluate_states(val_states, seq_len)
        final_metrics.update({
            "model_id": model_id,
            "architecture": architecture,
            "epoch": epochs,
            "status": "Training Completed",
            "training_time": time.perf_counter() - start_time,
            "checkpoint": str(checkpoint_path) if checkpoint_path.exists() else None,
            "model_path": str(final_model_path),
            "best_epoch": best_epoch if best_epoch is not None else fallback_epoch,
            "best_is_eligible": best_epoch is not None,
        })

        clean_final = sanitize_for_arrow(final_metrics)
        append_metric("train_final", model_id, clean_final)

        if tracker.is_active:
            tracker.log_pytorch_model(agent.model, final_model_path, artifact_path="model")
            registry = ModelRegistryManager(tracker)
            version = registry.register_model(agent_type=architecture, artifact_path="model")
            if version:
                registry.validate_and_promote(architecture, version, clean_final)

        if save_destination == "MLflow Only" and final_model_path.exists():
            final_model_path.unlink()
            final_saved_path = "MLflow_Registry"
        else:
            final_saved_path = str(final_model_path)

        register_model(sanitize_for_arrow({
            "model_id": model_id,
            "architecture": architecture,
            "checkpoint": str(checkpoint_path),
            "model_path": final_saved_path,
            "save_destination": save_destination,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "hidden_dim": hidden_dim,
            "epochs": epochs,
            "training_time": clean_final["training_time"],
            "accuracy": clean_final.get("accuracy", 0.0),
            "precision": clean_final.get("precision", 0.0),
            "recall": clean_final.get("recall", 0.0),
            "f1_score": clean_final.get("f1_score", 0.0),
            "slo_compliance": clean_final.get("slo_compliance", 0.0),
        }))


# ----------------------------------------------------------------------------
# Offline evaluation (used by the "Offline Evaluation" page)
# ----------------------------------------------------------------------------
def _resolve_model_path(record: dict[str, Any]) -> str | None:
    """model_path first (final model), then checkpoint - same order as load_saved_agent."""
    for key in ("model_path", "checkpoint"):
        candidate = record.get(key)
        if candidate and Path(str(candidate)).exists():
            return str(candidate)
    return None


def list_saved_models() -> list[dict[str, Any]]:
    """Models available for offline testing.

    Primary source: the model registry (metrics/model_registry.jsonl), which stores
    architecture, hidden_dim and the training scores. Any .pt file in models/ or
    checkpoints/ that is not registered is added too (architecture inferred from the
    <architecture>_<timestamp>_<n> id). Newest first.
    """
    results: dict[str, dict[str, Any]] = {}

    for record in list_registered_models():
        path = _resolve_model_path(record)
        if not path or record.get("architecture") not in MODEL_CHOICES:
            continue
        model_id = record["model_id"]
        hidden = record.get("hidden_dim")
        if hidden is None:
            hidden = (load_config(model_id) or {}).get("hidden_dim")
        results[model_id] = {
            "model_id": model_id,
            "architecture": record["architecture"],
            "path": path,
            "hidden_dim": int(hidden) if hidden else None,
            "sort_key": str(record.get("created_at", "")),
            "train_accuracy": record.get("accuracy"),
            "train_f1": record.get("f1_score"),
            "registered": True,
        }

    archs = sorted(MODEL_CHOICES, key=len, reverse=True)
    for folder in ("checkpoints", "models"):
        for path in Path(folder).glob("*.pt"):
            model_id = path.stem
            if model_id in results:
                continue
            arch = next((a for a in archs if model_id == a or model_id.startswith(a + "_")), None)
            if arch is None:
                continue
            results[model_id] = {
                "model_id": model_id,
                "architecture": arch,
                "path": str(path),
                "hidden_dim": None,
                "sort_key": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(path.stat().st_mtime)),
                "registered": False,
            }

    return sorted(results.values(), key=lambda r: r["sort_key"], reverse=True)


def _confusion_summary(cm: np.ndarray) -> dict[str, Any]:
    """Per-class precision / recall / F1 / support from a confusion matrix."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    pred_total = cm.sum(axis=0)
    precision = np.divide(tp, pred_total, out=np.zeros_like(tp), where=pred_total > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return {
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": support.astype(int).tolist(),
    }


def evaluate_offline(
    architecture: str,
    model_path: str,
    test_path: str,
    limit: int | None,
    model_id: str | None = None,
    hidden_dim: int | None = None,
    log_mongo: bool = False,
    log_mlflow: bool = False,
    progress_callback: Callable[[float], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Offline test of a saved agent (same logic as test_offline.py).

    Returns (flat_metrics, details):
      flat_metrics - sanitized, CSV/Arrow-safe dict (also appended to the metrics log)
      details      - raw objects for display (confusion matrix, action_pct dict, per-class)
    """
    from src.data.tensor_dataset import load_tensor

    model_id = model_id or Path(model_path).stem
    agent_config = load_merged_agent_config(architecture)
    env_config = load_yaml("confige/env_config.yaml")
    if hidden_dim:                      # must match the value used when the model was trained
        agent_config["hidden_dim"] = int(hidden_dim)

    agent = build_agent(architecture, agent_config, env_config)
    agent.load(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent.device = device
    if hasattr(agent, "model"):
        agent.model.to(device)
    if hasattr(agent, "target_model"):
        agent.target_model.to(device)

    seq_len = int(agent_config.get("sequence_length", 12))
    test_states = load_tensor(test_path, limit=None, mode="normal")
    available_windows = (
        max(0, len(test_states) - seq_len + 1)
        if getattr(test_states, "ndim", 0) == 2
        else len(test_states)
    )
    eval_limit = available_windows if not limit else min(int(limit), available_windows)
    evaluation_states = sample_evaluation_windows(
        test_states, seq_len, eval_limit
    )

    start = time.perf_counter()
    if progress_callback:
        progress_callback(0.05)

    def report_evaluation_progress(fraction: float) -> None:
        if progress_callback:
            progress_callback(0.05 + 0.9 * fraction)

    metrics = agent.evaluate_states(
        evaluation_states,
        seq_len,
        progress_callback=report_evaluation_progress if progress_callback else None,
    )
    eval_seconds = time.perf_counter() - start

    accuracy = float(metrics.get("accuracy", 0.0))
    f1 = float(metrics.get("macro_f1", metrics.get("f1_score", 0.0)))
    precision = float(metrics.get("macro_precision", metrics.get("precision", 0.0)))
    recall = float(metrics.get("macro_recall", metrics.get("recall", 0.0)))
    slo_compliance = 1.0 - float(metrics.get("slo_violation_rate", 0.0))
    avg_reward = float(metrics.get("average_reward", metrics.get("val_reward", 0.0)))

    # action distribution (0: NOOP, 1: HOT, 2: WARM, 3: COLD)
    action_names = ["NOOP", "HOT", "WARM", "COLD"]
    raw_action_pct = metrics.get("action_pct", {}) or {}
    action_pct = {
        action_names[a]: float(raw_action_pct.get(a, raw_action_pct.get(str(a), 0.0)))
        for a in range(4)
    }
    action_dist_str = ", ".join(f"{k}={v:.2f}%" for k, v in action_pct.items())

    # single-label collapse detection (same rules as test_offline.py)
    per_class_recalls: list[float] = []
    pcr = metrics.get("per_class_recall")
    if isinstance(pcr, dict):
        per_class_recalls = [float(v) for v in pcr.values()]
    elif isinstance(pcr, (list, tuple)):
        per_class_recalls = [float(v) for v in pcr]
    has_zero_recall = any(r == 0.0 for r in per_class_recalls) if per_class_recalls else (f1 < 0.20)
    is_accuracy_collapsed = (0.32 <= accuracy <= 0.36) and (f1 < 0.35)
    is_mode_collapsed = has_zero_recall or is_accuracy_collapsed

    composite_score = (0.35 * f1) + (0.25 * precision) + (0.25 * recall) + (0.15 * accuracy) + 0.001 * avg_reward
    if is_mode_collapsed:
        composite_score *= 0.10

    cm = np.asarray(metrics.get("confusion_matrix", []), dtype=np.int64)
    cm_valid = cm.ndim == 2 and cm.shape[0] == cm.shape[1] and cm.size > 0
    cm_empty = (not cm_valid) or int(cm.sum()) == 0
    if cm_valid:
        print_debug_confusion_matrix(cm.tolist(), ["HOT", "WARM", "COLD"][: cm.shape[0]] if cm.shape[0] == 3 else None)

    metrics.update({
        "phase": "offline_test",
        "model": architecture,
        "model_id": model_id,
        "architecture": architecture,
        "accuracy": accuracy,
        "macro_f1": f1,
        "macro_precision": precision,
        "macro_recall": recall,
        "composite_score": composite_score,
        "is_mode_collapsed": is_mode_collapsed,
        "slo_compliance_rate": slo_compliance,
        "average_reward": avg_reward,
        "checkpoint": str(model_path),
        "test_path": str(test_path),
        "rows_evaluated": eval_limit,
        "eval_seconds": eval_seconds,
        "action_distribution": action_dist_str,
    })
    clean = sanitize_for_arrow(metrics)
    append_metric("offline_test", model_id, clean)
    if progress_callback:
        progress_callback(1.0)

    notes: list[str] = []
    if log_mongo:
        try:
            from src.storage.mongo_client import MongoLogger
            MongoLogger(load_yaml("confige/mongodb_config.yaml")).insert_metric(clean)
            notes.append("Logged to MongoDB.")
        except Exception as exc:
            notes.append(f"MongoDB skipped: {exc}")
    if log_mlflow:
        try:
            mlflow_cfg = Path("confige/mlflow_config.yaml")
            tracker = MLflowTracker(load_yaml(str(mlflow_cfg)) if mlflow_cfg.exists() else {}, enabled=True)
            with tracker.start_run(agent_type=architecture, dataset_split="offline_test",
                                   run_name=f"{model_id}-offline-test") as run:
                target = run if hasattr(run, "log_metrics") else tracker
                target.log_metrics({
                    "composite_score": composite_score, "macro_f1": f1, "macro_precision": precision,
                    "macro_recall": recall, "accuracy": accuracy, "average_reward": avg_reward,
                    "slo_compliance_rate": slo_compliance,
                    "total_storage_cost": float(metrics.get("total_storage_cost", 0.0)),
                    "slo_violations": float(metrics.get("slo_violations", 0)),
                })
            notes.append("Logged to MLflow.")
        except Exception as exc:
            notes.append(f"MLflow skipped: {exc}")

    details = {
        "confusion_matrix": cm.tolist() if cm_valid else [],
        "confusion_empty": cm_empty,
        "per_class": _confusion_summary(cm) if cm_valid and not cm_empty else None,
        "action_pct": action_pct,
        "notes": notes,
    }
    return clean, details


def online_stream_live(record: dict[str, Any], data_path: str, row_limit: int, delay: float) -> Iterator[dict[str, Any]]:
    from src.data.tensor_dataset import load_tensor

    agent, agent_config, env_config = load_saved_agent(record)
    states = load_tensor(data_path, limit=row_limit, mode="normal")
    seq_len = int(agent_config.get("sequence_length", 12))
    env = StorageTieringEnv(env_config)

    total_reward = 0.0
    slo = 0
    migrations = 0
    class_pairs: list[tuple[int, int]] = []
    hidden = None
    steps = max(0, len(states) - seq_len)

    warmup_steps = min(20, max(0, steps))
    for w in range(warmup_steps):
        seq = states[w : w + seq_len]
        try:
            _, hidden, _ = agent.act(seq, hidden=hidden)
        except Exception:
            hidden = None

    for idx in range(warmup_steps, steps):
        seq = states[idx : idx + seq_len]
        action, hidden, _ = agent.act(seq, hidden=hidden)
        result = env.step(seq[-1], action)

        total_reward += result.reward
        slo += int(result.slo_violation)
        migrations += int(result.migration)
        class_pairs.append((recommended_tier_from_state(seq[-1]), result.tier))
        scores = macro_scores(class_pairs)

        flat_state = seq[-1].cpu().numpy().flatten() if hasattr(seq[-1], "cpu") else np.array(seq[-1]).flatten()
        size_norm = float(flat_state[2]) if len(flat_state) > 2 else 0.1

        step_number = idx - warmup_steps + 1
        metrics = {
            "model_id": record["model_id"],
            "architecture": record["architecture"],
            "step": step_number,
            "reward": result.reward,
            "average_reward": total_reward / max(1, step_number),
            "slo_violation_rate": slo / max(1, step_number),
            "migrations": float(migrations),
            "tier": result.tier,
            "tier_name": result.tier_name,
            "latency_ms": result.latency_ms,
            "size_norm": size_norm,
            "hot_occupancy_ratio": result.hot_occupancy_ratio,
            **scores,
        }
        clean_metrics = sanitize_for_arrow(metrics)
        append_metric("online", record["model_id"], clean_metrics)
        yield clean_metrics

        if delay > 0:
            time.sleep(delay)



# ----------------------------------------------------------------------------
# Model management & comparison (used by the "Model Management" and
# "Model Comparison" pages)
# ----------------------------------------------------------------------------
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.\-]+$")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read every valid JSON line of a metrics file (bad lines are skipped)."""
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _read_last_jsonl(path: Path) -> dict[str, Any] | None:
    """Last valid JSON line of a (possibly huge) file, read from its tail only."""
    if not path.exists():
        return None
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            block = min(size, 256 * 1024)
            handle.seek(size - block)
            tail = handle.read().decode("utf-8", errors="ignore").splitlines()
    except OSError:
        return None
    for line in reversed(tail):
        line = line.strip()
        if line:
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def latest_run(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A metrics file is append-only, so re-training under the same id (e.g. the
    `drqn` model from train.py) stacks several runs. Keep only the newest run:
    a new run starts whenever the epoch number stops increasing."""
    start, prev = 0, None
    for i, row in enumerate(rows):
        epoch = row.get("epoch")
        if isinstance(epoch, (int, float)):
            if prev is not None and epoch <= prev:
                start = i
            prev = epoch
    return rows[start:]


def _pick(row: dict[str, Any] | None, *keys: str) -> float | None:
    """First numeric value found under any of `keys` (None if missing)."""
    if not row:
        return None
    for key in keys:
        value = row.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
    return None


def best_online_test_runs(model_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Return each model's highest-scoring completed run without changing stored history."""
    histories = {
        model_id: load_model_metrics(model_id)["online_test"]
        for model_id in model_ids
    }
    return select_best_online_runs(histories)


def load_model_metrics(model_id: str) -> dict[str, Any]:
    """All stored metrics of one model: training epochs, final training score,
    every offline test run, and the last online-stream step."""
    empty = {"train": [], "train_final": [], "offline_test": [], "online_test": [], "online_last": None}
    if not _SAFE_ID.match(model_id or ""):
        return empty
    base = Path(METRICS_DIR)
    return {
        "train": _read_jsonl(base / f"train_{model_id}.jsonl"),
        "train_final": _read_jsonl(base / f"train_final_{model_id}.jsonl"),
        "offline_test": _read_jsonl(base / f"offline_test_{model_id}.jsonl"),
        "online_test": _read_jsonl(base / f"online_test_{model_id}.jsonl"),
        "online_last": _read_last_jsonl(base / f"online_{model_id}.jsonl"),
    }


def build_model_catalog(
    online_overrides: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """One flat row per model: files, hyper-parameters, validation (training) scores,
    latest offline-test scores, online scores and the validation->test gap.

    Includes registry entries whose weight file is gone (file_present=False) so
    stale entries can be cleaned up from the UI.
    """
    registry = {r["model_id"]: r for r in list_registered_models() if r.get("model_id")}
    models: dict[str, dict[str, Any]] = {m["model_id"]: dict(m) for m in list_saved_models()}

    for model_id, record in registry.items():
        if model_id not in models and record.get("architecture") in MODEL_CHOICES:
            models[model_id] = {
                "model_id": model_id,
                "architecture": record["architecture"],
                "path": None,
                "hidden_dim": record.get("hidden_dim"),
                "sort_key": str(record.get("created_at", "")),
                "registered": True,
            }

    catalog: list[dict[str, Any]] = []
    for model_id, info in models.items():
        record = registry.get(model_id, {})
        data = load_model_metrics(model_id)

        train_rows = latest_run(data["train"])
        final = data["train_final"][-1] if data["train_final"] else None
        last_train = train_rows[-1] if train_rows else None
        val = final or last_train or record          # validation scores, best available
        offline_rows = data["offline_test"]
        off = offline_rows[-1] if offline_rows else None
        online_test_rows = data["online_test"]
        # Prefer the completed online-test summary; fall back to an online stream metric.
        online = (online_overrides or {}).get(model_id)
        if online is None:
            online = online_test_rows[-1] if online_test_rows else data["online_last"]
        pure_tier_baselines = _as_mapping((online or {}).get("pure_tier_baselines"))
        online_tier_gb = _as_mapping((online or {}).get("tier_gb"))
        online_tier_decision_counts = _as_mapping((online or {}).get("tier_decision_counts"))

        path = Path(info["path"]) if info.get("path") else None
        size_mb = round(path.stat().st_size / 1_048_576, 3) if path and path.exists() else 0.0

        val_f1 = _pick(val, "f1_score", "macro_f1")
        off_f1 = _pick(off, "macro_f1", "f1_score")
        val_acc = _pick(val, "accuracy")
        off_acc = _pick(off, "accuracy")

        best_epoch = (final or {}).get("best_epoch", (final or {}).get("selected_epoch"))
        catalog.append({
            "model_id": model_id,
            "architecture": info["architecture"],
            "hidden_dim": info.get("hidden_dim") or record.get("hidden_dim"),
            "created_at": str(record.get("created_at") or info.get("sort_key") or "")[:19],
            "registered": bool(info.get("registered")),
            "file_present": bool(path and path.exists()),
            "path": str(path) if path else "",
            "size_mb": size_mb,
            "learning_rate": record.get("learning_rate"),
            "batch_size": record.get("batch_size"),
            "epochs_planned": record.get("epochs"),
            "save_destination": record.get("save_destination"),
            "epochs_run": len(train_rows),
            "best_epoch": best_epoch,
            "training_time_s": _pick(final, "training_time") or record.get("training_time"),
            "val_accuracy": val_acc,
            "val_precision": _pick(val, "precision", "macro_precision"),
            "val_recall": _pick(val, "recall", "macro_recall"),
            "val_f1": val_f1,
            "val_reward": _pick(val, "average_reward"),
            "offline_runs": len(offline_rows),
            "offline_accuracy": off_acc,
            "offline_precision": _pick(off, "macro_precision", "precision"),
            "offline_recall": _pick(off, "macro_recall", "recall"),
            "offline_f1": off_f1,
            "offline_composite": _pick(off, "composite_score"),
            "offline_reward": _pick(off, "average_reward"),
            "offline_slo_compliance": _pick(off, "slo_compliance_rate"),
            "offline_storage_cost": _pick(off, "total_storage_cost"),
            "offline_slo_violations": _pick(off, "slo_violations"),
            "offline_collapsed": bool(off.get("is_mode_collapsed")) if off else None,
            "gap_accuracy": (val_acc - off_acc) if None not in (val_acc, off_acc) else None,
            "gap_f1": (val_f1 - off_f1) if None not in (val_f1, off_f1) else None,
            "online_accuracy": _pick(online, "accuracy"),
            "online_f1": _pick(online, "f1_score"),
            "online_reward": _pick(online, "average_reward"),
            "online_test_runs": len(online_test_rows),
            "online_run_id": (online or {}).get("run_id"),
            "online_comparison_score": _pick(online, "comparison_score"),
            "online_avg_latency_ms": _pick(online, "avg_latency_ms"),
            "online_total_storage_cost": _pick(online, "total_storage_cost"),
            "online_avg_storage_cost": _pick(online, "avg_storage_cost"),
            "online_final_cost_run_rate": _pick(online, "final_cost_run_rate"),
            **{
                f"online_{tier.lower()}_{metric}": _pick(pure_tier_baselines.get(tier), metric)
                for tier in ("Hot", "Warm", "Cold")
                for metric in ("total_storage_cost", "avg_storage_cost", "avg_latency_ms", "final_cost_run_rate")
            },
            **{
                f"online_{tier.lower()}_data_gb": _pick(online_tier_gb, tier)
                for tier in ("Hot", "Warm", "Cold")
            },
            "online_total_data_gb": _pick(online, "distinct_volume_data_gb"),
            "online_workload_path": (online or {}).get("workload_path"),
            "online_environment_signature": (online or {}).get("environment_signature"),
            "online_record_limit": _pick(online, "record_limit"),
            **{
                f"online_{tier.lower()}_baseline_data_gb": _pick(pure_tier_baselines.get(tier), "total_data_gb")
                for tier in ("Hot", "Warm", "Cold")
            },
            **{
                f"online_{tier.lower()}_baseline_macro_f1": _pick(pure_tier_baselines.get(tier), "macro_f1")
                for tier in ("Hot", "Warm", "Cold")
            },
            **{
                f"online_{tier.lower()}_decisions": _pick(online_tier_decision_counts, tier)
                for tier in ("Hot", "Warm", "Cold")
            },
            "online_decisions": _pick(online, "decisions"),
            "online_records_processed": _pick(online, "records_processed"),
            "sort_key": info.get("sort_key", ""),
        })

    catalog.sort(key=lambda r: r["sort_key"], reverse=True)
    return catalog


def training_curves(model_ids: list[str], metric: str = "f1_score") -> dict[str, dict[int, float]]:
    """{model_id: {epoch: value}} from the newest training run of each model."""
    curves: dict[str, dict[int, float]] = {}
    for model_id in model_ids:
        rows = latest_run(load_model_metrics(model_id)["train"])
        series = {
            int(r["epoch"]): float(r[metric])
            for r in rows
            if isinstance(r.get("epoch"), (int, float)) and isinstance(r.get(metric), (int, float))
        }
        if series:
            curves[model_id] = series
    return curves


def latest_offline_action_pct(model_id: str) -> dict[str, float]:
    """Action mix of the newest offline test, e.g. {'NOOP': 24.7, 'HOT': 0.1, ...}."""
    rows = load_model_metrics(model_id)["offline_test"]
    if not rows:
        return {}
    text = str(rows[-1].get("action_distribution", ""))
    return {name: float(value) for name, value in re.findall(r"([A-Z]+)=([0-9.]+)%", text)}


def delete_models_full(model_ids: list[str], delete_metrics: bool = True) -> dict[str, dict[str, Any]]:
    """Delete models completely: weight files in models/ and checkpoints/, registry
    entries, saved config, and (optionally) metric history + saved CSVs.

    Only files named exactly after the model id are touched. MLflow runs and
    MongoDB documents are NOT removed. Returns {model_id: {ok, removed, errors}}.
    """
    reports: dict[str, dict[str, Any]] = {}
    deleted_ids: set[str] = set()

    for model_id in model_ids:
        removed: list[str] = []
        errors: list[str] = []
        if not _SAFE_ID.match(model_id or ""):
            reports[model_id] = {"ok": False, "removed": [], "errors": ["Invalid model id."]}
            continue

        targets = [Path("models") / f"{model_id}.pt", Path("checkpoints") / f"{model_id}.pt",
                   Path(CONFIG_DIR) / f"{model_id}_config.json"]
        if delete_metrics:
            base = Path(METRICS_DIR)
            for kind in ("train", "train_final", "offline_test", "online", "online_stream"):
                targets.append(base / f"{kind}_{model_id}.jsonl")
            saved = base / "saved"
            targets += [saved / f"{model_id}.csv",
                        saved / f"{model_id}_offline_test.csv",
                        saved / f"{model_id}_offline_test_confusion_matrix.csv"]

        for target in targets:
            if target.exists():
                try:
                    target.unlink()
                    removed.append(str(target))
                except OSError as exc:      # e.g. file still open on Windows
                    errors.append(f"{target}: {exc}")

        if not errors:
            deleted_ids.add(model_id)
        reports[model_id] = {"ok": not errors, "removed": removed, "errors": errors}

    # Registry: rewrite once without the deleted ids
    registry_path = Path(REGISTRY_PATH)
    if deleted_ids and registry_path.exists():
        try:
            kept = []
            with registry_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        if json.loads(line).get("model_id") in deleted_ids:
                            continue
                    except json.JSONDecodeError:
                        pass
                    kept.append(line)
            with registry_path.open("w", encoding="utf-8") as handle:
                handle.write("".join(line + "\n" for line in kept))
            for model_id in deleted_ids:
                reports[model_id]["removed"].append(f"{registry_path} (entry)")
        except OSError as exc:
            for model_id in deleted_ids:
                reports[model_id]["ok"] = False
                reports[model_id]["errors"].append(f"{registry_path}: {exc}")

    return reports
