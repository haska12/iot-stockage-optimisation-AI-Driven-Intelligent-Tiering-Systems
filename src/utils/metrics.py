from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


METRICS_DIR = Path("metrics")
REGISTRY_PATH = METRICS_DIR / "model_registry.jsonl"
CONFIG_DIR = METRICS_DIR / "configs"


def append_metric(kind: str, model: str, payload: dict[str, Any], metrics_dir: str | Path = METRICS_DIR) -> Path:
    output_dir = Path(metrics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{kind}_{model}.jsonl"
    row = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "kind": kind,
        "model": model,
        **payload,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, default=str) + "\n")
    return path


def aggregate_episode_metrics(infos: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates the per-step `info` dicts returned by StorageTieringEnv.step()
    into the per-episode figures Phase 4.2 requires alongside loss/reward:
    SLA (SLO) violations, storage cost, and average tier occupancy.
    Safe to call with an empty list.
    """
    steps = len(infos)
    if steps == 0:
        return {
            "slo_violations": 0,
            "slo_violation_rate": 0.0,
            "total_storage_cost": 0.0,
            "avg_storage_cost": 0.0,
            "migrations": 0,
            "migration_rate": 0.0,
            "avg_tier_occupancy_pct": [0.0, 0.0, 0.0],
        }

    slo_violations = sum(1 for info in infos if info.get("slo_violation"))
    migrations = sum(1 for info in infos if info.get("migration"))
    total_storage_cost = sum(float(info.get("storage_cost", 0.0)) for info in infos)

    occupancy_rows = [info.get("tier_occupancy_ratios", [0.0, 0.0, 0.0]) for info in infos]
    num_tiers = len(occupancy_rows[0]) if occupancy_rows else 3
    avg_occupancy_pct = [
        round(100.0 * sum(row[t] for row in occupancy_rows) / steps, 2) for t in range(num_tiers)
    ]

    return {
        "slo_violations": slo_violations,
        "slo_violation_rate": slo_violations / steps,
        "total_storage_cost": total_storage_cost,
        "avg_storage_cost": total_storage_cost / steps,
        "migrations": migrations,
        "migration_rate": migrations / steps,
        "avg_tier_occupancy_pct": avg_occupancy_pct,
    }


def dataset_tier_occupancy_pct(
    states: Any,
    predicted_tiers: list[int],
    capacities: list[float],
    size_norm_scale: float = 1.0,
) -> list[float]:
    """Estimate dataset utilization by summing item sizes per predicted tier.

    Unlike episode occupancy, this treats each validation row as an item in a
    population and does not reset or move one shared environment item.
    """
    if len(states) != len(predicted_tiers):
        raise ValueError("states and predicted_tiers must have the same length")
    totals = [0.0 for _ in capacities]
    for state, tier in zip(states, predicted_tiers):
        if 0 <= tier < len(totals):
            totals[tier] += max(0.0, float(state[2])) * size_norm_scale
    return [
        round(100.0 * total / capacity, 2) if capacity > 0 else 0.0
        for total, capacity in zip(totals, capacities)
    ]


def predicted_tier_episode_occupancy_pct(
    states: Any,
    predicted_tiers: list[int],
    capacities: list[float],
    size_norm_scale: float = 1.0,
    episode_length: int = 100,
) -> list[float]:
    """Average occupancy for predicted placements over fixed-size episodes."""
    if len(states) != len(predicted_tiers):
        raise ValueError("states and predicted_tiers must have the same length")
    if episode_length < 1:
        raise ValueError("episode_length must be positive")

    episode_ratios: list[list[float]] = []
    for start in range(0, len(states), episode_length):
        totals = [0.0 for _ in capacities]
        for state, tier in zip(states[start : start + episode_length], predicted_tiers[start : start + episode_length]):
            if 0 <= tier < len(totals):
                totals[tier] += max(0.0, float(state[2])) * size_norm_scale
        episode_ratios.append([
            total / capacity if capacity > 0 else 0.0
            for total, capacity in zip(totals, capacities)
        ])

    return [
        round(100.0 * sum(row[tier] for row in episode_ratios) / len(episode_ratios), 2)
        for tier in range(len(capacities))
    ]


def read_metrics(metrics_dir: str | Path = METRICS_DIR) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(metrics_dir).glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def _metric_number(row: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
    return None


def online_comparison_score(
    f1: float,
    cost: float,
    latency: float,
    best_cost: float,
    best_latency: float,
) -> float | None:
    """Same 50% F1 / 25% relative cost / 25% relative latency score as Model Comparison."""
    values = (f1, cost, latency, best_cost, best_latency)
    if not all(math.isfinite(float(value)) for value in values):
        return None
    if cost <= 0 or latency <= 0 or best_cost <= 0 or best_latency <= 0:
        return None
    return 100.0 * (
        0.50 * max(0.0, min(1.0, f1))
        + 0.25 * best_cost / cost
        + 0.25 * best_latency / latency
    )


def select_best_online_runs(
    histories: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Select each model's highest-scoring completed online run without changing history."""
    runs_by_model: dict[str, list[dict[str, Any]]] = {}
    candidates: list[dict[str, Any]] = []
    for model_id, history in histories.items():
        valid_runs = []
        for index, run in enumerate(history):
            reason = str(run.get("reason") or "").strip().lower()
            processed = _metric_number(run, "records_processed")
            record_limit = _metric_number(run, "record_limit")
            completed = reason in {"data limit reached", "producer finished and lag drained"}
            if not reason and processed is not None and record_limit is not None:
                completed = processed >= record_limit
            if (
                not completed
                or run.get("placement_error")
                or (_metric_number(run, "capacity_rejections") or 0) > 0
            ):
                continue
            f1 = _metric_number(run, "f1_score", "macro_f1")
            cost = _metric_number(run, "final_cost_run_rate")
            latency = _metric_number(run, "avg_latency_ms")
            if f1 is None or cost is None or latency is None or cost <= 0 or latency <= 0:
                continue
            candidate = {**run, "_history_index": index}
            valid_runs.append(candidate)
            candidates.append(candidate)
        runs_by_model[model_id] = valid_runs

    if not candidates:
        return {}
    best_cost = min(float(run["final_cost_run_rate"]) for run in candidates)
    best_latency = min(float(run["avg_latency_ms"]) for run in candidates)
    selected: dict[str, dict[str, Any]] = {}
    for model_id, runs in runs_by_model.items():
        ranked = []
        for run in runs:
            f1 = _metric_number(run, "f1_score", "macro_f1")
            if f1 is None:
                continue
            score = online_comparison_score(
                f1,
                float(run["final_cost_run_rate"]),
                float(run["avg_latency_ms"]),
                best_cost,
                best_latency,
            )
            if score is not None:
                ranked.append((score, int(run["_history_index"]), run))
        if ranked:
            score, _, run = max(ranked, key=lambda item: (item[0], item[1]))
            selected[model_id] = {
                key: value for key, value in run.items() if key != "_history_index"
            } | {"comparison_score": score}
    return selected


def latest_checkpoint(model: str) -> Path:
    return Path("checkpoints") / f"{model}.pt"


def save_config(model_id: str, config: dict[str, Any]) -> Path:
    """Save hyperparameter configuration for a model"""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config_path = CONFIG_DIR / f"{model_id}_config.json"
    config["saved_at"] = datetime.now(timezone.utc).isoformat()
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, default=str)
    return config_path


def load_config(model_id: str) -> dict[str, Any] | None:
    """Load hyperparameter configuration for a model"""
    config_path = CONFIG_DIR / f"{model_id}_config.json"
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    return None


def register_model(record: dict[str, Any]) -> Path:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    row = {"created_at": datetime.now(timezone.utc).isoformat(), **record}
    with REGISTRY_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, default=str) + "\n")
    return REGISTRY_PATH


def list_registered_models() -> list[dict[str, Any]]:
    if not REGISTRY_PATH.exists():
        return []
    records: list[dict[str, Any]] = []
    with REGISTRY_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    latest: dict[str, dict[str, Any]] = {}
    for record in records:
        latest[record["model_id"]] = record
    return sorted(latest.values(), key=lambda item: item.get("created_at", ""), reverse=True)


def delete_model(model_id: str) -> tuple[bool, str]:
    """Delete a model checkpoint and its registry entry. Returns (success, message)"""
    try:
        # Delete checkpoint file
        checkpoint_path = Path("models") / f"{model_id}.pt"
        if checkpoint_path.exists():
            checkpoint_path.unlink()
        
        # Remove from registry
        if REGISTRY_PATH.exists():
            records = []
            with REGISTRY_PATH.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        record = json.loads(line)
                        if record.get("model_id") != model_id:
                            records.append(record)
            
            with REGISTRY_PATH.open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, default=str) + "\n")
        
        # Delete config file
        config_path = CONFIG_DIR / f"{model_id}_config.json"
        if config_path.exists():
            config_path.unlink()
        
        # Delete associated metrics files
        metrics_dir = Path("metrics")
        for pattern in ["train_", "offline_test_", "online_stream_"]:
            for path in metrics_dir.glob(f"{pattern}{model_id}.jsonl"):
                path.unlink()
        
        return True, f"Model '{model_id}' deleted successfully"
    except Exception as e:
        return False, f"Error deleting model: {str(e)}"

def print_debug_confusion_matrix(cm: list[list[int]], labels: list[str] = None):
    if labels is None:
        labels = ["HOT", "WARM", "COLD"]

    print("[debug] confusion matrix (rows=true, cols=pred):")
    print(f"{'':15}" + "".join(f"{label:>8}" for label in labels))

    for i, label in enumerate(labels):
        row = cm[i] if i < len(cm) else [0] * len(labels)
        total = sum(row)
        recall = (row[i] / total) if total > 0 else 0.0
        row_counts = "".join(f"{val:>8}" for val in row)
        print(f"    true={label:>5}   {row_counts}   (n={total}, recall={recall:.3f})")