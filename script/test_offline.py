from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent.factory import MODEL_CHOICES, build_agent, checkpoint_path
from src.data.tensor_dataset import load_tensor
from src.storage.mongo_client import MongoLogger
from src.tracking.mlflow_client import MLflowTracker
from src.utils.yaml_func import load_yaml
from src.utils.metrics import append_metric


def sample_evaluation_windows(
    states: torch.Tensor, seq_len: int, limit: int | None
) -> torch.Tensor:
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
    return torch.stack(
        [states[start : start + seq_len] for start in starts.tolist()]
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Offline evaluation for direct placement storage agents.")
    parser.add_argument("--test-data", default="data/process_data/test_offline_features.pt", help="test data location")
    parser.add_argument(
        "--limit",
        type=int,
        default=10000,
        help="evaluation windows sampled evenly across the test timeline; 0 evaluates all",
    )
    parser.add_argument("--model", choices=MODEL_CHOICES, default="drqn", help="model name [drqn, dqn, double_dqn, pure_lstm]")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="checkpoint path; defaults to the configured path for the selected model",
    )
    parser.add_argument("--no-mongo", action="store_true", help="Disable mongo storage")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow experiment tracking")
    
    # NEW: Allow overriding architecture dimensions from the CLI to match checkpoints
    parser.add_argument("--hidden-dim", type=int, default=None, help="Override the hidden layer size (e.g., 256 or 512)")
    parser.add_argument("--input-dim", type=int, default=None, help="Override the input/state feature dimension (e.g., 5 or 512)")
    parser.add_argument("--action-dim", type=int, default=4, help="Override the action dimension (e.g., 4 for NOOP, HOT, WARM, COLD)")
    
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    agent_config = load_yaml("confige/agent_config.yaml")
    env_config = load_yaml("confige/env_config.yaml")
    
    # Inject CLI overrides into the configuration before building the model
    if args.hidden_dim is not None:
        agent_config["hidden_dim"] = args.hidden_dim
        agent_config["hidden_size"] = args.hidden_dim  # Fallback for some architectures
        
    if args.input_dim is not None:
        agent_config["input_size"] = args.input_dim
        env_config["state_dim"] = args.input_dim
        
    if args.action_dim is not None:
        agent_config["action_dim"] = args.action_dim
        agent_config["output_size"] = args.action_dim # Fallback for some architectures
        env_config["action_dim"] = args.action_dim

    try:
        mlflow_config = load_yaml("confige/mlflow_config.yaml")
    except FileNotFoundError:
        mlflow_config = {}

    agent = build_agent(args.model, agent_config, env_config)
    seq_len = int(agent_config.get("sequence_length", 16))

    checkpoint = args.checkpoint or checkpoint_path(agent_config, args.model)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found at '{checkpoint}'. Please train the model first.")

    agent.load(checkpoint)
    print(f"Loaded {args.model.upper()} agent checkpoint from: {checkpoint}")

    test_states = load_tensor(args.test_data, limit=None, mode="normal")
    evaluation_states = sample_evaluation_windows(
        test_states, seq_len, args.limit if args.limit > 0 else None
    )
    if evaluation_states.ndim == 3 or args.model in ("dqn", "double_dqn"):
        evaluation_count = len(evaluation_states)
    else:
        evaluation_count = len(evaluation_states) - seq_len + 1
    print(
        f"Evaluating {evaluation_count} windows sampled across "
        f"{len(test_states)} chronological test rows..."
    )

    metrics = agent.evaluate_states(evaluation_states, seq_len)

    # Multi-metric extraction
    accuracy = float(metrics.get("accuracy", 0.0))
    f1 = float(metrics.get("macro_f1", metrics.get("f1_score", 0.0)))
    precision = float(metrics.get("macro_precision", metrics.get("precision", 0.0)))
    recall = float(metrics.get("macro_recall", metrics.get("recall", 0.0)))
    slo_compliance = 1.0 - float(metrics.get("slo_violation_rate", 0.0))
    avg_reward = float(metrics.get("average_reward", metrics.get("val_reward", 0.0)))

    # Format Action Breakdown dynamically based on action_dim
    if args.action_dim == 4:
        action_names = ["NOOP", "HOT", "WARM", "COLD"]
    else:
        action_names = [f"ACT_{i}" for i in range(args.action_dim)]
        
    action_pct = metrics.get("action_pct", {})
    action_dist_str = ", ".join(
        f"{action_names[a]}={action_pct.get(a, action_pct.get(str(a), 0.0)):.2f}%"
        for a in range(args.action_dim)
    )

    # Detect Single-Label Mode Collapse
    per_class_recalls = []
    if "per_class_recall" in metrics:
        pcr = metrics["per_class_recall"]
        if isinstance(pcr, dict):
            per_class_recalls = [float(v) for v in pcr.values()]
        elif isinstance(pcr, (list, tuple)):
            per_class_recalls = [float(v) for v in pcr]

    has_zero_recall = any(r == 0.0 for r in per_class_recalls) if per_class_recalls else (f1 < 0.20)
    is_accuracy_collapsed = (0.32 <= accuracy <= 0.36) and (f1 < 0.35)
    is_mode_collapsed = has_zero_recall or is_accuracy_collapsed

    # Composite Score Calculation
    reward_scale = 0.001 * avg_reward
    composite_score = (0.35 * f1) + (0.25 * precision) + (0.25 * recall) + (0.15 * accuracy) + reward_scale
    if is_mode_collapsed:
        composite_score *= 0.10

    metrics.update(
        {
            "phase": "offline_test",
            "model": args.model,
            "accuracy": accuracy,
            "macro_f1": f1,
            "macro_precision": precision,
            "macro_recall": recall,
            "composite_score": composite_score,
            "is_mode_collapsed": is_mode_collapsed,
            "slo_compliance_rate": slo_compliance,
            "checkpoint": str(checkpoint),
            "action_distribution": action_dist_str,
        }
    )

    metric_path = append_metric("offline_test", args.model, metrics)

    collapse_status = "WARNING: Single-Label Collapse Detected!" if is_mode_collapsed else "NO (Balanced Predictions)"
    print(
        f"\n[Offline Test Results]\n"
        f"  Model:               {args.model}\n"
        f"  Action Distribution: {action_dist_str}\n"
        f"  Composite Score:     {composite_score:.5f}\n"
        f"  Macro F1:            {f1:.5f}\n"
        f"  Macro Precision:     {precision:.5f}\n"
        f"  Macro Recall:        {recall:.5f}\n"
        f"  Accuracy:            {accuracy:.5f}\n"
        f"  Average Reward:      {avg_reward:.5f}\n"
        f"  SLO Compliance Rate: {slo_compliance:.5f}\n"
        f"  Storage Cost (total):{metrics.get('total_storage_cost', 0.0):.5f}\n"
        f"  SLA Violations:      {metrics.get('slo_violations', 0)}\n"
        f"  Mode Collapsed:      {collapse_status}\n"
        f"Saved offline metrics to: {metric_path}"
    )

    if not args.no_mongo:
        try:
            MongoLogger(load_yaml("confige/mongodb_config.yaml")).insert_metric(metrics)
            print("Successfully logged offline evaluation metrics to MongoDB.")
        except Exception as exc:
            print(f"Mongo offline test metric skipped: {exc}")

    tracker = MLflowTracker(mlflow_config, enabled=not args.no_mlflow)
    with tracker.start_run(agent_type=args.model, dataset_split="offline_test", run_name=f"{args.model}-offline-test") as run:
        run.log_metrics(
            {
                "composite_score": composite_score,
                "macro_f1": f1,
                "macro_precision": precision,
                "macro_recall": recall,
                "accuracy": accuracy,
                "average_reward": avg_reward,
                "slo_compliance_rate": slo_compliance,
                "total_storage_cost": metrics.get("total_storage_cost", 0.0),
                "slo_violations": metrics.get("slo_violations", 0),
            }
        )
        run.set_tags(
            {
                "checkpoint": str(checkpoint),
                "is_mode_collapsed": str(is_mode_collapsed),
            }
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
