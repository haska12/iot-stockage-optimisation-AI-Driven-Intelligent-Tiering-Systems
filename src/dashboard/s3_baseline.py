from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

from src.pipelines.workflows_online_test import TIER_NAMES, simulate_s3_intelligent_tiering
from src.pipelines.live_workflows import list_saved_models, load_model_metrics, load_saved_agent
from src.utils.metrics import append_metric
from src.utils.yaml_func import load_yaml


ROOT = Path(__file__).resolve().parents[2]
S3_MODEL_ID = "s3_intelligent_tiering"


def _trace_files() -> list[Path]:
    data_root = ROOT / "data"
    return sorted(path for path in data_root.rglob("*.parquet") if "online_runs" not in path.parts)


def render_s3_baseline_simulator() -> None:
    st.header("Rule-Based (S3) Baseline Simulator")
    st.caption(
        "S3-inspired access-frequency simulation: objects start Hot, reads promote immediately to Hot, "
        "and no-read event steps move them to Warm and then Cold. Thresholds count events per volume, not days. "
        "This baseline models the tiering rule and simulated cost/latency; it does not enforce physical tier capacity."
    )

    files = _trace_files()
    if not files:
        st.warning(f"No Parquet traces found under `{ROOT / 'data'}`.")
        return

    labels = {path.relative_to(ROOT).as_posix(): path for path in files}
    options = list(labels)
    preferred = "data/process_data/test_online_raw.parquet"
    default_index = options.index(preferred) if preferred in options else 0
    selected = st.selectbox("Trace workload", options, index=default_index)
    trace = labels[selected]
    try:
        row_count = int(pq.ParquetFile(trace).metadata.num_rows)
    except Exception as exc:
        st.error(f"Cannot read this Parquet trace: {exc}")
        return

    saved_models = [m for m in list_saved_models() if m.get("path") and Path(str(m["path"])).exists()]
    environment_options = ["Current confige/env_config.yaml"] + [str(m["model_id"]) for m in saved_models]
    environment_choice = st.selectbox(
        "Tiering cost/latency configuration",
        environment_options,
        help="Choose an RL model to reuse its saved environment configuration for an apples-to-apples comparison.",
    )

    left, right, limit_col = st.columns(3)
    warm_steps = left.number_input("Warm Idle Steps", min_value=1, value=30, step=1)
    cold_steps = right.number_input("Cold Idle Steps", min_value=2, value=90, step=1)
    record_limit = limit_col.number_input(
        "Maximum trace records",
        min_value=1,
        max_value=max(1, row_count),
        value=min(100_000, max(1, row_count)),
        step=min(10_000, max(1, row_count)),
    )
    st.caption(f"Trace contains {row_count:,} rows. Simulation preserves the Parquet row order.")

    if int(cold_steps) <= int(warm_steps):
        st.error("Cold Idle Steps must be greater than Warm Idle Steps.")
        return

    if st.button("Run Baseline Simulation", type="primary"):
        try:
            with st.spinner("Loading environment settings and replaying the trace..."):
                env_config = load_yaml(ROOT / "confige" / "env_config.yaml") or {}
                reference_model_id = None
                if environment_choice != "Current confige/env_config.yaml":
                    reference = next(m for m in saved_models if str(m["model_id"]) == environment_choice)
                    reference = {**reference, "model_path": reference["path"]}
                    _, _, env_config = load_saved_agent(reference)
                    reference_model_id = environment_choice
                result = simulate_s3_intelligent_tiering(
                    trace_path=trace,
                    env_config=env_config,
                    max_records=int(record_limit),
                    idle_warm_threshold=int(warm_steps),
                    idle_cold_threshold=int(cold_steps),
                    scaler_path=ROOT / "data" / "scaler" / "scalers.json",
                )
                result["reference_model_id"] = reference_model_id
                append_metric(
                    "online_test",
                    S3_MODEL_ID,
                    result,
                )
            st.session_state["latest_s3_baseline"] = result
            st.success("Baseline results saved with the online-test metrics.")
        except Exception as exc:
            st.error(f"Baseline simulation failed: {exc}")

    saved_runs = load_model_metrics(S3_MODEL_ID).get("online_test", [])
    result = st.session_state.get("latest_s3_baseline") or (saved_runs[-1] if saved_runs else None)
    if not result:
        return

    st.subheader("Latest S3 Baseline Results")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Macro F1", f"{float(result['macro_f1']):.4f}")
    k2.metric("Test storage cost", f"{float(result['test_storage_cost']):,.2f}")
    k3.metric("Average latency", f"{float(result['avg_latency_ms']):.2f} ms")
    k4.metric("Final cost run-rate", f"{float(result['final_cost_run_rate']):,.2f}")
    st.caption(
        f"Trace `{Path(result['workload_path']).name}` · {int(result['records_processed']):,} decisions across "
        f"{int(result['distinct_volumes']):,} volumes · "
        f"idle thresholds {int(result['idle_warm_threshold'])}/{int(result['idle_cold_threshold'])} steps · "
        f"migrations {int(result['migrations']):,} · "
        f"environment: {result.get('reference_model_id') or 'current YAML'}"
    )
    tiers = pd.DataFrame({
        "Tier": TIER_NAMES,
        "Decision count": [result["decision_counts"][name] for name in TIER_NAMES],
        "Decision share (%)": [result["tier_decision_share_pct"][name] for name in TIER_NAMES],
        "Current data (GB)": [result["tier_gb"][name] for name in TIER_NAMES],
    })
    st.dataframe(tiers, hide_index=True, width='stretch')
