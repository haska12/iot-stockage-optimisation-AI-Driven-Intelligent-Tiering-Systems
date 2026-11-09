from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.dashboard.workflows import (
    check_torch_runtime,initialize_backend_services
)
from src.utils.yaml_func import load_merged_agent_config,load_yaml
from src.utils.model_ids import make_model_id
from src.agent.factory import MODEL_CHOICES
from src.utils.metrics import select_best_online_runs
from src.pipelines.live_workflows import (
    load_saved_agent, train_live, evaluate_offline, list_saved_models,
    build_model_catalog, load_model_metrics, latest_run, training_curves,
    latest_offline_action_pct, delete_models_full, _as_mapping,
)



@st.cache_resource
def cached_torch_check():
    return check_torch_runtime()


def save_named_metrics(df: pd.DataFrame, name: str) -> Path:
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()).strip("_")
    if not safe_name:
        raise ValueError("Enter a file name before saving.")
    output_dir = Path("metrics") / "saved"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{safe_name}.csv"
    df.to_csv(output, index=False)
    return output



def _rerun() -> None:
    if hasattr(st, "rerun"):
        st.rerun()
    else:  # older Streamlit
        st.experimental_rerun()


NUMERIC_CATALOG_COLS = [
    "hidden_dim", "size_mb", "epochs_run", "best_epoch", "training_time_s",
    "val_accuracy", "val_precision", "val_recall", "val_f1", "val_reward",
    "offline_runs", "offline_accuracy", "offline_precision", "offline_recall", "offline_f1",
    "offline_composite", "offline_reward", "offline_slo_compliance", "offline_storage_cost",
    "offline_slo_violations", "gap_accuracy", "gap_f1", "online_accuracy", "online_f1", "online_reward",
    "online_avg_latency_ms", "online_total_storage_cost", "online_final_cost_run_rate",
    "online_decisions", "online_records_processed", "online_record_limit",
    "online_comparison_score",
]


def catalog_frame(
    online_overrides: dict[str, dict] | None = None,
) -> pd.DataFrame:
    df = pd.DataFrame(build_model_catalog(online_overrides=online_overrides))
    for col in NUMERIC_CATALOG_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


@st.cache_resource(show_spinner="Starting backend services...")
def startup_once() -> list[str]:
    return initialize_backend_services()


try:
    startup_logs = startup_once()
except Exception as e:
    startup_logs = [f"Backend startup warning: {e}"]

with st.sidebar:
    st.subheader("System Status")
    torch_ok, torch_message = cached_torch_check()
    if torch_ok:
        st.success(torch_message)
    else:
        st.warning(torch_message)

    with st.expander(" Initialization Logs", expanded=False):
        for line in startup_logs:
            st.caption(line)
    st.set_page_config(
    page_title="Model Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
    )

    page = st.radio(
        "Page",
        ["Training", "Offline Evaluation", "Online Testing", "Rule-Based (S3) Baseline Simulator", "Model Management", "Model Comparison"],
    )


if page == "Training":
    st.header("Training Page")
    yaml_path = "confige/models_config.yaml"
    try:
        CONFIG_DEFAULTS = load_yaml(yaml_path)
    except Exception:
        st.error(f"Configuration file `{yaml_path}` not found!")
        st.stop()

    def update_architecture_defaults():
        selected_arch = st.session_state["selected_architecture"]
        fallback_key = MODEL_CHOICES[0] if MODEL_CHOICES else None
        defaults = CONFIG_DEFAULTS.get(selected_arch, CONFIG_DEFAULTS.get(fallback_key, {}))
        if defaults:
            st.session_state["model_id"] = make_model_id(selected_arch)
            st.session_state["learning_rate"] = defaults.get("learning_rate", 0.00038)
            st.session_state["batch_size"] = defaults.get("batch_size", 128)
            st.session_state["hidden_dim"] = defaults.get("hidden_dim", 256)
            st.session_state["epochs"] = defaults.get("epochs", 30)
            st.session_state["steps_per_epoch"] = defaults.get("steps_per_epoch", 1000)
            st.session_state["row_limit"] = defaults.get("row_limit", 5444820)
            st.session_state["val_limit"] = defaults.get("val_limit", 90000)
            st.session_state["accuracy_threshold"] = defaults.get("accuracy_threshold", 0.95)
            st.session_state["train_path"] = defaults.get("train_path", "data/process_data/train_features.pt")
            st.session_state["validation_path"] = defaults.get("validation_path", "data/process_data/val_features.pt")
            st.session_state["pretrain_epochs"] = defaults.get("pretrain_epochs", 8)
            st.session_state["min_td_epochs"] = defaults.get("min_td_epochs", 3)
            st.session_state["confirm_epochs"] = defaults.get("confirm_epochs", 3)
            st.session_state["patience"] = defaults.get("patience", 10)
            st.session_state["replay_refresh_size"] = defaults.get("replay_refresh_size", 10000)

    if "selected_architecture" not in st.session_state:
        st.session_state["selected_architecture"] = MODEL_CHOICES[0] if MODEL_CHOICES else None
        update_architecture_defaults()

    for _key, _val in {
        "pretrain_epochs": 8, "min_td_epochs": 3, "confirm_epochs": 3,
        "patience": 10, "replay_refresh_size": 10000,
    }.items():
        st.session_state.setdefault(_key, _val)

    s1, s2 = st.columns(2)
    architecture = s1.selectbox(
        "Model architecture", 
        MODEL_CHOICES, 
        key="selected_architecture", 
        on_change=update_architecture_defaults
    )
    model_id = s2.text_input("Model ID / save name", st.session_state.get("model_id", make_model_id(architecture)))

    c1, c2, c3, c4 = st.columns(4)
    learning_rate = c1.number_input("Learning rate", min_value=0.00001, max_value=1.0, format="%.9f", key="learning_rate")
    batch_size = c2.number_input("Batch size", min_value=1, max_value=2048, step=8, key="batch_size")
    hidden_dim = c3.number_input("Hidden size", min_value=8, max_value=512, step=8, key="hidden_dim")
    epochs = c4.number_input("Epochs", min_value=1, max_value=500, key="epochs")

    p1, p2, p3, p4 = st.columns(4)
    steps_per_epoch = p1.number_input("Steps per epoch", min_value=1, max_value=10000, step=50, key="steps_per_epoch")
    train_row_limit = p2.number_input("Tensor train limit", min_value=0, step=1000, key="row_limit")
    val_data_limit = p3.number_input(
        "Validation limit (0 = all)",
        min_value=0,
        step=1000,
        key="val_limit",
        help="Maximum validation rows sampled across the full validation tensor. Enter 0 to use every row.",
    )
    accuracy_threshold = p4.number_input(
        "Accuracy threshold", min_value=0.0, max_value=1.0, step=0.01, key="accuracy_threshold",
        help="Checkpoint eligibility gate. Training only stops on it after it has held for "
             "'Confirm epochs' in a row (see Advanced).",
    )

    with st.expander("Advanced: stopping & replay settings", expanded=False):
        a1, a2, a3, a4, a5 = st.columns(5)
        pretrain_epochs = a1.number_input(
            "Pretrain epochs (BC only)", min_value=0, max_value=100, key="pretrain_epochs",
            help="Epochs of behavior-cloning before the TD phase starts.",
        )
        min_td_epochs = a2.number_input(
            "Min TD epochs before stop", min_value=0, max_value=50, key="min_td_epochs",
            help="No early stop before pretrain epochs + this many TD epochs.",
        )
        confirm_epochs = a3.number_input(
            "Confirm epochs", min_value=1, max_value=20, key="confirm_epochs",
            help="Accuracy target must hold this many epochs in a row to stop.",
        )
        patience = a4.number_input(
            "Patience (TD epochs)", min_value=1, max_value=100, key="patience",
            help="Stop when the 3-epoch average F1 has not improved for this many epochs.",
        )
        replay_refresh_size = a5.number_input(
            "Replay refresh / epoch", min_value=2000, max_value=200000, step=2000, key="replay_refresh_size",
            help="Fresh sequences added each epoch. Larger = less memorization, slower epochs.",
        )

    t1, t2, t3 = st.columns(3)
    train_path = t1.text_input("Training tensor", key="train_path")
    val_path = t2.text_input("Validation tensor", key="validation_path")
    save_destination = t3.radio("Save Final Model To:", ["Local Only", "MLflow Only", "Both"])

    start_clicked = st.button("Start Training", type="primary")
    if start_clicked and int(epochs) <= int(pretrain_epochs) + int(min_td_epochs):
        st.warning(
            f"Epochs ({int(epochs)}) must be larger than pretrain epochs + min TD epochs "
            f"({int(pretrain_epochs) + int(min_td_epochs)}), otherwise early stopping can never trigger."
        )

    if start_clicked:
        status_box = st.empty()
        progress_bar = st.progress(0)

        # Define persistent container placeholders
        m1, m2, m3, m4, m5 = st.columns(5)
        p_acc = m1.empty()
        p_prec = m2.empty()
        p_f1 = m3.empty()
        p_rew = m4.empty()
        p_time = m5.empty()

        st.subheader("Training Progress & Metrics")
        chart_place = st.empty()
        
        st.subheader("Confusion Matrix")
        cm_place = st.empty()

        st.subheader("Recent Epoch Logs")
        table_place = st.empty()

        history = []
        df_history = pd.DataFrame()

        for metrics in train_live(
            architecture=architecture,
            model_id=model_id,
            train_path=train_path,
            val_path=val_path,
            learning_rate=float(learning_rate),
            batch_size=int(batch_size),
            hidden_dim=int(hidden_dim),
            epochs=int(epochs),
            steps_per_epoch=int(steps_per_epoch),
            row_limit=int(train_row_limit) if train_row_limit > 0 else None,
            val_data_limit=int(val_data_limit),
            accuracy_threshold=float(accuracy_threshold) if accuracy_threshold > 0 else None,
            save_destination=save_destination,
            pretrain_epochs=int(pretrain_epochs),
            min_td_epochs=int(min_td_epochs),
            confirm_epochs=int(confirm_epochs),
            patience=int(patience),
            replay_refresh_size=int(replay_refresh_size),
        ):
            history.append(metrics)
            epoch = metrics["epoch"]
            total_epochs = max(1, int(epochs))

            progress_bar.progress(min(1.0, epoch / float(total_epochs)))
            status_box.info(
                f"Epoch {epoch}/{epochs} | Phase: {metrics.get('train_phase', '-')} | "
                f"Status: {metrics.get('status', 'Running')} | Loss: {metrics.get('loss', 0.0):.4f}"
            )

            # Update persistent metric cards
            p_acc.metric("Accuracy", f"{metrics.get('accuracy', 0.0):.2%}")
            p_prec.metric("Precision", f"{metrics.get('precision', 0.0):.2%}")
            p_f1.metric("F1 Score", f"{metrics.get('f1_score', 0.0):.4f}")
            p_rew.metric("Avg Reward", f"{metrics.get('average_reward', 0.0):.2f}")
            p_time.metric("Time Elapsed", f"{metrics.get('training_time', 0.0):.1f}s")

            # Update Confusion Matrix Table
            cm = np.asarray(metrics.get("confusion_matrix", []))
            print(cm)
            if cm.shape == (3, 3):
                cm_df = pd.DataFrame(
                    cm,
                    index=["True HOT", "True WARM", "True COLD"],
                    columns=["Pred HOT", "Pred WARM", "Pred COLD"]
                )
                cm_place.dataframe(cm_df,  width="stretch")

            df_history = pd.DataFrame(history)
            if not df_history.empty:
                chart_cols = [c for c in ["accuracy", "precision", "f1_score", "loss"] if c in df_history.columns]
                if len(df_history) > 1 and "epoch" in df_history.columns:
                    chart_place.line_chart(df_history.set_index("epoch")[chart_cols])

                table_place.dataframe(df_history.tail(5),  width="stretch")

            if metrics.get("early_stopped"):
                # Do NOT break here: closing the generator early would skip the code at the
                # end of train_live that copies the model to models/ and registers it.
                # train_live stops itself right after yielding this message.
                st.warning(f"Training stopped early: {metrics.get('stop_reason')}")

        status_box.success("Training sequence complete!")
        if not df_history.empty:
            save_named_metrics(df_history, model_id)

      
        #st.balloons()


elif page == "Offline Evaluation":
    st.header("Offline Evaluation Page")

    saved_models = list_saved_models()
    if not saved_models:
        st.warning("No saved models found in `models/` or `checkpoints/`. Train a model first.")
        st.stop()

    labels = {
        m["model_id"]: m["model_id"] + ("" if m["registered"] else "  (unregistered)")
        for m in saved_models
    }
    by_id = {m["model_id"]: m for m in saved_models}

    o1, o2 = st.columns([2, 1])
    chosen_id = o1.selectbox("Model", list(labels), format_func=lambda k: labels[k])
    chosen = by_id[chosen_id]
    o2.text_input("Architecture", chosen["architecture"], disabled=True)

    if chosen.get("hidden_dim"):
        default_hidden = int(chosen["hidden_dim"])          # saved in the registry at training time
        hidden_source = "from model registry"
    else:
        try:
            default_hidden = int(load_merged_agent_config(chosen["architecture"]).get("hidden_dim", 256))
        except Exception:
            default_hidden = 256
        hidden_source = "from config (not in registry - check it matches training)"

    if chosen.get("train_accuracy") is not None:
        st.caption(
            f"Training result for this model: accuracy {float(chosen['train_accuracy']):.2%}, "
            f"F1 {float(chosen.get('train_f1') or 0.0):.4f}"
        )

    d1, d2, d3 = st.columns([3, 1, 1])
    test_path = d1.text_input("Test tensor", "data/process_data/test_offline_features.pt")
    test_limit = d2.number_input(
        "Evaluation windows (0 = all)", min_value=0, max_value=10_000_000, value=100000, step=1000,
        key="offline_test_limit",
        help="Samples sequence windows evenly across the full test timeline. 0 = all windows.",
    )
    hidden_dim = d3.number_input(
        "Hidden size", min_value=8, max_value=512, step=8, value=default_hidden,
        key=f"off_hidden_{chosen_id}",
        help=f"Must match training. Default {hidden_source}.",
    )

    l1, l2 = st.columns(2)
    log_mongo = l1.checkbox("Log to MongoDB", value=False)
    log_mlflow = l2.checkbox("Log to MLflow", value=False)

    if st.button(" Run Offline Test", type="primary"):
        progress_bar = st.progress(0)
        progress_status = st.empty()

        def update_offline_progress(fraction: float) -> None:
            percent = max(0, min(100, int(fraction * 100)))
            progress_bar.progress(percent)
            progress_status.caption(f"Offline evaluation progress: {percent}%")

        progress_status.info("Loading model and test data...")
        with st.spinner(f"Evaluating {chosen_id}..."):
            try:
                flat, details = evaluate_offline(
                    architecture=chosen["architecture"],
                    model_path=chosen["path"],
                    test_path=test_path,
                    limit=int(test_limit) if test_limit > 0 else None,
                    model_id=chosen_id,
                    hidden_dim=int(hidden_dim),
                    log_mongo=log_mongo,
                    log_mlflow=log_mlflow,
                    progress_callback=update_offline_progress,
                )
                st.session_state["offline_result"] = (flat, details)
                progress_status.success("Offline evaluation complete.")
            except Exception as exc:
                st.session_state.pop("offline_result", None)
                progress_bar.empty()
                progress_status.empty()
                st.error(f"Offline evaluation failed: {exc}")

    if "offline_result" in st.session_state:
        flat, details = st.session_state["offline_result"]
        st.divider()
        st.subheader(f"Results: {flat['model_id']}")

        if flat.get("is_mode_collapsed"):
            st.error("Single-label collapse detected: the model is predicting (almost) one class.")
        for note in details.get("notes", []):
            st.caption(note)

        r1 = st.columns(5)
        r1[0].metric("Accuracy", f"{flat['accuracy']:.2%}")
        r1[1].metric("Macro Precision", f"{flat['macro_precision']:.2%}")
        r1[2].metric("Macro Recall", f"{flat['macro_recall']:.2%}")
        r1[3].metric("Macro F1", f"{flat['macro_f1']:.4f}")
        r1[4].metric("Composite Score", f"{flat['composite_score']:.4f}")

        r2 = st.columns(5)
        r2[0].metric("Avg Reward", f"{flat['average_reward']:.4f}")
        r2[1].metric("SLO Compliance", f"{flat['slo_compliance_rate']:.2%}")
        r2[2].metric("Total Storage Cost", f"{float(flat.get('total_storage_cost', 0.0)):,.1f}")
        r2[3].metric("SLO Violations", f"{int(float(flat.get('slo_violations', 0)))}")
        r2[4].metric("Rows Evaluated", f"{int(flat['rows_evaluated']):,}")

        st.subheader("Action Distribution")
        st.bar_chart(pd.Series(details["action_pct"], name="% of actions"))

        st.subheader("Confusion Matrix")
        cm = np.asarray(details["confusion_matrix"])
        if cm.size == 0:
            st.warning("The agent's `evaluate_states` returned no confusion matrix.")
        else:
            n = cm.shape[0]
            names = {3: ["HOT", "WARM", "COLD"], 4: ["NOOP", "HOT", "WARM", "COLD"]}.get(
                n, [str(i) for i in range(n)]
            )
            cm_df = pd.DataFrame(cm, index=[f"True {x}" for x in names], columns=[f"Pred {x}" for x in names])
            if details["confusion_empty"]:
                st.warning(
                    "The confusion matrix is all zeros even though accuracy/F1 are non-zero. "
                    "`agent.evaluate_states` is not filling it. Check how it builds the matrix."
                )
            tab_counts, tab_norm = st.tabs(["Counts", "Row-normalized (recall %)"])
            tab_counts.dataframe(cm_df,  width="stretch")
            row_sum = cm.sum(axis=1, keepdims=True)
            norm = np.divide(cm * 100.0, row_sum, out=np.zeros(cm.shape, dtype=float), where=row_sum > 0)
            tab_norm.dataframe(
                pd.DataFrame(norm, index=cm_df.index, columns=cm_df.columns).round(2),
                 width="stretch",
            )

            pc = details.get("per_class")
            if pc:
                st.caption("Per-class metrics")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "precision": pc["precision"],
                            "recall": pc["recall"],
                            "f1": pc["f1"],
                            "support": pc["support"],
                        },
                        index=names,
                    ).round(4),
                     width="stretch",
                )

        st.subheader("Save Test Metrics")
        s1, s2 = st.columns([3, 1])
        save_name = s1.text_input("File name", f"{flat['model_id']}_offline_test")
        if s2.button("Save",  width="stretch"):
            try:
                row_df = pd.DataFrame([{**flat, "confusion_matrix": str(details["confusion_matrix"])}])
                out = save_named_metrics(row_df, save_name)
                if details["confusion_matrix"]:
                    save_named_metrics(
                        pd.DataFrame(details["confusion_matrix"]), f"{save_name}_confusion_matrix"
                    )
                st.success(f"Saved to `{out}`")
            except Exception as exc:
                st.error(f"Could not save: {exc}")

        st.download_button(
            "⬇️ Download metrics CSV",
            pd.DataFrame([{**flat, "confusion_matrix": str(details["confusion_matrix"])}]).to_csv(index=False),
            file_name=f"{flat['model_id']}_offline_test.csv",
            mime="text/csv",
        )



elif page == "Model Management":
    st.header("Model Management")

    report = st.session_state.pop("delete_report", None)
    if report:
        for mid, res in report.items():
            if res["ok"]:
                st.success(f"Deleted `{mid}` ({len(res['removed'])} item(s) removed).")
            else:
                st.error(f"`{mid}`: " + "; ".join(res["errors"]))

    df = catalog_frame()
    if df.empty:
        st.info("No models found yet. Train a model first (Training page or `script/train.py`).")
        st.stop()

    # ---- summary cards ----------------------------------------------------
    k = st.columns(4)
    k[0].metric("Models", len(df))
    k[1].metric("With offline test", int((df["offline_runs"] > 0).sum()))
    k[2].metric("Disk used", f"{df['size_mb'].sum():.1f} MB")
    if df["offline_f1"].notna().any():
        top = df.loc[df["offline_f1"].idxmax()]
        k[3].metric("Best offline F1", f"{top['offline_f1']:.4f}", help=top["model_id"])
    else:
        k[3].metric("Best offline F1", "–", help="Run an offline test first.")

    # ---- filters + table --------------------------------------------------
    f1c, f2c, f3c = st.columns([2, 1, 2])
    archs = sorted(df["architecture"].unique())
    pick_archs = f1c.multiselect("Architecture", archs, default=archs)
    sort_label = f2c.selectbox(
        "Sort by",
        ["Newest", "Offline F1", "Offline accuracy", "Validation F1", "Smallest val→test gap", "Name"],
    )
    query = f3c.text_input("Search model id", "")

    view = df[df["architecture"].isin(pick_archs)]
    if query.strip():
        view = view[view["model_id"].str.contains(query.strip(), case=False, regex=False)]

    sort_spec = {
        "Newest": ("created_at", False),
        "Offline F1": ("offline_f1", False),
        "Offline accuracy": ("offline_accuracy", False),
        "Validation F1": ("val_f1", False),
        "Smallest val→test gap": ("gap_f1", True),
        "Name": ("model_id", True),
    }
    sort_col, ascending = sort_spec[sort_label]
    view = view.sort_values(sort_col, ascending=ascending, na_position="last")

    table_cols = [
        "model_id", "architecture", "hidden_dim", "created_at", "epochs_run", "best_epoch",
        "val_accuracy", "val_f1", "offline_runs", "offline_accuracy", "offline_f1",
        "offline_composite", "gap_f1",
    ]
    st.dataframe(view[table_cols].round(4),  width="stretch", hide_index=True)
    st.caption(
        "val_* = score on the validation set at the end of training (the same data used to pick the "
        "checkpoint, so it is optimistic). offline_* = latest offline test. gap_f1 = val_f1 − offline_f1."
    )
    st.download_button(
        "⬇️ Download catalog CSV",
        view[table_cols].to_csv(index=False),
        file_name="model_catalog.csv",
        mime="text/csv",
    )

    # ---- details ----------------------------------------------------------
    st.divider()
    st.subheader("Model details")
    ids = view["model_id"].tolist() or df["model_id"].tolist()
    chosen_id = st.selectbox("Model", ids, key="mm_detail_model")
    row = df[df["model_id"] == chosen_id].iloc[0]
    data = load_model_metrics(chosen_id)

    if not row["file_present"]:
        st.warning("The weight file for this model is missing (registry entry only). You can delete the entry below.")

    t_over, t_train, t_off, t_on = st.tabs(["Overview", "Training history", "Offline tests", "Online"])

    with t_over:
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("Architecture", row["architecture"])
        o2.metric("Hidden size", "–" if pd.isna(row["hidden_dim"]) else int(row["hidden_dim"]))
        o3.metric("File size", f"{row['size_mb']:.2f} MB")
        o4.metric("Offline runs", int(row["offline_runs"]))

        g1, g2, g3, g4 = st.columns(4)
        def _fmt(value, pct=False):
            if pd.isna(value):
                return "–"
            return f"{value:.2%}" if pct else f"{value:.4f}"
        g1.metric("Validation accuracy", _fmt(row["val_accuracy"], True))
        g2.metric("Offline accuracy", _fmt(row["offline_accuracy"], True))
        g3.metric("Validation F1", _fmt(row["val_f1"]))
        g4.metric("Offline F1", _fmt(row["offline_f1"]))
        if pd.notna(row["gap_f1"]) and row["gap_f1"] > 0.10:
            st.warning(
                f"Validation→test F1 gap is {row['gap_f1']:.3f}. Check that the offline test reads rows in "
                "order (mode='normal') and that checkpoint selection is not tuned on the same validation slice."
            )
        st.caption(f"File: `{row['path'] or '—'}`")
        st.json(
            {k: (v.item() if hasattr(v, "item") else v) for k, v in row.drop(labels=["sort_key"]).to_dict().items() if pd.notna(v)},
            expanded=False,
        )

    with t_train:
        run_rows = latest_run(data["train"])
        if not run_rows:
            st.info(f"No training metrics file for `{chosen_id}` (expected `metrics/train_{chosen_id}.jsonl`).")
        else:
            hist = pd.DataFrame(run_rows)
            if "epoch" in hist.columns:
                hist = hist.set_index("epoch")
            curve_cols = [c for c in ["accuracy", "precision", "recall", "f1_score"] if c in hist.columns]
            if curve_cols:
                st.line_chart(hist[curve_cols])
            if "loss" in hist.columns:
                st.caption("Loss")
                st.line_chart(hist[["loss"]])
            show_cols = [c for c in [
                "train_phase", "loss", "accuracy", "precision", "recall", "f1_score",
                "average_reward", "slo_compliance", "epoch_duration", "status",
            ] if c in hist.columns]
            st.dataframe(hist[show_cols],  width="stretch")
        if data["train_final"]:
            st.caption("Final training evaluation (last entry)")
            final_row = {k: v for k, v in data["train_final"][-1].items() if not isinstance(v, (list, dict))}
            st.dataframe(pd.DataFrame([final_row]),  width="stretch", hide_index=True)

    with t_off:
        if not data["offline_test"]:
            st.info("No offline tests yet. Use the **Offline Evaluation** page or `script/test_offline.py`.")
        else:
            off_df = pd.DataFrame(data["offline_test"])
            off_cols = [c for c in [
                "created_at", "rows_evaluated", "accuracy", "macro_precision", "macro_recall", "macro_f1",
                "composite_score", "average_reward", "slo_compliance_rate", "total_storage_cost",
                "is_mode_collapsed", "action_distribution",
            ] if c in off_df.columns]
            st.dataframe(off_df[off_cols].iloc[::-1],  width="stretch", hide_index=True)
            action_mix = latest_offline_action_pct(chosen_id)
            if action_mix:
                st.caption("Action mix of the latest run (%)")
                st.bar_chart(pd.Series(action_mix, name="% of actions"))

    with t_on:
        last = data["online_last"]
        if not last:
            st.info("No online-stream metrics for this model.")
        else:
            st.caption("Last recorded step of the online stream")
            st.dataframe(
                pd.DataFrame([{k: v for k, v in last.items() if not isinstance(v, (list, dict))}]),
                 width="stretch", hide_index=True,
            )

    # ---- delete -----------------------------------------------------------
    st.divider()
    st.subheader("Delete models")
    to_delete = st.multiselect(
        "Select models to delete",
        df["model_id"].tolist(),
        format_func=lambda mid: mid + ("" if df.loc[df["model_id"] == mid, "file_present"].iloc[0] else "  (file missing)"),
    )
    delete_history = st.checkbox("Also delete metric history and saved CSVs", value=True)
    st.caption(
        "Removes the weight files in `models/` and `checkpoints/`, the registry entry and the saved config. "
        "MLflow runs and MongoDB documents are not touched."
    )
    confirmed = st.checkbox(f"I understand this permanently deletes {len(to_delete)} model(s).", disabled=not to_delete)
    if st.button("Delete selected models", type="primary", disabled=not (to_delete and confirmed)):
        st.session_state["delete_report"] = delete_models_full(to_delete, delete_metrics=delete_history)
        st.session_state.pop("offline_result", None)
        _rerun()
elif page == "Model Comparison":
    st.header("Model Comparison ")

    df = catalog_frame()
    if df.empty:
        st.info("No models found yet.")
        st.stop()

    ranked = df.sort_values("offline_f1", ascending=False, na_position="last")
    default_ids = ranked["model_id"].head(3).tolist()
    chosen_ids = st.multiselect(
        "Models to compare (2 or more)",
        df["model_id"].tolist(),
        default=default_ids,
    )
    if len(chosen_ids) < 2:
        st.info("Pick at least two models.")
        st.stop()

    online_histories = {
        model_id: load_model_metrics(model_id)["online_test"]
        for model_id in chosen_ids
    }
    best_online_runs = select_best_online_runs(online_histories)
    comparison_df = catalog_frame(online_overrides=best_online_runs)
    sel = comparison_df[comparison_df["model_id"].isin(chosen_ids)].set_index("model_id").loc[
        chosen_ids
    ]

    no_offline = [m for m in chosen_ids if sel.loc[m, "offline_runs"] == 0]
    if no_offline:
        st.warning(
            "No offline test yet for: "
            + ", ".join(f"`{m}`" for m in no_offline)
        )

    # Calculate remaining Train vs Offline gaps
    train_acc = (
        sel["train_accuracy"]
        if "train_accuracy" in sel.columns
        else sel.get("val_accuracy", 0.0)
    )
    train_f1 = (
        sel["train_f1"]
        if "train_f1" in sel.columns
        else sel.get("val_f1", 0.0)
    )

    sel["gap_train_offline_acc"] = train_acc - sel["offline_accuracy"]
    sel["gap_f1"] = train_f1 - sel["offline_f1"]

    sel["online_tradeoff_score"] = sel.get("online_comparison_score", np.nan)

    # Metric label -> (column, higher_is_better or None for no ranking)
    spec = {
        "Offline • Accuracy": ("offline_accuracy", True),
        "Offline • Macro precision": ("offline_precision", True),
        "Offline • Macro recall": ("offline_recall", True),
        "Offline • Macro F1": ("offline_f1", True),
        "Offline • Composite score": ("offline_composite", True),
        "Offline • Avg reward": ("offline_reward", True),
        "Offline • Storage cost": ("offline_storage_cost", False),
        "Train • Accuracy": (
            "train_accuracy"
            if "train_accuracy" in sel.columns
            else "val_accuracy",
            True,
        ),
        "Train • Macro F1": (
            "train_f1" if "train_f1" in sel.columns else "val_f1",
            True,
        ),
        "Gap • Train − Offline Accuracy": ("gap_train_offline_acc", False),
        "Gap • Train − Offline F1": ("gap_f1", False),
        "Online • Accuracy": ("online_accuracy", True),
        "Online • Macro F1": ("online_f1", True),
        "Online • Avg reward": ("online_reward", True),
        "Online • Avg latency (ms)": ("online_avg_latency_ms", False),
        "Online • Total storage cost": ("online_total_storage_cost", False),
        "Online • Avg storage cost / decision": ("online_avg_storage_cost", False),
        "Online • Final cost run-rate": ("online_final_cost_run_rate", False),
        "Online • Quality/cost/latency score": ("online_tradeoff_score", True),
    }

    # Filter spec to available columns in sel
    valid_spec = {
        label: (col, higher)
        for label, (col, higher) in spec.items()
        if col in sel.columns
    }
    table = pd.DataFrame(
        {label: sel[col] for label, (col, _) in valid_spec.items()}
    ).T.astype(float)
    table = table.dropna(how="all")

    def _highlight_best(row):
        higher = valid_spec[row.name][1]
        if higher is None or row.notna().sum() < 2:
            return [""] * len(row)
        best = row.max() if higher else row.min()
        return [
            "background-color: #1f7a3d55; font-weight: 600" if v == best else ""
            for v in row
        ]

    st.subheader("Side-by-side metrics")
    try:
        st.dataframe(
            table.style.apply(_highlight_best, axis=1).format(
                "{:.4f}", na_rep="–"
            ),
             width="stretch",
        )
    except Exception:
        st.dataframe(table.round(4),  width="stretch")
    st.caption(
        "Green = best value in the row. Lower online latency and storage costs are better. "
        "Each model uses its highest-scoring completed online run (the same 50% online macro F1, "
        "25% inverse final cost run-rate, and 25% inverse average latency formula), scored relative to "
        "completed runs for the selected models. Run history is retained."
    )
    run_selection = pd.DataFrame([
        {
            "Model": model_id,
            "Selected online run": (
                str(sel.loc[model_id].get("online_run_id"))
                if isinstance(sel.loc[model_id].get("online_run_id"), str)
                else "—"
            ),
            "Selection": (
                "Best completed run"
                if model_id in best_online_runs
                else "Latest available (no completed scoreable run)"
            ),
            "Records processed": sel.loc[model_id].get("online_records_processed", np.nan),
            "Record limit": sel.loc[model_id].get("online_record_limit", np.nan),
            "Comparison score": sel.loc[model_id].get("online_tradeoff_score", np.nan),
        }
        for model_id in chosen_ids
    ])
    st.dataframe(run_selection, width="stretch", hide_index=True)

    st.subheader("Online Agent vs. Fixed-Tier Baselines vs. Rule-Based Baselines")
    st.caption(
        "Each model's Agent result is shown once. The All Hot, All Warm, and All Cold counterfactuals are shown "
        "once, using one selected model's accepted online decision states; they exclude migration cost and capacity "
        "rejection. Their reference model is shown in the Model column. Compare sample counts before comparing costs. "
        "S3 is shown only when its trace, record limit, and environment match that reference model; S3 counts raw trace "
        "events while online results count evaluated decisions."
    )
    baseline_rows = []
    baseline_columns = (
        ("All Hot", "online_hot_total_storage_cost", "online_hot_avg_storage_cost",
         "online_hot_avg_latency_ms", "online_hot_final_cost_run_rate",
         "online_hot_baseline_macro_f1", 0),
        ("All Warm", "online_warm_total_storage_cost", "online_warm_avg_storage_cost",
         "online_warm_avg_latency_ms", "online_warm_final_cost_run_rate",
         "online_warm_baseline_macro_f1", 1),
        ("All Cold", "online_cold_total_storage_cost", "online_cold_avg_storage_cost",
         "online_cold_avg_latency_ms", "online_cold_final_cost_run_rate",
         "online_cold_baseline_macro_f1", 2),
    )
    reference_candidates = [
        model_id for model_id in chosen_ids
        if not pd.isna(sel.loc[model_id].get("online_decisions", np.nan))
        and any(
            not pd.isna(sel.loc[model_id].get(cost_col, np.nan))
            for _, cost_col, *_ in baseline_columns
        )
    ]
    reference_model_id = (
        st.selectbox(
            "Reference model for shared fixed-tier baselines",
            reference_candidates,
        )
        if reference_candidates
        else None
    )

    for model_id in chosen_ids:
        row = sel.loc[model_id]
        if pd.isna(row.get("online_decisions", np.nan)):
            continue
        total_gb = row.get("online_total_data_gb", np.nan)
        if pd.isna(total_gb):
            total_gb = row.get("online_hot_baseline_data_gb", np.nan)
        decisions = [
            row.get(f"online_{tier.lower()}_decisions", np.nan)
            for tier in ("Hot", "Warm", "Cold")
        ]
        baseline_rows.append({
            "Model": model_id,
            "Placement": "Agent",
            "Macro F1": row.get("online_f1", np.nan),
            "Decisions (H/W/C)": " / ".join(
                "—" if pd.isna(value) else f"{int(value):,}" for value in decisions
            ),
            "Samples evaluated": row.get("online_decisions", np.nan),
            "Hot data (GB)": row.get("online_hot_data_gb", np.nan),
            "Warm data (GB)": row.get("online_warm_data_gb", np.nan),
            "Cold data (GB)": row.get("online_cold_data_gb", np.nan),
            "Total data stored (GB)": total_gb,
            "Test storage cost": row.get("online_total_storage_cost", np.nan),
            "Avg cost / decision": row.get("online_avg_storage_cost", np.nan),
            "Average latency (ms)": row.get("online_avg_latency_ms", np.nan),
            "Final cost run-rate": row.get("online_final_cost_run_rate", np.nan),
        })

    if reference_model_id is not None:
        row = sel.loc[reference_model_id]
        total_gb = row.get("online_total_data_gb", np.nan)
        if pd.isna(total_gb):
            total_gb = row.get("online_hot_baseline_data_gb", np.nan)
        decision_count = row.get("online_decisions", np.nan)
        for strategy, cost_col, avg_cost_col, latency_col, run_rate_col, f1_col, fixed_tier in baseline_columns:
            if pd.isna(row.get(cost_col, np.nan)):
                continue
            baseline_rows.append({
                "Model": f"Reference: {reference_model_id}",
                "Placement": strategy,
                "Macro F1": row.get(f1_col, np.nan),
                "Decisions (H/W/C)": " / ".join(
                    f"{int(decision_count):,}" if i == fixed_tier else "0"
                    for i in range(3)
                ),
                "Samples evaluated": decision_count,
                "Hot data (GB)": total_gb if fixed_tier == 0 else 0.0,
                "Warm data (GB)": total_gb if fixed_tier == 1 else 0.0,
                "Cold data (GB)": total_gb if fixed_tier == 2 else 0.0,
                "Total data stored (GB)": total_gb,
                "Test storage cost": row.get(cost_col, np.nan),
                "Avg cost / decision": row.get(avg_cost_col, np.nan),
                "Average latency (ms)": row.get(latency_col, np.nan),
                "Final cost run-rate": row.get(run_rate_col, np.nan),
            })

    s3_runs = load_model_metrics("s3_intelligent_tiering").get("online_test", [])
    s3 = s3_runs[-1] if s3_runs else None
    if s3:
        def _record_limit(value):
            try:
                return 0 if pd.isna(value) else int(value)
            except (TypeError, ValueError, OverflowError):
                return 0

        s3_signature = (
            str(s3.get("workload_path") or ""),
            _record_limit(s3.get("record_limit")),
            _as_mapping(s3.get("environment_signature")),
        )
        matching_reference = False
        if reference_model_id is not None:
            row = sel.loc[reference_model_id]
            model_signature = (
                str(row.get("online_workload_path") or ""),
                _record_limit(row.get("online_record_limit")),
                _as_mapping(row.get("online_environment_signature")),
            )
            matching_reference = (
                model_signature == s3_signature
                and model_signature[0]
                and model_signature[2]
            )

        if matching_reference:
            s3_gb = s3.get("tier_gb", {})
            s3_counts = s3.get("decision_counts", s3.get("tier_decision_counts", {}))
            baseline_rows.append({
                "Model": "S3 Intelligent-Tiering",
                "Placement": f"S3 Intelligent-Tiering ({int(s3.get('idle_warm_threshold', 30))}/{int(s3.get('idle_cold_threshold', 90))} idle events)",
                "Macro F1": s3.get("macro_f1", s3.get("f1_score", np.nan)),
                "Decisions (H/W/C)": " / ".join(
                    f"{int(s3_counts.get(name, 0)):,}" for name in ("Hot", "Warm", "Cold")
                ),
                "Samples evaluated": s3.get("records_processed", np.nan),
                "Hot data (GB)": s3_gb.get("Hot", np.nan),
                "Warm data (GB)": s3_gb.get("Warm", np.nan),
                "Cold data (GB)": s3_gb.get("Cold", np.nan),
                "Total data stored (GB)": s3.get("distinct_volume_data_gb", np.nan),
                "Test storage cost": s3.get("test_storage_cost", s3.get("total_storage_cost", np.nan)),
                "Avg cost / decision": s3.get("avg_storage_cost", np.nan),
                "Average latency (ms)": s3.get("avg_latency_ms", s3.get("avg_latency", np.nan)),
                "Final cost run-rate": s3.get("final_cost_run_rate", s3.get("final_cost_runrate", np.nan)),
            })
        else:
            st.info(
                "The latest S3 baseline is not shown because its trace, record limit, or tier cost/latency "
                "configuration does not match the fixed-tier reference model's latest online run. Re-run it "
                "using the same trace, limit, and reference model's saved environment configuration."
            )
    elif not any(item["Placement"] == "Agent" for item in baseline_rows):
        st.info("No completed online test or saved S3 baseline is available for this comparison yet.")
    baseline_table = pd.DataFrame(baseline_rows)
    if not baseline_table.empty and baseline_table.drop(columns=["Model", "Placement"]).notna().any().any():
        evaluation_strategies = {
            "Cost-oriented": (0.70, 0.30),
            "Balanced": (0.50, 0.50),
            "Performance-oriented": (0.30, 0.70),
        }
        selected_strategy = st.selectbox(
            "Evaluation strategy",
            list(evaluation_strategies),
            format_func=lambda strategy: (
                f"{strategy} ({evaluation_strategies[strategy][0]:.0%} cost / "
                f"{evaluation_strategies[strategy][1]:.0%} latency)"
            ),
            key="comparison_evaluation_strategy",
        )
        cost_weight, latency_weight = evaluation_strategies[selected_strategy]

        score_metrics = baseline_table[
            ["Final cost run-rate", "Average latency (ms)"]
        ].apply(pd.to_numeric, errors="coerce")
        score_metrics = score_metrics.replace([np.inf, -np.inf], np.nan)
        valid_score_metrics = score_metrics.dropna()
        baseline_table["Score"] = np.nan
        if not valid_score_metrics.empty:
            def _normalize_lower_is_better(values):
                minimum = values.min()
                maximum = values.max()
                if maximum == minimum:
                    return pd.Series(0.0, index=values.index)
                return (values - minimum) / (maximum - minimum)

            cost_normalized = _normalize_lower_is_better(
                valid_score_metrics["Final cost run-rate"]
            )
            latency_normalized = _normalize_lower_is_better(
                valid_score_metrics["Average latency (ms)"]
            )
            baseline_table.loc[valid_score_metrics.index, "Score"] = (
                cost_weight * cost_normalized
                + latency_weight * latency_normalized
            )

        st.caption(
            f"{selected_strategy}: {cost_weight:.0%} cost + {latency_weight:.0%} latency. "
            "Score = weighted normalized final cost run-rate and average latency, calculated "
            "across the displayed rows; lower is better (0 = best, 1 = worst)."
        )
        baseline_table = baseline_table.sort_values(
            "Score", ascending=True, na_position="last", kind="mergesort"
        )
        st.dataframe(
            baseline_table.style.format(
                {"Macro F1": "{:.4f}", "Samples evaluated": "{:,.0f}",
                 "Hot data (GB)": "{:,.2f}", "Warm data (GB)": "{:,.2f}", "Cold data (GB)": "{:,.2f}",
                 "Total data stored (GB)": "{:,.2f}", "Test storage cost": "{:,.2f}",
                 "Avg cost / decision": "{:,.4f}",
                 "Average latency (ms)": "{:,.2f}", "Final cost run-rate": "{:,.2f}",
                 "Score": "{:.4f}"},
                na_rep="—",
            ),
            hide_index=True,
            width='stretch',
        )
    else:
        st.info("No saved online cost or latency data for the selected models.")

    with_offline = sel[sel["offline_runs"] > 0]
    if not with_offline.empty:
        best_id = with_offline["offline_f1"].idxmax()
        st.success(
            f"Best offline macro-F1: **{best_id}** "
            f"({with_offline.loc[best_id, 'offline_f1']:.4f}, accuracy {with_offline.loc[best_id, 'offline_accuracy']:.2%})."
        )

        st.subheader("Offline quality")
        quality = with_offline[
            ["offline_accuracy", "offline_precision", "offline_recall", "offline_f1"]
        ]
        quality.columns = ["Accuracy", "Precision", "Recall", "F1"]
        # stack=False places each metric bar side-by-side per model
        st.bar_chart(quality, stack=False)

        

    c1, c2 = st.columns(2)
    c1.subheader("Training curves")
    metric_label = c1.selectbox(
        "Metric",
        [
            "f1_score",
            "accuracy",
            "precision",
            "recall",
            "loss",
            "average_reward",
        ],
    )
    curves = training_curves(chosen_ids, metric_label)
    if curves:
        c1.line_chart(pd.DataFrame(curves).sort_index())
    else:
        c1.info(
            "No per-epoch training metrics found for the selected models."
        )

    c2.subheader("Action mix (latest offline test, %)")
    mix = {m: latest_offline_action_pct(m) for m in chosen_ids}
    mix = {m: v for m, v in mix.items() if v}
    if mix:
        # stack=False places action percentage bars side-by-side per model
        c2.bar_chart(pd.DataFrame(mix).T.fillna(0.0), stack=False,horizontal=True)
    else:
        c2.info("No action distribution recorded yet.")

    st.download_button(
        "⬇️ Download comparison CSV",
        table.round(6).to_csv(),
        file_name="model_comparison.csv",
        mime="text/csv",
    )

elif page == "Online Testing":
    from src.dashboard.online_test import render_online_test
    render_online_test()
elif page == "Rule-Based (S3) Baseline Simulator":
    from src.dashboard.s3_baseline import render_s3_baseline_simulator
    render_s3_baseline_simulator()
