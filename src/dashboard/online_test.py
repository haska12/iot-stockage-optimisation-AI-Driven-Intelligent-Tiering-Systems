from __future__ import annotations

from src.pipelines.workflows_online_test import *
from src.pipelines.workflows_online_test import _cfg,_start,_save,_poll,_finish,_render_live,_status_text,_diag


import json
import threading
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.pipelines.workflows_online_test import list_saved_models




_CSS = """<style>
.fl{display:flex;align-items:center;gap:10px;margin:6px 0 14px}.fl .ar{font-size:26px;color:#fff;opacity:.9}
.row{display:grid;gap:14px;margin:8px 0 6px}.r4{grid-template-columns:repeat(4,1fr)}.r3{grid-template-columns:repeat(3,1fr)}
.cd{border-radius:14px;padding:14px 16px;color:#fff;position:relative;min-height:112px;box-shadow:0 4px 14px rgba(0,0,0,.25)}
.fl .cd{flex:1}.cd .t{font-size:14px;font-weight:600}
.cd .v{font-size:28px;font-weight:700;margin:8px 0 4px}.cd .s{font-size:12px;opacity:.9}
.g1{background:linear-gradient(135deg,#667eea,#764ba2)}.g2{background:linear-gradient(135deg,#f093fb,#f5576c)}
.g3{background:linear-gradient(135deg,#4facfe,#00f2fe)}.g4{background:linear-gradient(135deg,#43e97b,#38f9d7)}
.k1{background:linear-gradient(135deg,#11998e,#38ef7d)}.k2{background:linear-gradient(135deg,#ff416c,#ff4b2b)}
.k3{background:linear-gradient(135deg,#8e2de2,#4a00e0)}.k4{background:linear-gradient(135deg,#e65c00,#f9d423)}
.hot{background:linear-gradient(135deg,#ff7e5f,#feb47b)}.warm{background:linear-gradient(135deg,#43c6ac,#3fa7d6)}
.cold{background:linear-gradient(135deg,#a8e6cf,#4caf50)}
.tc{display:flex;justify-content:space-between;gap:10px}.tc .oc{text-align:right;min-width:42%}
.oc .ov{font-size:22px;font-weight:700}.oc .ol{font-size:11px;opacity:.9;text-transform:uppercase;letter-spacing:.04em}
.bar{height:7px;border-radius:4px;background:rgba(255,255,255,.35);margin-top:6px;overflow:hidden}
.bar i{display:block;height:100%;background:#fff;border-radius:4px}
.lt{font-size:12px;margin-top:6px;font-weight:600}
</style>"""


def _size(gb: float) -> str:
    return f"{gb * 1024:.2f} MB" if gb < 1 else f"{gb:.2f} GB"


def _card(cls: str, title: str, value: str, sub: str) -> str:
    return (f'<div class="cd {cls}"><div class="t">{title}</div>'
            f'<div class="v">{value}</div><div class="s">{sub}</div></div>')


def _render_dashboard(s: dict, ph: dict) -> None:
    df = pd.DataFrame(s["rows"])
    last, d = df.iloc[-1], max(1, s["decisions"])
    cfg = s["cfg"]
    model_id = str(cfg["record"]["model_id"])
    inf = float(np.mean(s.get("inf_ms", [0.0])))
    w = df.tail(10)  # rates over the last ~10 refreshes: Spark reports per batch and Kafka per poll, so single polls jitter
    span = float(w["t"].iloc[-1] - w["t"].iloc[0])
    kafka_eps = float(w["produced"].iloc[-1] - w["produced"].iloc[0]) / span if span > 0 else float(last["kafka_eps"])
    spark_eps = float(w["processed"].iloc[-1] - w["processed"].iloc[0]) / span if span > 0 else float(last["spark_eps"])
    arrow = '<div class="ar">&rarr;</div>'
    ph["flow"].markdown('<div class="fl">' + arrow.join([
        _card("g1", "IoT Sensors", f"{kafka_eps:.1f} evt/s", f"Raw edge telemetry · playback x{cfg['speed']:g}"),
        _card("g2", "Kafka Producer", f"{int(last['produced']):,}", f"records ingested · {cfg['partitions']} partitions"),
        _card("g3", "Spark Processing", f"{spark_eps:.1f} evt/s",
              f"Micro-batch {s['batch_ms']} ms · lag {int(last['lag']):,}"),
        _card("g4", model_id, f"{s['decisions']:,}",
              f"decisions · inference {inf:.1f} ms · reward {s['reward_sum'] / d:.2f}")]) + "</div>",
        unsafe_allow_html=True)
    ph["kpi"].markdown('<div class="row r3">' + "".join([
        _card("k1", "Estimated Tier Cost", f"{s['cost_sum']:.2f}", f"Accumulated storage cost · run-rate {last['cost_rate']:.2f}"),
        _card("k2", "Storage Access Latency", f"{s['lat_sum'] / max(1, s['lat_n']):.2f} ms", "Average simulated latency"),
        _card("k3", "SLO Violation Rate", f"{100 * s['slo'] / d:.2f}%", f"{s['slo']} violations / {s['decisions']} decisions")]) + "</div>",
        unsafe_allow_html=True)
    meta = [("hot", "Hot (SSD)", "hot"), ("warm", "Warm (IDB)", "warm"), ("cold", "Cold (HDFS)", "cold")]
    cards = []
    for i, (k, name, cls) in enumerate(meta):
        occ = float(last[f"occ_{k}"])
        lat = float(last[f"lat_{k}"])
        cards.append(
            f'<div class="cd {cls}"><div class="t">{name}</div><div class="tc"><div>'
            f'<div class="v">{_size(float(last[f"gb_{k}"]))}</div>'
            f'<div class="s">Agent routed {s["tier_counts"][i]:,} decisions here</div>'
            f'<div class="lt">Latency: {f"{lat:.1f} ms" if lat else "n/a"}</div></div>'
            f'<div class="oc"><div class="ol">Occupancy</div><div class="ov">{occ:.2f}%</div>'
            f'<div class="bar"><i style="width:{min(100.0, occ):.1f}%"></i></div>'
            f'<div class="s">of {s["caps"][i]:g} env units</div></div></div></div>')
    ph["tiers"].markdown('<div class="row r3">' + "".join(cards) + "</div>", unsafe_allow_html=True)
    ph["prog"].progress(min(1.0, float(last["processed"]) / cfg["limit"]),
                        text=f"Processed {int(last['processed']):,} / {int(cfg['limit']):,}")
    idx = df.set_index("t")
    ph["c3"].line_chart(idx[["lat_hot", "lat_warm", "lat_cold"]].rename(
        columns={"lat_hot": "Hot", "lat_warm": "Warm", "lat_cold": "Cold"}))
    ph["c5"].line_chart(idx[["cost_rate"]])
    ph["c6"].line_chart(idx[["reward"]])
    diag = _diag(s)
    if diag:
        (ph["diag"].warning if diag[1] else ph["diag"].caption)(diag[0])
    ph["log"].code("\n".join(s["log"][-6:] + s["errors"][-3:]) + "\n" + _status_text(s, df, last))


def render_online_test() -> None:
    st.header("Online Testing")
    s = st.session_state.get(SS)

    if s is None:
        models = list_saved_models()
        if not models:
            st.warning("No saved models found. Train a model first.")
            return
        envc = _cfg("confige/env_config.yaml")
        t1 = (_cfg("confige/kafka_topic_config.yaml").get("topic_1") or {})
        c1, c2, c3 = st.columns(3)
        label = {m["model_id"]: f"{m['model_id']}  ({m['architecture']})" for m in models}
        mid = c1.selectbox("Model", list(label), format_func=label.get)
        limit = c2.number_input("Data limit (records)", min_value=1000, value=100000, step=1000)
        speed = c3.number_input("Kafka produce speed (playback ×)", min_value=0.1, max_value=500.0, value=100.0, step=10.0,
                                help="Playback multiplier follows source timestamps. Start at 100x; raise gradually while lag stays low, and reduce it if Spark falls behind. "
                                     "Each run gets isolated volume IDs, so previous Redis history is not reused.")
        d1, d2, d3 = st.columns(3)
        parquet = d1.text_input("Raw parquet", "data/process_data/test_online_raw.parquet")
        parts = d2.number_input("Kafka partitions", min_value=1, max_value=64, value=int(t1.get("num_partitions", 6)))
        slo = d3.number_input(f"SLO latency (ms), 0 = env default ({envc.get('slo_latency_ms', 50)})", min_value=0.0, value=0.0)
        caps_default = envc.get("max_tier_capacities", [10.0, 20.0, 80.0])
        e1, e2, e3, e4 = st.columns(4)
        caps = [e1.number_input("Hot capacity (env units)", value=float(caps_default[0])),
                e2.number_input("Warm capacity (env units)", value=float(caps_default[1])),
                e3.number_input("Cold capacity (env units)", value=float(caps_default[2]))]
        maxd = e4.number_input("Max agent decisions / refresh", min_value=1, value=200)
        # initial_tier_occupancies is stored in env units; the UI edits it as % of tier capacity.
        occ_default = envc.get("initial_tier_occupancies", [0.0, 0.0, 0.0])
        placement_ratio = float(envc.get("placement_capacity_ratio", envc.get("capacity_threshold", 0.7)))
        max_initial_pct = max(0.0, min(100.0, 100.0 * placement_ratio))
        st.caption(
            "Initial occupancy is limited to the placement capacity "
            f"({max_initial_pct:.0f}% of each tier's configured capacity)."
        )
        o1, o2, o3 = st.columns(3)
        occ_pct = []
        for col, name, d, cap in zip((o1, o2, o3), ("Hot", "Warm", "Cold"), occ_default, caps):
            default_pct = round(100.0 * float(d) / cap, 2) if cap > 0 else 0.0
            occ_pct.append(col.number_input(
                f"{name} initial occupancy (%)", min_value=0.0, max_value=max_initial_pct,
                value=min(max_initial_pct, default_pct), step=1.0, key=f"init_occ_{name.lower()}",
            ))
        chosen = next(m for m in models if m["model_id"] == mid)
        hidden = st.number_input("Hidden size (must match training; 0 = use registry value)", min_value=0,
                                 value=int(chosen.get("hidden_dim") or 0), step=8)
        save = st.radio("When the test finishes, save to:", ["Local", "MLflow", "Both", "Don't save"], horizontal=True)
        if st.button("Start online test", type="primary"):
            cfg = dict(limit=int(limit), speed=float(speed), parquet=parquet, partitions=int(parts), slo_ms=float(slo),
                       caps=caps, init_occ_pct=[float(x) for x in occ_pct], max_decisions=int(maxd), save=save, hidden_dim=int(hidden),
                       record=next(m for m in models if m["model_id"] == mid),
                       started_at=datetime.now().isoformat(timespec="seconds"))
            try:
                with st.spinner("Creating topic, starting Spark and producer..."):
                    st.session_state[SS] = _start(cfg)
                st.rerun()
            except Exception as exc:
                st.error(f"Could not start: {exc}")
        return

    # ----- running or finished
    cfg = s["cfg"]
    st.caption(f"Run {s['run_id']} · model {cfg['record']['model_id']} · topic {s['topic']} · save: {cfg['save']}")

    if s["finished"]:
        if s.get("placement_error"):
            st.error(f"Online test stopped: {s['placement_error']}")
        else:
            st.success(f"Test finished: {s['reason']}")
        st.json(s["summary"])
        if s["rows"]:
            st.line_chart(pd.DataFrame(s["rows"]).set_index("t")[["kafka_eps", "spark_eps", "lag"]])
        if s["saved_msg"]:
            st.info(s["saved_msg"])
        elif st.button("Apply save choice now"):
            s["saved_msg"] = _save(s)
            st.rerun()
        if st.button("New test"):
            del st.session_state[SS]
            st.rerun()
        return

    stop = st.button("Stop and finish")
    st.markdown(_CSS, unsafe_allow_html=True)
    ph: dict = {"flow": st.empty()}
    st.subheader("Dynamic Performance, Capacity & Cost Metrics")
    ph["kpi"] = st.empty()
    st.subheader("Multi-Tier Storage Accumulator")
    st.caption(
        "GB is the sum of each distinct, sequence-ready volume's latest full disk size in its assigned tier; "
        "it can jump when new volumes become eligible and is not bytes ingested during that second. "
        "Occupancy % uses the environment's normalized units and configured capacities, not GB/capacity."
    )
    ph["tiers"] = st.empty()
    ph["prog"] = st.empty()
    ph["diag"] = st.empty()
    a, b, c3 = st.columns(3)
    a.caption("Tier latency (ms) - average per tier"); ph["c3"] = a.empty()
    b.caption("Cost run-rate (sum of GB x tier_cost)"); ph["c5"] = b.empty()
    c3.caption("Reward per decision"); ph["c6"] = c3.empty()
    ph["log"] = st.empty()

    if stop:
        s["producer"].stop_event.set()
        s["stop_requested"] = True
        st.info("Stopping the producer and waiting for Spark to drain the Kafka backlog...")

    while True:
        row = _poll(s)
        _render_dashboard(s, ph)
        if s.get("placement_error"):
            _finish(s, "stopped because no valid tier placement was available")
            s["saved_msg"] = _save(s)
            st.rerun()
        drained = not s["prod_thread"].is_alive() and row["lag"] == 0
        done = row["processed"] >= cfg["limit"] or (
            drained and (row["produced"] > 0 or s.get("stop_requested"))
            and time.time() - s["t0"] > 10
        )
        if done:
            if row["processed"] >= cfg["limit"]:
                reason = "data limit reached"
            elif s.get("stop_requested"):
                reason = "stopped by user after Kafka lag drained"
            else:
                reason = "producer finished and lag drained"
            _finish(s, reason)
            s["saved_msg"] = _save(s)
            st.rerun()
        time.sleep(1.0)
