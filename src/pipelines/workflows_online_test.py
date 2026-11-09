from __future__ import annotations

import json
import math
import threading
import sys
import time
from collections import deque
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

from src.environment.tiering_env import StorageTieringEnv
from src.monitoring.check_pipeline_health import FeatureStoreClient
from src.streaming.dlq_producer import get_dlq_producer
from src.streaming.kafka_producer import TencentDataProducer
from src.pipelines.live_workflows import list_saved_models, load_saved_agent, recommended_tiers_vectorized, sanitize_for_arrow
from src.tracking import MLflowTracker
from src.utils.classification_metrics import macro_scores, recommended_tier_from_state
from src.utils.metrics import aggregate_episode_metrics, append_metric, save_config
from src.utils.yaml_func import load_yaml

TIER_NAMES = ["Hot", "Warm", "Cold"]
SS = "online_test"  # session_state key
RUNS_DIR = ROOT / "metrics" / "online_runs"
ENV_SIGNATURE_KEYS = ("tier_cost", "tier_latency_ms", "slo_latency_ms", "label_cost_weight", "label_latency_weight", "size_norm_scale")


def _environment_signature(config: dict) -> dict:
    return {key: config.get(key) for key in ENV_SIGNATURE_KEYS}


def _stage_volume_occupancy(
    env: StorageTieringEnv,
    tier: int,
    item_units: float,
    previous_units: float = 0.0,
) -> bool:
    """Replace a volume's existing allocation only when its current tier can fit it."""
    available = max(0.0, float(env.tier_occupancies[tier]) - previous_units)
    env.tier_occupancies[tier] = available
    if available + item_units > env._placement_capacity(tier):
        return False
    env.tier_occupancies[tier] += item_units
    return True


def _capacity_fallback_action(
    env: StorageTieringEnv,
    action_mask: np.ndarray,
    action: int,
    current_tier: int,
) -> tuple[int | None, bool]:
    if 0 <= action < len(action_mask) and action_mask[action]:
        return action, False

    alternatives = [
        candidate
        for candidate in range(1, len(action_mask))
        if action_mask[candidate]
        and env._target_tier_for_action(candidate) != current_tier
    ]
    if alternatives:
        action = max(
            alternatives,
            key=lambda candidate: (
                env._placement_capacity(env._target_tier_for_action(candidate))
                - float(env.tier_occupancies[env._target_tier_for_action(candidate)])
            ),
        )
        return action, True
    if action_mask[0]:
        return 0, True
    return None, True


def _cfg(path: str) -> dict:
    try:
        return load_yaml(path)
    except Exception:
        return {}


class S3IntelligentTieringPolicy:
    """Step-based access-frequency policy: reads promote to Hot, idle objects demote."""

    def __init__(self, idle_warm_threshold: int = 30, idle_cold_threshold: int = 90):
        self.idle_warm_threshold = int(idle_warm_threshold)
        self.idle_cold_threshold = int(idle_cold_threshold)
        if self.idle_warm_threshold < 1 or self.idle_cold_threshold <= self.idle_warm_threshold:
            raise ValueError("Idle thresholds must satisfy 1 <= Warm < Cold.")
        self._volumes: dict[str, dict[str, int]] = {}

    def decide(self, volume_id: str, recent_reads: float) -> tuple[int, bool, int]:
        """Return (tier, migrated, idle_steps) for the current event."""
        state = self._volumes.setdefault(str(volume_id), {"tier": 0, "idle_steps": 0})
        previous = state["tier"]
        if math.isfinite(float(recent_reads)) and float(recent_reads) > 0.0:
            state["idle_steps"] = 0
            state["tier"] = 0
        else:
            state["idle_steps"] += 1
            if state["idle_steps"] >= self.idle_cold_threshold:
                state["tier"] = 2
            elif state["idle_steps"] >= self.idle_warm_threshold:
                state["tier"] = 1
        return state["tier"], state["tier"] != previous, state["idle_steps"]


def simulate_s3_intelligent_tiering(
    trace_path: str | Path,
    env_config: dict,
    max_records: int = 100_000,
    idle_warm_threshold: int = 30,
    idle_cold_threshold: int = 90,
    scaler_path: str | Path = "data/scaler/scalers.json",
) -> dict:
    """Replay a raw trace in file order and return online-test-schema baseline metrics."""
    import pyarrow.parquet as pq

    trace = Path(trace_path).resolve()
    if not trace.is_file():
        raise FileNotFoundError(f"Trace workload not found: {trace}")
    scaler_file = Path(scaler_path)
    if not scaler_file.is_file():
        raise FileNotFoundError(f"Live feature scaler file not found: {scaler_file}")
    with scaler_file.open("r", encoding="utf-8") as handle:
        scalers = json.load(handle)

    parquet = pq.ParquetFile(trace)
    names = set(parquet.schema.names)
    def _column(*candidates: str) -> str:
        found = next((name for name in candidates if name in names), None)
        if found is None:
            raise ValueError(f"Trace is missing a required column; expected one of {candidates}.")
        return found

    volume_col = _column("volume_id", "vol_id", "volume")
    timestamp_col = _column("timestamp", "event_time", "time")
    read_col = _column("read_IOPS", "read_iops", "read_requests", "recent_reads")
    write_col = next((name for name in ("write_IOPS", "write_iops") if name in names), None)
    size_col = _column("disk_usage", "disk_usage_mb", "size_mb")
    columns = list(dict.fromkeys([volume_col, timestamp_col, read_col, size_col] + ([write_col] if write_col else [])))

    limit = max(1, int(max_records))
    policy = S3IntelligentTieringPolicy(idle_warm_threshold, idle_cold_threshold)
    windows: dict[str, deque] = {}
    rolling_iops: dict[str, float] = {}
    latest_size_gb: dict[str, float] = {}
    placements: dict[str, int] = {}
    pairs: list[tuple[int, int]] = []
    counts = [0, 0, 0]
    total_cost = latency_sum = 0.0
    migrations = slo_violations = processed = scanned = 0

    max_freq = float(scalers.get("max_freq", 819070.0))
    max_size_gb = float(scalers.get("max_size_gb", 1000.0))
    tier_cost = [float(v) for v in env_config.get("tier_cost", [1.8, 0.8, 0.3])]
    tier_latency = [float(v) for v in env_config.get("tier_latency_ms", [5.0, 15.0, 25.0])]
    slo_ms = float(env_config.get("slo_latency_ms", 50.0))
    if len(tier_cost) != 3 or len(tier_latency) != 3:
        raise ValueError("The S3 baseline expects exactly three configured tiers.")

    for batch in parquet.iter_batches(batch_size=8192, columns=columns):
        for record in batch.to_pylist():
            if scanned >= limit:
                break
            scanned += 1
            raw_volume = record.get(volume_col)
            if raw_volume is None or not str(raw_volume).strip():
                continue
            volume = str(raw_volume)
            timestamp = record.get(timestamp_col)
            if hasattr(timestamp, "timestamp"):
                event_ts = float(timestamp.timestamp())
            else:
                parsed_ts = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
                event_ts = float(parsed_ts.timestamp())

            def _number(value: Any) -> float:
                try:
                    number = float(value or 0.0)
                    return number if math.isfinite(number) else 0.0
                except (TypeError, ValueError):
                    return 0.0

            reads = _number(record.get(read_col))
            writes = _number(record.get(write_col)) if write_col else 0.0
            io_total = reads + writes
            queue = windows.setdefault(volume, deque())
            rolling = rolling_iops.get(volume, 0.0)
            cutoff = event_ts - 900.0
            while queue and queue[0][0] < cutoff:
                _, expired = queue.popleft()
                rolling -= expired
            queue.append((event_ts, io_total))
            rolling += io_total
            rolling_iops[volume] = max(0.0, rolling)

            frequency_norm = rolling_iops[volume] / max_freq if max_freq > 0 else 0.0
            disk_usage_mb = max(0.0, _number(record.get(size_col)))
            size_norm = (disk_usage_mb / 1024.0) / max_size_gb if max_size_gb > 0 else 0.0
            tier, migrated, _ = policy.decide(volume, reads)
            placements[volume] = tier
            latest_size_gb[volume] = disk_usage_mb / 1024.0
            counts[tier] += 1
            migrations += int(migrated)

            cost = tier_cost[tier] * (1.0 + size_norm)
            latency = tier_latency[tier] * (1.0 + frequency_norm)
            total_cost += cost
            latency_sum += latency
            slo_violations += int(frequency_norm > 0.0 and latency > slo_ms)
            state = [frequency_norm, 0.0, size_norm, 0.0, float(tier)]
            target = int(recommended_tier_from_state(state, config=env_config))
            pairs.append((target, tier))
            processed += 1
        if processed >= limit:
            break

    if processed == 0:
        raise ValueError("The selected trace produced no valid volume records.")

    scores = macro_scores(pairs)
    tier_gb = {name: 0.0 for name in TIER_NAMES}
    for volume, tier in placements.items():
        tier_gb[TIER_NAMES[tier]] += latest_size_gb.get(volume, 0.0)
    total_data_gb = sum(latest_size_gb.values())
    final_cost_run_rate = sum(tier_gb[name] * tier_cost[i] for i, name in enumerate(TIER_NAMES))
    decision_counts = {name: int(counts[i]) for i, name in enumerate(TIER_NAMES)}
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return {
        "run_id": f"s3_{run_id}",
        "model_id": "s3_intelligent_tiering",
        "architecture": "rule_based",
        "policy": "s3_frequency_idle_steps",
        "workload_path": trace.as_posix(),
        "environment_signature": _environment_signature(env_config),
        "record_limit": limit,
        "records_read": scanned,
        "records_processed": processed,
        "decisions": processed,
        "distinct_volumes": len(placements),
        "idle_warm_threshold": int(idle_warm_threshold),
        "idle_cold_threshold": int(idle_cold_threshold),
        "test_storage_cost": total_cost,
        "total_storage_cost": total_cost,
        "avg_storage_cost": total_cost / processed,
        "avg_latency": latency_sum / processed,
        "avg_latency_ms": latency_sum / processed,
        "final_cost_runrate": final_cost_run_rate,
        "final_cost_run_rate": final_cost_run_rate,
        "macro_f1": float(scores["f1_score"]),
        **scores,
        "decision_counts": decision_counts,
        "tier_decision_counts": decision_counts,
        "tier_decision_share_pct": {name: 100.0 * counts[i] / processed for i, name in enumerate(TIER_NAMES)},
        "tier_gb": tier_gb,
        "distinct_volume_data_gb": total_data_gb,
        "migrations": migrations,
        "migration_rate": migrations / processed,
        "slo_violations": slo_violations,
        "slo_violation_rate": slo_violations / processed,
        "capacity_rejections": 0,
    }


def _store() -> FeatureStoreClient:
    """Existing feature-store client (also exposes the raw Redis handle as .redis)."""
    c = _cfg("confige/Redis_config.yaml")
    return FeatureStoreClient(host=c.get("REDIS_HOST", "localhost"), port=c.get("REDIS_PORT", 6379), db=c.get("REDIS_DB", 0))


def _bootstrap() -> str:
    return str(_cfg("confige/kafka_config.yaml").get("bootstrap_servers", "localhost:9092"))


def _create_topic(topic: str, partitions: int) -> None:
    from kafka import KafkaAdminClient
    from src.utils.kafka_topic import kafka_topic

    base = {}
    for v in _cfg("confige/kafka_topic_config.yaml").values():
        if isinstance(v, dict) and v.get("topic_name"):
            base = v
            break
    admin = KafkaAdminClient(bootstrap_servers=_bootstrap(), client_id="online_test")
    try:
        kafka_topic(admin, topic_name=topic, num_partitions=partitions,
                    replication_factor=int(base.get("replication_factor", 1)),
                    retention_ms=str(base.get("retention_ms", 604800000))).creat_topic()
    finally:
        admin.close()


_PROBES: dict = {}


def _kafka_produced(topic: str) -> int:
    """Total messages ever written to the topic (sum of partition high watermarks)."""
    from confluent_kafka import Consumer, TopicPartition

    c = _PROBES.get(topic)
    if c is None:  # one consumer per run; creating one every second made the Kafka rate jittery (often 0)
        c = _PROBES[topic] = Consumer({"bootstrap.servers": _bootstrap(), "group.id": "online-test-probe"})
    parts = c.list_topics(topic, timeout=5).topics[topic].partitions
    return int(sum(c.get_watermark_offsets(TopicPartition(topic, p), timeout=3, cached=False)[1] for p in parts))


def _close_probe(topic: str) -> None:
    c = _PROBES.pop(topic, None)
    if c is not None:
        try:
            c.close()
        except Exception:
            pass


class _StoppableProducer(TencentDataProducer):
    """Your TencentDataProducer unchanged, plus a stop flag checked between chunks."""

    def __init__(self, *args, **kwargs):
        self.stop_event = threading.Event()
        super().__init__(*args, **kwargs)

    def _read_parquet_chunks(self):
        for chunk in super()._read_parquet_chunks():
            if self.stop_event.is_set():
                return
            yield chunk


def _spark_progress(s: dict) -> int:
    """Rows Spark has read so far, from the StreamingQuery's own progress reports."""
    if s["query"] is None:
        new = [q for q in s["spark"].streams.active if q.id not in s["known_q"]]
        if new:
            s["query"] = new[0]
    if s["query"] is not None:
        for prog in s["query"].recentProgress:
            if prog["batchId"] > s["last_batch"]:
                s["last_batch"] = prog["batchId"]
                s["spark_rows"] += int(prog.get("numInputRows", 0))
                s["batch_ms"] = prog.get("durationMs", {}).get("triggerExecution", s["batch_ms"])
                s["batch_ms_total"] = s.get("batch_ms_total", 0) + int(s["batch_ms"] or 0)
    return s["spark_rows"]


def _train_stats(env_config: dict, path: str = "data/process_data/val_features.pt") -> dict:
    """Reference distribution from the validation features the model was scored on offline."""
    try:
        from src.data.tensor_dataset import load_tensor
        states = load_tensor(path, limit=20000, mode="normal")
        arr = states.numpy() if isinstance(states, torch.Tensor) else np.asarray(states)
        lab = recommended_tiers_vectorized(states, env_config)
        return {"n": int(len(arr)), "size_q": np.quantile(arr[:, 2], [0.1, 0.5, 0.9]).tolist(),
                "label_share": (np.bincount(lab, minlength=3) / len(lab) * 100).tolist()}
    except Exception as exc:
        return {"error": str(exc)}


def _diag(s: dict):
    """(message, is_warning) comparing live features with the training distribution, or None."""
    lf = s.get("live_feats") or []
    if not lf:
        return None
    live = np.asarray(lf, dtype=np.float32)
    share = np.bincount(recommended_tiers_vectorized(live, s["env_config"]), minlength=3) / len(live) * 100
    q = np.quantile(live[:, 2], [0.1, 0.5, 0.9])
    msg = (f"Feature check - live: {len(live)} decisions on {len(s['vol_place'])} volume(s), size_norm p10/p50/p90 = "
           f"{q[0]:.4f}/{q[1]:.4f}/{q[2]:.4f}, label mix Hot/Warm/Cold = {share[0]:.0f}/{share[1]:.0f}/{share[2]:.0f}%")
    ts, warn = s.get("train_stats") or {}, False
    if "size_q" in ts:
        t, ls = ts["size_q"], ts["label_share"]
        msg += (f" | training: size_norm p10/p50/p90 = {t[0]:.4f}/{t[1]:.4f}/{t[2]:.4f}, "
                f"label mix = {ls[0]:.0f}/{ls[1]:.0f}/{ls[2]:.0f}%")
        warn = bool(t[1] > 0 and q[1] < 0.25 * t[1])
        if warn:
            msg += (". Live sizes are far smaller than in training, so the cost/SLO rule itself labels them Hot. "
                    "Check scalers.json (read relative to the working directory) and the disk_usage unit in the Spark consumer.")
    elif "error" in ts:
        msg += f" | training reference unavailable: {ts['error']}"
    return msg, warn


def _start(cfg: dict) -> dict:
    parquet_path = Path(cfg["parquet"])
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Online test parquet not found: {parquet_path}")
    import pyarrow.parquet as pq
    parquet_columns = set(pq.ParquetFile(parquet_path).schema.names)
    if not parquet_columns.intersection({"volume_id", "vol_id", "volume"}):
        raise ValueError(
            f"Online test parquet '{parquet_path}' has no volume identifier column. "
            "Rebuild the raw parquet with volume_id preserved before starting the test."
        )

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    topic = f"iot-storage-workload-test-{run_id}"
    volume_id_prefix = f"online_{run_id}__"
    cfg["volume_id_prefix"] = volume_id_prefix

    store = _store()
    r = store.redis
    dlq0 = int(r.get("dlq:count") or 0)
    seen = {}  # namespaced IDs make previous test timestamps and sequences irrelevant

    record = cfg["record"]
    # list_saved_models() stores the checkpoint under "path"; load_saved_agent reads "model_path".
    record = {**record, "model_path": record.get("path")}
    if not record["model_path"] or not Path(str(record["model_path"])).exists():
        raise FileNotFoundError(f"Checkpoint not found for model '{record.get('model_id')}': {record.get('path')}")
    if cfg.get("hidden_dim"):  # must match the hidden size used when the model was trained
        record["hidden_dim"] = int(cfg["hidden_dim"])
    agent, agent_config, env_config = load_saved_agent(record)
    if cfg["slo_ms"]:
        env_config = {**env_config, "slo_latency_ms": float(cfg["slo_ms"])}
    # Apply the capacities and initial occupancies chosen on the page. The env reads both from its config;
    # initial_tier_occupancies is in env units (the page edits it as % of capacity).
    caps_eff = [float(c) for c in (cfg.get("caps") or env_config.get("max_tier_capacities", [10.0, 20.0, 80.0]))]
    env_config = {**env_config, "max_tier_capacities": caps_eff}
    occ_pct = cfg.get("init_occ_pct")
    if occ_pct is not None:
        if len(occ_pct) != len(caps_eff) or any(not 0.0 <= float(p) <= 100.0 for p in occ_pct):
            raise ValueError(f"init_occ_pct must be {len(caps_eff)} values between 0 and 100, got {occ_pct}")
        env_config["initial_tier_occupancies"] = [float(p) / 100.0 * c for p, c in zip(occ_pct, caps_eff)]
    env = StorageTieringEnv(env_config)
    env.reset(seed=42)
    _create_topic(topic, cfg["partitions"])  # only after the model and capacity config are validated
    ckpt = run_dir / "spark_checkpoint"

    from src.streaming import sparck_consumer as sc  # lazy: reads the jars folder on import

    spark = sc.create_spark_session()
    known_q = {q.id for q in spark.streams.active}
    errors: list[str] = []

    def _consume():
        try:  # run_consumer blocks until the query stops
            sc.run_consumer(topic=topic, bootstrap_servers=_bootstrap(), checkpoint_dir=ckpt.as_posix())
        except Exception as exc:
            errors.append(f"consumer ended: {exc}")

    producer = _StoppableProducer(topic=topic, parquet_file_path=cfg["parquet"], playback_speed=cfg["speed"], volume_id_prefix=volume_id_prefix,
                                  max_records=int(cfg["limit"]), batch_size=500, background_delivery_reports_fr=1000)
    cons_thread = threading.Thread(target=_consume, daemon=True)
    prod_thread = threading.Thread(target=producer.run, daemon=True)
    cons_thread.start()
    time.sleep(2)
    prod_thread.start()

    caps = env_config.get("max_tier_capacities", [10.0, 20.0, 80.0])
    return dict(
        store=store, infos=[], cfg=cfg, run_id=run_id, run_dir=str(run_dir), topic=topic, ckpt=str(ckpt),
        volume_id_prefix=volume_id_prefix,
        agent=agent, env=env, env_config=env_config,
        seq_len=int(agent_config.get("sequence_length", 12)),
        spark=spark, known_q=known_q, query=None, last_batch=-1, spark_rows=0, batch_ms=0, dlq0=dlq0,
        producer=producer, prod_thread=prod_thread, cons_thread=cons_thread, errors=errors, seen=seen, vol_place={}, seed=42, lat_n=0,
        scale=float(env_config.get("size_norm_scale", 1.0)),
        caps=[float(c) for c in cfg.get("caps") or caps], tier_cost=env_config.get("tier_cost", [1.69, 0.67, 0.22]),
        t0=time.time(), last_t=time.time(), last_prod=0, last_proc=0,
        train_stats=_train_stats(env_config), live_feats=[],
        rows=[], pairs=[], reward_sum=0.0, slo=0, mig=0, decisions=0, cost_sum=0.0, lat_sum=0.0,
        baseline_tiers=[{"cost_sum": 0.0, "lat_sum": 0.0, "count": 0} for _ in TIER_NAMES],
        tier_counts=[0, 0, 0], capacity_rejections=0, placement_fallbacks=0,
        placement_error=None,
        log=[], finished=False, reason="", summary=None, saved_msg="")


def _poll(s: dict) -> dict:
    """One refresh: read pipeline counters, run the agent on changed volumes, return a chart row."""
    r, cfg = s["store"].redis, s["cfg"]
    env = s["env"]
    tl = s.setdefault("tier_lat", [[0.0, 0], [0.0, 0], [0.0, 0]])  # per tier: [sum latency ms, count]
    now = time.time()
    dt = max(now - s["last_t"], 1e-6)
    produced = _kafka_produced(s["topic"])
    processed = _spark_progress(s)

    budget, step_rew, step_lat, step_cost, n, step_nlat = cfg["max_decisions"], 0.0, 0.0, 0.0, 0, 0
    for key in r.scan_iter("volume:*:state"):
        if n >= budget:
            break
        vol = key[len("volume:"):-len(":state")]
        if not vol.startswith(s["volume_id_prefix"]):
            continue
        ts = r.hget(key, "timestamp")
        if ts is None or s["seen"].get(vol) == ts:
            continue
        s["seen"][vol] = ts
        seq = torch.tensor(s["store"].get_lstm_sequence(vol, s["seq_len"]), dtype=torch.float32)
        # Cold start: the feature store zero-pads volumes with < seq_len events. Training/offline windows never
        # contain padding, so scoring them measures the padding, not the model.
        if float(seq[0].abs().sum()) == 0.0:
            s["skipped_cold"] = s.get("skipped_cold", 0) + 1
            continue
        size_gb = float(r.hget(key, "disk_usage") or 0.0) / 1024.0
        # Feature 4 is the training-time frequency-derived tier feature. Actual
        # placement is tracked separately by the environment and must not
        # overwrite a model input feature.
        raw_tier = int(np.clip(round(float(seq[-1, 4])), 0, env.tier_count - 1))
        tier_hist = s.setdefault("raw_tier_feat", {})
        tier_hist[raw_tier] = tier_hist.get(raw_tier, 0) + 1
        prev = s["vol_place"].get(vol)
        # Offline state evaluation seeds placement from feature 4. Use that
        # same starting tier on a volume's first online decision.
        cur_tier = int(prev[0]) if prev else raw_tier
        real = seq[-1].numpy()
        item_units = max(0.0, float(real[2]) * env.size_norm_scale)

        # Stage a new or resized allocation only if the source tier can admit it.
        # If it cannot, the model may still migrate it to another feasible tier.
        previous_units = (
            max(0.0, float(prev[2][2]) * env.size_norm_scale) if prev else 0.0
        )
        source_fits = _stage_volume_occupancy(
            env, cur_tier, item_units, previous_units
        )

        # Same protocol as the agents' evaluate_states(): the env is gym-style (step(action)),
        # so inject this volume's real latest state and its current tier, then step.
        env._state_buffer[-1] = real
        env.current_tier = cur_tier
        mask = env.get_action_mask().astype(bool)
        if not source_fits:
            mask[0] = False
        if not mask.any():
            s["capacity_rejections"] += 1
            # Restore a prior allocation if an updated volume cannot fit anywhere.
            if prev:
                env.tier_occupancies[cur_tier] += previous_units
            occupancy = ", ".join(
                f"{TIER_NAMES[tier]} {float(env.tier_occupancies[tier]):.3f}/"
                f"{env._placement_capacity(tier):.3f}"
                for tier in range(env.tier_count)
            )
            s["placement_error"] = (
                f"No tier has enough placement capacity for volume {vol} "
                f"({item_units:.3f} env units). Current occupancy/placement limit: "
                f"{occupancy}. The online test was stopped."
            )
            s["producer"].stop_event.set()
            s["log"].append(s["placement_error"])
            break

        t_inf = time.perf_counter()
        action, _, _ = s["agent"].act(seq, hidden=None, action_mask=mask)  # full sequence given -> fresh hidden
        inf_ms = (time.perf_counter() - t_inf) * 1000.0
        action, used_fallback = _capacity_fallback_action(
            env, mask, int(action), cur_tier
        )
        if used_fallback:
            s["placement_fallbacks"] += 1
        if action is None:
            s["capacity_rejections"] += 1
            s["placement_error"] = (
                f"No tier has enough placement capacity for volume {vol} "
                f"({item_units:.3f} env units). The online test was stopped."
            )
            s["producer"].stop_event.set()
            s["log"].append(s["placement_error"])
            break
        if not source_fits:
            # step() removes this volume from its source tier during migration.
            # Stage it only for the synchronous step so other source allocations
            # are not accidentally deducted when this volume was not admitted.
            env.tier_occupancies[cur_tier] += item_units
        _, reward, _, _, info = env.step(action)

        if info.get("status") == "REJECTED_TIER_FULL":
            s["capacity_rejections"] += 1
            env.tier_occupancies[cur_tier] = max(
                0.0, env.tier_occupancies[cur_tier] - item_units
            )
            if prev:
                env.tier_occupancies[cur_tier] += previous_units
            rejected_tier = int(info.get("rejected_target_tier", cur_tier))
            s["placement_error"] = (
                f"{TIER_NAMES[rejected_tier]} rejected volume {vol} despite an available-tier "
                "placement decision. The online test was stopped to avoid silently losing data."
            )
            s["producer"].stop_event.set()
            s["log"].append(s["placement_error"])
            break

        tier = int(info.get("tier", action))

        s["vol_place"][vol] = (tier, size_gb, seq[-1].tolist())
        s["live_feats"].append(real.tolist())
        del s["live_feats"][:-5000]  # keep the latest 5000 for the feature check
        s["decisions"] += 1
        s["reward_sum"] += reward
        s["slo"] += int(bool(info.get("slo_violation", False)))
        s["mig"] += int(bool(info.get("migration", False)))
        s["tier_counts"][tier] += 1
        if "latency_ms" in info:  # absent when the env rejected the move (target tier full)
            cost = float(info.get("storage_cost", s["tier_cost"][tier] * (1.0 + float(real[2]))))
            lat = float(info["latency_ms"])
            s["cost_sum"] += cost
            s["lat_sum"] += lat
            s["lat_n"] += 1
            tl[tier][0] += lat
            tl[tier][1] += 1
            step_lat += lat
            step_cost += cost
            step_nlat += 1
        s["infos"].append(info)
        s["pairs"].append((env.recommended_tier_from_state(real), tier))  # label from the env's own config
        # Counterfactual fixed-tier metrics on the same accepted online states.
        # These estimates exclude migration cost and capacity constraints.
        for baseline_tier, baseline in enumerate(s["baseline_tiers"]):
            projected = env.simulator.simulate_step(
                current_tier=baseline_tier,
                target_tier=baseline_tier,
                frequency=float(real[0]),
                size_norm=float(real[2]),
                slo_latency_ms=env.slo_latency_ms,
            )
            baseline["cost_sum"] += float(projected["storage_cost"])
            baseline["lat_sum"] += float(projected["latency_ms"])
            baseline["count"] += 1
        step_rew += reward
        n += 1
        s.setdefault("inf_ms", []).append(inf_ms)

    gb = [0.0, 0.0, 0.0]
    placed = list(s["vol_place"].values())
    for tier, size, _ in placed:
        gb[tier] += size
    occ = [
        100.0 * float(used) / float(cap) if cap > 0 else 0.0
        for used, cap in zip(env.tier_occupancies, s["caps"])
    ]
    run_rate = sum(g * c for g, c in zip(gb, s["tier_cost"]))  # sum of GB x tier_cost
    row = {
        "t": round(now - s["t0"], 1),
        "kafka_eps": (produced - s["last_prod"]) / dt,
        "spark_eps": (processed - s["last_proc"]) / dt,
        "lag": max(0, produced - processed),
        "latency_ms": step_lat / step_nlat if step_nlat else (s["rows"][-1]["latency_ms"] if s["rows"] else 0.0),
        "reward": step_rew / n if n else (s["rows"][-1]["reward"] if s["rows"] else 0.0),
        "cost_rate": run_rate,
        "produced": produced, "processed": processed,
        "gb_hot": gb[0], "gb_warm": gb[1], "gb_cold": gb[2],
        "lat_hot": tl[0][0] / tl[0][1] if tl[0][1] else 0.0, "lat_warm": tl[1][0] / tl[1][1] if tl[1][1] else 0.0,
        "lat_cold": tl[2][0] / tl[2][1] if tl[2][1] else 0.0,
        "occ_hot": occ[0], "occ_warm": occ[1], "occ_cold": occ[2],
        "slo_rate": s["slo"] / max(1, s["decisions"]), "decisions": s["decisions"],
        "batch_ms": s["batch_ms"], "dlq": int(r.get("dlq:count") or 0) - s["dlq0"],
    }
    s["rows"].append(row)
    s["last_t"], s["last_prod"], s["last_proc"] = now, produced, processed
    if len(s["rows"]) % 10 == 1:
        s["log"].append(f"[{row['t']:>6}s] produced={produced} processed={processed} lag={row['lag']} "
                        f"decisions={s['decisions']} slo={s['slo']} avg_reward={s['reward_sum'] / max(1, s['decisions']):.3f}")
    return row


def _finish(s: dict, reason: str) -> None:
    s["producer"].stop_event.set()
    _close_probe(s["topic"])
    try:
        if s["query"] is not None:
            s["query"].stop()
    except Exception:
        pass
    if s["rows"] and s["rows"][-1]["dlq"] > 0:
        get_dlq_producer().flush()  # existing KafkaDLQProducer.flush
    s["finished"], s["reason"] = True, reason
    last = s["rows"][-1] if s["rows"] else {}
    d = max(1, s["decisions"])
    scores = macro_scores(s["pairs"]) if s["pairs"] else {}
    fixed_tier_f1 = {
        name: float(macro_scores([(int(true_tier), tier) for true_tier, _ in s["pairs"]])["f1_score"])
        for tier, name in enumerate(TIER_NAMES)
    } if s["pairs"] else {name: 0.0 for name in TIER_NAMES}
    total_gb = sum(float(size) for _, size, _ in s["vol_place"].values())
    pure_tier_baselines = {
        name: {
            "total_storage_cost": float(baseline["cost_sum"]),
            "avg_storage_cost": float(baseline["cost_sum"]) / max(1, int(baseline["count"])),
            "avg_latency_ms": float(baseline["lat_sum"]) / max(1, int(baseline["count"])),
            "final_cost_run_rate": total_gb * float(s["tier_cost"][i]),
            "total_data_gb": total_gb,
            "macro_f1": fixed_tier_f1[name],
        }
        for i, (name, baseline) in enumerate(zip(TIER_NAMES, s["baseline_tiers"]))
    }
    s["summary"] = sanitize_for_arrow({
        "run_id": s["run_id"], "model_id": s["cfg"]["record"]["model_id"], "architecture": s["cfg"]["record"]["architecture"],
        "workload_path": Path(str(s["cfg"]["parquet"])).resolve().as_posix(),
        "environment_signature": _environment_signature(s["env_config"]),
        "record_limit": int(s["cfg"]["limit"]),
        "reason": reason, "duration_s": round(time.time() - s["t0"], 1),
        "records_produced": last.get("produced", 0), "records_processed": last.get("processed", 0),
        "dlq_records": s["rows"][-1]["dlq"] if s["rows"] else 0, "peak_lag": max([x["lag"] for x in s["rows"]] or [0]),
        "decisions": s["decisions"], "average_reward": s["reward_sum"] / d,
        "skipped_cold_start": s.get("skipped_cold", 0), "pipeline_current_tier_values": s.get("raw_tier_feat", {}),
        "capacity_rejections": s.get("capacity_rejections", 0),
        "placement_fallbacks": s.get("placement_fallbacks", 0),
        "placement_error": s.get("placement_error"),
        "distinct_volumes": len(s["vol_place"]),
        "distinct_volume_data_gb": total_gb,
        "avg_latency_ms": s["lat_sum"] / max(1, s["lat_n"]), "avg_inference_ms": float(np.mean(s.get("inf_ms", [0.0]))),
        **{k: v for k, v in aggregate_episode_metrics(s["infos"]).items() if k != "avg_tier_occupancy_pct"},
        "final_cost_run_rate": last.get("cost_rate", 0.0),
        "pure_tier_baselines": pure_tier_baselines,
        "tier_gb": {n: round(last.get(f"gb_{n.lower()}", 0.0), 3) for n in TIER_NAMES},
        "tier_occupancy_pct": {n: round(last.get(f"occ_{n.lower()}", 0.0), 2) for n in TIER_NAMES},
        "tier_decision_share_pct": {n: round(100 * c / d, 2) for n, c in zip(TIER_NAMES, s["tier_counts"])},
        "tier_decision_counts": {n: int(c) for n, c in zip(TIER_NAMES, s["tier_counts"])},
        **scores,
    })


def _save(s: dict) -> str:
    mode, cfg, sm = s["cfg"]["save"], s["cfg"], s["summary"]
    if mode == "Don't save":
        return "Not saved (your choice at the start)."
    msgs = []
    cfg_dump = {k: v for k, v in cfg.items() if k != "record"} | {"model_id": cfg["record"]["model_id"],
                                                                    "architecture": cfg["record"]["architecture"]}
    log_file = Path(s["run_dir"]) / "online_test.log"
    log_file.write_text("\n".join(s["log"]), encoding="utf-8")
    if mode in ("Local", "Both"):
        # Same schema as online_stream_live -> shows up in Model Management / Comparison.
        append_metric("online", cfg["record"]["model_id"], {**sm, "step": s["decisions"],
                      "reward": s["rows"][-1]["reward"] if s["rows"] else 0.0})
        append_metric("online_test", cfg["record"]["model_id"], sm)
        save_config(f"{cfg['record']['model_id']}_online_{s['run_id']}", cfg_dump)
        pd.DataFrame(s["rows"]).to_csv(Path(s["run_dir"]) / "history.csv", index=False)
        msgs.append(f"Local: metrics/ + {s['run_dir']}")
    if mode in ("MLflow", "Both"):
        try:
            tracker = MLflowTracker(_cfg("confige/mlflow_config.yaml"), enabled=True)
            with tracker.start_run(agent_type=cfg["record"]["architecture"], dataset_split="online",
                                   run_name=f"online_test_{s['run_id']}", tags={"model_id": cfg["record"]["model_id"]}) as t:
                t.log_params(cfg_dump)
                for i, row in enumerate(s["rows"]):
                    t.log_metrics({k: v for k, v in row.items() if isinstance(v, (int, float))}, step=i)
                t.log_metrics({k: v for k, v in sm.items() if isinstance(v, (int, float))})
                t.log_artifact(log_file)
            msgs.append("MLflow: run logged.")
        except Exception as exc:
            msgs.append(f"MLflow failed: {exc}")
    return " ".join(msgs)


# --------------------------------------------------------------------------- UI
def _status_text(s: dict, df, last) -> str:
    status = (f"producer: {'running' if s['prod_thread'].is_alive() else 'finished'} · "
              f"Spark batch: {s['batch_ms']} ms · DLQ records: {int(last['dlq'])}")
    cap = s["spark_rows"] * 1000.0 / s["batch_ms_total"] if s.get("batch_ms_total") else 0.0
    prod_eps = float(df["kafka_eps"].tail(10).mean())
    if cap > 0 and prod_eps > 1.2 * cap and last["lag"] > 2000:
        status += (f"\nWARNING: Spark sustains ~{cap:.0f} ev/s but Kafka produces ~{prod_eps:.0f} ev/s, so lag keeps growing. "
                   f"Stop and restart with playback speed ~{max(0.1, s['cfg']['speed'] * cap / prod_eps * 0.9):.1f}.")
    elif last["processed"] == 0 and last["t"] > 30:
        status += "\nWaiting for Spark's first batch (JVM/Kafka startup)..."
    return status


def _render_live(s: dict, ph: dict) -> None:
    df = pd.DataFrame(s["rows"])
    last, d = df.iloc[-1], max(1, s["decisions"])
    lim = s["cfg"]["limit"]
    ph["prog"].progress(min(1.0, last["processed"] / lim), text=f"Processed {int(last['processed']):,} / {int(lim):,}")
    k = ph["kpi"].columns(8)
    for col, (lab, val) in zip(k, [
        ("Produced", f"{int(last['produced']):,}"), ("Kafka ev/s", f"{last['kafka_eps']:.0f}"),
        ("Spark ev/s", f"{last['spark_eps']:.0f}"), ("Lag", f"{int(last['lag']):,}"),
        ("Avg latency", f"{s['lat_sum'] / max(1, s['lat_n']):.1f} ms"), ("SLO viol.", f"{s['slo']} ({100 * s['slo'] / d:.1f}%)"),
        ("Cost run-rate", f"{last['cost_rate']:.2f}"), ("Avg reward", f"{s['reward_sum'] / d:.3f}")]):
        col.metric(lab, val)
    idx = df.set_index("t")
    ph["c1"].line_chart(idx[["kafka_eps", "spark_eps"]])
    ph["c2"].line_chart(idx[["lag"]])
    ph["c3"].line_chart(idx[["latency_ms"]])
    ph["c4"].line_chart(idx[["cost_rate"]])
    ph["c5"].line_chart(idx[["reward"]])
    tier = pd.DataFrame({"Tier": TIER_NAMES, "Data (GB, real)": [last["gb_hot"], last["gb_warm"], last["gb_cold"]],
                         "Occupation % (env units)": [last["occ_hot"], last["occ_warm"], last["occ_cold"]],
                         "Decisions": s["tier_counts"]})
    ph["tier"].dataframe(tier, hide_index=True, width='stretch')
    status = (f"producer: {'running' if s['prod_thread'].is_alive() else 'finished'} · "
              f"Spark batch: {s['batch_ms']} ms · DLQ records: {int(last['dlq'])}")
    # Spark capacity = rows per second of batch time. If Kafka produces faster, lag grows without bound and the
    # agent only ever sees a tiny, stale slice of the stream.
    cap = s["spark_rows"] * 1000.0 / s["batch_ms_total"] if s.get("batch_ms_total") else 0.0
    prod_eps = float(df["kafka_eps"].tail(10).mean())
    if cap > 0 and prod_eps > 1.2 * cap and last["lag"] > 2000:
        status += (f"\nWARNING: Spark sustains ~{cap:.0f} ev/s but Kafka produces ~{prod_eps:.0f} ev/s, so lag keeps growing. "
                   f"Stop and restart with playback speed ~{max(0.1, s['cfg']['speed'] * cap / prod_eps * 0.9):.1f}.")
    elif last["processed"] == 0 and last["t"] > 30:
        status += "\nWaiting for Spark's first batch (JVM/Kafka startup)..."
    ph["log"].code("\n".join(s["log"][-8:] + s["errors"][-3:]) + "\n" + status)
