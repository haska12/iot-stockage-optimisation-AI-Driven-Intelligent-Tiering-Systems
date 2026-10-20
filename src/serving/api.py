"""

Run directly:
    python -m src.serving.api
or via uvicorn:
    uvicorn src.serving.api:app --host 0.0.0.0 --port 8000

Endpoints
---------
GET  /healthz                          - liveness probe (process is up)
GET  /volumes/{volume_id}/state        - latest feature state hash
GET  /volumes/{volume_id}/sequence     - T=12 (configurable) LSTM sequence matrix
GET  /volumes/{volume_id}/freshness    - staleness check for one volume
GET  /volumes/{volume_id}              - state + sequence + freshness in one call
GET  /pipeline/lag/{group_id}          - consumer lag summary (1.2)
GET  /pipeline/dlq                     - light DLQ dashboard counters (1.2)
GET  /model/status                     - active Production model version/source (4.4)
POST /model/refresh                    - force a registry poll + hot-swap (4.4)
POST /volumes/{volume_id}/recommendation - live tier action from the Production model (4.4)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import redis
import yaml
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.monitoring.check_pipeline_health import FeatureStoreClient
from src.monitoring.consumer_lag import check_consumer_lag_health
from src.serving.model_loader import ProductionModelLoader

DEFAULT_SEQUENCE_LENGTH = 12


def _load_redis_config(file_path: str = "confige/Redis_config.yaml") -> dict:
    try:
        with open(file_path, "r") as fh:
            return yaml.safe_load(fh) or {}
    except FileNotFoundError:
        return {}


def _load_yaml_config(file_path: str) -> dict:
    try:
        with open(file_path, "r") as fh:
            return yaml.safe_load(fh) or {}
    except FileNotFoundError:
        return {}


_redis_config = _load_redis_config()
REDIS_HOST = _redis_config.get("REDIS_HOST", "localhost")
REDIS_PORT = _redis_config.get("REDIS_PORT", 6379)
REDIS_DB = _redis_config.get("REDIS_DB", 0)
SEQUENCE_LENGTH = int(_redis_config.get("SEQUENCE_LENGTH", DEFAULT_SEQUENCE_LENGTH))

# 4.4: which registered model this API instance serves for real-time
# routing decisions. Kept in its own small config so swapping the served
# architecture (drqn/dqn/double_dqn/pure_lstm) doesn't require touching
# training config files.
_serving_config = _load_yaml_config("confige/serving_config.yaml")
SERVING_MODEL_NAME = _serving_config.get("model_name", "drqn")
MODEL_REFRESH_INTERVAL_SECONDS = float(_serving_config.get("refresh_interval_seconds", 60.0))

_model_loader: Optional[ProductionModelLoader] = None


def get_model_loader() -> ProductionModelLoader:
    if _model_loader is None:
        raise HTTPException(status_code=503, detail="Model loader not initialized yet.")
    return _model_loader

# Single shared connection pool for the life of the process - cheap to
# create per-request handles from, same pattern FeatureStoreClient already uses.
_redis_pool = redis.ConnectionPool(
    host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB, decode_responses=True
)


def get_redis() -> redis.Redis:
    return redis.Redis(connection_pool=_redis_pool)


def get_feature_store() -> FeatureStoreClient:
    # FeatureStoreClient builds its own pool; fine at this scale, and keeps
    # this wrapper a thin pass-through rather than reimplementing its logic.
    return FeatureStoreClient(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB)


# ------------------------------------------------------------------
# Response models
# ------------------------------------------------------------------
class VolumeStateResponse(BaseModel):
    volume_id: str
    state: Dict[str, Any]


class VolumeSequenceResponse(BaseModel):
    volume_id: str
    sequence_length: int
    sequence: List[List[float]]


class FreshnessResponse(BaseModel):
    volume_id: str
    status: str
    is_fresh: bool
    staleness_seconds: Optional[float]
    message: str


class VolumeSnapshotResponse(BaseModel):
    volume_id: str
    state: Optional[Dict[str, Any]]
    sequence: List[List[float]]
    freshness: FreshnessResponse


class LagHealthResponse(BaseModel):
    group_id: str
    status: str
    total_lag: Optional[int]
    per_partition: Optional[Dict[str, int]] = None
    message: Optional[str] = None


class DLQSummaryResponse(BaseModel):
    total: int
    by_reason: Dict[str, int]


class ModelStatusResponse(BaseModel):
    model_name: str
    active_version: Optional[str]
    source: str
    loaded_at: Optional[float]


class TierRecommendationResponse(BaseModel):
    volume_id: str
    model_name: str
    active_version: Optional[str]
    action: int
    tier_name: str


_TIER_NAMES = ["HOT", "WARM", "COLD"]
_TIER_ACTIONS = {1: 0, 2: 1, 3: 2}  # action id -> absolute tier index, for actions that pin a tier


def create_app() -> FastAPI:
    app = FastAPI(
        title="IoT Storage Workload Feature Store API",
        description=(
            "HTTP wrapper around the Redis feature store (1.5) for "
            "environments that can't use the Python/Redis client directly."
        ),
        version="1.0.0",
    )
             
    @app.get("/")
    def home_page(r: redis.Redis = Depends(get_redis)) -> Dict[str, str]:
        return {
            "/healthz": "liveness probe (process is up)",
            "/volumes/{volume_id}/state": "latest feature state hash",
            "/volumes/{volume_id}/sequence": "T=12 (configurable) LSTM sequence matrix",
            "/volumes/{volume_id}/freshness": "staleness check for one volume",
            "/volumes/{volume_id}": "state + sequence + freshness in one call",
            "/pipeline/lag/{group_id}": "consumer lag summary (1.2)",
            "/pipeline/dlq": "light DLQ dashboard counters (1.2)",
        }
    

    @app.get("/healthz")
    def healthz(r: redis.Redis = Depends(get_redis)) -> Dict[str, str]:
        try:
            r.ping()
        except redis.RedisError as exc:
            raise HTTPException(status_code=503, detail=f"Redis unavailable: {exc}") from exc
        return {"status": "ok"}

    @app.get("/volumes/{volume_id}/state", response_model=VolumeStateResponse)
    def volume_state(volume_id: str, r: redis.Redis = Depends(get_redis)) -> VolumeStateResponse:
        state = r.hgetall(f"volume:{volume_id}:state")
        if not state:
            raise HTTPException(status_code=404, detail=f"No state found for volume '{volume_id}'")
        return VolumeStateResponse(volume_id=volume_id, state=state)

    @app.get("/volumes/{volume_id}/sequence", response_model=VolumeSequenceResponse)
    def volume_sequence(
        volume_id: str,
        length: int = SEQUENCE_LENGTH,
        store: FeatureStoreClient = Depends(get_feature_store),
    ) -> VolumeSequenceResponse:
        matrix = store.get_lstm_sequence(volume_id, target_len=length)
        return VolumeSequenceResponse(volume_id=volume_id, sequence_length=length, sequence=matrix)

    @app.get("/volumes/{volume_id}/freshness", response_model=FreshnessResponse)
    def volume_freshness(
        volume_id: str,
        max_staleness_seconds: int = 300,
        store: FeatureStoreClient = Depends(get_feature_store),
    ) -> FreshnessResponse:
        result = store.check_volume_freshness(volume_id, max_staleness_seconds=max_staleness_seconds)
        return FreshnessResponse(volume_id=volume_id, **result)

    @app.get("/volumes/{volume_id}", response_model=VolumeSnapshotResponse)
    def volume_snapshot(
        volume_id: str,
        length: int = SEQUENCE_LENGTH,
        max_staleness_seconds: int = 300,
        r: redis.Redis = Depends(get_redis),
        store: FeatureStoreClient = Depends(get_feature_store),
    ) -> VolumeSnapshotResponse:

        state = r.hgetall(f"volume:{volume_id}:state") or None
        sequence = store.get_lstm_sequence(volume_id, target_len=length)
        freshness = store.check_volume_freshness(volume_id, max_staleness_seconds=max_staleness_seconds)
        return VolumeSnapshotResponse(
            volume_id=volume_id,
            state=state,
            sequence=sequence,
            freshness=FreshnessResponse(volume_id=volume_id, **freshness),
        )

    @app.get("/pipeline/lag/{group_id}", response_model=LagHealthResponse)
    def pipeline_lag(
        group_id: str, max_lag: int = 10000, r: redis.Redis = Depends(get_redis)
    ) -> LagHealthResponse:
        result = check_consumer_lag_health(r, group_id, max_lag=max_lag)
        return LagHealthResponse(group_id=group_id, **result)

    @app.get("/pipeline/dlq", response_model=DLQSummaryResponse)
    def pipeline_dlq(r: redis.Redis = Depends(get_redis)) -> DLQSummaryResponse:

        total = int(r.get("dlq:count") or 0)
        by_reason = r.hgetall("dlq:count:by_reason") or {}
        return DLQSummaryResponse(total=total, by_reason={k: int(v) for k, v in by_reason.items()})

    # ------------------------------------------------------------------
    # 4.4: model serving - load the active Production model once at
    # startup, then poll for promotions in the background so a newly
    # promoted model is picked up without restarting this process.
    # ------------------------------------------------------------------
    @app.on_event("startup")
    def _load_production_model() -> None:
        global _model_loader
        try:
            agent_config = _load_yaml_config("confige/agent_config.yaml")
            env_config = _load_yaml_config("confige/env_config.yaml")
            mlflow_config = _load_yaml_config("confige/mlflow_config.yaml")
            _model_loader = ProductionModelLoader(
                model_name=SERVING_MODEL_NAME,
                agent_config=agent_config,
                env_config=env_config,
                mlflow_config=mlflow_config,
                refresh_interval_seconds=MODEL_REFRESH_INTERVAL_SECONDS,
            )
            _model_loader.start_background_refresh()
        except Exception as exc:
            # Fail open: the feature-store endpoints above stay usable even
            # if no model/checkpoint is available yet.
            print(f"Model loader startup skipped: {exc}")

    @app.on_event("shutdown")
    def _stop_model_refresh() -> None:
        if _model_loader is not None:
            _model_loader.stop_background_refresh()

    @app.get("/model/status", response_model=ModelStatusResponse)
    def model_status(loader: ProductionModelLoader = Depends(get_model_loader)) -> ModelStatusResponse:
        return ModelStatusResponse(**loader.status())

    @app.post("/model/refresh", response_model=ModelStatusResponse)
    def model_refresh(loader: ProductionModelLoader = Depends(get_model_loader)) -> ModelStatusResponse:
        loader.refresh(force=True)
        return ModelStatusResponse(**loader.status())

    @app.post("/volumes/{volume_id}/recommendation", response_model=TierRecommendationResponse)
    def volume_recommendation(
        volume_id: str,
        length: int = SEQUENCE_LENGTH,
        loader: ProductionModelLoader = Depends(get_model_loader),
        store: FeatureStoreClient = Depends(get_feature_store),
    ) -> TierRecommendationResponse:
        """Real-time routing: fetches the volume's latest LSTM sequence
        from the feature store and asks the currently-loaded Production
        model which tier action to take."""
        sequence = store.get_lstm_sequence(volume_id, target_len=length)
        if not sequence:
            raise HTTPException(status_code=404, detail=f"No sequence available for volume '{volume_id}'")

        action, _hidden, *_ = loader.get_action(sequence)
        tier_idx = _TIER_ACTIONS.get(action)
        tier_name = _TIER_NAMES[tier_idx] if tier_idx is not None else "N/A"

        status = loader.status()
        return TierRecommendationResponse(
            volume_id=volume_id,
            model_name=status["model_name"],
            active_version=status["active_version"],
            action=action,
            tier_name=tier_name,
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
