from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Optional

from src.agent.factory import build_agent, checkpoint_path
from src.tracking.mlflow_client import MLflowTracker
from src.tracking.model_registry import ModelRegistryManager


class ProductionModelLoader:
    """Inference wrapper (4.4) that keeps an in-memory agent loaded from
    whichever checkpoint is currently tagged `Production` in the MLflow
    Model Registry, for real-time routing decisions.

    Swap strategy: a newly-promoted model is built and loaded fully
    off to the side, then a single object reference is flipped under a
    lock. In-flight callers that already grabbed the old agent finish
    against it; every call after the swap sees the new one immediately.
    There's never a window where the loader has no model or a half
    loaded one, so `get_action()` never blocks on a reload - that's the
    "without pipeline downtime" requirement in 4.4.
    """

    def __init__(
        self,
        model_name: str,
        agent_config: dict[str, Any],
        env_config: dict[str, Any],
        mlflow_config: dict[str, Any],
        refresh_interval_seconds: float = 60.0,
    ):
        self.model_name = model_name
        self.agent_config = agent_config
        self.env_config = env_config
        self.refresh_interval_seconds = refresh_interval_seconds

        self.tracker = MLflowTracker(mlflow_config, enabled=True)
        self.registry = ModelRegistryManager(self.tracker)

        self._lock = threading.RLock()
        self._agent = None
        self._active_version: Optional[str] = None
        self._source: str = "unloaded"
        self._loaded_at: Optional[float] = None

        self._stop_event = threading.Event()
        self._refresh_thread: Optional[threading.Thread] = None

        self._load_initial()

    # ------------------------------------------------------------------
    # startup / loading
    # ------------------------------------------------------------------
    def _load_initial(self) -> None:
        """Loads a model synchronously at construction time: prefer the
        Production registry version, fall back to the local checkpoint on
        disk so the serving process can still start when MLflow itself is
        unreachable (same fail-open philosophy as MLflowTracker)."""
        agent, version = self._build_from_registry()
        source = "mlflow-production"
        if agent is None:
            agent, version = self._build_from_local_checkpoint()
            source = "local-checkpoint"
        if agent is None:
            raise RuntimeError(
                f"Could not load a '{self.model_name}' model from either the "
                "MLflow Production stage or a local checkpoint."
            )
        with self._lock:
            self._agent = agent
            self._active_version = version
            self._source = source
            self._loaded_at = time.time()

    def _latest_production_version(self) -> Optional[str]:
        if not self.tracker.is_active:
            return None
        try:
            versions = self.registry.list_versions(self.model_name)
            production = [v for v in versions if v.get("stage") == "Production"]
            if not production:
                return None
            return str(max(production, key=lambda v: int(v["version"]))["version"])
        except Exception as exc:
            print(f"ProductionModelLoader: could not query registry: {exc}")
            return None

    def _build_from_registry(self):
        if not self.tracker.is_active:
            return None, None
        try:
            latest_version = self._latest_production_version()
            if latest_version is None:
                return None, None

            import mlflow

            model_uri = self.registry.production_model_uri(self.model_name)
            local_path = mlflow.artifacts.download_artifacts(artifact_uri=model_uri)
            weights_file = self._resolve_weights_file(local_path)

            agent = build_agent(self.model_name, self.agent_config, self.env_config)
            agent.load(weights_file)
            print(f"Loaded {self.model_name} v{latest_version} (Production) from MLflow registry.")
            return agent, latest_version
        except Exception as exc:
            print(f"ProductionModelLoader: MLflow registry load failed, will fall back: {exc}")
            return None, None

    @staticmethod
    def _resolve_weights_file(local_path: str) -> Path:
        path = Path(local_path)
        if path.is_file():
            return path
        pt_files = sorted(path.glob("**/*.pt"))
        if not pt_files:
            raise FileNotFoundError(f"No .pt artifact found under downloaded model path: {path}")
        return pt_files[0]

    def _build_from_local_checkpoint(self):
        try:
            path = checkpoint_path(self.agent_config, self.model_name)
            if not path.exists():
                return None, None
            agent = build_agent(self.model_name, self.agent_config, self.env_config)
            agent.load(path)
            print(f"Loaded {self.model_name} from local checkpoint: {path}")
            return agent, "local-checkpoint"
        except Exception as exc:
            print(f"ProductionModelLoader: local checkpoint load failed: {exc}")
            return None, None

    # ------------------------------------------------------------------
    # hot reload (4.4)
    # ------------------------------------------------------------------
    def refresh(self, force: bool = False) -> bool:
        """Checks the registry for a Production version newer than the one
        currently serving and, if found, hot-swaps it in. Returns True iff
        a swap happened. Cheap no-op when nothing has changed."""
        latest_version = self._latest_production_version()
        if latest_version is None:
            return False
        if not force and latest_version == self._active_version:
            return False

        new_agent, new_version = self._build_from_registry()
        if new_agent is None:
            return False

        with self._lock:
            self._agent = new_agent
            self._active_version = new_version
            self._source = "mlflow-production"
            self._loaded_at = time.time()
        print(f"ProductionModelLoader: hot-swapped {self.model_name} -> v{new_version} (no downtime).")
        return True

    def start_background_refresh(self) -> None:
        """Polls the registry on a timer so a newly-promoted Production
        model gets picked up automatically, without restarting the
        serving process."""
        if self._refresh_thread and self._refresh_thread.is_alive():
            return

        def _loop():
            while not self._stop_event.wait(self.refresh_interval_seconds):
                try:
                    self.refresh()
                except Exception as exc:
                    print(f"ProductionModelLoader background refresh error: {exc}")

        self._stop_event.clear()
        self._refresh_thread = threading.Thread(target=_loop, daemon=True)
        self._refresh_thread.start()

    def stop_background_refresh(self) -> None:
        self._stop_event.set()
        if self._refresh_thread:
            self._refresh_thread.join(timeout=5)

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------
    def get_action(self, sequence: Any, hidden: Any = None):
        """Routes a feature sequence through whichever agent is currently
        loaded. Reads a single reference under the lock, then runs
        inference outside it so a concurrent hot-swap never blocks
        request latency."""
        with self._lock:
            agent = self._agent
        return agent.act(sequence, hidden=hidden)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "model_name": self.model_name,
                "active_version": self._active_version,
                "source": self._source,
                "loaded_at": self._loaded_at,
            }
