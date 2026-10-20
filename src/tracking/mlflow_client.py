from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class MLflowTracker:
    """Thin wrapper around the MLflow tracking/registry APIs.

    Mirrors the "optional dependency, fail open" pattern MongoLogger uses
    elsewhere in this project: if the tracking server (or the `mlflow`
    package itself) is unavailable, every method degrades to a no-op
    instead of raising, so train.py / test_offline.py / test_online.py
    keep working off local jsonl metrics + checkpoints only.
    """

    def __init__(self, config: dict[str, Any], enabled: bool = True):
        self.config = config or {}
        self.fail_open = bool(self.config.get("fail_open", True))
        self.enabled = enabled
        self.mlflow = None
        self.active_run = None
        self._run_id: str | None = None

        if enabled:
            self._connect()

    # ------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------
    def _connect(self) -> None:
        try:
            import mlflow

            self.mlflow = mlflow
            self._configure_backend()
            registry_uri = self.config.get("registry_uri")
            if registry_uri:
                mlflow.set_registry_uri(registry_uri)
        except Exception as exc:
            self.mlflow = None
            if not self.fail_open:
                raise RuntimeError(
                    "MLflow is unavailable. Install `mlflow` or run with tracking "
                    "disabled where supported."
                ) from exc
            print(f"MLflow tracking disabled (fail-open): {exc}")

    def _configure_backend(self) -> None:
        backend = str(self.config.get("backend", "local")).lower()
        tracking_uri = self.config.get("tracking_uri", "file:./mlruns")
        self.mlflow.set_tracking_uri(tracking_uri)

        if backend == "s3":
            # Works unmodified for a self-hosted MinIO endpoint or real
            # AWS S3 (just omit endpoint_url to fall back to AWS).
            s3_cfg = self.config.get("s3", {})
            endpoint_url = s3_cfg.get("endpoint_url")
            if endpoint_url:
                os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", endpoint_url)
            artifact_root = s3_cfg.get("artifact_root")
            if artifact_root:
                os.environ.setdefault("MLFLOW_ARTIFACT_ROOT", artifact_root)

    @property
    def is_active(self) -> bool:
        return self.mlflow is not None

    # ------------------------------------------------------------------
    # experiment naming (4.1)
    # ------------------------------------------------------------------
    def experiment_name(self, agent_type: str, dataset_split: str, date: str | None = None) -> str:
        """Builds the enforced `agent_type/dataset_split/date` name."""
        date = date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        template = self.config.get("experiment_name_template", "{agent_type}/{dataset_split}/{date}")
        return template.format(agent_type=agent_type, dataset_split=dataset_split, date=date)

    def registered_model_name(self, agent_type: str) -> str:
        template = self.config.get("registered_model_template", "storage_tiering_{agent_type}")
        return template.format(agent_type=agent_type)

    def _ensure_experiment(self, name: str) -> str | None:
        if not self.is_active:
            return None
        experiment = self.mlflow.get_experiment_by_name(name)
        if experiment is None:
            return self.mlflow.create_experiment(name)
        return experiment.experiment_id

    # ------------------------------------------------------------------
    # run lifecycle
    # ------------------------------------------------------------------
    @contextmanager
    def start_run(
        self,
        agent_type: str,
        dataset_split: str,
        run_name: str | None = None,
        tags: dict[str, Any] | None = None,
    ):
        """Opens (and always closes) an MLflow run under the correctly
        named experiment, yielding self so callers can chain
        log_params/log_metrics/log_artifact inside the block. Safe to use
        even when MLflow is unavailable - yields a no-op tracker so
        calling code never has to branch on `is_active` itself.
        """
        if not self.is_active:
            yield self
            return

        exp_name = self.experiment_name(agent_type, dataset_split)
        try:
            experiment_id = self._ensure_experiment(exp_name)
            run = self.mlflow.start_run(
                experiment_id=experiment_id,
                run_name=run_name,
                tags={"agent_type": agent_type, "dataset_split": dataset_split, **(tags or {})},
            )
            self.active_run = run
            self._run_id = run.info.run_id
        except Exception as exc:
            self._fail("start_run", exc)
            yield self
            return

        try:
            yield self
        finally:
            try:
                self.mlflow.end_run()
            except Exception:
                pass
            self.active_run = None

    @property
    def run_id(self) -> str | None:
        return self._run_id

    # ------------------------------------------------------------------
    # logging (4.2)
    # ------------------------------------------------------------------
    def log_params(self, params: dict[str, Any]) -> None:
        if not self.is_active:
            return
        try:
            flat = {k: v for k, v in params.items() if not isinstance(v, (dict, list))}
            self.mlflow.log_params(flat)
        except Exception as exc:
            self._fail("log_params", exc)

    def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
        if not self.is_active:
            return
        try:
            numeric = {
                k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and v is not None
            }
            if numeric:
                self.mlflow.log_metrics(numeric, step=step)
        except Exception as exc:
            self._fail("log_metrics", exc)

    def log_episode_metrics(
        self,
        episode: int,
        loss: float | None,
        reward: float,
        slo_violations: int,
        storage_cost: float,
        **extra: Any,
    ) -> None:
        """Logs the per-episode metrics required by 4.2: loss, reward, SLA
        violations, and storage cost - stepped by episode index so MLflow
        renders them as time series."""
        payload: dict[str, Any] = {
            "reward": reward,
            "slo_violations": slo_violations,
            "storage_cost": storage_cost,
            **extra,
        }
        if loss is not None:
            payload["loss"] = loss
        self.log_metrics(payload, step=episode)

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        if not self.is_active:
            return
        try:
            self.mlflow.log_artifact(str(path), artifact_path=artifact_path)
        except Exception as exc:
            self._fail("log_artifact", exc)

    def log_model_checkpoint(self, checkpoint_path: str | Path, hyperparameters: dict[str, Any]) -> None:
        """Logs hyperparameter config + the saved .pt checkpoint together
        (4.2: "Log hyperparameter configs and save PyTorch (.pt) model
        artifacts")."""
        self.log_params(hyperparameters)
        self.log_artifact(checkpoint_path, artifact_path="model")

    def log_pytorch_model(self, model: Any, checkpoint_path: str | Path, artifact_path: str = "model") -> None:
        """Log a registry-compatible native PyTorch model plus its .pt file.

        MLflow's model registry accepts a logged model at ``runs:/.../model``;
        uploading a checkpoint as an ordinary artifact at that path is not
        sufficient.  Keep the checkpoint under a separate artifact directory
        for direct PyTorch loading as well.
        """
        if not self.is_active:
            return
        try:
            self.mlflow.pytorch.log_model(model, artifact_path=artifact_path)
            self.log_artifact(checkpoint_path, artifact_path="checkpoint")
        except Exception as exc:
            self._fail("log_pytorch_model", exc)

    def set_tags(self, tags: dict[str, Any]) -> None:
        if not self.is_active:
            return
        try:
            self.mlflow.set_tags(tags)
        except Exception as exc:
            self._fail("set_tags", exc)

    # ------------------------------------------------------------------
    def _fail(self, where: str, exc: Exception) -> None:
        if not self.fail_open:
            raise RuntimeError(f"MLflow {where} failed") from exc
        print(f"MLflow {where} skipped: {exc}")
