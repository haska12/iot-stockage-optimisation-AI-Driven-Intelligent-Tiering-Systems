from __future__ import annotations

from typing import Any

from src.tracking.mlflow_client import MLflowTracker


class ModelRegistryManager:
    """Model lifecycle management (4.3): register a trained checkpoint as
    a new MLflow Model Registry version, then move it through
    None -> Staging -> Production -> Archived, gated by a validation
    check (4.3: "Implement validation gate ... before model promotion").
    """

    STAGES = ("None", "Staging", "Production", "Archived")

    def __init__(self, tracker: MLflowTracker):
        self.tracker = tracker
        self.config = tracker.config
        self.promotion_cfg = self.config.get("promotion", {})

    @property
    def _client(self):
        if not self.tracker.is_active:
            return None
        try:
            from mlflow.tracking import MlflowClient

            return MlflowClient()
        except Exception as exc:
            print(f"ModelRegistryManager: MlflowClient unavailable ({exc})")
            return None

    # ------------------------------------------------------------------
    # registration
    # ------------------------------------------------------------------
    def register_model(self, agent_type: str, run_id: str | None = None, artifact_path: str = "model"):
        """Registers the model artifact logged in the given run (defaults
        to the tracker's currently active run) as a new version under
        `storage_tiering_{agent_type}`, and moves it straight to Staging
        so it's discoverable for offline validation before anything
        promotes it to Production."""
        client = self._client
        if client is None:
            return None

        run_id = run_id or self.tracker.run_id
        if not run_id:
            print("ModelRegistryManager: no active run_id, skipping registration.")
            return None

        model_name = self.tracker.registered_model_name(agent_type)
        model_uri = f"runs:/{run_id}/{artifact_path}"

        try:
            result = self.tracker.mlflow.register_model(model_uri=model_uri, name=model_name)
            client.transition_model_version_stage(name=model_name, version=result.version, stage="Staging")
            print(f"Registered {model_name} v{result.version} (Staging)")
            return result.version
        except Exception as exc:
            print(f"ModelRegistryManager.register_model skipped: {exc}")
            return None

    def transition_stage(
        self, agent_type: str, version: str | int, stage: str, archive_existing: bool = True
    ) -> bool:
        if stage not in self.STAGES:
            raise ValueError(f"Unknown stage '{stage}'. Expected one of: {', '.join(self.STAGES)}")
        client = self._client
        if client is None:
            return False
        model_name = self.tracker.registered_model_name(agent_type)
        try:
            client.transition_model_version_stage(
                name=model_name,
                version=version,
                stage=stage,
                archive_existing_versions=archive_existing and stage == "Production",
            )
            return True
        except Exception as exc:
            print(f"ModelRegistryManager.transition_stage skipped: {exc}")
            return False

    # ------------------------------------------------------------------
    # validation gate (4.3)
    # ------------------------------------------------------------------
    def _current_production_reward(self, agent_type: str) -> float | None:
        client = self._client
        if client is None:
            return None
        model_name = self.tracker.registered_model_name(agent_type)
        try:
            versions = client.get_latest_versions(model_name, stages=["Production"])
            if not versions:
                return None
            run = client.get_run(versions[0].run_id)
            return run.data.metrics.get("average_reward")
        except Exception:
            return None

    def meets_promotion_criteria(self, agent_type: str, metrics: dict[str, Any]) -> tuple[bool, str]:
        """Minimum-reward validation gate, plus an SLO-compliance floor
        and an optional regression guard against whatever is currently
        serving in Production. Returns (passed, reason)."""
        min_reward = float(self.promotion_cfg.get("min_average_reward", float("-inf")))
        min_slo = float(self.promotion_cfg.get("min_slo_compliance_rate", 0.0))
        require_improvement = bool(self.promotion_cfg.get("require_improvement_over_production", True))

        avg_reward = float(metrics.get("average_reward", float("-inf")))
        slo_compliance = float(metrics.get("slo_compliance_rate", 0.0))

        if avg_reward < min_reward:
            return False, f"average_reward {avg_reward:.4f} below minimum threshold {min_reward:.4f}"
        if slo_compliance < min_slo:
            return False, f"slo_compliance_rate {slo_compliance:.4f} below minimum threshold {min_slo:.4f}"

        if require_improvement:
            prod_reward = self._current_production_reward(agent_type)
            if prod_reward is not None and avg_reward <= prod_reward:
                return False, (
                    f"average_reward {avg_reward:.4f} does not improve on current "
                    f"Production model ({prod_reward:.4f})"
                )

        return True, "passed validation gate"

    def validate_and_promote(self, agent_type: str, version: str | int, metrics: dict[str, Any]) -> bool:
        """Runs the validation gate and, only if it passes, promotes the
        given version Staging -> Production (archiving whatever was
        previously in Production). Leaves the version in Staging - and
        prints why - if the gate fails, instead of raising."""
        if version is None:
            return False

        passed, reason = self.meets_promotion_criteria(agent_type, metrics)
        if not passed:
            print(f"Promotion blocked for {agent_type} v{version}: {reason}")
            return False

        promoted = self.transition_stage(agent_type, version, "Production", archive_existing=True)
        if promoted:
            print(f"Promoted {agent_type} v{version} to Production: {reason}")
        return promoted

    # ------------------------------------------------------------------
    # lookups used by the serving layer (4.4)
    # ------------------------------------------------------------------
    def production_model_uri(self, agent_type: str) -> str:
        model_name = self.tracker.registered_model_name(agent_type)
        return f"models:/{model_name}/Production"

    def list_versions(self, agent_type: str) -> list[dict[str, Any]]:
        client = self._client
        if client is None:
            return []
        model_name = self.tracker.registered_model_name(agent_type)
        try:
            versions = client.search_model_versions(f"name='{model_name}'")
            return [
                {"version": v.version, "stage": v.current_stage, "run_id": v.run_id, "status": v.status}
                for v in versions
            ]
        except Exception as exc:
            print(f"ModelRegistryManager.list_versions skipped: {exc}")
            return []
