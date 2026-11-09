import os
import yaml
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Tuple, Optional
from src.utils.classification_metrics import cost_aware_optimal_tier


class SimulatedStorageTierEngine:
    """Analytical simulator for dynamic latency, monetary cost, and migration penalties."""

    def __init__(
        self,
        tier_latency_ms: Optional[list] = None,
        tier_cost: Optional[list] = None,
        migration_cost_per_unit: float = 0.05,
    ):
        self.tier_latency_ms = np.array(
            tier_latency_ms if tier_latency_ms is not None else [5.0, 15.0, 25.0],
            dtype=np.float32,
        )
        self.tier_cost = np.array(
            tier_cost if tier_cost is not None else [1.69, 0.67, 0.22],
            dtype=np.float32,
        )
        self.migration_cost_per_unit = float(migration_cost_per_unit)

    def simulate_step(
        self,
        current_tier: int,
        target_tier: int,
        frequency: float,
        size_norm: float,
        slo_latency_ms: float,
    ) -> Dict[str, Any]:
        """Calculates step metrics analytically."""
        migration = bool(target_tier != current_tier)
        tier_distance = abs(target_tier - current_tier)

        migration_cost = tier_distance * size_norm * self.migration_cost_per_unit if migration else 0.0
        storage_cost = float(self.tier_cost[target_tier]) * (1.0 + size_norm)
        latency_ms = float(self.tier_latency_ms[target_tier]) * (1.0 + frequency)
        slo_violation = bool((frequency > 0) and (latency_ms > slo_latency_ms))

        return {
            "migration": migration,
            "migration_cost": float(migration_cost),
            "storage_cost": float(storage_cost),
            "latency_ms": float(latency_ms),
            "slo_violation": slo_violation,
        }


class StorageTieringEnv(gym.Env):
    """Gymnasium Environment for Storage Tiering with Normalized Reward Signals."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        env_config: Optional[Dict[str, Any]] = None,
        config_path: Optional[str] = "env_config.yaml",
        mode: str = "offline",
        redis_client: Optional[Any] = None,
        volume_id: Optional[str] = None,
    ):
        super().__init__()

        cfg: Dict[str, Any] = {}
        if config_path and os.path.exists(config_path):
            with open(config_path, "r") as f:
                cfg = yaml.safe_load(f) or {}

        if isinstance(env_config, dict):
            cfg.update(env_config)

        # Core Parameters
        self.tier_count = int(cfg.get("tier_count", 3))
        self.initial_tier = int(cfg.get("initial_tier", 0))
        self.sequence_length = int(cfg.get("sequence_length", 12))
        self.num_features = 5
        self.slo_latency_ms = float(cfg.get("slo_latency_ms", 30.0))
        self.mode = cfg.get("mode", mode)
        self.redis_client = redis_client
        self.volume_id = volume_id

        # Metadata
        self.tier_names = cfg.get("tier_names", ["Hot", "Warm", "Cold"])
        self.tier_backends = cfg.get(
            "tier_backends",
            ["SSD/RAM local cache", "InfluxDB time-series store", "HDFS cold archive"],
        )

        # Configurable Capacity per Tier
        self.max_tier_capacities = np.array(
            cfg.get("max_tier_capacities", [20.0, 100.0, 500.0]),
            dtype=np.float32,
        )
        self.initial_tier_occupancies = np.array(
            cfg.get("initial_tier_occupancies", [0.0, 0.0, 0.0]),
            dtype=np.float32,
        )
        self.size_norm_scale = float(cfg.get("size_norm_scale", 1.0))
        self.rejected_migration_penalty = float(
            cfg.get("rejected_migration_penalty", 2.0)
        )
        self.tier_occupancies = self.initial_tier_occupancies.copy()

        # Occupancy Penalty Configuration
        self.lower_capacity_threshold = float(cfg.get("lower_capacity_threshold", 0.50))
        self.capacity_threshold = float(cfg.get("capacity_threshold", 0.70))
        self.capacity_penalty_weight = float(cfg.get("capacity_penalty_weight", 0.3))
        self.capacity_exponent = float(cfg.get("capacity_exponent", 3.0))
        self.placement_capacity_ratio = float(
            cfg.get("placement_capacity_ratio", self.capacity_threshold)
        )
        if not 0.0 <= self.placement_capacity_ratio <= 1.0:
            raise ValueError("placement_capacity_ratio must be between 0 and 1.")
        if np.any(
            self.initial_tier_occupancies
            > self.max_tier_capacities * self.placement_capacity_ratio
        ):
            raise ValueError(
                "Initial tier occupancy exceeds the configured placement capacity."
            )

        # Re-balanced Reward Weights
        self.cost_weight = float(cfg.get("cost_weight", 0.25))
        self.latency_weight = float(cfg.get("latency_weight", 0.15))
        self.migration_penalty = float(cfg.get("migration_penalty", 0.05))
        self.slo_penalty = float(cfg.get("slo_penalty", 5.0))
        self.tier_distance_penalty_weight = float(cfg.get("tier_distance_penalty_weight", 0.2))
        #  Underutilization 
        self.underutilization_threshold=float(cfg.get("underutilization_threshold",0.4))
        self.underutilization_penalty_weight=float(cfg.get("underutilization_penalty_weight",0.06))

        # Action & Observation Spaces
        # 4 actions: 0=NOOP (keep current tier), 1=HOT, 2=WARM, 3=COLD (direct placement).
        # PROMOTE/DEMOTE were removed: they mapped to the exact same target_tier,
        # reward, and next state as the corresponding direct-placement action, so
        # Q-learning had no signal to ever distinguish them (action degeneracy).
        self.action_space = spaces.Discrete(4)
        observation_low = np.zeros((self.sequence_length, self.num_features), dtype=np.float32)
        observation_high = np.ones((self.sequence_length, self.num_features), dtype=np.float32)
        observation_high[:, 4] = self.tier_count - 1
        self.observation_space = spaces.Box(
            low=observation_low,
            high=observation_high,
            dtype=np.float32,
        )

        self.simulator = SimulatedStorageTierEngine(
            tier_latency_ms=cfg.get("tier_latency_ms", [5.0, 15.0, 25.0]),
            tier_cost=cfg.get("tier_cost", [1.69, 0.67, 0.22]),
            migration_cost_per_unit=self.migration_penalty,
        )

        # Dynamically read cost and latency weights from YAML config
        self._label_config = {
            "tier_cost": self.simulator.tier_cost.tolist(),
            "tier_latency_ms": self.simulator.tier_latency_ms.tolist(),
            "slo_latency_ms": self.slo_latency_ms,
            "label_cost_weight": float(cfg.get("label_cost_weight", 1.931)),
            "label_latency_weight": float(cfg.get("label_latency_weight", 0.0112)),
            "size_norm_scale": self.size_norm_scale,
        }

        self.current_tier = self.initial_tier
        self._current_step = 0
        self._max_steps = 100
        self._state_buffer = None

    def recommended_tier_from_state(self, features: np.ndarray) -> int:
        return cost_aware_optimal_tier(features, self._label_config)

    def _clip_tier(self, tier: int) -> int:
        return int(np.clip(tier, 0, self.tier_count - 1))

    def _target_tier_for_action(self, action: int) -> int:
        if action == 0:
            return self.current_tier
        if action in (1, 2, 3):
            return action - 1
        return self.current_tier

    def _current_item_size(self) -> float:
        if self._state_buffer is None:
            return 0.0
        return max(0.0, float(self._state_buffer[-1, 2]) * self.size_norm_scale)

    def _placement_capacity(self, tier: int) -> float:
        return float(self.max_tier_capacities[tier] * self.placement_capacity_ratio)

    def get_action_mask(self) -> np.ndarray:
        mask = np.ones(4, dtype=np.int8)
        # The direct-placement action that re-selects the tier the item is
        # already in is redundant with NOOP (action 0) — mask it out so the
        # network isn't given two value-identical ways to express "keep".
        mask[self.current_tier + 1] = 0

        item_size = self._current_item_size()
        for action in range(1, self.action_space.n):
            if not mask[action]:
                continue
            target_tier = self._clip_tier(self._target_tier_for_action(action))
            if target_tier == self.current_tier:
                continue
            if self.tier_occupancies[target_tier] + item_size > self._placement_capacity(target_tier):
                mask[action] = 0
        return mask

    def _advance_state(self) -> None:
        self._current_step += 1
        next_state_slice = self._fetch_state_from_redis() if self.mode == "live" else None
        if next_state_slice is not None:
            self._state_buffer = np.asarray(next_state_slice, dtype=np.float32)
        else:
            next_features = self.np_random.uniform(
                0.0, 1.0, size=(1, self.num_features)
            ).astype(np.float32)
            self._state_buffer = np.vstack([self._state_buffer[1:], next_features])
        self._state_buffer[:, 4] = self.current_tier

    def _fetch_state_from_redis(self) -> Optional[np.ndarray]:
        if not self.redis_client or not self.volume_id:
            return None
        try:
            raw_sequence = self.redis_client.lrange(f"{self.volume_id}:sequence", 0, self.sequence_length - 1)
            if len(raw_sequence) == self.sequence_length:
                return np.array([list(map(float, item.decode("utf-8").split(","))) for item in raw_sequence], dtype=np.float32)
        except Exception:
            pass
        return None

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        self.current_tier = self.initial_tier
        self.tier_occupancies = self.initial_tier_occupancies.copy()
        self._current_step = 0

        state_buffer = self._fetch_state_from_redis() if self.mode == "live" else None
        if state_buffer is None:
            state_buffer = self.np_random.uniform(
                0.0,
                1.0,
                size=(self.sequence_length, self.num_features),
            ).astype(np.float32)

        self._state_buffer = np.asarray(state_buffer, dtype=np.float32)
        self._state_buffer[:, 4] = self.current_tier

        info = {
            "action_mask": self.get_action_mask(),
            "tier": self.current_tier,
            "tier_name": self.tier_names[self.current_tier],
        }
        return self._state_buffer.copy(), info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        old_tier = self.current_tier
        current_features = self._state_buffer[-1]
        frequency = float(current_features[0])
        size_norm = float(current_features[2])
        occupancy_size_norm = size_norm * self.size_norm_scale
        target_tier = self._clip_tier(self._target_tier_for_action(action))

        # Check physical placement limits
        if target_tier != old_tier and (
            self.tier_occupancies[target_tier] + occupancy_size_norm
            > self._placement_capacity(target_tier)
        ):
            self._advance_state()
            terminated = self._current_step >= self._max_steps
            occupancy_ratios = self.tier_occupancies / self.max_tier_capacities
            info = {
                "status": "REJECTED_TIER_FULL",
                "rejection_reason": "target_tier_placement_limit_reached",
                "action_mask": self.get_action_mask(),
                "tier": self.current_tier,
                "tier_name": self.tier_names[self.current_tier],
                "migration": False,
                "tier_occupancy_ratios": occupancy_ratios.tolist(),
                "rejected_target_tier": target_tier,
            }
            return self._state_buffer.copy(), -self.rejected_migration_penalty, terminated, False, info

        self.current_tier = target_tier
        recommended_tier = self.recommended_tier_from_state(current_features)

        if old_tier != self.current_tier:
            self.tier_occupancies[old_tier] = max(
                0.0,
                self.tier_occupancies[old_tier] - occupancy_size_norm,
            )
            self.tier_occupancies[self.current_tier] += occupancy_size_norm

        occupancy_ratios = self.tier_occupancies / self.max_tier_capacities

        sim_metrics = self.simulator.simulate_step(
            current_tier=old_tier,
            target_tier=self.current_tier,
            frequency=frequency,
            size_norm=size_norm,
            slo_latency_ms=self.slo_latency_ms,
        )

        # 1. Base Normalized Reward Signal
        if sim_metrics["slo_violation"]:
            reward = -self.slo_penalty
        else:
            cost_penalty = self.cost_weight * sim_metrics["storage_cost"]
            norm_latency = sim_metrics["latency_ms"] / self.slo_latency_ms
            latency_penalty = self.latency_weight * norm_latency
            reward = -(cost_penalty + latency_penalty)

        # 2. Migration Cost
        if sim_metrics["migration"]:
            reward -= sim_metrics["migration_cost"]

        # 3. Label Alignment Penalty
        alignment_penalty = self.tier_distance_penalty_weight * abs(
            self.current_tier - recommended_tier
        )
        reward -= alignment_penalty

        # 4. Upper Bound Capacity Penalty
        total_capacity_penalty = 0.0
        r1 = self.lower_capacity_threshold
        r2 = self.capacity_threshold
        w = self.capacity_penalty_weight
        k = self.capacity_exponent
        linear_slope = w / (r2 - r1)

        for ratio in occupancy_ratios:
            if ratio <= r1:
                continue
            elif r1 < ratio <= r2:
                scaled_excess = (ratio - r1) / (r2 - r1)
                total_capacity_penalty += w * scaled_excess
            else:
                dx = ratio - r2
                scaled_dx = dx / (1.0 - r2)
                total_capacity_penalty += (
                    w + (linear_slope * dx) + (w * (scaled_dx ** k))
                )
        reward -= total_capacity_penalty

        # 5. Underutilization Penalty
        total_underutil_penalty = 0.0
        #underutil_threshold = getattr(self, "underutilization_threshold", 0.4)
        #underutil_weight = getattr(self, "underutilization_penalty_weight", 0.06)
        underutil_weight=self.underutilization_penalty_weight

        for ratio in occupancy_ratios:
            if ratio < self.underutilization_threshold:
                scale = 0.32  
                penalty_val = math.exp(-ratio / scale)
                
                total_underutil_penalty += underutil_weight * penalty_val
                
        reward -= total_underutil_penalty

        self._advance_state()

        terminated = self._current_step >= self._max_steps
        truncated = False

        info = {
            "action_mask": self.get_action_mask(),
            "tier": self.current_tier,
            "tier_name": self.tier_names[self.current_tier],
            "slo_violation": sim_metrics["slo_violation"],
            "latency_ms": sim_metrics["latency_ms"],
            "storage_cost": sim_metrics["storage_cost"],
            "migration": sim_metrics["migration"],
            "migration_cost": sim_metrics["migration_cost"],
            "recommended_tier": recommended_tier,
            "capacity_penalty": float(total_capacity_penalty),
            "underutilization_penalty": float(total_underutil_penalty),
            "alignment_penalty": float(alignment_penalty),
            "tier_occupancy_ratios": occupancy_ratios.tolist(),
        }

        return self._state_buffer, float(reward), terminated, truncated, info