from __future__ import annotations

import random
from pathlib import Path
import sys
from typing import Any, Callable, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.agent.replay_buffer import PrioritizedReplayBuffer
from src.environment.tiering_env import StorageTieringEnv
from src.utils.classification_metrics import macro_scores, recommended_tier_from_state
from src.utils.config import resolve_device


class DuelingDQN(nn.Module):
    """Dueling Deep Q-Network splitting Value and Advantage streams."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super(DuelingDQN, self).__init__()
        
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        features = self.feature_layer(state)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        
        q_values = values + (advantages - advantages.mean(dim=-1, keepdim=True))
        return q_values


class DQNAgent:
    """Supports both standard DQN and Double DQN with Class-Weighted TD Loss and BC."""

    def __init__(self, config: dict[str, Any], env_config: dict[str, Any], double_dqn: bool = False):
        self.config = config
        self.env_config = env_config
        self.device = resolve_device(str(config.get("device", "auto")))
        self.double_dqn = bool(config.get("double_dqn", double_dqn))
        
        self.state_dim = int(config.get("state_dim", 5))
        self.action_dim = int(config.get("action_dim", 4))
        self.hidden_dim = int(config.get("hidden_dim", 64))
        
        self.gamma = float(config.get("gamma", 0.99))
        self.beta = float(config.get("priority_beta", 0.4))
        self.mixed_precision = bool(config.get("mixed_precision", True)) and self.device.type == "cuda"
        
        self.model = DuelingDQN(self.state_dim, self.action_dim, self.hidden_dim).to(self.device)
        self.target_model = DuelingDQN(self.state_dim, self.action_dim, self.hidden_dim).to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=float(config.get("learning_rate", 5e-4)))
        self.loss_fn = nn.SmoothL1Loss(reduction="none")
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.mixed_precision)
        self.replay = PrioritizedReplayBuffer(
            int(config.get("replay_size", 50000)),
            float(config.get("priority_alpha", 0.6)),
        )
        self.seed = int(config.get("seed", 42))
        self.train_steps = 0
        self.target_update_interval = int(config.get("target_update_interval", 250))
        
        self.behavior_clone_weight = float(config.get("behavior_clone_weight", 0.25))
        if self.behavior_clone_weight < 0.0:
            raise ValueError("behavior_clone_weight must be non-negative")
            
        self.auxiliary_by_action: dict[int, list[tuple[np.ndarray, int]]] = {
            action: [] for action in range(self.action_dim)
        }
        self.last_auxiliary_counts: dict[int, int] = {action: 0 for action in range(self.action_dim)}
        self.bc_class_weights: torch.Tensor | None = None
        
        self.exploration_epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.05
        self.exploration_steps = 0

        self.env = StorageTieringEnv(env_config)

    def _determine_target_action(self, current_tier: int, recommended_tier: int) -> int:
        if current_tier == recommended_tier:
            return 0  # NOOP
        return recommended_tier + 1  # Direct target-tier assignment

    def set_bc_class_weights(self, class_counts: dict[int, int]) -> None:
        """Keep neutral weights because the auxiliary sampler already balances actions."""
        self.auxiliary_action_counts = {
            action: int(class_counts.get(action, 0)) for action in range(self.action_dim)
        }
        self.bc_class_weights = torch.ones(self.action_dim, dtype=torch.float32, device=self.device)

    def remember_from_states(self, states: Any, seq_len: int = 1, epsilon: float | None = None) -> None:
        if len(states) <= 1:
            return

        env = StorageTieringEnv(self.env_config)
        env.reset(seed=self.seed)

        for i in range(len(states) - 1):
            seq = states[i].cpu().numpy() if hasattr(states[i], "cpu") else np.asarray(states[i])
            next_seq = states[i + 1].cpu().numpy() if hasattr(states[i + 1], "cpu") else np.asarray(states[i + 1])

            st_vec = seq[-1] if seq.ndim > 1 else seq
            nst_vec = next_seq[-1] if next_seq.ndim > 1 else next_seq

            env.reset(seed=self.seed + i)
            env._state_buffer[-1] = st_vec
            env.current_tier = int(np.clip(round(float(st_vec[4])), 0, env.tier_count - 1))
            action_mask = env.get_action_mask()
            current_epsilon = self.exploration_epsilon if epsilon is None else epsilon

            if random.random() < current_epsilon:
                action = int(random.choice(np.flatnonzero(action_mask).tolist()))
            else:
                with torch.no_grad():
                    st_tensor = torch.FloatTensor(st_vec).unsqueeze(0).to(self.device)
                    q_vals = self.model(st_tensor)
                    action = self._masked_argmax(q_vals, action_mask)

            _, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)

            self.replay.push(st_vec, action, reward, nst_vec, done)

            current_tier = int(np.clip(round(float(st_vec[4])), 0, 2))
            recommended_tier = recommended_tier_from_state(st_vec)
            target_action = self._determine_target_action(current_tier, recommended_tier)

            target_bucket = self.auxiliary_by_action[target_action]
            target_bucket.append((st_vec.copy(), target_action))
            max_auxiliary_examples = max(2000, self.replay.capacity // 10)
            if len(target_bucket) > max_auxiliary_examples:
                del target_bucket[: len(target_bucket) - max_auxiliary_examples]

            if done:
                env.reset(seed=self.seed + i + 1)
            self.exploration_steps += 1

        self.last_auxiliary_counts = {
            action: len(bucket) for action, bucket in self.auxiliary_by_action.items()
        }

    def remember_from_sequences(
        self,
        sequences: list[tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, int]],
        epsilon: float | None = None,
    ) -> None:
        """Add explicitly labeled balanced refresh sequences to replay and BC pools."""
        env = StorageTieringEnv(self.env_config)
        max_auxiliary_examples = max(2000, self.replay.capacity // 10)

        for index, item in enumerate(sequences):
            if len(item) == 3:
                seq, next_seq, explicit_target_action = item
            else:
                seq, next_seq = item
                explicit_target_action = None

            seq = np.asarray(seq, dtype=np.float32)
            next_seq = np.asarray(next_seq, dtype=np.float32)
            st_vec = seq[-1] if seq.ndim > 1 else seq
            nst_vec = next_seq[-1] if next_seq.ndim > 1 else next_seq

            env.reset(seed=self.seed + index)
            env._state_buffer[-1] = st_vec
            env.current_tier = int(np.clip(round(float(st_vec[4])), 0, env.tier_count - 1))
            action_mask = env.get_action_mask()
            current_epsilon = self.exploration_epsilon if epsilon is None else epsilon

            if random.random() < current_epsilon:
                action = int(random.choice(np.flatnonzero(action_mask).tolist()))
            else:
                with torch.no_grad():
                    st_tensor = torch.as_tensor(st_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
                    action = self._masked_argmax(self.model(st_tensor), action_mask)

            _, reward, terminated, truncated, _ = env.step(action)
            self.replay.push(st_vec, action, reward, nst_vec, bool(terminated or truncated))

            current_tier = int(np.clip(round(float(st_vec[4])), 0, 2))
            if explicit_target_action is not None and 0 <= int(explicit_target_action) < self.action_dim:
                target_action = int(explicit_target_action)
            else:
                recommended_tier = recommended_tier_from_state(st_vec)
                target_action = self._determine_target_action(current_tier, recommended_tier)

            bucket = self.auxiliary_by_action[target_action]
            bucket.append((st_vec.copy(), target_action))
            if len(bucket) > max_auxiliary_examples:
                del bucket[: len(bucket) - max_auxiliary_examples]

        self.last_auxiliary_counts = {
            action: len(bucket) for action, bucket in self.auxiliary_by_action.items()
        }

    def sample_auxiliary_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
        samples_per_action = max(1, batch_size // self.action_dim)
        batch_states = []
        batch_targets = []

        for action_id in range(self.action_dim):
            pool = self.auxiliary_by_action.get(action_id, [])
            if not pool:
                continue
            sampled_items = random.choices(pool, k=samples_per_action)
            for st_vec, target_action in sampled_items:
                batch_states.append(st_vec)
                batch_targets.append(target_action)

        if not batch_states:
            return None, None

        states_tensor = torch.tensor(np.array(batch_states), dtype=torch.float32, device=self.device)
        targets_tensor = torch.tensor(np.array(batch_targets), dtype=torch.long, device=self.device)
        return states_tensor, targets_tensor

    def train_batch(self, batch_size: int, pretrain_only: bool = False) -> float | None:
        if len(self.replay) < batch_size and not pretrain_only:
            return None

        self.model.train()

        # 1. Behavior Cloning (BC) Loss with Class Weights
        bc_states, bc_targets = self.sample_auxiliary_batch(batch_size)
        if bc_states is not None and bc_targets is not None:
            with torch.cuda.amp.autocast(enabled=self.mixed_precision):
                bc_q_out = self.model(bc_states)
                bc_loss = F.cross_entropy(bc_q_out, bc_targets, weight=self.bc_class_weights)
        else:
            bc_loss = torch.tensor(0.0, device=self.device)

        # 2. Class-Weighted Temporal Difference (TD) Loss
        if not pretrain_only and len(self.replay) >= batch_size:
            states, actions, rewards, next_states, dones, indices, weights = self.replay.sample(batch_size, beta=self.beta)

            st_t = torch.tensor(states, dtype=torch.float32, device=self.device)
            a_t = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
            r_t = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
            nst_t = torch.tensor(next_states, dtype=torch.float32, device=self.device)
            d_t = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)
            w_t = torch.tensor(weights, dtype=torch.float32, device=self.device).unsqueeze(1)

            with torch.cuda.amp.autocast(enabled=self.mixed_precision):
                q_vals = self.model(st_t)
                state_action_values = q_vals.gather(1, a_t)

                with torch.no_grad():
                    next_masks = torch.stack([
                        torch.as_tensor(self._action_mask_for_state(state), device=self.device)
                        for state in next_states
                    ])
                    
                    if self.double_dqn:
                        next_q_values = self.model(nst_t).masked_fill(~next_masks, float("-inf"))
                        next_actions = next_q_values.argmax(dim=1, keepdim=True)
                        next_state_values = self.target_model(nst_t).gather(1, next_actions)
                    else:
                        next_q_values = self.target_model(nst_t).masked_fill(~next_masks, float("-inf"))
                        next_state_values = next_q_values.max(1, keepdim=True)[0]

                    expected_state_action_values = r_t + (self.gamma * next_state_values * (1.0 - d_t))

                td_loss_per_sample = self.loss_fn(state_action_values, expected_state_action_values)

                # Prioritized replay importance weights correct sampling bias. Do not
                # apply supervised class weights to TD targets: actions are not labels.
                td_loss = (w_t * td_loss_per_sample).mean()

            td_errors = torch.abs(state_action_values - expected_state_action_values).detach().cpu().numpy().flatten()
            self.replay.update_priorities(indices, td_errors)
        else:
            td_loss = torch.tensor(0.0, device=self.device)

        # 3. Combined Loss Formulation
        if pretrain_only:
            loss = bc_loss
        else:
            w_bc = self.behavior_clone_weight
            loss = (1.0 - w_bc) * td_loss + w_bc * bc_loss

        self.optimizer.zero_grad()
        if self.scaler is not None and self.mixed_precision:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

        self.train_steps += 1

        if self.train_steps % self.target_update_interval == 0:
            self.target_model.load_state_dict(self.model.state_dict())

        return float(loss.item())

    def act_single(self, state: Any, hidden=None, epsilon: float = 0.0, action_mask: Any | None = None) -> Tuple[int, Any]:
        action, hidden, _ = self.act(state, hidden=hidden, epsilon=epsilon, action_mask=action_mask)
        return action, hidden

    def act(self, state_seq: torch.Tensor, hidden=None, epsilon: float = 0.0, action_mask: Any | None = None):
        if torch.rand(1).item() < epsilon:
            valid_actions = np.flatnonzero(action_mask) if action_mask is not None else np.arange(self.action_dim)
            return int(random.choice(valid_actions.tolist())), hidden, None
        with torch.no_grad():
            state = state_seq[-1] if state_seq.dim() > 1 else state_seq
            if not isinstance(state, torch.Tensor):
                state = torch.FloatTensor(state)
            q_values = self.model(state.unsqueeze(0).to(self.device).float())
            action = self._masked_argmax(q_values, action_mask) if action_mask is not None else int(q_values.argmax(dim=1).item())
        return action, hidden, q_values.squeeze(0).detach().cpu()

    def _masked_argmax(self, q_values: torch.Tensor, action_mask: Any) -> int:
        mask = torch.as_tensor(action_mask, dtype=torch.bool, device=q_values.device).view(1, -1)
        return int(q_values.masked_fill(~mask, float("-inf")).argmax(dim=1).item())

    def _action_mask_for_state(self, state: np.ndarray) -> np.ndarray:
        tier = int(np.clip(round(float(state[-1, 4] if np.asarray(state).ndim > 1 else state[4])), 0, 2))
        mask = np.ones(self.action_dim, dtype=bool)
        mask[tier + 1] = False
        return mask

    def evaluate_states(
        self,
        val_states: Any,
        seq_len: int = 1,
        limit: int | None = None,
        progress_callback: Callable[[float], None] | None = None,
    ) -> dict[str, Any]:
        from src.utils.classification_metrics import macro_scores, recommended_tier_from_state
        from src.utils.metrics import (
            aggregate_episode_metrics,
            dataset_tier_occupancy_pct,
            predicted_tier_episode_occupancy_pct,
        )

        env = StorageTieringEnv(self.env_config)
        class_pairs = []
        selected_actions = []
        step_infos = []
        total_reward = 0.0

        evaluation_count = len(val_states) if limit is None else min(len(val_states), limit)
        state_batch = val_states[:evaluation_count]
        if getattr(state_batch, "ndim", 0) == 3:
            last_state_batch = state_batch[:, -1, :]
        else:
            last_state_batch = state_batch
        last_state_batch = torch.as_tensor(last_state_batch, dtype=torch.float32, device=self.device)

        self.model.eval()
        with torch.no_grad():
            if progress_callback:
                progress_callback(0.0)
            q_batch = self.model(last_state_batch)

        progress_interval = max(1, evaluation_count // 100)
        for i in range(evaluation_count):
            last_state = last_state_batch[i]
            real_np = last_state.detach().cpu().numpy()
            env.reset(seed=self.seed + i)
            env._state_buffer[-1] = real_np
            env.current_tier = int(np.clip(round(float(real_np[4])), 0, env.tier_count - 1))
            action = self._masked_argmax(q_batch[i : i + 1], env.get_action_mask())

            _, reward, _, _, info = env.step(action)
            step_infos.append(info)

            tier = info.get("tier", action)
            rec_tier = recommended_tier_from_state(real_np)
            class_pairs.append((rec_tier, tier))
            selected_actions.append(int(action))
            total_reward += reward
            if progress_callback and (
                (i + 1) % progress_interval == 0 or i + 1 == evaluation_count
            ):
                progress_callback(0.95 * (i + 1) / max(1, evaluation_count))

        scores = macro_scores(class_pairs)
        scores["average_reward"] = total_reward / max(1, len(class_pairs))
        scores.update(aggregate_episode_metrics(step_infos))

        pred_tiers = [p for _, p in class_pairs]
        tier_counts = {t: pred_tiers.count(t) for t in sorted(set(pred_tiers))}
        action_counts = {a: selected_actions.count(a) for a in sorted(set(selected_actions))}

        print(f"   [debug] raw-action distribution: {action_counts}")
        print(f"   [debug] predicted-tier distribution: {tier_counts}")

        tier_names = ("HOT", "WARM", "COLD")
        matrix = [[0, 0, 0] for _ in range(3)]
        for true_t, pred_t in class_pairs:
            if 0 <= true_t < 3 and 0 <= pred_t < 3:
                matrix[true_t][pred_t] += 1
        header = "   [debug] confusion matrix (rows=true, cols=pred):"
        print(header)
        print(f"           {'':>6} " + " ".join(f"{n:>6}" for n in tier_names))
        for true_idx, row in enumerate(matrix):
            row_total = sum(row)
            row_acc = (row[true_idx] / row_total) if row_total else 0.0
            print(
                f"    true={tier_names[true_idx]:>5} " + " ".join(f"{v:>6}" for v in row)
                + f"   (n={row_total}, recall={row_acc:.3f})"
            )

        scores["confusion_matrix"] = matrix
        scores["action_distribution"] = action_counts
        scores["predicted_tier_distribution"] = tier_counts
        total_predictions = max(1, len(selected_actions))
        scores["action_pct"] = {
            action: round(100.0 * count / total_predictions, 2)
            for action, count in action_counts.items()
        }
        scores["tier_pct"] = {
            tier: round(100.0 * count / total_predictions, 2)
            for tier, count in tier_counts.items()
        }
        capacities = self.env_config.get("max_tier_capacities", [20.0, 100.0, 500.0])
        size_scale = float(self.env_config.get("size_norm_scale", 1.0))
        states_np = last_state_batch.detach().cpu().numpy()
        predicted_tiers = [predicted for _, predicted in class_pairs]
        if predicted_tiers:
            dataset_occupancy = dataset_tier_occupancy_pct(
                states_np, predicted_tiers, capacities, size_scale
            )
            predicted_occupancy = predicted_tier_episode_occupancy_pct(
                states_np, predicted_tiers, capacities, size_scale
            )
        else:
            dataset_occupancy = [0.0] * len(capacities)
            predicted_occupancy = [0.0] * len(capacities)
        scores["avg_tier_occupancy_pct"] = predicted_occupancy
        scores["predicted_tier_occupancy_pct"] = predicted_occupancy
        scores["dataset_tier_occupancy_pct"] = dataset_occupancy
        scores["dataset_capacity_pressure_pct"] = dataset_occupancy
        scores["occupancy_evaluation"] = "predicted tier placements"
        scores["occupancy_evaluation_steps"] = evaluation_count
        if progress_callback:
            progress_callback(1.0)
        return scores

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load(self, path: str | Path) -> None:
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.target_model.load_state_dict(self.model.state_dict())