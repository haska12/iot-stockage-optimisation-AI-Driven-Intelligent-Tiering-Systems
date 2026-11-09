from __future__ import annotations

import random
from pathlib import Path
import sys
from typing import Any, Callable, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.agent.replay_buffer import PrioritizedReplayBuffer
from src.environment.tiering_env import StorageTieringEnv
from src.utils.classification_metrics import macro_scores, recommended_tier_from_state
from src.utils.config import resolve_device


class DRQNNetwork(nn.Module):
    def __init__(self, input_dim: int = 5, action_dim: int = 4, hidden_dim: int = 128):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x: torch.Tensor, hidden: Tuple[torch.Tensor, torch.Tensor] | None = None):
        if x.dim() == 2:
            x = x.unsqueeze(1)
            
        lstm_out, hidden_out = self.lstm(x, hidden)
        q_vals = self.fc(lstm_out[:, -1, :])
        return q_vals, hidden_out


class DRQNAgent:
    def __init__(self, config: dict[str, Any], env_config: dict[str, Any], double_dqn: bool = False):
        self.config = config
        self.env_config = env_config
        self.device = resolve_device(str(config.get("device", "auto")))
        self.double_dqn = bool(config.get("double_dqn", double_dqn))
        
        self.state_dim = int(config.get("state_dim", 5))
        self.action_dim = int(config.get("action_dim", 4))
        self.hidden_dim = int(config.get("hidden_dim", 128))
        
        self.gamma = float(config.get("gamma", 0.99))
        self.beta = float(config.get("priority_beta", 0.4))
        self.mixed_precision = bool(config.get("mixed_precision", True)) and self.device.type == "cuda"

        self.model = DRQNNetwork(self.state_dim, self.action_dim, self.hidden_dim).to(self.device)
        self.target_model = DRQNNetwork(self.state_dim, self.action_dim, self.hidden_dim).to(self.device)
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
        # Class weights for the BC cross-entropy loss, set via set_bc_class_weights()
        # from the true global target-action distribution. sample_auxiliary_batch
        # already draws an equal example count per action, so these weights don't
        # rebalance batch composition — they rebalance loss *magnitude*, so the
        # optimizer can't minimize BC loss cheaply by nailing the easy/common
        # classes (e.g. a tier-only HOT/WARM shortcut) while shrugging off the
        # harder, feature-dependent ones (NOOP, COLD).
        self.bc_class_weights: torch.Tensor | None = None
        self.exploration_epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.05
        self.exploration_steps = 0

        self.env = StorageTieringEnv(env_config)

    def _determine_target_action(self, current_tier: int, recommended_tier: int) -> int:
        # 4-action scheme: 0=NOOP, 1..3=direct HOT/WARM/COLD placement.
        # PROMOTE/DEMOTE were removed because they mapped to the exact same
        # target_tier (and therefore the exact same reward/next-state) as the
        # corresponding direct action, giving Q-learning no signal to ever
        # distinguish them.
        if current_tier == recommended_tier:
            return 0  # NOOP
        return recommended_tier + 1  # Direct target-tier assignment

    def remember_from_states(self, states: Any, seq_len: int, epsilon: float | None = None) -> None:
        if seq_len < 2:
            raise ValueError("DRQN sequence length must be at least 2")
        if len(states) <= seq_len:
            return

        env = StorageTieringEnv(self.env_config)
        env.reset(seed=self.seed)

        for i in range(len(states) - seq_len):
            seq_rows = states[i : i + seq_len]
            next_rows = states[i + 1 : i + seq_len + 1]
            seq = seq_rows.cpu().numpy() if hasattr(seq_rows, "cpu") else np.asarray(seq_rows)
            next_seq = next_rows.cpu().numpy() if hasattr(next_rows, "cpu") else np.asarray(next_rows)
            
            if getattr(env, "_state_buffer", None) is None:
                window_size = getattr(env, "window_size", seq_len)
                num_features = seq.shape[-1] if seq.ndim > 1 else len(seq[-1])
                env._state_buffer = np.zeros((window_size, num_features), dtype=np.float32)
            
            env._state_buffer[-1] = seq[-1]
            env.current_tier = int(np.clip(round(float(seq[-1, 4])), 0, env.tier_count - 1))
            current_epsilon = self.exploration_epsilon if epsilon is None else epsilon

            if random.random() < current_epsilon:
                valid_actions = np.flatnonzero(env.get_action_mask()).tolist()
                action = random.choice(valid_actions)
            else:
                with torch.no_grad():
                    st = torch.FloatTensor(seq).unsqueeze(0).to(self.device)
                    q_vals, _ = self.model(st)
                    action = self._masked_argmax(q_vals, env.get_action_mask())

            _, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)

            self.replay.push(seq, action, reward, next_seq, done)

            current_tier = int(np.clip(round(float(seq[-1, 4])), 0, 2))
            recommended_tier = recommended_tier_from_state(seq[-1])
            target_action = self._determine_target_action(current_tier, recommended_tier)

            target_bucket = self.auxiliary_by_action[target_action]
            target_bucket.append((seq.copy(), target_action))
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
        env = StorageTieringEnv(self.env_config)
        for index, item in enumerate(sequences):
            if len(item) == 3:
                seq, next_seq, explicit_target_action = item
            else:
                seq, next_seq = item
                explicit_target_action = None

            env.reset(seed=self.seed + index)
            env._state_buffer[-1] = seq[-1]
            env.current_tier = int(np.clip(round(float(seq[-1, 4])), 0, 2))
            current_epsilon = self.exploration_epsilon if epsilon is None else epsilon
            if random.random() < current_epsilon:
                action = random.choice(np.flatnonzero(env.get_action_mask()).tolist())
            else:
                with torch.no_grad():
                    q_vals, _ = self.model(torch.as_tensor(seq, dtype=torch.float32, device=self.device).unsqueeze(0))
                    action = self._masked_argmax(q_vals, env.get_action_mask())
            _, reward, terminated, truncated, _ = env.step(action)
            self.replay.push(seq, action, reward, next_seq, bool(terminated or truncated))

            current_tier = int(np.clip(round(float(seq[-1, 4])), 0, 2))
            if explicit_target_action is not None and 0 <= explicit_target_action < self.action_dim:
                target_action = explicit_target_action
            else:
                recommended_tier = recommended_tier_from_state(seq[-1])
                target_action = self._determine_target_action(current_tier, recommended_tier)

            bucket = self.auxiliary_by_action[target_action]
            bucket.append((seq.copy(), target_action))
            max_auxiliary_examples = max(2000, self.replay.capacity // 10)
            if len(bucket) > max_auxiliary_examples:
                del bucket[: len(bucket) - max_auxiliary_examples]
        self.last_auxiliary_counts = {
            action: len(bucket) for action, bucket in self.auxiliary_by_action.items()
        }

    def sample_auxiliary_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
        samples_per_action = max(1, batch_size // self.action_dim)
        batch_seqs = []
        batch_targets = []

        for action_id in range(self.action_dim):
            pool = self.auxiliary_by_action.get(action_id, [])
            if not pool:
                continue
            sampled_items = random.choices(pool, k=samples_per_action)
            for seq, target_action in sampled_items:
                batch_seqs.append(seq)
                batch_targets.append(target_action)

        if not batch_seqs:
            return None, None

        states_tensor = torch.tensor(np.array(batch_seqs), dtype=torch.float32, device=self.device)
        targets_tensor = torch.tensor(np.array(batch_targets), dtype=torch.long, device=self.device)
        return states_tensor, targets_tensor

    def set_bc_class_weights(self, class_counts: dict[int, int]) -> None:
        """Sets inverse-frequency class weights for the BC cross-entropy loss.

        `class_counts` should be the TRUE global target-action distribution
        (e.g. train.py's `action_counts`), not the artificially class-balanced
        auxiliary pool — the auxiliary pool is already sampled evenly per
        action in `sample_auxiliary_batch`, so weighting by its own counts
        would have no effect. Uses the standard "balanced" formula:
        weight_i = total_samples / (num_classes * count_i), then normalizes
        so the weights average to 1 (keeps the BC loss on a comparable scale
        to before weighting was added).
        """
        counts = np.array(
            [max(1, int(class_counts.get(action, 0))) for action in range(self.action_dim)],
            dtype=np.float64,
        )
        total = counts.sum()
        raw_weights = total / (self.action_dim * counts)
        normalized_weights = raw_weights / raw_weights.mean()
        self.bc_class_weights = torch.tensor(normalized_weights, dtype=torch.float32, device=self.device)

    def _masked_argmax(self, q_vals: torch.Tensor, action_mask: Any | None = None) -> int:
        if action_mask is None:
            return int(q_vals.argmax(dim=1).item())
        mask = torch.as_tensor(action_mask, dtype=torch.bool, device=q_vals.device).view(1, -1)
        if mask.shape[1] != q_vals.shape[1] or not bool(mask.any()):
            return int(q_vals.argmax(dim=1).item())
        return int(q_vals.masked_fill(~mask, float("-inf")).argmax(dim=1).item())

    def _action_mask_for_state(self, state: np.ndarray) -> np.ndarray:
        tier = int(np.clip(round(float(state[-1, 4] if np.asarray(state).ndim > 1 else state[4])), 0, 2))
        mask = np.ones(self.action_dim, dtype=bool)
        # Mask the direct-placement action that re-selects the tier the item
        # is already in; NOOP (0) already covers "keep".
        mask[tier + 1] = False
        return mask

    def train_batch(self, batch_size: int, pretrain_only: bool = False) -> float | None:
        if len(self.replay) < batch_size and not pretrain_only:
            return None

        self.model.train()

        # 1. Behavior Cloning (BC) Loss on Ground-Truth Expert Labels
        bc_states, bc_targets = self.sample_auxiliary_batch(batch_size)
        if bc_states is not None and bc_targets is not None:
            with torch.cuda.amp.autocast(enabled=self.mixed_precision):
                bc_q_out, _ = self.model(bc_states)
                bc_loss = F.cross_entropy(bc_q_out, bc_targets, weight=self.bc_class_weights)
        else:
            bc_loss = torch.tensor(0.0, device=self.device)

        # 2. Temporal Difference (TD) Loss on Replay Buffer Transitions
        if not pretrain_only and len(self.replay) >= batch_size:
            states, actions, rewards, next_states, dones, indices, weights = self.replay.sample(batch_size, beta=self.beta)

            st_t = torch.tensor(states, dtype=torch.float32, device=self.device)
            a_t = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
            r_t = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
            nst_t = torch.tensor(next_states, dtype=torch.float32, device=self.device)
            d_t = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)
            w_t = torch.tensor(weights, dtype=torch.float32, device=self.device).unsqueeze(1)

            with torch.cuda.amp.autocast(enabled=self.mixed_precision):
                q_out, _ = self.model(st_t)
                state_action_values = q_out.gather(1, a_t)

                with torch.no_grad():
                    next_masks = torch.stack([
                        torch.as_tensor(self._action_mask_for_state(state), device=self.device)
                        for state in next_states
                    ])
                    next_q_out, _ = self.model(nst_t) if self.double_dqn else self.target_model(nst_t)
                    next_q_values = next_q_out.masked_fill(~next_masks, float("-inf"))

                    if self.double_dqn:
                        next_actions = next_q_values.argmax(dim=1, keepdim=True)
                        target_q_out, _ = self.target_model(nst_t)
                        next_state_values = target_q_out.gather(1, next_actions)
                    else:
                        next_state_values = next_q_values.max(1, keepdim=True)[0]

                    expected_state_action_values = r_t + (self.gamma * next_state_values * (1.0 - d_t))

                td_loss_per_sample = self.loss_fn(state_action_values, expected_state_action_values)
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

    def act_single(self, state: Any, hidden: Any = None, action_mask: Any | None = None) -> Tuple[int, Any]:
        self.model.eval()
        with torch.no_grad():
            if hasattr(state, "cpu"):
                st = state.unsqueeze(0).to(self.device)
            else:
                st = torch.FloatTensor(np.array(state)).unsqueeze(0).to(self.device)

            if st.dim() == 2:
                st = st.unsqueeze(1)

            q_vals, new_hidden = self.model(st, hidden)
            action = self._masked_argmax(q_vals, action_mask)
        return action, new_hidden

    def act(self, sequence: Any, hidden: Any = None, action_mask: Any | None = None) -> Tuple[int, Any, float]:
        self.model.eval()
        with torch.no_grad():
            if hasattr(sequence, "cpu"):
                seq_t = sequence.unsqueeze(0).to(self.device)
            else:
                seq_t = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)
                
            if seq_t.dim() == 2:
                seq_t = seq_t.unsqueeze(1)
                
            q_vals, new_hidden = self.model(seq_t, hidden)
            action = self._masked_argmax(q_vals, action_mask)
        return action, new_hidden, 0.0

    def evaluate_states(
        self,
        val_states: Any,
        seq_len: int,
        limit: int | None = None,
        progress_callback: Callable[[float], None] | None = None,
    ) -> dict[str, Any]:
        from src.utils.classification_metrics import macro_scores, recommended_tier_from_state
        from src.utils.metrics import (
            aggregate_episode_metrics,
            dataset_tier_occupancy_pct,
            predicted_tier_episode_occupancy_pct,
        )

        class_pairs = []
        selected_actions = []
        step_infos = []
        total_reward = 0.0

        if getattr(val_states, "ndim", 0) == 2:
            available_count = max(0, len(val_states) - seq_len + 1)
        else:
            available_count = len(val_states)
        evaluation_count = available_count if limit is None else min(available_count, limit)
        if evaluation_count == available_count:
            window_indices = np.arange(available_count, dtype=np.int64)
        elif evaluation_count > 0:
            # Sample across the full ordered test tensor while preserving each
            # sequence's chronology. A prefix can contain only one volume/tier.
            window_indices = np.linspace(
                0, available_count - 1, num=evaluation_count, dtype=np.int64
            )
        else:
            window_indices = np.empty(0, dtype=np.int64)

        env = StorageTieringEnv(self.env_config)
        self.model.eval()

        eval_batch_size = int(self.config.get("eval_batch_size", 2048))
        if progress_callback:
            progress_callback(0.0)

        for batch_start in range(0, evaluation_count, eval_batch_size):
            batch_end = min(batch_start + eval_batch_size, evaluation_count)
            batch_indices = window_indices[batch_start:batch_end]

            if getattr(val_states, "ndim", 0) == 2:
                seq_list = [val_states[int(i) : int(i) + seq_len] for i in batch_indices]
                if isinstance(val_states, torch.Tensor):
                    batch_seqs = torch.stack(seq_list).to(self.device)
                else:
                    batch_seqs = torch.tensor(np.array(seq_list), dtype=torch.float32, device=self.device)
            else:
                seq_list = [val_states[int(i)] for i in batch_indices]
                if isinstance(val_states, torch.Tensor):
                    batch_seqs = torch.stack(seq_list).to(self.device)
                else:
                    batch_seqs = torch.tensor(np.array(seq_list), dtype=torch.float32, device=self.device)

            if batch_seqs.dim() == 2:
                batch_seqs = batch_seqs.unsqueeze(1)

            with torch.no_grad():
                q_vals, _ = self.model(batch_seqs)

            last_states = batch_seqs[:, -1, :]
            current_tiers = torch.clamp(torch.round(last_states[:, 4]), 0, 2).long()

            for idx, sample_index in enumerate(batch_indices):
                i = int(sample_index)
                seq = val_states[i : i + seq_len] if getattr(val_states, "ndim", 0) == 2 else val_states[i]
                last_state = seq[-1] if hasattr(seq, "ndim") and seq.ndim > 1 else seq

                real_np = last_state.cpu().numpy() if hasattr(last_state, "cpu") else np.asarray(last_state)

                env.reset(seed=self.seed + i)
                env._state_buffer[-1] = real_np
                env.current_tier = int(current_tiers[idx].item())

                # Use the same capacity-aware mask as online inference.
                mask = torch.as_tensor(env.get_action_mask(), dtype=torch.bool, device=self.device)
                action = int(q_vals[idx].masked_fill(~mask, float("-inf")).argmax().item())

                next_state, reward, terminated, truncated, info = env.step(action)
                step_infos.append(info)
                tier = info.get("tier", int(action))

                rec_tier = env.recommended_tier_from_state(real_np)

                class_pairs.append((rec_tier, tier))
                total_reward += reward
                selected_actions.append(int(action))

            if progress_callback:
                progress_callback(
                    0.85 * batch_end / max(1, evaluation_count)
                )

        scores = macro_scores(class_pairs)
        scores["average_reward"] = total_reward / max(1, len(class_pairs))
        scores.update(aggregate_episode_metrics(step_infos))

        occupancy_env = StorageTieringEnv(self.env_config)
        occupancy_env.reset(seed=self.seed)
        occupancy_infos = []
        occupancy_hidden = None
        occupancy_limit = min(
            evaluation_count,
            int(self.config.get("occupancy_evaluation_limit", 5000)),
        )
        for occupancy_index, i in enumerate(window_indices[:occupancy_limit], start=1):
            i = int(i)
            seq = val_states[i : i + seq_len] if getattr(val_states, "ndim", 0) == 2 else val_states[i]
            model_seq = seq
            action, occupancy_hidden, _ = self.act(
                model_seq,
                hidden=occupancy_hidden,
                action_mask=occupancy_env.get_action_mask(),
            )
            _, _, terminated, truncated, info = occupancy_env.step(action)
            occupancy_infos.append(info)
            if terminated or truncated:
                occupancy_env.reset(seed=self.seed + i + 1)
                occupancy_hidden = None
            if progress_callback and (
                occupancy_index % max(1, occupancy_limit // 100) == 0
                or occupancy_index == occupancy_limit
            ):
                progress_callback(
                    0.85 + 0.14 * occupancy_index / max(1, occupancy_limit)
                )

        occupancy_metrics = aggregate_episode_metrics(occupancy_infos)
        predicted_tiers = [predicted for _, predicted in class_pairs]
        dataset_states = [
            val_states[i + seq_len - 1] if getattr(val_states, "ndim", 0) == 2 else val_states[i][-1]
            for i in window_indices
        ]
        dataset_occupancy = dataset_tier_occupancy_pct(
            dataset_states,
            predicted_tiers,
            self.env_config.get("max_tier_capacities", [20.0, 100.0, 500.0]),
            float(self.env_config.get("size_norm_scale", 1.0)),
        )
        predicted_episode_occupancy = predicted_tier_episode_occupancy_pct(
            dataset_states,
            predicted_tiers,
            self.env_config.get("max_tier_capacities", [20.0, 100.0, 500.0]),
            float(self.env_config.get("size_norm_scale", 1.0)),
        )
        scores["avg_tier_occupancy_pct"] = predicted_episode_occupancy
        scores["predicted_tier_occupancy_pct"] = predicted_episode_occupancy
        scores["sequential_tier_occupancy_pct"] = occupancy_metrics["avg_tier_occupancy_pct"]
        scores["dataset_capacity_pressure_pct"] = dataset_occupancy
        scores["occupancy_evaluation"] = "sequential"
        scores["occupancy_evaluation_steps"] = occupancy_limit
        scores["dataset_tier_occupancy_pct"] = dataset_occupancy

        tier_counts = {t: predicted_tiers.count(t) for t in sorted(set(predicted_tiers))}
        action_counts = {a: selected_actions.count(a) for a in sorted(set(selected_actions))}
        total_predictions = max(1, len(selected_actions))
        scores["action_pct"] = {
            action: round(100.0 * count / total_predictions, 2)
            for action, count in action_counts.items()
        }
        scores["tier_pct"] = {
            tier: round(100.0 * count / total_predictions, 2)
            for tier, count in tier_counts.items()
        }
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
