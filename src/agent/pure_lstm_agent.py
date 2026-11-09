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

from src.environment.tiering_env import StorageTieringEnv
from src.utils.classification_metrics import macro_scores, recommended_tier_from_state
from src.utils.config import resolve_device


class PureLSTMNetwork(nn.Module):
    def __init__(self, input_dim: int = 5, action_dim: int = 4, hidden_dim: int = 128):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x: torch.Tensor, hidden: Tuple[torch.Tensor, torch.Tensor] | None = None):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        lstm_out, hidden_out = self.lstm(x, hidden)
        logits = self.fc(lstm_out[:, -1, :])
        return logits, hidden_out


class PureLSTMAgent:
    """Sequence-based Pure LSTM agent using Class-Weighted Cross-Entropy Loss."""

    def __init__(self, agent_config: dict[str, Any], env_config: dict[str, Any]):
        self.agent_config = agent_config
        self.env_config = env_config
        self.device = resolve_device(str(agent_config.get("device", "auto")))
        
        self.state_dim = int(agent_config.get("state_dim", 5))
        self.action_dim = int(agent_config.get("action_dim", 4))
        self.hidden_dim = int(agent_config.get("hidden_dim", 128))
        
        self.model = PureLSTMNetwork(self.state_dim, self.action_dim, self.hidden_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=float(agent_config.get("learning_rate", 1e-3)))
        
        self.auxiliary_by_action: dict[int, list[tuple[np.ndarray, int]]] = {
            action: [] for action in range(self.action_dim)
        }
        self.bc_class_weights: torch.Tensor | None = None
        self.seed = int(agent_config.get("seed", 42))
        self.train_steps = 0
        self.env = StorageTieringEnv(env_config)

    def _determine_target_action(self, current_tier: int, recommended_tier: int) -> int:
        if current_tier == recommended_tier:
            return 0  # NOOP
        return recommended_tier + 1  # Direct target-tier assignment

    def set_bc_class_weights(self, class_counts: dict[int, int]) -> None:
        """Sets inverse-frequency class weights to handle class imbalance across actions."""
        counts = np.array(
            [max(1, int(class_counts.get(action, 0))) for action in range(self.action_dim)],
            dtype=np.float64,
        )
        total = counts.sum()
        raw_weights = total / (self.action_dim * counts)
        normalized_weights = raw_weights / raw_weights.mean()
        self.bc_class_weights = torch.tensor(normalized_weights, dtype=torch.float32, device=self.device)

    def remember_from_states(self, states: Any, seq_len: int = 5, epsilon: float = 0.1) -> None:
        if len(states) < seq_len:
            return

        for i in range(len(states) - seq_len):
            seq_rows = states[i : i + seq_len]
            seq = seq_rows.cpu().numpy() if hasattr(seq_rows, "cpu") else np.asarray(seq_rows)
            
            current_tier = int(np.clip(round(float(seq[-1, 4])), 0, 2))
            recommended_tier = recommended_tier_from_state(seq[-1])
            target_action = self._determine_target_action(current_tier, recommended_tier)

            bucket = self.auxiliary_by_action[target_action]
            bucket.append((seq.copy(), target_action))
            if len(bucket) > 5000:
                del bucket[: len(bucket) - 5000]

    def sample_batch(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor] | Tuple[None, None]:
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

    def train_batch(self, batch_size: int, pretrain_only: bool = False) -> float | None:
        self.model.train()
        states, targets = self.sample_batch(batch_size)

        if states is None or targets is None:
            return None

        logits, _ = self.model(states)
        loss = F.cross_entropy(logits, targets, weight=self.bc_class_weights)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.train_steps += 1
        return float(loss.item())

    def _masked_argmax(self, logits: torch.Tensor, action_mask: Any | None = None) -> int:
        if action_mask is None:
            return int(logits.argmax(dim=1).item())
        mask = torch.as_tensor(action_mask, dtype=torch.bool, device=logits.device).view(1, -1)
        return int(logits.masked_fill(~mask, float("-inf")).argmax(dim=1).item())

    def act_single(self, state: Any, hidden: Any = None, action_mask: Any | None = None) -> Tuple[int, Any]:
        self.model.eval()
        with torch.no_grad():
            st = torch.FloatTensor(np.array(state)).unsqueeze(0).to(self.device)
            if st.dim() == 2:
                st = st.unsqueeze(1)
            logits, new_hidden = self.model(st, hidden)
            action = self._masked_argmax(logits, action_mask)
        return action, new_hidden

    def act(self, sequence: Any, hidden: Any = None, action_mask: Any | None = None) -> Tuple[int, Any, float]:
        self.model.eval()
        with torch.no_grad():
            seq_t = torch.FloatTensor(np.array(sequence)).unsqueeze(0).to(self.device)
            if seq_t.dim() == 2:
                seq_t = seq_t.unsqueeze(1)
            logits, new_hidden = self.model(seq_t, hidden)
            action = self._masked_argmax(logits, action_mask)
        return action, new_hidden, 0.0

    def evaluate_states(
        self,
        val_states: Any,
        seq_len: int = 5,
        limit: int | None = None,
        progress_callback: Callable[[float], None] | None = None,
    ) -> dict[str, Any]:
        from src.utils.metrics import aggregate_episode_metrics

        env = StorageTieringEnv(self.env_config)
        class_pairs = []
        selected_actions = []
        step_infos = []
        total_reward = 0.0

        if getattr(val_states, "ndim", 0) == 2:
            available_count = max(0, len(val_states) - seq_len + 1)
        else:
            available_count = len(val_states)
        evaluation_count = available_count if limit is None else min(available_count, limit)

        if progress_callback:
            progress_callback(0.0)
        progress_interval = max(1, evaluation_count // 100)
        for i in range(evaluation_count):
            seq = val_states[i : i + seq_len] if getattr(val_states, "ndim", 0) == 2 else val_states[i]
            last_state = seq[-1] if hasattr(seq, "ndim") and seq.ndim > 1 else seq
            real_np = last_state.cpu().numpy() if hasattr(last_state, "cpu") else np.asarray(last_state)

            env.reset(seed=self.seed + i)
            env._state_buffer[-1] = real_np
            env.current_tier = int(np.clip(round(float(real_np[4])), 0, env.tier_count - 1))

            action, _, _ = self.act(seq, hidden=None, action_mask=env.get_action_mask())

            next_state, reward, terminated, truncated, info = env.step(action)
            step_infos.append(info)
            tier = info.get("tier", action)

            rec_tier = recommended_tier_from_state(last_state)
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
        if progress_callback:
            progress_callback(1.0)
        return scores

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load(self, path: str | Path) -> None:
        self.model.load_state_dict(torch.load(path, map_location=self.device))