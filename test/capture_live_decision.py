import json
import sys
from pathlib import Path
import numpy as np
import redis
import torch

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipelines.live_workflows import load_saved_agent


def compute_4_action_mask(current_tier: int, size_norm: float) -> list[bool]:
    """Computes the 4-action mask [NOOP, HOT, WARM, COLD].

    Actions: 0=NOOP, 1=HOT, 2=WARM, 3=COLD
    """
    mask = [True, True, True, True]

    HOT_CAPACITY_LIMIT = 0.5
    WARM_CAPACITY_LIMIT = 1.0

    # 1. Capacity & Size constraints
    if size_norm > HOT_CAPACITY_LIMIT:
        mask[1] = False
    if size_norm > WARM_CAPACITY_LIMIT:
        mask[2] = False

    # 2. Current Tier redundant actions (redundant with NOOP)
    if current_tier == 0:    # Currently HOT
        mask[1] = False
    elif current_tier == 1:  # Currently WARM
        mask[2] = False
    elif current_tier == 2:  # Currently COLD
        mask[3] = False

    return mask


def inspect_and_run_inference(target_volume_id: str = None, checkpoint_rel_path: str = "models/drqn_20261001_170552_18.pt"):
    """Fetches Redis state & sequence, constructs input tensor, computes 4-action mask, and executes DRQN inference via pipeline loader."""
    r = redis.Redis(host="localhost", port=6379, db=0, decode_responses=True)

    # 1. Active Key Discovery
    all_state_keys = r.keys("volume:*:state")
    if not all_state_keys:
        all_state_keys = [k for k in r.keys("volume:*") if not k.endswith(":sequence")]

    if not all_state_keys:
        print("[INFO] No volume records found in Redis.")
        return

    print("=================== 1. ACTIVE REDIS KEYS ===================")
    print(f"Found {len(all_state_keys)} active volume state(s) in Redis:")
    for k in all_state_keys[:5]:
        print(f" - {k}")

    # Determine Target Key
    if target_volume_id is None:
        target_state_key = all_state_keys[0]
        vol_id = target_state_key.split(":")[1]
    else:
        vol_id = target_volume_id.replace("volume:", "").replace(":state", "")
        target_state_key = f"volume:{vol_id}:state"

    target_seq_key = f"volume:{vol_id}:sequence"

    # 2. Fetch State & Sequence Payloads
    raw_state = r.hgetall(target_state_key) if r.type(target_state_key) == "hash" else r.get(target_state_key)
    if isinstance(raw_state, str):
        try:
            raw_state = json.loads(raw_state)
        except Exception:
            raw_state = {}

    raw_seq = r.lrange(target_seq_key, 0, -1) if r.exists(target_seq_key) else []

    print(f"\n=================== 2. TARGET VOLUME: {vol_id} ===================")
    print(f"State Key    : {target_state_key}")
    print(f"Sequence Key : {target_seq_key} (Length = {len(raw_seq)})")

    # Correct parsing of current_tier_norm (Default to 2.0 = Cold)
    raw_tier_val = raw_state.get("current_tier_norm", raw_state.get("current_tier", raw_state.get("tier", "2.0")))
    current_tier = int(float(raw_tier_val))
    tier_names = {0: "HOT", 1: "WARM", 2: "COLD"}

    disk_usage = float(raw_state.get("disk_usage", 0.0))
    size_norm = float(raw_state.get("size_norm", (disk_usage / 1024.0) / 1000.0))
    recency_norm = float(raw_state.get("recency_norm", 0.0))
    frequency_norm = float(raw_state.get("frequency_norm", 0.0))
    age_norm = float(raw_state.get("age_norm", 0.0))

    # 3. Build 12x5 Sequence Feature Tensor
    seq_features = []
    if raw_seq:
        for step in raw_seq:
            step_data = json.loads(step) if isinstance(step, str) else step
            seq_features.append([
                float(step_data.get("frequency_norm", 0.0)),
                float(step_data.get("recency_norm", 0.0)),
                float(step_data.get("size_norm", size_norm)),
                float(step_data.get("age_norm", 0.0)),
                float(step_data.get("current_tier_norm", current_tier)),
            ])

    current_vector = [frequency_norm, recency_norm, size_norm, age_norm, float(current_tier)]
    while len(seq_features) < 12:
        seq_features.insert(0, current_vector)
    seq_features = seq_features[-12:]

    seq_tensor = torch.tensor([seq_features], dtype=torch.float32)  # Shape: (1, 12, 5)

    print("\n=================== 3. FEATURE TENSOR (LAST STEP) ===================")
    print(f"Vector [freq, recency, size, age, tier] : {seq_features[-1]}")
    print(f"Disk Usage                              : {disk_usage:.2f} MB ({disk_usage / 1024.0:.2f} GB)")
    print(f"size_norm                               : {size_norm:.6f}")
    print(f"recency_norm                            : {recency_norm:.6f}")
    print(f"Current Tier                            : {current_tier} ({tier_names.get(current_tier, 'UNKNOWN')})")

    # 4. Compute 4-Action Mask
    action_mask = compute_4_action_mask(current_tier, size_norm)
    action_names = ["0: NOOP", "1: MOVE_HOT", "2: MOVE_WARM", "3: MOVE_COLD"]

    print("\n=================== 4. 4-ACTION MASK AUDIT ===================")
    print(f"Mask [NOOP, HOT, WARM, COLD] : {action_mask}")
    print(f"Allowed Actions              : {[action_names[i] for i, valid in enumerate(action_mask) if valid]}")

    # 5. Load Saved Agent via Pipeline Loader
    ckpt_path = PROJECT_ROOT / checkpoint_rel_path
    if not ckpt_path.exists():
        print(f"[ERROR] Checkpoint file does not exist at: {ckpt_path}")
        return

    print("\n=================== 5. LOADING AGENT & INFERENCE ===================")
    print(f"Loading checkpoint from: {ckpt_path}")
    agent, agent_config, env_config = load_saved_agent({
        "architecture": "drqn",
        "model_path": str(ckpt_path),
    })

    # Execute action selection
    action, _, _ = agent.act(
        seq_tensor.squeeze(0).to(agent.device),
        hidden=None,
        action_mask=action_mask,
    )

    # Compute model Q-values
    with torch.no_grad():
        q, _ = agent.model(seq_tensor.to(agent.device))
    q_values = q.squeeze(0).cpu().tolist()

    # Map action to resulting tier
    action_tier_map = {0: current_tier, 1: 0, 2: 1, 3: 2}
    resulting_tier = action_tier_map[action]

    print("\n=================== 6. DRQN DECISION OUTPUT ===================")
    print(f"Raw Model Q-Values    : {q_values}")
    print(f"Chosen Action         : {action_names[action]}")
    print(f"Resulting Tier        : {resulting_tier} ({tier_names.get(resulting_tier)})")


if __name__ == "__main__":
    inspect_and_run_inference()