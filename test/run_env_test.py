# script/run_env_test.py

import sys
import os
import numpy as np

# Add project root directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.environment.tiering_env import StorageTieringEnv


def run_comprehensive_env_test():
    print("==================================================")
    print(" RUNNING PHASE 2 ENVIRONMENT VALIDATION TEST ")
    print("==================================================\n")

    # 1. Instantiate Offline Mode Environment
    env = StorageTieringEnv(mode="offline")
    obs, info = env.reset()

    print("[Check 1] Environment Reset:")
    print(f" -> State Buffer Shape: {obs.shape}")
    print(f" -> Initial Tier Feature: {obs[-1, 4]}")
    print(f" -> Initial Action Mask: {info['action_mask']}")
    assert obs.shape == (12, 5), "Error: Observation shape incorrect!"
    assert len(info["action_mask"]) == 6, "Error: Action mask size incorrect!"
    print(" -> PASSED!\n")

    # 2. Test Step Dynamics and Action Masking
    print("[Check 2] Step Execution & Action Masking:")
    total_reward = 0.0

    for step_idx in range(1, 11):
        # Retrieve valid actions from mask
        action_mask = info["action_mask"]
        valid_actions = np.where(action_mask == 1)[0]
        action = int(np.random.choice(valid_actions))

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        occupancy = info["tier_occupancy_ratios"]
        print(f"  Step {step_idx:02d} | Action: {action} | Tier: {info['tier_name']}")
        print(f"          | Reward: {reward:8.4f} | Latency: {info['latency_ms']:6.2f}ms | Occupancy: {occupancy}")

    assert terminated is False, "Error: Episode terminated early!"
    print(" -> PASSED!\n")

    # 3. Test Action Boundary Constraints (HOT promotion mask)
    print("[Check 3] Boundary Mask Verification:")
    env.current_tier = 0  # Force to HOT tier
    mask_hot = env.get_action_mask()
    print(f" -> Mask at Tier 0 (HOT): {mask_hot}")
    assert mask_hot[4] == 0, "Error: Action 4 (Promote) should be masked out at HOT tier!"

    env.current_tier = 2  # Force to COLD tier
    mask_cold = env.get_action_mask()
    print(f" -> Mask at Tier 2 (COLD): {mask_cold}")
    assert mask_cold[5] == 0, "Error: Action 5 (Demote) should be masked out at COLD tier!"
    print(" -> PASSED!\n")

    # 4. Capacity is a hard physical boundary, even if a caller bypasses the
    # action mask and directly submits an infeasible migration.
    print("[Check 4] Full-tier migration rejection:")
    env = StorageTieringEnv(
        env_config={
            "sequence_length": 2,
            "initial_tier": 1,
            "max_tier_capacities": [1.0, 10.0, 10.0],
            "initial_tier_occupancies": [0.6, 0.0, 0.0],
            "size_norm_scale": 1.0,
        },
        config_path=None,
    )
    env.reset(seed=1)
    env._state_buffer[-1, 2] = 0.2
    before = env.tier_occupancies.copy()
    assert env.get_action_mask()[1] == 0, "Full HOT tier should be masked"
    _, reward, _, _, info = env.step(1)  # Explicit migration to HOT.
    assert info["status"] == "REJECTED_TIER_FULL"
    assert reward == -env.rejected_migration_penalty
    assert env.current_tier == 1 and np.array_equal(env.tier_occupancies, before)
    assert all(ratio <= 1.0 for ratio in info["tier_occupancy_ratios"])
    print(" -> PASSED!\n")

    print("==================================================")
    print(f" SUCCESS: All Phase 2 Checks Passed! (10-step reward: {total_reward:.4f})")
    print("==================================================")


if __name__ == "__main__":
    run_comprehensive_env_test()
