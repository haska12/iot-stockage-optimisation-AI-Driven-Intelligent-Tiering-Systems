import unittest

import numpy as np

from src.environment.tiering_env import StorageTieringEnv
from src.pipelines.workflows_online_test import (
    _capacity_fallback_action,
    _stage_volume_occupancy,
)


class OnlinePlacementCapacityTests(unittest.TestCase):
    def environment(self, initial_occupancies):
        return StorageTieringEnv(
            env_config={
                "sequence_length": 2,
                "max_tier_capacities": [10.0, 10.0, 10.0],
                "initial_tier_occupancies": initial_occupancies,
                "placement_capacity_ratio": 0.7,
            },
            config_path=None,
        )

    def test_new_volume_is_not_staged_in_a_full_source_tier(self):
        env = self.environment([6.9, 0.0, 0.0])

        self.assertFalse(_stage_volume_occupancy(env, tier=0, item_units=0.2))
        self.assertAlmostEqual(float(env.tier_occupancies[0]), 6.9, places=5)
        self.assertAlmostEqual(float(env.tier_occupancies[1]), 0.0)
        self.assertTrue(_stage_volume_occupancy(env, tier=1, item_units=0.2))
        self.assertAlmostEqual(float(env.tier_occupancies[0]), 6.9, places=5)
        self.assertAlmostEqual(float(env.tier_occupancies[1]), 0.2, places=5)

    def test_oversized_update_is_removed_from_source_for_migration_check(self):
        env = self.environment([2.0, 0.0, 0.0])

        self.assertFalse(
            _stage_volume_occupancy(
                env, tier=0, item_units=8.0, previous_units=2.0
            )
        )
        self.assertTrue(all(float(value) == 0.0 for value in env.tier_occupancies))

    def test_initial_occupancy_above_placement_limit_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError, "Initial tier occupancy exceeds"
        ):
            self.environment([7.1, 0.0, 0.0])

    def test_masked_full_tier_action_falls_back_to_available_tier(self):
        env = self.environment([7.0, 6.9, 0.0])
        env.reset(seed=1)
        env.current_tier = 0
        env._state_buffer[-1, 2] = 0.2
        mask = env.get_action_mask().astype(bool)
        mask[0] = False

        action, used_fallback = _capacity_fallback_action(
            env, mask, action=2, current_tier=0
        )

        self.assertEqual(action, 3)
        self.assertTrue(used_fallback)

    def test_masked_action_keeps_volume_in_source_when_no_migration_fits(self):
        env = self.environment([1.0, 7.0, 7.0])
        env.reset(seed=1)
        env.current_tier = 0
        mask = env.get_action_mask().astype(bool)
        mask[1:] = False

        action, used_fallback = _capacity_fallback_action(
            env, mask, action=2, current_tier=0
        )

        self.assertEqual(action, 0)
        self.assertTrue(used_fallback)

    def test_no_fallback_exists_when_every_tier_rejects_placement(self):
        env = self.environment([7.0, 7.0, 7.0])
        env.reset(seed=1)
        env.current_tier = 0
        mask = np.zeros(4, dtype=bool)

        action, used_fallback = _capacity_fallback_action(
            env, mask, action=1, current_tier=0
        )

        self.assertIsNone(action)
        self.assertTrue(used_fallback)


if __name__ == "__main__":
    unittest.main()
