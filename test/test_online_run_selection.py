import unittest

from src.utils.metrics import select_best_online_runs


class BestOnlineRunSelectionTests(unittest.TestCase):
    def test_selects_highest_scoring_completed_run_and_preserves_history(self):
        histories = {
            "model_a": [
                {
                    "run_id": "a-low",
                    "reason": "data limit reached",
                    "f1_score": 0.7,
                    "final_cost_run_rate": 100.0,
                    "avg_latency_ms": 10.0,
                    "capacity_rejections": 0,
                },
                {
                    "run_id": "a-higher-f1",
                    "reason": "data limit reached",
                    "f1_score": 0.8,
                    "final_cost_run_rate": 150.0,
                    "avg_latency_ms": 20.0,
                    "capacity_rejections": 0,
                },
                {
                    "run_id": "a-failed",
                    "reason": "stopped because no valid tier placement was available",
                    "placement_error": "No tier has capacity",
                    "f1_score": 0.99,
                    "final_cost_run_rate": 1.0,
                    "avg_latency_ms": 1.0,
                    "capacity_rejections": 1,
                },
            ],
            "model_b": [
                {
                    "run_id": "b-only",
                    "reason": "data limit reached",
                    "f1_score": 0.6,
                    "final_cost_run_rate": 50.0,
                    "avg_latency_ms": 30.0,
                    "capacity_rejections": 0,
                }
            ],
        }

        selected = select_best_online_runs(histories)

        self.assertEqual(selected["model_a"]["run_id"], "a-low")
        self.assertAlmostEqual(selected["model_a"]["comparison_score"], 72.5)
        self.assertEqual(selected["model_b"]["run_id"], "b-only")
        self.assertEqual(len(histories["model_a"]), 3)

    def test_returns_no_best_run_when_only_failed_runs_exist(self):
        failed = {
            "model_a": [{
                "run_id": "failed",
                "reason": "stopped because no valid tier placement was available",
                "placement_error": "No tier has capacity",
                "f1_score": 0.9,
                "final_cost_run_rate": 10.0,
                "avg_latency_ms": 5.0,
            }]
        }
        self.assertEqual(select_best_online_runs(failed), {})


if __name__ == "__main__":
    unittest.main()
