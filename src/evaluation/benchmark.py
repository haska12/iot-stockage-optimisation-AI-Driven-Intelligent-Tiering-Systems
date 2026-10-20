import numpy as np

class StaticHotBaseline:
    def select_action(self, state):
        return 0  # Action representing keeping data in HOT tier


class RuleBasedHeuristicBaseline:
    def select_action(self, state):
        # State schema assumption: [access_frequency, data_age, size, cost, lat_req]
        access_freq, age = state[0], state[1]
        if access_freq > 0.8:
            return 0  # Hot tier
        elif access_freq > 0.3:
            return 1  # Warm tier
        else:
            return 2  # Cold tier


def evaluate_agent(env, agent, num_episodes: int = 50):
    total_rewards = []
    sla_violations = 0
    total_steps = 0
    migration_count = 0
    total_cost = 0.0

    for _ in range(num_episodes):
        state, info = env.reset()
        hidden = None

        episode_reward = 0
        done = False
        prev_action = None

        while not done:
            if isinstance(agent, (StaticHotBaseline, RuleBasedHeuristicBaseline)):
                action = agent.select_action(state)
            elif hasattr(agent, "act"):
                try:
                    action, hidden, _ = agent.act(
                        state,
                        hidden=hidden,
                        action_mask=info.get("action_mask") if isinstance(info, dict) else None,
                    )
                except TypeError:
                    action, hidden, _ = agent.act(state, hidden=hidden)
            elif hasattr(agent, "act_single"):
                action, hidden = agent.act_single(state, hidden=hidden)
            else:
                raise TypeError(f"Agent {type(agent).__name__} has no supported action method")

            next_state, reward, done, truncated, info = env.step(action)

            episode_reward += reward
            total_steps += 1

            if prev_action is not None and action != prev_action:
                migration_count += 1
            prev_action = action

            sla_violations += info.get("sla_violation", 0)
            total_cost += info.get("cost", 0.0)

            state = next_state
            done = done or truncated

        total_rewards.append(episode_reward)

    return {
        "cumulative_reward": np.mean(total_rewards),
        "sla_violation_rate": sla_violations / max(1, total_steps),
        "total_cost": total_cost,
        "migration_count": migration_count
    }


def run_benchmark(env, agents_dict: dict, num_episodes: int = 50):
    results = {}
    static_perf = evaluate_agent(env, StaticHotBaseline(), num_episodes)
    results["Static (Always HOT)"] = static_perf

    heuristic_perf = evaluate_agent(env, RuleBasedHeuristicBaseline(), num_episodes)
    results["Rule-Based Heuristic"] = heuristic_perf

    for agent_name, agent in agents_dict.items():
        perf = evaluate_agent(env, agent, num_episodes)
        cost_savings = (
            (static_perf["total_cost"] - perf["total_cost"]) / max(1e-5, static_perf["total_cost"])
        ) * 100.0
        perf["cost_savings_pct"] = cost_savings
        results[agent_name] = perf

    print(f"\n{'Agent':<25} | {'Cum. Reward':<12} | {'SLA Viol. Rate':<15} | {'Migrations':<12} | {'Cost Savings (%)':<15}")
    print("-" * 90)
    for name, metrics in results.items():
        print(
            f"{name:<25} | {metrics['cumulative_reward']:<12.2f} | "
            f"{metrics['sla_violation_rate']:<15.4f} | {metrics['migration_count']:<12} | "
            f"{metrics.get('cost_savings_pct', 0.0):<15.2f}"
        )

    return results