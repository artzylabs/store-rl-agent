# train.py

import csv
import argparse
from typing import Dict, Any

from envs.grid_store_env import GridStoreEnv
from envs.bandit_env import BernoulliBanditEnv
from rl.tabular_q_agent import TabularQAgent


CONFIG: Dict[str, Any] = {
    "ENV_TYPE": "GRID",            # 'GRID' or 'BANDIT'
    "EPISODES": 2000,
    "MAX_STEPS_PER_EPISODE": 100,
    "LOG_FILE": "training_log_grid_store.csv",
}


ARM_PROBS = [0.1, 0.4, 0.6, 0.5, 0.2]  # true q(a) for bandit arms


def run_training(config: Dict[str, Any]) -> None:
    # 1. Environment
    if config["ENV_TYPE"] == "GRID":
        env = GridStoreEnv(width=10, height=10, n_stores=3, seed=42)
        action_space = [0, 1, 2, 3]  # UP, RIGHT, DOWN, LEFT
    elif config["ENV_TYPE"] == "BANDIT":
        env = BernoulliBanditEnv(arm_probabilities=ARM_PROBS)
        action_space = list(range(env.k))
    else:
        raise ValueError("Invalid ENV_TYPE")

    # 2. Agent
    agent = TabularQAgent(
        action_space=action_space,
        alpha=0.1,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.005,
    )

    print(f"Training {config['ENV_TYPE']} environment for {config['EPISODES']} episodes...")

    with open(config["LOG_FILE"], "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "total_reward", "avg_abs_td_error", "epsilon", "steps"])

        for episode in range(config["EPISODES"]):
            state = env.reset()
            total_reward = 0.0
            td_errors = []
            steps = 0

            step_limit = config["MAX_STEPS_PER_EPISODE"]

            for t in range(step_limit):
                steps += 1
                action = agent.select_action(state)
                next_state, reward, terminated, _ = env.step(action)

                td = agent.update(state, action, reward, next_state, terminated)

                total_reward += reward
                td_errors.append(abs(td))
                state = next_state

                if terminated and config["ENV_TYPE"] == "GRID":
                    break

            avg_abs_td = sum(td_errors) / len(td_errors) if td_errors else 0.0
            eps_now = agent.current_epsilon()

            writer.writerow([episode, total_reward, avg_abs_td, eps_now, steps])

            if episode % 200 == 0:
                print(
                    f"Ep {episode}: "
                    f"R={total_reward:.2f}, "
                    f"avg|TD|={avg_abs_td:.4f}, "
                    f"eps={eps_now:.3f}, "
                    f"steps={steps}"
                )

    print(f"Done. Logged to {config['LOG_FILE']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="GRID", choices=["GRID", "BANDIT"])
    parser.add_argument("--episodes", type=int, default=CONFIG["EPISODES"])
    args = parser.parse_args()

    CONFIG["ENV_TYPE"] = args.env
    CONFIG["EPISODES"] = args.episodes

    if CONFIG["ENV_TYPE"] == "BANDIT":
        CONFIG["MAX_STEPS_PER_EPISODE"] = 1000
        CONFIG["LOG_FILE"] = "training_log_bandit.csv"

    run_training(CONFIG)
