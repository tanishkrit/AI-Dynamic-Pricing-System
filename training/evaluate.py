"""
Evaluation Module
=================
Loads trained DQN agents and evaluates them against the static baseline.
Produces comparison metrics and price/demand/revenue trajectories.
"""

import os
import json
import numpy as np
from typing import Dict, List

from config import VEGETABLES, MAX_EPISODES, MAX_STEPS_PER_EPISODE, MODEL_SAVE_DIR, LOG_DIR
from environment.pricing_env import VegetablePricingEnv
from agent.dqn_agent import DQNAgent
from training.train import static_pricing_baseline


def evaluate_agent(
    veg_name: str,
    num_episodes: int = 100,
    seed: int = 123,
) -> Dict:
    """
    Evaluate a trained DQN agent on fresh episodes.

    Returns
    -------
    dict
        Per-episode metrics for the RL agent.
    """
    env = VegetablePricingEnv(vegetable_name=veg_name, seed=seed)
    agent = DQNAgent()

    model_path = os.path.join(MODEL_SAVE_DIR, f"dqn_{veg_name}.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No trained model for {veg_name} at {model_path}")
    agent.load(model_path)
    agent.epsilon = 0.0  # Fully greedy

    history = {
        "episode": [],
        "total_revenue": [],
        "total_reward": [],
        "avg_price": [],
        "total_waste": [],
        "total_stockouts": [],
        "steps": [],
    }

    for ep in range(1, num_episodes + 1):
        state = env.reset()
        episode_reward = 0.0
        prices = []

        for _ in range(MAX_STEPS_PER_EPISODE):
            action = agent.select_action(state, greedy=True)
            next_state, reward, done, info = env.step(action)
            episode_reward += reward
            prices.append(info["price"])
            state = next_state
            if done:
                break

        summary = env.get_episode_summary()
        history["episode"].append(ep)
        history["total_revenue"].append(summary["total_revenue"])
        history["total_reward"].append(round(episode_reward, 2))
        history["avg_price"].append(round(np.mean(prices), 2))
        history["total_waste"].append(summary["total_waste"])
        history["total_stockouts"].append(summary["total_stockouts"])
        history["steps"].append(summary["steps"])

    return history


def compare_with_baseline(veg_name: str, num_episodes: int = 100, seed: int = 123) -> Dict:
    """
    Compare DQN agent vs static pricing baseline.

    Returns
    -------
    dict
        Summary statistics for both approaches.
    """
    rl_hist = evaluate_agent(veg_name, num_episodes, seed)
    bl_hist = static_pricing_baseline(veg_name, num_episodes, seed)

    comparison = {
        "vegetable": veg_name,
        "rl_avg_revenue": round(np.mean(rl_hist["total_revenue"]), 2),
        "rl_avg_reward": round(np.mean(rl_hist["total_reward"]), 2),
        "rl_avg_waste": round(np.mean(rl_hist["total_waste"]), 2),
        "baseline_avg_revenue": round(np.mean(bl_hist["total_revenue"]), 2),
        "baseline_avg_reward": round(np.mean(bl_hist["total_reward"]), 2),
        "revenue_improvement_pct": round(
            100 * (np.mean(rl_hist["total_revenue"]) - np.mean(bl_hist["total_revenue"]))
            / max(np.mean(bl_hist["total_revenue"]), 1),
            2,
        ),
    }
    return comparison


def evaluate_all(num_episodes: int = 100) -> List[Dict]:
    """Evaluate all trained vegetables and return comparison table."""
    results = []
    for veg_name in VEGETABLES:
        model_path = os.path.join(MODEL_SAVE_DIR, f"dqn_{veg_name}.pt")
        if os.path.exists(model_path):
            comp = compare_with_baseline(veg_name, num_episodes)
            results.append(comp)
            print(
                f"  {veg_name:15s} | RL Revenue: {comp['rl_avg_revenue']:8.1f} | "
                f"Baseline: {comp['baseline_avg_revenue']:8.1f} | "
                f"Improvement: {comp['revenue_improvement_pct']:+.1f}%"
            )
    return results


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("  Evaluation: DQN Agent vs Static Pricing Baseline")
    print("=" * 70 + "\n")
    evaluate_all()
