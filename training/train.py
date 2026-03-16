"""
Training Script
===============
Trains a DQN agent for each vegetable in the catalogue.
Logs per-episode metrics (revenue, reward, prices) and saves
trained model weights.
"""

import os
import sys
import json
import numpy as np
from typing import Dict, List

from config import ALL_PRODUCTS, MAX_EPISODES, MAX_STEPS_PER_EPISODE, MODEL_SAVE_DIR, LOG_DIR
from environment.pricing_env import VegetablePricingEnv
from agent.dqn_agent import DQNAgent


def train_single_vegetable(
    veg_name: str,
    num_episodes: int = MAX_EPISODES,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """
    Train a DQN agent for one vegetable.

    Parameters
    ----------
    veg_name : str
        Vegetable key from VEGETABLES catalogue.
    num_episodes : int
        Number of training episodes (days).
    seed : int
        Random seed.
    verbose : bool
        Print progress every 50 episodes.

    Returns
    -------
    dict
        Training history with lists of per-episode metrics.
    """
    env = VegetablePricingEnv(vegetable_name=veg_name, seed=seed)
    agent = DQNAgent()

    history = {
        "episode": [],
        "total_revenue": [],
        "total_reward": [],
        "avg_price": [],
        "total_waste": [],
        "total_stockouts": [],
        "epsilon": [],
    }

    for ep in range(1, num_episodes + 1):
        state = env.reset()
        episode_reward = 0.0
        prices = []

        for step in range(MAX_STEPS_PER_EPISODE):
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)

            agent.store_transition(state, action, reward, next_state, done)
            loss = agent.train()

            episode_reward += reward
            prices.append(info["price"])
            state = next_state

            if done:
                break

        # Soft update target network each episode
        agent.soft_update_target()
        agent.decay_epsilon()

        summary = env.get_episode_summary()
        history["episode"].append(ep)
        history["total_revenue"].append(summary["total_revenue"])
        history["total_reward"].append(round(episode_reward, 2))
        history["avg_price"].append(round(np.mean(prices), 2))
        history["total_waste"].append(summary["total_waste"])
        history["total_stockouts"].append(summary["total_stockouts"])
        history["epsilon"].append(round(agent.epsilon, 4))

        if verbose and ep % 50 == 0:
            print(
                f"  [{veg_name}] Episode {ep:4d}/{num_episodes}  "
                f"Revenue={summary['total_revenue']:8.1f}  "
                f"Reward={episode_reward:8.1f}  "
                f"AvgPrice={np.mean(prices):6.1f}  "
                f"Waste={summary['total_waste']:3.0f}  "
                f"ε={agent.epsilon:.3f}"
            )

    # Save model
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    agent.save(vegetable=veg_name)
    if verbose:
        print(f"  ✓ Saved model → {MODEL_SAVE_DIR}/dqn_{veg_name}.pt")

    return history


def train_all_vegetables(num_episodes: int = MAX_EPISODES, seed: int = 42) -> Dict[str, Dict]:
    """
    Train DQN agents for every vegetable in the catalogue.

    Returns
    -------
    dict
        Mapping vegetable_name → training history.
    """
    all_histories = {}
    for veg_name in ALL_PRODUCTS:
        print(f"\n{'='*60}")
        print(f"  Training agent for: {veg_name}")
        print(f"{'='*60}")
        history = train_single_vegetable(veg_name, num_episodes=num_episodes, seed=seed)
        all_histories[veg_name] = history

    # Save combined logs
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, "training_history.json")
    with open(log_path, "w") as f:
        json.dump(all_histories, f, indent=2)
    print(f"\n✓ Training logs saved → {log_path}")

    return all_histories


# ──────────────────────────────────────────────
# Static pricing baseline for comparison
# ──────────────────────────────────────────────
def static_pricing_baseline(
    veg_name: str,
    num_episodes: int = MAX_EPISODES,
    seed: int = 42,
) -> Dict:
    """
    Run the environment with a static pricing policy (action=2, keep unchanged).
    Used as a baseline to evaluate the RL agent.
    """
    env = VegetablePricingEnv(vegetable_name=veg_name, seed=seed)
    history = {"episode": [], "total_revenue": [], "total_reward": []}

    for ep in range(1, num_episodes + 1):
        state = env.reset()
        episode_reward = 0.0
        for _ in range(MAX_STEPS_PER_EPISODE):
            _, reward, done, _ = env.step(2)  # Always keep price unchanged
            episode_reward += reward
            if done:
                break
        summary = env.get_episode_summary()
        history["episode"].append(ep)
        history["total_revenue"].append(summary["total_revenue"])
        history["total_reward"].append(round(episode_reward, 2))

    return history


# ──────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    episodes = int(sys.argv[1]) if len(sys.argv) > 1 else MAX_EPISODES
    train_all_vegetables(num_episodes=episodes)
