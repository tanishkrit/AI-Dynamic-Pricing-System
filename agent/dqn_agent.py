"""
Deep Q-Network (DQN) Agent
===========================
Implements a DQN agent with:
- Two-layer MLP Q-network
- Target network with soft updates
- Epsilon-greedy exploration with decay
- Experience replay
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional

from config import (
    STATE_DIM, NUM_ACTIONS, HIDDEN_DIM,
    LEARNING_RATE, GAMMA, BATCH_SIZE,
    EPSILON_START, EPSILON_END, EPSILON_DECAY,
    REPLAY_BUFFER_SIZE, TAU, MODEL_SAVE_DIR,
)
from agent.replay_buffer import ReplayBuffer


# ─────────────────────────────────────────────
# Q-Network Architecture
# ─────────────────────────────────────────────
class QNetwork(nn.Module):
    """Simple two-hidden-layer MLP that outputs Q-values for each action."""

    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = NUM_ACTIONS,
                 hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────
# DQN Agent
# ─────────────────────────────────────────────
class DQNAgent:
    """
    DQN Agent for dynamic pricing.

    Attributes
    ----------
    policy_net : QNetwork
        Network used for action selection and gradient updates.
    target_net : QNetwork
        Slowly-updated copy used for stable target Q-value computation.
    optimizer : Adam
        Optimiser for policy_net.
    replay_buffer : ReplayBuffer
        Stores past transitions.
    epsilon : float
        Current exploration rate.
    """

    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = NUM_ACTIONS,
                 device: str = "cpu"):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = torch.device(device)

        # Networks
        self.policy_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimiser & loss
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LEARNING_RATE)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss

        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=REPLAY_BUFFER_SIZE)

        # Exploration
        self.epsilon = EPSILON_START

        # Tracking
        self.train_step = 0

    # ------------------------------------------------------------------ #
    #  Action Selection                                                   #
    # ------------------------------------------------------------------ #

    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        """
        Epsilon-greedy action selection.

        Parameters
        ----------
        state : np.ndarray
            Current environment state.
        greedy : bool
            If True, always pick the best action (no exploration).

        Returns
        -------
        int
            Chosen action index.
        """
        if not greedy and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)

        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.policy_net(state_t)
        return int(q_values.argmax(dim=1).item())

    # ------------------------------------------------------------------ #
    #  Training                                                           #
    # ------------------------------------------------------------------ #

    def store_transition(self, state, action, reward, next_state, done):
        """Store a transition in the replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train(self) -> Optional[float]:
        """
        Sample a batch from replay buffer and perform one gradient step.

        Returns
        -------
        float or None
            Training loss, or None if buffer too small.
        """
        if len(self.replay_buffer) < BATCH_SIZE:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(BATCH_SIZE)

        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)

        # Current Q-values
        q_values = self.policy_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Target Q-values (no grad)
        with torch.no_grad():
            next_q_values = self.target_net(next_states_t).max(dim=1)[0]
            target_q = rewards_t + GAMMA * next_q_values * (1.0 - dones_t)

        loss = self.loss_fn(q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.train_step += 1
        return loss.item()

    def soft_update_target(self):
        """Soft (Polyak) update target network: θ_target ← τ·θ_policy + (1−τ)·θ_target."""
        for target_param, policy_param in zip(
            self.target_net.parameters(), self.policy_net.parameters()
        ):
            target_param.data.copy_(
                TAU * policy_param.data + (1.0 - TAU) * target_param.data
            )

    def decay_epsilon(self):
        """Multiplicatively decay epsilon."""
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)

    # ------------------------------------------------------------------ #
    #  Persistence                                                        #
    # ------------------------------------------------------------------ #

    def save(self, path: str = None, vegetable: str = "model"):
        """Save policy network weights."""
        if path is None:
            os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
            path = os.path.join(MODEL_SAVE_DIR, f"dqn_{vegetable}.pt")
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path: str):
        """Load policy network weights (also copies to target net)."""
        self.policy_net.load_state_dict(torch.load(path, map_location=self.device))
        self.target_net.load_state_dict(self.policy_net.state_dict())
