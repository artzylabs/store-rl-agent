# rl/tabular_q_agent.py

import random
import math
from collections import defaultdict
from typing import Hashable, List, Dict, Tuple


class TabularQAgent:
    """
    Tabular Q-learning agent.

    - Q(s,a): action-value function stored in a dict.
    - epsilon-greedy policy for exploration vs exploitation.
    - Returns TD error on each update (interpret as Reward Prediction Error).
    """

    def __init__(
        self,
        action_space: List[int],
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.001,
    ):
        # learning hyperparameters
        self.alpha: float = alpha
        self.gamma: float = gamma
        self.epsilon_start: float = epsilon_start
        self.epsilon_min: float = epsilon_min
        self.epsilon_decay: float = epsilon_decay

        # available actions
        self.action_space: List[int] = action_space

        # Q-table: (state, action) -> value
        self.q_table: Dict[Tuple[Hashable, int], float] = defaultdict(float)

        # simple time counter for epsilon scheduling
        self.step_count: int = 0

    def _epsilon(self) -> float:
        """Exponential decay epsilon schedule."""
        eps = self.epsilon_start * math.exp(-self.epsilon_decay * self.step_count)
        return max(self.epsilon_min, eps)

    def select_action(self, state: Hashable) -> int:
        """
        Epsilon-greedy policy:
        - with probability epsilon: random action (exploration)
        - otherwise: greedy w.r.t. Q(s,a) (exploitation)
        """
        eps = self._epsilon()
        self.step_count += 1

        # exploration
        if random.random() < eps:
            return random.choice(self.action_space)

        # exploitation
        q_values = [self.q_table[(state, a)] for a in self.action_space]
        max_q = max(q_values)
        # break ties randomly
        best_actions = [a for a, q in zip(self.action_space, q_values) if q == max_q]
        return random.choice(best_actions)

    def update(
        self,
        state: Hashable,
        action: int,
        reward: float,
        next_state: Hashable,
        terminated: bool,
    ) -> float:
        """
        Q-learning update:

        Q(s,a) ← Q(s,a) + α [ r + γ max_a' Q(s',a') − Q(s,a) ]

        Returns:
            td_error: the temporal-difference error (reward prediction error).
        """
        current_q = self.q_table[(state, action)]

        if terminated:
            target = reward
        else:
            next_q_vals = [self.q_table[(next_state, a)] for a in self.action_space]
            target = reward + self.gamma * max(next_q_vals)

        td_error = target - current_q
        self.q_table[(state, action)] = current_q + self.alpha * td_error

        return td_error

    def current_epsilon(self) -> float:
        """Expose current epsilon (for logging)."""
        return self._epsilon()
