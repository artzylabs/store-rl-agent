# envs/bandit_env.py

import random
from typing import List, Tuple, Dict


class BernoulliBanditEnv:
    """
    k-armed Bernoulli bandit.

    - State is constant (0): nonassociative problem.
    - Each arm a has probability p_a of giving reward 1.0.
    """

    def __init__(self, arm_probabilities: List[float]):
        self.arms = arm_probabilities
        self.k = len(arm_probabilities)

    def reset(self) -> int:
        """Stateless bandit: always returns the same dummy state."""
        return 0

    def step(self, action: int) -> Tuple[int, float, bool, Dict]:
        """Pull an arm and return (state, reward, terminated, info)."""
        p = self.arms[action]
        reward = 1.0 if random.random() < p else 0.0
        # continuing task
        return 0, reward, False, {}
