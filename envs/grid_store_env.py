# envs/grid_store_env.py

import random
from typing import Tuple, Dict, Hashable


class GridStoreEnv:
    """
    Simple gridworld with reward locations ("stores").

    - State: (x, y) coordinates.
    - Actions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT.
    - Reward:
        +10 when reaching a store (episode terminates).
        -0.1 per move (time/effort cost).
    """

    def __init__(self, width: int = 10, height: int = 10, n_stores: int = 2, seed: int | None = None):
        if seed is not None:
            random.seed(seed)

        self.width = width
        self.height = height
        self.n_stores = n_stores

        self.store_locations: set[Tuple[int, int]] = set()
        self.agent_pos: Tuple[int, int] = (0, 0)

        self._init_stores()

    def _init_stores(self) -> None:
        """Randomly place store locations (goal states), avoiding (0,0)."""
        self.store_locations.clear()
        while len(self.store_locations) < self.n_stores:
            loc = (random.randint(0, self.width - 1), random.randint(0, self.height - 1))
            if loc != (0, 0):
                self.store_locations.add(loc)

    def reset(self) -> Hashable:
        """Reset agent to the starting position and return initial state."""
        self.agent_pos = (0, 0)
        return self.agent_pos

    def step(self, action: int) -> Tuple[Hashable, float, bool, Dict]:
        """
        Apply an action and return:
            next_state, reward, terminated, info
        """
        x, y = self.agent_pos

        if action == 0:      # UP
            y = max(0, y - 1)
        elif action == 1:    # RIGHT
            x = min(self.width - 1, x + 1)
        elif action == 2:    # DOWN
            y = min(self.height - 1, y + 1)
        elif action == 3:    # LEFT
            x = max(0, x - 1)

        self.agent_pos = (x, y)
        next_state = self.agent_pos

        if self.agent_pos in self.store_locations:
            reward = 10.0
            terminated = True
        else:
            reward = -0.1
            terminated = False

        return next_state, reward, terminated, {}
