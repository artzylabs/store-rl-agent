#!/usr/bin/env python3
"""
bandit_game.py
================

This module implements a simple reinforcement-learning experiment in which an
agent navigates a two‑dimensional gridworld filled with grocery stores. Each
store offers multi‑attribute rewards for items such as bread, milk and eggs,
but also imposes a penalty based on its level of dirtiness. The agent learns
via a Q‑learning algorithm with epsilon‑greedy exploration and decaying
exploration rate. Results such as the average reward prediction error (RPE)
per episode and the learned Q‑table can optionally be saved to disk for
post‑analysis.

The simulation uses `pygame` for a lightweight visualisation of the grid and
`matplotlib` for plotting the learning curve at the end of training. 
License: MIT
"""

from __future__ import annotations

import csv
import pickle
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Third‑party imports with basic error handling
#
try:
    import pygame  # type: ignore
except ImportError as exc:  # pragma: no cover - runtime dependency
    print("Error: pygame is required to run this simulation.\n"
          "You can install it with `pip install pygame`.", file=sys.stderr)
    raise SystemExit(1) from exc

try:
    import matplotlib.pyplot as plt  # type: ignore
except ImportError as exc:  # pragma: no cover - runtime dependency
    print("Error: matplotlib is required for plotting results.\n"
          "You can install it with `pip install matplotlib`.", file=sys.stderr)
    raise SystemExit(1) from exc


# Debug printing of store stats (off by default)
DEBUG_PRINT_STORES = False


@dataclass
class Config:
    """Configuration parameters for training, exploration and the environment."""

    # Training parameters
    episodes: int = 730
    max_steps_per_episode: int = 100
    alpha: float = 0.1
    gamma: float = 0.9

    # Exploration parameters
    epsilon_start: float = 0.9
    epsilon_min: float = 0.05
    epsilon_decay_rate: float = 0.005

    # Environment parameters
    grid_w: int = 20
    grid_h: int = 15
    cell_size: int = 40
    dirt_penalty_scale: float = 2.0
    n_stores: int = 5

    # Visual parameters
    bg_color: Tuple[int, int, int] = (30, 30, 30)
    heatmap_color: Tuple[int, int, int] = (255, 0, 0)
    grid_line_color: Tuple[int, int, int] = (50, 50, 50)
    store_color: Tuple[int, int, int] = (0, 150, 255)
    agent_color: Tuple[int, int, int] = (255, 200, 0)
    text_color: Tuple[int, int, int] = (200, 200, 200)
    highlight_color: Tuple[int, int, int] = (255, 255, 0)

    @property
    def screen_width(self) -> int:
        return self.grid_w * self.cell_size

    @property
    def screen_height(self) -> int:
        return self.grid_h * self.cell_size

    @property
    def start_pos(self) -> Tuple[int, int]:
        """Return a sensible starting position near the bottom centre of the grid."""
        return (self.grid_w // 2, self.grid_h - 2)


@dataclass
class Store:
    """Represent a store with a position, per‑product mean rewards and dirt level."""

    position: Tuple[int, int]
    product_means: List[float]
    dirt_level: float

    def sample_reward(self) -> float:
        """Return a sampled total reward for visiting this store.

        Each product reward is sampled from a Gaussian around its mean and
        clipped to the interval [0, 1]. The total reward is penalised by the
        dirt level scaled by a configurable constant.

        """
        product_rewards = [max(0.0, min(1.0, random.gauss(mu, 0.05)))
                           for mu in self.product_means]
        return sum(product_rewards)


class QLearningAgent:
    """A simple Q‑learning agent for navigating a gridworld to find good stores."""

    def __init__(self, config: Config, stores: List[Store]) -> None:
        self.config = config
        self.stores = stores
        # Q‑table mapping (state, action) -> value
        self.Q: Dict[Tuple[Tuple[int, int], str], float] = {}
        # Actions and their associated movement deltas
        self.actions = ['UP', 'DOWN', 'LEFT', 'RIGHT']
        self.action_deltas: Dict[str, Tuple[int, int]] = {
            'UP': (0, -1),
            'DOWN': (0, 1),
            'LEFT': (-1, 0),
            'RIGHT': (1, 0),
        }

    def get_Q(self, state: Tuple[int, int], action: str) -> float:
        """Return the Q‑value for a given state–action pair, defaulting to zero."""
        return self.Q.get((state, action), 0.0)

    def choose_action(self, state: Tuple[int, int], epsilon: float) -> str:
        """Select an action via epsilon‑greedy strategy."""
        if random.random() < epsilon:
            return random.choice(self.actions)
        # Exploit: choose the action with the highest Q value
        q_values = [self.get_Q(state, a) for a in self.actions]
        max_q = max(q_values)
        best_actions = [a for a, q in zip(self.actions, q_values) if q == max_q]
        return random.choice(best_actions)

    def move(self, pos: Tuple[int, int], action: str) -> Tuple[int, int]:
        """Compute the next grid position after taking the given action."""
        dx, dy = self.action_deltas[action]
        new_x = max(0, min(self.config.grid_w - 1, pos[0] + dx))
        new_y = max(0, min(self.config.grid_h - 1, pos[1] + dy))
        return (new_x, new_y)

    def find_store_index(self, pos: Tuple[int, int]) -> Optional[int]:
        """Return the index of the store at the given position, if any."""
        for i, store in enumerate(self.stores):
            if pos == store.position:
                return i
        return None

    def get_state_value(self, state: Tuple[int, int]) -> float:
        """Return the maximum Q‑value over all actions in the given state."""
        return max([self.get_Q(state, a) for a in self.actions], default=0.0)

    def update_Q(self, state: Tuple[int, int], action: str,
                 reward: float, next_state: Tuple[int, int]) -> float:
        """Perform the Q‑learning update and return the resulting RPE (reward prediction error)."""
        old_q = self.get_Q(state, action)
        max_next_q = max([self.get_Q(next_state, a) for a in self.actions], default=0.0)
        # Compute RPE
        rpe = reward + self.config.gamma * max_next_q - old_q
        # Update the Q table
        new_q = old_q + self.config.alpha * rpe
        self.Q[(state, action)] = new_q
        return abs(rpe)


def initialize_stores(config: Config) -> List[Store]:
    """Create a list of stores with random locations, rewards and dirt levels."""
    locations = []
    # Ensure stores do not overlap and are within bounds
    while len(locations) < config.n_stores:
        candidate = (random.randint(2, config.grid_w - 3), random.randint(2, config.grid_h - 3))
        if candidate not in locations:
            locations.append(candidate)
    stores: List[Store] = []
    for pos in locations:
        means = [random.uniform(0.2, 0.8) for _ in range(3)]  # bread, milk, eggs
        dirt = random.uniform(0.0, 1.0)
        stores.append(Store(position=pos, product_means=means, dirt_level=dirt))
    # Print debugging information about stores
    if DEBUG_PRINT_STORES:
        print("Store locations and parameters:")
        for idx, store in enumerate(stores):
            print(f"  Store {idx+1} at {store.position}: Bread={store.product_means[0]:.2f}, Milk={store.product_means[1]:.2f}, Eggs={store.product_means[2]:.2f}, Dirt={store.dirt_level:.2f}")
    return stores


def draw_heatmap(screen: pygame.Surface, agent: QLearningAgent, config: Config) -> None:
    """Draw a heatmap of state values onto the screen."""
    state_values: List[float] = []
    for x in range(config.grid_w):
        for y in range(config.grid_h):
            state_values.append(agent.get_state_value((x, y)))
    if not state_values:
        return
    v_min = min(state_values)
    v_max = max(state_values)
    # Avoid division by zero
    denom = v_max - v_min if v_max != v_min else 1.0
    i = 0
    for x in range(config.grid_w):
        for y in range(config.grid_h):
            intensity = int(255 * (state_values[i] - v_min) / denom)
            colour = (intensity, 0, 0)  # red channel only
            rect = pygame.Rect(x * config.cell_size, y * config.cell_size,
                               config.cell_size, config.cell_size)
            pygame.draw.rect(screen, colour, rect)
            i += 1


def draw_grid_lines(screen: pygame.Surface, config: Config) -> None:
    """Draw the grid lines for visualising cells."""
    for x in range(config.grid_w):
        for y in range(config.grid_h):
            rect = pygame.Rect(x * config.cell_size, y * config.cell_size,
                               config.cell_size, config.cell_size)
            pygame.draw.rect(screen, config.grid_line_color, rect, 1)


def draw_stores(screen: pygame.Surface, stores: List[Store], font: pygame.font.Font, config: Config) -> None:
    """Draw stores and their dirt level annotations."""
    for idx, store in enumerate(stores):
        sx, sy = store.position
        rect = pygame.Rect(sx * config.cell_size, sy * config.cell_size,
                           config.cell_size, config.cell_size)
        pygame.draw.rect(screen, config.store_color, rect)
        label1 = font.render(f"Store {idx+1}", True, (255, 255, 255))
        label2 = font.render(f"Dirt:{store.dirt_level:.2f}", True, (255, 255, 255))
        screen.blit(label1, (sx * config.cell_size + 2, sy * config.cell_size + 5))
        screen.blit(label2, (sx * config.cell_size + 2, sy * config.cell_size + 25))


def draw_agent(screen: pygame.Surface, agent_pos: Tuple[int, int], config: Config) -> None:
    """Draw the agent as a coloured square inside its current grid cell."""
    x, y = agent_pos
    rect = pygame.Rect(x * config.cell_size + 5, y * config.cell_size + 5,
                       config.cell_size - 10, config.cell_size - 10)
    pygame.draw.rect(screen, config.agent_color, rect)


def draw_stats(screen: pygame.Surface, font: pygame.font.Font, episode: int, config: Config,
               episode_reward: float, cumulative_reward: float, epsilon: float,
               avg_rpe: float) -> None:
    """Render textual statistics on top of the screen."""
    lines = [
        f"Episode: {episode}/{config.episodes}",
        f"Episode Reward: {episode_reward:.2f}",
        f"Total Cumulative Reward: {cumulative_reward:.2f}",
        f"Epsilon: {epsilon:.3f}",
        f"Avg RPE: {avg_rpe:.3f}",
    ]
    for idx, text in enumerate(lines):
        label = font.render(text, True, config.text_color)
        screen.blit(label, (10, 10 + idx * 25))


def run_training(agent: QLearningAgent, stores: List[Store], config: Config) -> Tuple[List[float], List[float]]:
    """Train the Q‑learning agent and return per‑episode RPE and reward lists."""
    pygame.init()
    font = pygame.font.SysFont(None, 24)
    screen = pygame.display.set_mode((config.screen_width, config.screen_height))
    pygame.display.set_caption("Q‑Learning Agent Shopping in Stores")
    clock = pygame.time.Clock()

    episode_rpes: List[float] = []
    episode_rewards: List[float] = []
    total_cumulative_reward = 0.0
    running = True
    episode = 1
    while running and episode <= config.episodes:
        # Handle quit events early to allow user to abort
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        # Reset episode state
        agent_pos = config.start_pos
        episode_reward = 0.0
        step = 0
        reached_store = False
        # Decay epsilon linearly or via exponential; here we use exponential decay
        epsilon = max(config.epsilon_min,
                      config.epsilon_start * ((1.0 - config.epsilon_decay_rate) ** (episode - 1)))
        episode_rpe_sum = 0.0
        episode_rpe_count = 0
        while step < config.max_steps_per_episode and not reached_store:
            state = agent_pos
            action = agent.choose_action(state, epsilon)
            next_state = agent.move(state, action)
            # Determine reward
            reward = 0.0
            store_idx = agent.find_store_index(next_state)
            if store_idx is not None:
                # Reward from products
                reward = stores[store_idx].sample_reward()
                # Apply dirt penalty
                dirt_penalty = config.dirt_penalty_scale * stores[store_idx].dirt_level
                reward = max(0.0, reward - dirt_penalty)
                reached_store = True
            # Update reward counters
            episode_reward += reward
            total_cumulative_reward += reward
            # Perform Q‑learning update
            rpe = agent.update_Q(state, action, reward, next_state)
            episode_rpe_sum += rpe
            episode_rpe_count += 1
            # Transition to next state
            agent_pos = next_state
            step += 1
            # Draw environment
            screen.fill(config.bg_color)
            draw_heatmap(screen, agent, config)
            draw_grid_lines(screen, config)
            draw_stores(screen, stores, font, config)
            draw_agent(screen, agent_pos, config)
            # Compute running avg rpe for display
            avg_rpe = (episode_rpe_sum / episode_rpe_count) if episode_rpe_count else 0.0
            draw_stats(screen, font, episode, config, episode_reward,
                       total_cumulative_reward, epsilon, avg_rpe)
            pygame.display.flip()
            clock.tick(30)
        # Episode completed
        avg_rpe = (episode_rpe_sum / episode_rpe_count) if episode_rpe_count else 0.0
        episode_rpes.append(avg_rpe)
        episode_rewards.append(episode_reward)
        episode += 1
    # After training, display final heatmap. Allow the user a short time to view
    # the final state values. If no quit event occurs, automatically close
    # after a few seconds so that automated runs do not hang indefinitely.
    display_start_time = pygame.time.get_ticks()
    display_duration_ms = 3000  # display for 3 seconds
    done = False
    while not done:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                done = True
        # If the display duration has passed, exit automatically
        if pygame.time.get_ticks() - display_start_time > display_duration_ms:
            done = True
        screen.fill(config.bg_color)
        draw_heatmap(screen, agent, config)
        draw_grid_lines(screen, config)
        draw_stores(screen, stores, font, config)
        # Display final text
        final_label = font.render("TRAINING COMPLETE - Final Learned State Values", True, config.highlight_color)
        screen.blit(final_label, (10, 10))
        ep_label = font.render(f"Total Episodes: {config.episodes}", True, config.text_color)
        reward_label = font.render(f"Total Cumulative Reward: {total_cumulative_reward:.2f}", True, config.text_color)
        screen.blit(ep_label, (10, 35))
        screen.blit(reward_label, (10, 60))
        pygame.display.flip()
        clock.tick(30)
    pygame.quit()
    return episode_rpes, episode_rewards


def save_q_table(agent: QLearningAgent, filename: str) -> None:
    """Serialise the Q‑table to a pickle file for later inspection."""
    with open(filename, 'wb') as f:
        pickle.dump(agent.Q, f)
    print(f"Saved Q‑table to {filename}")


def save_results_to_csv(episode_rpes: List[float], episode_rewards: List[float], filename: str) -> None:
    """Write episode statistics to a CSV file."""
    with open(filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Episode', 'Avg_RPE', 'Episode_Reward'])
        for i, (rpe, reward) in enumerate(zip(episode_rpes, episode_rewards), start=1):
            writer.writerow([i, rpe, reward])
    print(f"Saved training results to {filename}")


def plot_learning_curve(episode_rpes: List[float]) -> None:
    """Plot the average RPE per episode using matplotlib."""
    plt.figure()
    plt.plot(range(1, len(episode_rpes) + 1), episode_rpes, marker='o', linestyle='-')
    plt.xlabel('Episode')
    plt.ylabel('Average RPE')
    plt.title('Learning Curve')
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def main() -> None:
    """Entry point for running the reinforcement‑learning simulation."""
    # Create configuration and initialise stores
    config = Config()
    stores = initialize_stores(config)
    # Instantiate agent
    agent = QLearningAgent(config, stores)
    # Run training loop
    episode_rpes, episode_rewards = run_training(agent, stores, config)
    # Save Q‑table and results
    save_q_table(agent, 'q_table.pkl')
    save_results_to_csv(episode_rpes, episode_rewards, 'results.csv')
    # Plot learning curve
    plot_learning_curve(episode_rpes)


if __name__ == '__main__':
    main()