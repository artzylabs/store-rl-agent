RL Fundamentals Lab — Q-Learning (Sutton & Barto Ch. 1–3)

A clean, minimal reinforcement-learning lab implementing:

Multi-Armed Bandits (Chapter 2)

Tabular Gridworld MDP (Chapter 3)

Q-Learning + ε-greedy exploration

Designed as a Week-5 study module to master RL foundations before moving to larger environments.

❖ What’s Inside
1. k-Armed Bandit Environment (envs/bandit_env.py)

A stateless Bernoulli bandit used to learn:

action-value estimates

exploration vs. exploitation

ε-greedy schedules

reward prediction error (TD target − old estimate)

Perfect for Chapter 2 intuition.

2. Gridworld MDP (envs/grid_store_env.py)

A simple finite Markov Decision Process:

state = (x, y)

actions = up, right, down, left

terminal “store” states give reward

per-step cost encourages efficient policies

Used to study:

value functions

action-value functions Q(s,a)

Bellman optimality

TD learning

3. Tabular Q-Learning Agent (rl/tabular_q_agent.py)

Implements:

Q(s,a) table

decaying ε-greedy policy

TD update

returns TD error (RPE) each step

Simple, readable, and exactly what you need for RL fundamentals.

4. Training Script (train.py)

Run either environment:

# Gridworld MDP
python train.py --env GRID --episodes 500

# Multi-Armed Bandit
python train.py --env BANDIT --episodes 500


Outputs:

per-episode reward

avg |TD error|

epsilon values

number of steps

Saved to results.csv (ignored by git).

❖ Installation
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt


Requires Python 3.9+.

❖ Repository Structure
envs/
  bandit_env.py         # Chapter 2: k-armed bandit
  grid_store_env.py     # Chapter 3: Gridworld MDP
rl/
  tabular_q_agent.py    # Tabular Q-learning
train.py                # Unified training runner
.gitignore              # Clean ignore list
README.md
requirements.txt
LICENSE