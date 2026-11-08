"""Tabular Q-Learning, plus explicit helpers for the separate online experiment."""

import random


class QLearningAgent:
    def __init__(self, states, actions, gamma: float = 0.9, alpha: float = 0.5,
                 epsilon: float = 0.3, epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.05, seed=None):
        self.states = list(states)
        supplied_actions = list(actions)
        if not self.states or not supplied_actions:
            raise ValueError("states and actions must be nonempty")
        if len(set(self.states)) != len(self.states) or len(set(supplied_actions)) != len(supplied_actions):
            raise ValueError("state and action names must be unique")
        if not 0 <= gamma < 1 or not 0 < alpha <= 1:
            raise ValueError("require gamma in [0,1) and alpha in (0,1]")
        if not 0 <= epsilon_min <= epsilon <= 1 or not 0 < epsilon_decay <= 1:
            raise ValueError("invalid exploration parameters")
        priority = [a for a in ("w", "g", "i1", "i2") if a in supplied_actions]
        self.actions = priority + [a for a in supplied_actions if a not in priority]
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon_min = float(epsilon_min)
        self.rng = random.Random(seed)
        self.q = {s: {a: 0.0 for a in self.actions} for s in self.states}
        self.update_count = 0

    def learn(self, episodes: list, mode: str = "fixed"):
        """Exactly one ordered pass; mode has no effect on offline learning.

        This method calls update() once per tuple. It neither samples actions
        nor changes epsilon, and may be called again to consume a new batch.
        """
        for episode in episodes:
            for state, action, reward, next_state, done in episode:
                self.update(state, action, reward, next_state, done)

    def update(self, state, action, reward, next_state, done: bool):
        old = self.q[state][action]
        target = float(reward)
        if not done:
            target += self.gamma * max(self.q[next_state].values())
        self.q[state][action] = float((1.0 - self.alpha) * old + self.alpha * target)
        self.update_count += 1

    def get_q_value(self, state, action) -> float:
        return float(self.q[state][action])

    def get_policy(self, state):
        row = self.q[state]
        return max(self.actions, key=row.__getitem__)

    def select_action(self, state):
        """Epsilon-greedy exploration; used only by the online experiment."""
        if self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)
        return self.get_policy(state)

    def decay_exploration(self):
        """Call once after each online episode, never during offline learn()."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
