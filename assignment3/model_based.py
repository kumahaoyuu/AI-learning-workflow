"""Empirical model learning and synchronous value iteration (standard library).

Only supplied transition tuples are used. No simulator internals are imported.
The empirical continuation kernel also records ``done`` so an ended episode
never bootstraps, including when a reset can return the same state label.
"""


class ModelBasedAgent:
    def __init__(self, states, actions, gamma: float = 0.9, seed=None):
        self.states = list(states)
        supplied_actions = list(actions)
        if not self.states or not supplied_actions:
            raise ValueError("states and actions must be nonempty")
        if len(set(self.states)) != len(self.states) or len(set(supplied_actions)) != len(supplied_actions):
            raise ValueError("state and action names must be unique")
        if not 0 <= gamma < 1:
            raise ValueError("gamma must be in [0, 1)")
        # Course priority for ties; other domains retain their supplied order.
        priority = [a for a in ("w", "g", "i1", "i2") if a in supplied_actions]
        self.actions = priority + [a for a in supplied_actions if a not in priority]
        self.gamma = float(gamma)
        self.seed = seed
        self._reset_model()

    def _reset_model(self):
        self.counts = {(s, a): 0 for s in self.states for a in self.actions}
        self.transition_counts = {
            (s, a): {ns: 0 for ns in self.states}
            for s in self.states for a in self.actions
        }
        self._continuing_counts = {
            pair: {ns: 0 for ns in self.states} for pair in self.counts
        }
        self._reward_sums = {pair: 0.0 for pair in self.counts}
        n = len(self.states)
        self._p = {pair: {ns: 1.0 / n for ns in self.states} for pair in self.counts}
        self._r = {pair: 0.0 for pair in self.counts}
        # The prior is uniform over next states, with zero continuation on
        # entering the publicly specified failure state B1.
        self._continuation = {
            pair: {ns: (0.0 if ns == "B1" else 1.0 / n) for ns in self.states}
            for pair in self.counts
        }
        self._v = {s: 0.0 for s in self.states}
        self.iterations = 0
        self.last_delta = 0.0
        self.bellman_residual = 0.0
        self.converged = False

    def learn_model(self, episodes: list):
        """Fit afresh: empirical frequencies, mean rewards, and done masks.

        An unseen (s,a) has uniform P and R=0 as required. A repeated call
        refits the model rather than silently adding a second copy of data.
        """
        self._reset_model()
        for episode in episodes:
            for state, action, reward, next_state, done in episode:
                pair = (state, action)
                if pair not in self.counts or next_state not in self._v:
                    raise ValueError("transition has an unknown state or action")
                self.counts[pair] += 1
                self.transition_counts[pair][next_state] += 1
                self._reward_sums[pair] += float(reward)
                if not done:
                    self._continuing_counts[pair][next_state] += 1
        for pair, count in self.counts.items():
            if count:
                self._p[pair] = {
                    ns: self.transition_counts[pair][ns] / count for ns in self.states
                }
                self._r[pair] = self._reward_sums[pair] / count
                self._continuation[pair] = {
                    ns: self._continuing_counts[pair][ns] / count for ns in self.states
                }

    def _action_value(self, state, action, values):
        pair = (state, action)
        return float(self._r[pair] + self.gamma * sum(
            prob * values[ns] for ns, prob in self._continuation[pair].items()
        ))

    def run_value_iteration(self, theta: float = 1e-4, max_iterations: int = 1000):
        """Use a separate old/new table for every synchronous Bellman sweep.

        Q = R_hat + gamma * sum(P_hat(s',done=False | s,a) * V(s')).
        The done mask is the episodic form of the assignment's Bellman rule.
        """
        if theta <= 0 or max_iterations < 1:
            raise ValueError("theta and max_iterations must be positive")
        self.iterations = 0
        self.converged = False
        for iteration in range(max_iterations):
            old_values = self._v.copy()
            new_values = {
                s: max(self._action_value(s, a, old_values) for a in self.actions)
                for s in self.states
            }
            self.last_delta = max(abs(new_values[s] - old_values[s]) for s in self.states)
            self._v = new_values
            self.iterations = iteration + 1
            if self.last_delta < theta:
                self.converged = True
                break
        self.bellman_residual = max(
            abs(max(self._action_value(s, a, self._v) for a in self.actions) - self._v[s])
            for s in self.states
        )

    def get_transition(self, state, action) -> dict:
        return self._p[(state, action)].copy()

    def get_reward(self, state, action) -> float:
        return float(self._r[(state, action)])

    def get_value(self, state) -> float:
        return float(self._v[state])

    def get_policy(self, state):
        # Python max retains the first action on exact equality.
        return max(self.actions, key=lambda a: self._action_value(state, a, self._v))

    def get_action_value(self, state, action) -> float:
        """Diagnostic accessor for explaining policy margins in the report."""
        return self._action_value(state, action, self._v)
