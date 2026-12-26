
import gymnasium as gym
import numpy as np


class GymEnv:
    """A normalized Gymnasium environment wrapper."""

    def __init__(self, name: str, max_steps: int = 1000):
        self.env = gym.make(name)

        # Environment dimensions
        self.n_a = self.env.action_space.n
        self.n_a_ls = [self.n_a]

        self.n_s = self.env.observation_space.shape[0]
        self.n_s_ls = [self.n_s]

        # Agent configuration
        self.agent = "iqld"
        self.T = max_steps
        self.t = 0

        # Observation normalization
        s_min = np.asarray(self.env.observation_space.low, dtype=np.float64)
        s_max = np.asarray(self.env.observation_space.high, dtype=np.float64)

        self.s_mean = (s_min + s_max) / 2
        self.s_scale = (s_max - s_min) / 2

        self.s_scale = np.where(
            np.isfinite(self.s_scale) & (self.s_scale > 0),
            self.s_scale,
            1.0,
        )

    def _scale_observation(self, observation):
        """Normalize observations."""
        observation = np.asarray(observation, dtype=np.float64)
        return (observation - self.s_mean) / self.s_scale

    def reset(self, seed: int | None = None):
        """Reset the environment."""
        self.t = 0

        observation, info = self.env.reset(seed=seed)

        return [self._scale_observation(observation)]

    def step(self, action):
        """Execute one environment transition."""
        observation, reward, terminated, truncated, info = (
            self.env.step(action[0])
        )

        self.t += 1

        # Enforce maximum episode length
        truncated = truncated or self.t >= self.T

        observation = self._scale_observation(observation)
        done = terminated or truncated

        return (
            np.array([observation]),
            np.array([reward]),
            terminated,
            truncated,
            info,
        )

    def seed(self, seed: int | None = None):
        """Set the environment random seed."""
        self.env.reset(seed=seed)

    def terminate(self):
        """Close the environment."""
        self.env.close()
