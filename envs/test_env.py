
import gymnasium as gym
import numpy as np


class GymEnv:
    """A normalized Gymnasium environment wrapper."""

    def __init__(self, name: str, max_steps: int = 1000):
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        self.env = gym.make(name)

        #  dimensions
        self.n_a = self.env.action_space.n
        self.n_a_ls = [self.n_a]

        self.n_s = self.env.observation_space.shape[0]
        self.n_s_ls = [self.n_s]

        #  configuration..
        self.agent = "iqld"
        self.T = max_steps
        self.t = 0

        # Precompute 
        low = np.asarray(
            self.env.observation_space.low,
            dtype=np.float64,
        )
        high = np.asarray(
            self.env.observation_space.high,
            dtype=np.float64,
        )

        finite_bounds = np.isfinite(low) & np.isfinite(high)

        self.s_mean = np.where(
            finite_bounds,
            (low + high) / 2.0,
            0.0,
        )

        scale = np.where(
            finite_bounds,
            (high - low) / 2.0,
            1.0,
        )

        valid_scale = np.isfinite(scale) & (scale > 0)

        self.s_inv_scale = np.where(
            valid_scale,
            1.0 / np.where(valid_scale, scale, 1.0),
            1.0,
        )

    def _scale_observation(self, observation):
        """Normalize observations."""
        observation = np.asarray(observation, dtype=np.float64)

        return (observation - self.s_mean) * self.s_inv_scale

    def reset(self, seed: int | None = None):
        """Reset the environment."""
        self.t = 0

        observation, info = self.env.reset(seed=seed)

        return [
            self._scale_observation(observation)
        ]

    def step(self, action):
        """Execute one environment transition."""
        observation, reward, terminated, truncated, info = (
            self.env.step(action[0])
        )

        self.t += 1

        terminated = bool(terminated)
        truncated = bool(truncated or self.t >= self.T)

        observation = self._scale_observation(observation)

        return (
            observation[None, :],
            np.asarray([reward]),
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
