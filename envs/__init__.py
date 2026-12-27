
"""
Real-world traffic network environment and signal controller.

Author: Tianshu Chu

Description:
    Defines the traffic network topology, signal phases,
    optimized greedy traffic signal controller, and SUMO-based
    simulation environment.
"""

from __future__ import annotations

import configparser
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from envs.env import PhaseMap, PhaseSet, TrafficSimulator
from real_net.data.build_file import gen_rou_file


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

STATE_NAMES = ["wave"]

# Keep your original NODES dictionary here.
# Keep your original PHASES dictionary here.


# ---------------------------------------------------------------------
# Traffic signal phase mapping
# ---------------------------------------------------------------------

class RealNetPhase(PhaseMap):
    """Traffic signal phase mapping for the real-world network."""

    def __init__(self) -> None:
        self.phases = {
            phase_id: PhaseSet(phases)
            for phase_id, phases in PHASES.items()
        }


# ---------------------------------------------------------------------
# Optimized greedy traffic signal controller
# ---------------------------------------------------------------------

class RealNetController:
    """
    Greedy traffic signal controller based on incoming traffic waves.

    Lane indices are precomputed during initialization to avoid
    repeated searches during simulation.
    """

    def __init__(
        self,
        node_names: list[str],
        nodes: dict[str, Any],
    ) -> None:

        self.name = "greedy"
        self.node_names = list(node_names)
        self.nodes = nodes

        # Precompute incoming lane indices for every phase.
        self._phase_indices = {}

        for node_name in self.node_names:

            if node_name not in NODES:
                raise KeyError(
                    f"Unknown network intersection: {node_name}"
                )

            if node_name not in nodes:
                raise KeyError(
                    f"Missing node object: {node_name}"
                )

            phase_id = NODES[node_name][0]
            node = nodes[node_name]

            phases = PHASES[phase_id]

            lane_indices = {
                lane: index
                for index, lane in enumerate(node.ilds_in)
            }

            node_phase_indices = []

            for phase in phases:

                if len(phase) != len(node.lanes_in):
                    raise ValueError(
                        f"Phase length mismatch at {node_name}: "
                        f"expected {len(node.lanes_in)}, "
                        f"received {len(phase)}."
                    )

                visited = set()
                indices = []

                for signal, lane in zip(phase, node.lanes_in):

                    if signal != "G" or lane in visited:
                        continue

                    try:
                        index = lane_indices[lane]
                    except KeyError:
                        raise ValueError(
                            f"Incoming lane {lane!r} at "
                            f"{node_name!r} is missing from ilds_in."
                        ) from None

                    indices.append(index)
                    visited.add(lane)

                node_phase_indices.append(
                    np.asarray(indices, dtype=np.intp)
                )

            self._phase_indices[node_name] = tuple(
                node_phase_indices
            )

    def greedy(
        self,
        observation: np.ndarray,
        node_name: str,
    ) -> int:
        """
        Select the phase with the highest incoming traffic wave.

        Each incoming lane contributes at most once per phase.
        """

        observation = np.asarray(observation)

        phase_indices = self._phase_indices[node_name]

        flows = np.empty(
            len(phase_indices),
            dtype=np.float64,
        )

        for index, lane_indices in enumerate(phase_indices):

            flows[index] = np.sum(
                observation[lane_indices],
                dtype=np.float64,
            )

        return int(np.argmax(flows))

    def forward(
        self,
        observations: list[np.ndarray],
    ) -> list[int]:
        """Generate traffic signal actions for all intersections."""

        if len(observations) != len(self.node_names):
            raise ValueError(
                f"Expected {len(self.node_names)} observations, "
                f"received {len(observations)}."
            )

        return [
            self.greedy(observation, node_name)
            for observation, node_name in zip(
                observations,
                self.node_names,
            )
        ]


# ---------------------------------------------------------------------
# Real-world traffic simulation environment
# ---------------------------------------------------------------------

class RealNetEnv(TrafficSimulator):
    """SUMO simulation environment for the real-world traffic network."""

    def __init__(
        self,
        config,
        port: int = 0,
        output_path: str | Path = "",
        is_record: bool = False,
        record_stat: bool = False,
    ) -> None:

        self.flow_rate = config.getint("flow_rate")

        super().__init__(
            config,
            str(output_path),
            is_record,
            record_stat,
            port=port,
        )

    def _get_node_phase_id(
        self,
        node_name: str,
    ) -> str:
        """Return the traffic signal phase ID."""

        return self.phase_node_map[node_name]

    def _init_neighbor_map(self) -> dict:
        """Initialize network adjacency mapping."""

        return {
            node_name: neighbors
            for node_name, (_, neighbors) in NODES.items()
        }

    def _init_map(self) -> None:
        """Initialize network topology and signal mappings."""

        self.neighbor_map = self._init_neighbor_map()

        self.phase_map = RealNetPhase()

        self.phase_node_map = {
            node_name: phase_id
            for node_name, (phase_id, _) in NODES.items()
        }

        self.state_names = STATE_NAMES

    def _init_sim_config(
        self,
        seed: int,
    ):
        """Generate SUMO route configuration."""

        return gen_rou_file(
            self.data_path,
            self.flow_rate,
            seed=seed,
            thread=self.sim_thread,
        )

    def plot_stat(
        self,
        rewards: np.ndarray,
    ) -> None:
        """Plot and save empirical cumulative distributions."""

        self.state_stat["reward"] = np.asarray(rewards)

        output_dir = Path(self.output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        for name, data in self.state_stat.items():

            data = np.asarray(data)

            if data.size == 0:
                logging.warning(
                    "Skipping empty statistical data: %s",
                    name,
                )
                continue

            fig, ax = plt.subplots(figsize=(8, 6))

            plot_cdf(
                data,
                ax=ax,
                label=name,
            )

            ax.set_xlabel(name)
            ax.set_ylabel("Cumulative probability")
            ax.grid(alpha=0.3)
            ax.legend()

            fig.tight_layout()

            output_file = (
                output_dir / f"{self.name}_{name}.png"
            )

            fig.savefig(
                output_file,
                dpi=300,
                bbox_inches="tight",
            )

            plt.close(fig)

            logging.info(
                "Saved statistical plot: %s",
                output_file,
            )


# ---------------------------------------------------------------------
# Statistical visualization
# ---------------------------------------------------------------------

def plot_cdf(
    data: np.ndarray,
    color: str = "b",
    label: str | None = None,
    ax=None,
):
    """Plot the empirical cumulative distribution function."""

    data = np.asarray(data).ravel()

    if data.size == 0:
        return ax

    if ax is None:
        _, ax = plt.subplots()

    sorted_data = np.sort(data)

    y_values = (
        np.arange(1, data.size + 1) / data.size
    )

    ax.plot(
        sorted_data,
        y_values,
        color=color,
        label=label,
    )

    return ax


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------

def evaluate(
    env: RealNetEnv,
    controller: RealNetController,
    test_seeds: list[int],
) -> np.ndarray:
    """Evaluate the greedy controller over multiple episodes."""

    rewards = []

    for episode in range(len(test_seeds)):

        observation = env.reset(test_ind=episode)

        episode_rewards = []
        episode_steps = 0

        while True:

            actions = controller.forward(observation)

            (
                next_observation,
                reward,
                done,
                global_reward,
            ) = env.step(actions)

            reward = np.asarray(reward).reshape(-1)

            episode_rewards.extend(reward.tolist())

            episode_steps += 1

            if done:
                break

            observation = next_observation

        rewards.extend(episode_rewards)

        logging.info(
            "Episode %d/%d | Steps: %d | "
            "Average reward: %.4f",
            episode + 1,
            len(test_seeds),
            episode_steps,
            np.mean(episode_rewards)
            if episode_rewards else 0.0,
        )

    return np.asarray(rewards)


# ---------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------

def main() -> None:
    """Run real-world traffic network evaluation."""

    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(message)s",
        level=logging.INFO,
    )

    # Configuration
    config_path = Path("./config/config_test_real.ini")

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    config = configparser.ConfigParser()
    config.read(config_path)

    if "ENV_CONFIG" not in config:
        raise KeyError(
            "Missing ENV_CONFIG section in configuration."
        )

    # Output directory
    output_dir = Path("./output_result")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Evaluation seeds
    test_seeds = list(
        range(10000, 100001, 10000)
    )

    env = RealNetEnv(
        config["ENV_CONFIG"],
        port=2,
        output_path=str(output_dir) + "/",
        is_record=True,
        record_stat=True,
    )

    try:

        env.train_mode = False

        controller = RealNetController(
            env.node_names,
            env.nodes,
        )

        logging.info(
            "Starting evaluation with %d episodes.",
            len(test_seeds),
        )

        # Initialize evaluation seeds
        env.init_test_seeds(test_seeds)

        # Run evaluation
        rewards = evaluate(
            env,
            controller,
            test_seeds,
        )

        # Save statistical results
        env.plot_stat(rewards)

        logging.info(
            "Evaluation completed. "
            "Mean reward: %.4f | Total transitions: %d",
            np.mean(rewards) if rewards.size else 0.0,
            rewards.size,
        )

    finally:

        # Always release simulation resources.
        env.terminate()

    # Collect generated simulation results.
    env.collect_tripinfo()
    env.output_data()

    logging.info("Simulation results successfully collected.")


if __name__ == "__main__":
    main()
