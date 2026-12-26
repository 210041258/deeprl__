
"""
Real-world traffic network environment and signal controller.

Author: Tianshu Chu
Description:
    Defines the traffic network topology, traffic signal phases,
    greedy traffic signal controller, and SUMO-based simulation
    environment for real-world traffic networks.
"""

from __future__ import annotations

import configparser
import logging
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from envs.env import PhaseMap, PhaseSet, TrafficSimulator
from real_net.data.build_file import gen_rou_file


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

STATE_NAMES = ["wave"]

# Network topology:
# node_id: (phase_id, neighboring_nodes)
NODES = {
    "10026": ("6.0", ["9431", "9561", "cluster_9563_9597", "9531"]),
    "8794": ("4.0", ["cluster_8985_9609", "9837", "9058", "cluster_9563_9597"]),
    "8940": ("2.1", ["9007", "9429"]),
    "8996": ("2.2", ["cluster_9389_9689", "9713"]),
    "9007": ("2.3", ["9309", "8940"]),
    "9058": ("4.0", ["cluster_8985_9609", "8794", "joinedS_0"]),
    "9153": ("2.0", ["9643"]),
    "9309": ("4.0", ["9466", "9007", "cluster_9043_9052"]),
    "9413": ("2.3", ["9721", "9837"]),
    "9429": ("5.0", ["cluster_9043_9052", "joinedS_1", "8940"]),
    "9431": ("2.4", ["9721", "9884", "9561", "10026"]),
    "9433": ("2.5", ["joinedS_1"]),
    "9466": ("4.0", ["9309", "joinedS_0", "cluster_9043_9052"]),
    "9480": ("2.3", ["8996", "9713"]),
    "9531": ("2.6", ["joinedS_1", "10026"]),
    "9561": ("4.0", ["cluster_9389_9689", "10026", "9431", "9884"]),
    "9643": ("2.3", ["9153"]),
    "9713": ("3.0", ["9721", "9884", "8996"]),
    "9721": ("6.0", ["9431", "9713", "9413"]),
    "9837": ("3.1", ["9413", "8794", "cluster_8985_9609"]),
    "9884": ("2.7", ["9713", "9431", "cluster_9389_9689", "9561"]),
    "cluster_8751_9630": ("4.0", ["cluster_9389_9689"]),
    "cluster_8985_9609": ("4.0", ["9837", "8794", "9058"]),
    "cluster_9043_9052": (
        "4.1",
        ["cluster_9563_9597", "9466", "9309", "10026", "joinedS_1"],
    ),
    "cluster_9389_9689": (
        "4.0",
        ["9884", "9561", "cluster_8751_9630", "8996"],
    ),
    "cluster_9563_9597": (
        "4.2",
        ["10026", "8794", "joinedS_0", "cluster_9043_9052"],
    ),
    "joinedS_0": ("6.1", ["9058", "cluster_9563_9597", "9466"]),
    "joinedS_1": ("3.2", ["9531", "9429"]),
}


# Traffic signal phase definitions.
PHASES = {
    "4.0": [
        "GGgrrrGGgrrr",
        "rrrGGgrrrGGg",
        "rrGrrrrrGrrr",
        "rrrrrGrrrrrG",
    ],
    "4.1": [
        "GGgrrGGGrrr",
        "rrGrrrrrrrr",
        "rrrGgrrrGGg",
        "rrrrGrrrrrG",
    ],
    "4.2": [
        "GGGGrrrrrrrr",
        "GGggrrGGggrr",
        "rrrGGGGrrrrr",
        "grrGGggrrGGg",
    ],
    "2.0": ["GGrrr", "ggGGG"],
    "2.1": ["GGGrrr", "rrGGGg"],
    "2.2": ["Grr", "gGG"],
    "2.3": ["GGGgrr", "GrrrGG"],
    "2.4": ["GGGGrr", "rrrrGG"],
    "2.5": ["Gg", "rG"],
    "2.6": ["GGGg", "rrrG"],
    "2.7": ["GGg", "rrG"],
    "3.0": ["GGgrrrGGg", "rrGrrrrrG", "rrrGGGGrr"],
    "3.1": ["GgrrGG", "rGrrrr", "rrGGGr"],
    "3.2": ["GGGGrrrGG", "rrrrGGGGr", "GGGGrrGGr"],
    "5.0": [
        "GGGGgrrrrGGGggrrrr",
        "grrrGrrrrgrrGGrrrr",
        "GGGGGrrrrrrrrrrrrr",
        "rrrrrrrrrGGGGGrrrr",
        "rrrrrGGggrrrrrggGg",
    ],
    "6.0": [
        "GGGgrrrGGGgrrr",
        "rrrGrrrrrrGrrr",
        "GGGGrrrrrrrrrr",
        "rrrrrrrrrrGGGG",
        "rrrrGGgrrrrGGg",
        "rrrrrrGrrrrrrG",
    ],
    "6.1": [
        "GGgrrGGGrrrGGGgrrrGGGg",
        "rrGrrrrrrrrrrrGrrrrrrG",
        "GGGrrrrrGGgrrrrGGgrrrr",
        "GGGrrrrrrrGrrrrrrGrrrr",
        "rrrGGGrrrrrrrrrrrrGGGG",
        "rrrGGGrrrrrGGGgrrrGGGg",
    ],
}


# ---------------------------------------------------------------------
# Traffic signal phase mapping
# ---------------------------------------------------------------------

class RealNetPhase(PhaseMap):
    """Traffic signal phase mapping for the real-world network."""

    def __init__(self):
        self.phases = {
            phase_id: PhaseSet(phase_list)
            for phase_id, phase_list in PHASES.items()
        }


# ---------------------------------------------------------------------
# Greedy traffic signal controller
# ---------------------------------------------------------------------

class RealNetController:
    """Greedy traffic signal controller based on incoming traffic waves."""

    def __init__(self, node_names, nodes):
        self.name = "greedy"
        self.node_names = node_names
        self.nodes = nodes

    def forward(self, observations):
        """Generate actions for all traffic signal intersections."""
        return [
            self.greedy(observation, node_name)
            for observation, node_name in zip(
                observations, self.node_names
            )
        ]

    def greedy(self, observation, node_name):
        """
        Select the phase with the highest incoming traffic flow.

        Each incoming lane is counted only once per phase.
        """
        phase_id = NODES[node_name][0]
        phases = PHASES[phase_id]
        node = self.nodes[node_name]

        flows = []

        for phase in phases:
            wave = 0.0
            visited_lanes = set()

            for index, signal in enumerate(phase):
                if signal != "G":
                    continue

                lane = node.lanes_in[index]

                if lane in visited_lanes:
                    continue

                lane_index = node.ilds_in.index(lane)
                wave += observation[lane_index]

                visited_lanes.add(lane)

            flows.append(wave)

        return int(np.argmax(flows))


# ---------------------------------------------------------------------
# Real-world traffic simulation environment
# ---------------------------------------------------------------------

class RealNetEnv(TrafficSimulator):
    """Simulation environment for the real-world traffic network."""

    def __init__(
        self,
        config,
        port=0,
        output_path="",
        is_record=False,
        record_stat=False,
    ):
        self.flow_rate = config.getint("flow_rate")

        super().__init__(
            config,
            output_path,
            is_record,
            record_stat,
            port=port,
        )

    def _get_node_phase_id(self, node_name):
        """Return the traffic signal phase ID of a node."""
        return self.phase_node_map[node_name]

    def _init_neighbor_map(self):
        """Initialize the network adjacency mapping."""
        return {
            node_name: neighbors
            for node_name, (_, neighbors) in NODES.items()
        }

    def _init_map(self):
        """Initialize network topology and traffic signal mappings."""
        self.neighbor_map = self._init_neighbor_map()
        self.phase_map = RealNetPhase()

        self.phase_node_map = {
            node_name: phase_id
            for node_name, (phase_id, _) in NODES.items()
        }

        self.state_names = STATE_NAMES

    def _init_sim_config(self, seed):
        """Generate simulation route configuration."""
        return gen_rou_file(
            self.data_path,
            self.flow_rate,
            seed=seed,
            thread=self.sim_thread,
        )

    def plot_stat(self, rewards):
        """Plot and save cumulative distribution statistics."""
        self.state_stat["reward"] = rewards

        output_dir = Path(self.output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        for name, data in self.state_stat.items():
            fig, ax = plt.subplots(figsize=(8, 6))

            plot_cdf(data, ax=ax)

            ax.set_xlabel(name)
            ax.set_ylabel("Cumulative probability")
            ax.grid(alpha=0.3)

            fig.tight_layout()

            output_file = output_dir / f"{self.name}_{name}.png"
            fig.savefig(output_file, dpi=300, bbox_inches="tight")

            plt.close(fig)


# ---------------------------------------------------------------------
# Statistical visualization
# ---------------------------------------------------------------------

def plot_cdf(data, color="b", label=None, ax=None):
    """Plot the empirical cumulative distribution function."""
    data = np.asarray(data)

    if data.size == 0:
        return

    sorted_data = np.sort(data)

    # Empirical CDF
    y_values = np.arange(1, len(sorted_data) + 1) / len(sorted_data)

    if ax is None:
        ax = plt.gca()

    ax.plot(sorted_data, y_values, color=color, label=label)


# ---------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------

def main():
    """Run the real-world traffic network simulation."""

    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(message)s",
        level=logging.INFO,
    )

    # Load simulation configuration
    config = configparser.ConfigParser()
    config.read("./config/config_test_real.ini")

    if "ENV_CONFIG" not in config:
        raise KeyError("Missing ENV_CONFIG section in configuration file.")

    output_dir = Path("./output_result")
    output_dir.mkdir(parents=True, exist_ok=True)

    env = RealNetEnv(
        config["ENV_CONFIG"],
        port=2,
        output_path=str(output_dir) + os_separator(),
        is_record=True,
        record_stat=True,
    )

    try:
        env.train_mode = False

        time.sleep(1)

        controller = RealNetController(
            env.node_names,
            env.nodes,
        )

        # Initialize evaluation seeds
        test_seeds = list(range(10000, 100001, 10000))
        env.init_test_seeds(test_seeds)

        rewards = []

        # Run evaluation episodes
        for episode in range(10):
            observation = env.reset(test_ind=episode)

            global_rewards = []
            current_step = 0

            while True:
                (
                    next_observation,
                    reward,
                    done,
                    global_reward,
                ) = env.step(controller.forward(observation))

                global_rewards.append(global_reward)
                rewards.extend(reward)

                current_step += 1

                if done:
                    break

                observation = next_observation

            logging.info(
                "Episode %d | Steps: %d | Average reward: %.2f",
                episode + 1,
                current_step,
                np.mean(global_rewards),
            )

            time.sleep(1)

        # Save statistical results
        env.plot_stat(np.asarray(rewards))

    finally:
        env.terminate()

    time.sleep(2)

    env.collect_tripinfo()
    env.output_data()


def os_separator():
    """Return a platform-independent directory separator."""
    return "/"


if __name__ == "__main__":
    main()
