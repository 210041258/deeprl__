
"""
Large 5x5 traffic grid environment and greedy signal controller.

Author: Tianshu Chu

Description:

    - Traffic network topology.
    - Neighbor and spatial distance mappings.
    - Traffic signal phase definitions.
    - Greedy traffic signal controller.
    - Traffic demand generation.
    - Statistical evaluation and CDF visualization.

Compatibility:
    Python 3.13
    NumPy
    Matplotlib
    Gym-independent TrafficSimulator 
"""

from __future__ import annotations

import configparser
import logging
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from envs.env import PhaseMap, PhaseSet, TrafficSimulator
from large_grid.data.build_file import gen_rou_file




STATE_NAMES = ["wave", "wait"]

PHASE_NUM = 5

GRID_SIZE = 5
NUM_NODES = GRID_SIZE * GRID_SIZE

MAX_DISTANCE = 6

PHASES = [
    "GGgrrrGGgrrr",
    "rrrGrGrrrGrG",
    "rrrGGrrrrGGr",
    "rrrGGGrrrrrr",
    "rrrrrrrrrGGG",
]


# 
# Traffic signal phase mapping
#

class LargeGridPhase(PhaseMap):
    """Traffic signal phase mapping for the large traffic grid."""

    def __init__(self) -> None:
        self.phases = {
            PHASE_NUM: PhaseSet(PHASES)
        }


# =====================================================================
# Greedy traffic signal controller
# =====================================================================

class LargeGridController:
    """
    Greedy traffic signal controller for a 5x5 traffic grid.

    Each intersection selects the phase with the highest estimated
    incoming traffic flow.

    The original state-to-phase mapping is preserved.
    """

    def __init__(
        self,
        node_names: list[str],
    ) -> None:

        self.name = "greedy"

        self.node_names = tuple(node_names)

        self.n_nodes = len(self.node_names)

        if self.n_nodes == 0:
            raise ValueError(
                "The controller requires at least one intersection."
            )

        if len(set(self.node_names)) != self.n_nodes:
            raise ValueError(
                "Duplicate intersection names were found."
            )

    @staticmethod
    def greedy(
        observation: np.ndarray,
        node_name: str = "",
    ) -> int:
        """
        Select the traffic signal phase with maximum incoming flow.

        Original phase-flow mapping:

            Phase 0: observation[0] + observation[3]
            Phase 1: observation[2] + observation[5]
            Phase 2: observation[1] + observation[4]
            Phase 3: observation[1] + observation[2]
            Phase 4: observation[4] + observation[5]

        Returns:
            Index of the selected traffic signal phase.
        """

        observation = np.asarray(observation)

        if observation.size < 6:
            raise ValueError(
                f"Intersection {node_name!r} requires at least "
                f"6 observation values; received {observation.size}."
            )

        observation = observation.reshape(-1)

        flows = (
            observation[0] + observation[3],
            observation[2] + observation[5],
            observation[1] + observation[4],
            observation[1] + observation[2],
            observation[4] + observation[5],
        )

        return int(np.argmax(flows))

    def forward(
        self,
        observations: list[np.ndarray],
    ) -> list[int]:
        """
        Generate simultaneous traffic signal actions.

        The observation order must match node_names.
        """

        if len(observations) != self.n_nodes:
            raise ValueError(
                f"Expected {self.n_nodes} observations, "
                f"received {len(observations)}."
            )

        return [
            self.greedy(observation, node_name)
            for observation, node_name in zip(
                observations,
                self.node_names,
            )
        ]


# =====================================================================
# Large grid traffic simulation environment
# =====================================================================

class LargeGridEnv(TrafficSimulator):
    """SUMO-based simulation environment for a 5x5 traffic grid."""

    def __init__(
        self,
        config,
        port: int = 0,
        output_path: str | Path = "",
        is_record: bool = False,
        record_stat: bool = False,
    ) -> None:

        self.peak_flow1 = config.getint("peak_flow1")
        self.peak_flow2 = config.getint("peak_flow2")
        self.init_density = config.getfloat("init_density")

        if self.peak_flow1 < 0 or self.peak_flow2 < 0:
            raise ValueError(
                "Traffic flow parameters must be non-negative."
            )

        if not 0.0 <= self.init_density <= 1.0:
            raise ValueError(
                "init_density must be between 0 and 1."
            )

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
    ) -> int:
        """Return the traffic signal phase identifier."""

        return PHASE_NUM

    # -----------------------------------------------------------------
    # Neighbor mapping
    # -----------------------------------------------------------------

    def _init_large_neighbor_map(self) -> dict[str, list[str]]:
        """
        Initialize the 5x5 grid adjacency mapping.

        
        """

        neighbor_map = {}

        # Corner nodes
        neighbor_map["nt1"] = ["nt6", "nt2"]
        neighbor_map["nt5"] = ["nt10", "nt4"]
        neighbor_map["nt21"] = ["nt22", "nt16"]
        neighbor_map["nt25"] = ["nt20", "nt24"]

        # Edge nodes
        neighbor_map["nt2"] = ["nt7", "nt3", "nt1"]
        neighbor_map["nt3"] = ["nt8", "nt4", "nt2"]
        neighbor_map["nt4"] = ["nt9", "nt5", "nt3"]

        neighbor_map["nt22"] = ["nt23", "nt17", "nt21"]
        neighbor_map["nt23"] = ["nt24", "nt18", "nt22"]
        neighbor_map["nt24"] = ["nt25", "nt19", "nt23"]

        neighbor_map["nt10"] = ["nt15", "nt5", "nt9"]
        neighbor_map["nt15"] = ["nt20", "nt10", "nt14"]
        neighbor_map["nt20"] = ["nt25", "nt15", "nt19"]

        neighbor_map["nt6"] = ["nt11", "nt7", "nt1"]
        neighbor_map["nt11"] = ["nt16", "nt12", "nt6"]
        neighbor_map["nt16"] = ["nt21", "nt17", "nt11"]

        # Internal nodes
        for i in (
            7, 8, 9,
            12, 13, 14,
            17, 18, 19,
        ):

            north = f"nt{i + 5}"
            south = f"nt{i - 5}"
            west = f"nt{i - 1}"
            east = f"nt{i + 1}"

            current = f"nt{i}"

            neighbor_map[current] = [
                north,
                east,
                south,
                west,
            ]

        return neighbor_map

    # -----------------------------------------------------------------
    # Spatial distance mapping
    # -----------------------------------------------------------------

    def _init_large_distance_map(self) -> dict:


        distance_map = {}

        # -------------------------------------------------------------
        # Corner nodes
        # -------------------------------------------------------------

        distance_map["nt1"] = {
            "nt3": 2, "nt7": 2, "nt11": 2,
            "nt4": 3, "nt8": 3, "nt12": 3, "nt16": 3,
            "nt5": 4, "nt9": 4, "nt13": 4, "nt17": 4, "nt21": 4,
            "nt10": 5, "nt14": 5, "nt18": 5, "nt22": 5,
        }

        distance_map["nt5"] = {
            "nt3": 2, "nt9": 2, "nt15": 2,
            "nt2": 3, "nt8": 3, "nt14": 3, "nt20": 3,
            "nt1": 4, "nt7": 4, "nt13": 4, "nt19": 4, "nt25": 4,
            "nt6": 5, "nt12": 5, "nt18": 5, "nt24": 5,
        }

        distance_map["nt21"] = {
            "nt11": 2, "nt17": 2, "nt23": 2,
            "nt6": 3, "nt12": 3, "nt18": 3, "nt24": 3,
            "nt1": 4, "nt7": 4, "nt13": 4, "nt19": 4, "nt25": 4,
            "nt2": 5, "nt8": 5, "nt14": 5, "nt20": 5,
        }

        distance_map["nt25"] = {
            "nt15": 2, "nt19": 2, "nt23": 2,
            "nt10": 3, "nt14": 3, "nt18": 3, "nt22": 3,
            "nt5": 4, "nt9": 4, "nt13": 4, "nt17": 4, "nt21": 4,
            "nt4": 5, "nt8": 5, "nt12": 5, "nt16": 5,
        }

        # -------------------------------------------------------------
        # Edge nodes
        # -------------------------------------------------------------

        distance_map["nt2"] = {
            "nt4": 2, "nt6": 2, "nt8": 2, "nt12": 2,
            "nt5": 3, "nt9": 3, "nt11": 3, "nt13": 3, "nt17": 3,
            "nt10": 4, "nt14": 4, "nt16": 4, "nt18": 4, "nt22": 4,
            "nt15": 5, "nt19": 5, "nt21": 5, "nt23": 5,
        }

        distance_map["nt3"] = {
            "nt1": 2, "nt5": 2, "nt7": 2, "nt9": 2, "nt13": 2,
            "nt6": 3, "nt10": 3, "nt12": 3, "nt14": 3, "nt18": 3,
            "nt11": 4, "nt15": 4, "nt17": 4, "nt19": 4, "nt23": 4,
            "nt16": 5, "nt20": 5, "nt22": 5, "nt24": 5,
        }

        distance_map["nt4"] = {
            "nt2": 2, "nt8": 2, "nt10": 2, "nt14": 2,
            "nt1": 3, "nt7": 3, "nt13": 3, "nt15": 3, "nt19": 3,
            "nt6": 4, "nt12": 4, "nt18": 4, "nt20": 4, "nt24": 4,
            "nt11": 5, "nt17": 5, "nt23": 5, "nt25": 5,
        }

        distance_map["nt22"] = {
            "nt12": 2, "nt16": 2, "nt18": 2, "nt24": 2,
            "nt7": 3, "nt11": 3, "nt13": 3, "nt19": 3, "nt25": 3,
            "nt2": 4, "nt6": 4, "nt8": 4, "nt14": 4, "nt20": 4,
            "nt1": 5, "nt3": 5, "nt9": 5, "nt15": 5,
        }

        distance_map["nt23"] = {
            "nt13": 2, "nt17": 2, "nt19": 2, "nt21": 2, "nt25": 2,
            "nt8": 3, "nt12": 3, "nt14": 3, "nt16": 3, "nt20": 3,
            "nt3": 4, "nt7": 4, "nt9": 4, "nt11": 4, "nt15": 4,
            "nt2": 5, "nt4": 5, "nt6": 5, "nt10": 5,
        }

        distance_map["nt24"] = {
            "nt14": 2, "nt18": 2, "nt20": 2, "nt22": 2,
            "nt9": 3, "nt13": 3, "nt15": 3, "nt17": 3, "nt21": 3,
            "nt4": 4, "nt8": 4, "nt10": 4, "nt12": 4, "nt16": 4,
            "nt3": 5, "nt5": 5, "nt7": 5, "nt11": 5,
        }

        distance_map["nt10"] = {
            "nt4": 2, "nt8": 2, "nt14": 2, "nt20": 2,
            "nt3": 3, "nt7": 3, "nt13": 3, "nt19": 3, "nt25": 3,
            "nt2": 4, "nt6": 4, "nt12": 4, "nt18": 4, "nt24": 4,
            "nt1": 5, "nt11": 5, "nt17": 5, "nt23": 5,
        }

        distance_map["nt15"] = {
            "nt5": 2, "nt9": 2, "nt13": 2, "nt19": 2, "nt25": 2,
            "nt4": 3, "nt8": 3, "nt12": 3, "nt18": 3, "nt24": 3,
            "nt3": 4, "nt7": 4, "nt11": 4, "nt13": 4, "nt23": 4,
            "nt2": 5, "nt6": 5, "nt16": 5, "nt22": 5,
        }

        distance_map["nt20"] = {
            "nt10": 2, "nt14": 2, "nt18": 2, "nt24": 2,
            "nt5": 3, "nt9": 3, "nt13": 3, "nt17": 3, "nt23": 3,
            "nt4": 4, "nt8": 4, "nt12": 4, "nt16": 4, "nt22": 4,
            "nt3": 5, "nt7": 5, "nt11": 5, "nt21": 5,
        }

        distance_map["nt6"] = {
            "nt2": 2, "nt8": 2, "nt12": 2, "nt16": 2,
            "nt3": 3, "nt9": 3, "nt13": 3, "nt17": 3, "nt21": 3,
            "nt4": 4, "nt10": 4, "nt14": 4, "nt18": 4, "nt22": 4,
            "nt5": 5, "nt15": 5, "nt19": 5, "nt23": 5,
        }

        distance_map["nt11"] = {
            "nt1": 2, "nt7": 2, "nt13": 2, "nt17": 2, "nt21": 2,
            "nt2": 3, "nt8": 3, "nt14": 3, "nt18": 3, "nt22": 3,
            "nt3": 4, "nt9": 4, "nt15": 4, "nt19": 4, "nt23": 4,
            "nt4": 5, "nt10": 5, "nt20": 5, "nt24": 5,
        }

        distance_map["nt16"] = {
            "nt2": 2, "nt8": 2, "nt12": 2, "nt16": 2,
            "nt3": 3, "nt9": 3, "nt13": 3, "nt17": 3, "nt21": 3,
            "nt4": 4, "nt10": 4, "nt14": 4, "nt18": 4, "nt22": 4,
            "nt5": 5, "nt15": 5, "nt19": 5, "nt23": 5,
        }

        # -------------------------------------------------------------
        # Internal nodes
        # -------------------------------------------------------------

        distance_map["nt7"] = {
            "nt1": 2, "nt3": 2, "nt9": 2, "nt11": 2,
            "nt13": 2, "nt17": 2,
            "nt4": 3, "nt10": 3, "nt14": 3,
            "nt16": 3, "nt18": 3, "nt22": 3,
            "nt5": 4, "nt15": 4, "nt19": 4,
            "nt21": 4, "nt23": 4,
            "nt20": 5, "nt24": 5,
        }

        distance_map["nt8"] = {
            "nt2": 2, "nt4": 2, "nt6": 2, "nt10": 2,
            "nt12": 2, "nt14": 2, "nt18": 2,
            "nt1": 3, "nt5": 3, "nt11": 3, "nt15": 3,
            "nt17": 3, "nt19": 3, "nt23": 3,
            "nt16": 4, "nt20": 4, "nt22": 4, "nt24": 4,
            "nt21": 5, "nt25": 5,
        }

        distance_map["nt9"] = {
            "nt3": 2, "nt5": 2, "nt7": 2,
            "nt13": 2, "nt15": 2, "nt19": 2,
            "nt2": 3, "nt6": 3, "nt12": 3,
            "nt18": 3, "nt20": 3, "nt24": 3,
            "nt1": 4, "nt11": 4, "nt17": 4,
            "nt23": 4, "nt25": 4,
            "nt16": 5, "nt22": 5,
        }

        distance_map["nt12"] = {
            "nt2": 2, "nt6": 2, "nt8": 2, "nt14": 2,
            "nt16": 2, "nt18": 2, "nt22": 2,
            "nt1": 3, "nt3": 3, "nt9": 3, "nt15": 3,
            "nt19": 3, "nt21": 3, "nt23": 3,
            "nt4": 4, "nt10": 4, "nt20": 4, "nt24": 4,
            "nt5": 5, "nt25": 5,
        }

        distance_map["nt13"] = {
            "nt3": 2, "nt7": 2, "nt9": 2, "nt11": 2,
            "nt15": 2, "nt17": 2, "nt19": 2, "nt23": 2,
            "nt2": 3, "nt4": 3, "nt6": 3, "nt10": 3,
            "nt16": 3, "nt20": 3, "nt22": 3, "nt24": 3,
            "nt1": 4, "nt5": 4, "nt21": 4, "nt25": 4,
        }

        distance_map["nt14"] = {
            "nt4": 2, "nt8": 2, "nt10": 2, "nt12": 2,
            "nt18": 2, "nt20": 2, "nt24": 2,
            "nt3": 3, "nt5": 3, "nt7": 3, "nt11": 3,
            "nt17": 3, "nt23": 3, "nt25": 3,
            "nt2": 4, "nt6": 4, "nt16": 4, "nt22": 4,
            "nt1": 5, "nt21": 5,
        }

        distance_map["nt17"] = {
            "nt7": 2, "nt11": 2, "nt13": 2,
            "nt19": 2, "nt21": 2, "nt23": 2,
            "nt2": 3, "nt6": 3, "nt8": 3,
            "nt14": 3, "nt20": 3, "nt24": 3,
            "nt1": 4, "nt3": 4, "nt9": 4,
            "nt15": 4, "nt25": 4,
            "nt4": 5, "nt10": 5,
        }

        distance_map["nt18"] = {
            "nt8": 2, "nt12": 2, "nt14": 2,
            "nt16": 2, "nt20": 2, "nt22": 2, "nt24": 2,
            "nt3": 3, "nt7": 3, "nt9": 3,
            "nt11": 3, "nt15": 3, "nt21": 3, "nt25": 3,
            "nt2": 4, "nt4": 4, "nt6": 4, "nt10": 4,
            "nt1": 5, "nt5": 5,
        }

        distance_map["nt19"] = {
            "nt9": 2, "nt13": 2, "nt15": 2,
            "nt17": 2, "nt23": 2, "nt25": 2,
            "nt4": 3, "nt8": 3, "nt10": 3,
            "nt12": 3, "nt16": 3, "nt22": 3,
            "nt3": 4, "nt5": 4, "nt7": 4,
            "nt11": 4, "nt21": 4,
            "nt2": 5, "nt6": 5,
        }

        return distance_map

    # -----------------------------------------------------------------
    # Environment initialization
    # -----------------------------------------------------------------

    def _init_map(self) -> None:
        """Initialize topology, distance map, and signal phases."""

        self.neighbor_map = self._init_large_neighbor_map()

        self.distance_map = self._init_large_distance_map()

        self.max_distance = MAX_DISTANCE

        self.phase_map = LargeGridPhase()

        self.state_names = STATE_NAMES

    # -----------------------------------------------------------------
    # Traffic generation
    # -----------------------------------------------------------------

    def _init_sim_config(
        self,
        seed: int,
    ):
        """the current simulation."""

        return gen_rou_file(
            self.data_path,
            self.peak_flow1,
            self.peak_flow2,
            self.init_density,
            seed=seed,
            thread=self.sim_thread,
        )
