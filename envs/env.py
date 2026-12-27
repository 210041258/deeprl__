
"""
Traffic network simulator using SUMO network files.

Original author: Tianshu Chu
Refactored for safer lifecycle management,
input validation, and clearer state/reward handling.
"""

from __future__ import annotations

import logging
import subprocess
import time
import xml.etree.ElementTree as ET

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import traci
from sumolib import checkBinary


DEFAULT_PORT = 8000
SEC_IN_MS = 1000
REALNET_REWARD_NORM = 20


class PhaseSet:
    """available traffic-light phases."""

    def __init__(self, phases: Sequence[str]) -> None:
        if not phases:
            raise ValueError("At least one traffic-light phase is required.")

        phase_lengths = {len(phase) for phase in phases}
        if len(phase_lengths) != 1:
            raise ValueError("All phases must have the same number of links.")

        self.phases = list(phases)
        self.num_phase = len(self.phases)
        self.num_lane = len(self.phases[0])

        self.red_lanes: list[list[int]] = []
        self._init_phase_set()

    @staticmethod
    def _get_phase_lanes(
        phase: str,
        signal: str = "r",
    ) -> list[int]:
        return [
            index
            for index, signal_state in enumerate(phase)
            if signal_state == signal
        ]

    def _init_phase_set(self) -> None:
        self.red_lanes = [
            self._get_phase_lanes(phase)
            for phase in self.phases
        ]


class PhaseMap:
    """ available signal configurations."""

    def __init__(self) -> None:
        self.phases: dict[int, PhaseSet] = {}

    def get_phase(self, phase_id: int, action: int) -> str:
        phase_set = self.phases[phase_id]
        action = int(action)

        if not 0 <= action < phase_set.num_phase:
            raise ValueError(
                f"Invalid action {action} for phase ID {phase_id}. "
                f"Valid actions: 0 to {phase_set.num_phase - 1}."
            )

        return phase_set.phases[action]

    def get_phase_num(self, phase_id: int) -> int:
        return self.phases[phase_id].num_phase

    def get_lane_num(self, phase_id: int) -> int:
        return self.phases[phase_id].num_lane

    def get_red_lanes(self, phase_id: int, action: int) -> list[int]:
        phase_set = self.phases[phase_id]
        action = int(action)

        if not 0 <= action < phase_set.num_phase:
            raise ValueError(
                f"Invalid action {action} for phase ID {phase_id}."
            )

        return phase_set.red_lanes[action]


class Node:
    """local observation information."""

    def __init__(
        self,
        name: str,
        neighbor: Sequence[str] | None = None,
        control: bool = False,
    ) -> None:
        self.name = name
        self.control = control
        self.neighbor = list(neighbor) if neighbor is not None else []

        self.lanes_in: list[str] = []
        self.ilds_in: list[str] = []

        self.fingerprint = np.array([], dtype=np.float32)
        self.wave_state = np.array([], dtype=np.float32)
        self.wait_state = np.array([], dtype=np.float32)

        self.num_state = 0
        self.num_fingerprint = 0

        self.phase_id = -1
        self.n_a = 0
        self.prev_action = -1


class TrafficSimulator:
    """
    Base SUMO traffic simulation environment.

    Subclasses must implement:
        _init_map()
        _get_node_phase_id()
        _init_sim_config()

    Expected step interface:
        state, reward, done, global_reward = env.step(action)
    """

    def __init__(
        self,
        config: Any,
        output_path: str | Path,
        is_record: bool,
        record_stats: bool,
        port: int = 0,
    ) -> None:
        self.name = config.get("scenario")
        self.seed = config.getint("seed")

        self.control_interval_sec = config.getint(
            "control_interval_sec"
        )
        self.yellow_interval_sec = config.getint(
            "yellow_interval_sec"
        )
        self.episode_length_sec = config.getint(
            "episode_length_sec"
        )

        if self.control_interval_sec <= 0:
            raise ValueError("control_interval_sec must be positive.")

        if self.yellow_interval_sec < 0:
            raise ValueError("yellow_interval_sec cannot be negative.")

        if self.yellow_interval_sec >= self.control_interval_sec:
            raise ValueError(
                "yellow_interval_sec must be smaller than "
                "control_interval_sec."
            )

        if self.episode_length_sec <= 0:
            raise ValueError("episode_length_sec must be positive.")

        self.T = int(
            np.ceil(
                self.episode_length_sec / self.control_interval_sec
            )
        )

        self.port = DEFAULT_PORT + int(port)
        self.sim_thread = int(port)

        self.obj = config.get("objective")
        self.data_path = config.get("data_path")
        self.agent = config.get("agent")

        self.coop_gamma = config.getfloat("coop_gamma")
        self.coef_wait = config.getfloat("coef_wait")

        self.norms = {
            "wave": config.getfloat("norm_wave"),
            "wait": config.getfloat("norm_wait"),
        }

        self.clips = {
            "wave": config.getfloat("clip_wave"),
            "wait": config.getfloat("clip_wait"),
        }

        for name, value in self.norms.items():
            if value == 0:
                raise ValueError(f"norm_{name} cannot be zero.")

        self.train_mode = True
        self.cur_episode = 0
        self.cur_sec = 0

        self.sim = None
        self.nodes: dict[str, Node] = {}
        self.node_names: list[str] = []

        self._sim_process: subprocess.Popen | None = None
        self._terminated = True

        test_seeds = [
            int(value.strip())
            for value in config.get("test_seeds").split(",")
            if value.strip()
        ]

        # Initialize subclass-specific configuration first.
        self._init_map()

        if self.neighbor_map is None:
            raise ValueError("Subclass must initialize neighbor_map.")

        if self.phase_map is None:
            raise ValueError("Subclass must initialize phase_map.")

        if self.state_names is None:
            raise ValueError("Subclass must initialize state_names.")

        self.init_data(
            is_record=is_record,
            record_stats=record_stats,
            output_path=output_path,
        )

        self.init_test_seeds(test_seeds)

        # Start the initial simulator to discover the network nodes.
        self._init_sim(self.seed)

        try:
            self._init_nodes()
        except Exception:
            self.terminate()
            raise

        # Keep the original initialization behavior: the initial SUMO
        # process is closed. reset() starts the actual episode.
        self.terminate()

    # 
    # 

    def _init_map(self) -> None:
        raise NotImplementedError

    def _get_node_phase_id(self, node_name: str) -> int:
        raise NotImplementedError

    def _init_sim_config(self, seed: int) -> str:
        raise NotImplementedError

    #
    # Simulator 
    # ------------------------------------------------------------------

    def _init_sim(
        self,
        seed: int,
        gui: bool = False,
    ) -> None:
        """Start SUMO and establish a TraCI connection."""

        # an earlier connection open.
        self.terminate()

        sumocfg_file = self._init_sim_config(seed)

        app = "sumo-gui" if gui else "sumo"

        command = [
            checkBinary(app),
            "-c",
            str(sumocfg_file),
            "--seed",
            str(seed),
            "--remote-port",
            str(self.port),
            "--no-step-log",
            "True",
            "--no-warnings",
            "True",
            "--duration-log.disable",
            "True",
        ]

        teleport_time = (
            300 if self.name == "real_net" else 600
        )

        command += [
            "--time-to-teleport",
            str(teleport_time),
        ]

        if self.is_record:
            trip_file = (
                Path(self.output_path)
                / f"{self.name}_{self.agent}_trip.xml"
            )
            command += [
                "--tripinfo-output",
                str(trip_file),
            ]

        logging.info("Starting SUMO: %s", " ".join(command))

        self._sim_process = subprocess.Popen(command)
        self._terminated = False

        try:
            # SUMO needs a short time to establish its TraCI server.
            time.sleep(2)
            self.sim = traci.connect(port=self.port)
        except Exception:
            self.terminate()
            raise

    def terminate(self) -> None:
        """Close the TraCI connection and stop the SUMO process."""

        if self._terminated:
            return

        if self.sim is not None:
            try:
                self.sim.close()
            except Exception:
                logging.debug(
                    "TraCI connection was already closed.",
                    exc_info=True,
                )
            finally:
                self.sim = None

        process = self._sim_process

        if process is not None:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logging.warning(
                    "SUMO did not exit normally; terminating it."
                )
                process.terminate()

                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

            self._sim_process = None

        self._terminated = True

    # ------------------------------------------------------------------
    # Node and action initialization
    # ------------------------------------------------------------------

    def _init_nodes(self) -> None:
        if self.sim is None:
            raise RuntimeError("SUMO is not connected.")

        nodes: dict[str, Node] = {}

        for node_name in self.sim.trafficlight.getIDList():
            neighbors = self.neighbor_map.get(node_name, [])

            if node_name not in self.neighbor_map:
                logging.info(
                    "Node %s has no neighbor-map entry.",
                    node_name,
                )

            node = Node(
                name=node_name,
                neighbor=neighbors,
                control=True,
            )

            lanes_in = self.sim.trafficlight.getControlledLanes(
                node_name
            )

            node.lanes_in = list(lanes_in)

            # Keep unique lane IDs while preserving their original order.
            node.ilds_in = list(dict.fromkeys(lanes_in))

            nodes[node_name] = node

        self.nodes = nodes
        self.node_names = sorted(nodes)

        if not self.node_names:
            raise RuntimeError(
                "SUMO returned no traffic-light nodes."
            )

        logging.info(
            "Initialized %d traffic-light nodes.",
            len(self.node_names),
        )

        for node in self.nodes.values():
            logging.debug(
                "Node %s | neighbors=%s | incoming lanes=%s",
                node.name,
                node.neighbor,
                node.ilds_in,
            )

        self._init_action_space()
        self._init_state_space()

    def _init_action_space(self) -> None:
        self.n_a_ls = []

        for node_name in self.node_names:
            node = self.nodes[node_name]

            phase_id = self._get_node_phase_id(node_name)
            node.phase_id = phase_id

            node.n_a = self.phase_map.get_phase_num(phase_id)
            self.n_a_ls.append(node.n_a)

        self.n_a = int(np.prod(self.n_a_ls))

    def _init_state_space(self) -> None:
        self._reset_state()

        self.n_s_ls = []
        self.n_w_ls = []
        self.n_f_ls = []

        for node_name in self.node_names:
            node = self.nodes[node_name]

            num_wave = node.num_state
            num_fingerprint = 0

            for neighbor_name in node.neighbor:
                if neighbor_name not in self.nodes:
                    raise ValueError(
                        f"Node {node_name} references unknown neighbor "
                        f"{neighbor_name}."
                    )

                if self.agent not in ("a2c", "greedy"):
                    num_wave += self.nodes[
                        neighbor_name
                    ].num_state

                if self.agent == "ma2c":
                    num_fingerprint += self.nodes[
                        neighbor_name
                    ].num_fingerprint

            num_wait = (
                0
                if "wait" not in self.state_names
                else node.num_state
            )

            self.n_s_ls.append(
                num_wave + num_wait + num_fingerprint
            )
            self.n_f_ls.append(num_fingerprint)
            self.n_w_ls.append(num_wait)

        self.n_s = int(np.sum(self.n_s_ls))

    def _get_node_state_num(self, node: Node) -> int:
        expected_lanes = self.phase_map.get_lane_num(
            node.phase_id
        )

        if len(node.lanes_in) != expected_lanes:
            raise ValueError(
                f"Node {node.name} has {len(node.lanes_in)} "
                f"controlled lanes, but its phase configuration "
                f"expects {expected_lanes}."
            )

        return len(node.ilds_in)

    def _reset_state(self) -> None:
        for node_name in self.node_names:
            node = self.nodes[node_name]

            node.prev_action = 0
            node.num_fingerprint = max(0, node.n_a - 1)
            node.num_state = self._get_node_state_num(node)

            node.wave_state = np.zeros(
                node.num_state,
                dtype=np.float32,
            )
            node.wait_state = np.zeros(
                node.num_state,
                dtype=np.float32,
            )
            node.fingerprint = np.zeros(
                node.num_fingerprint,
                dtype=np.float32,
            )

    # phase control

    def _get_node_phase(
        self,
        action: int,
        node_name: str,
        phase_type: str,
    ) -> str:
        node = self.nodes[node_name]

        current_phase = self.phase_map.get_phase(
            node.phase_id,
            action,
        )

        if phase_type == "green":
            return current_phase

        if phase_type != "yellow":
            raise ValueError(
                "phase_type must be 'green' or 'yellow'."
            )

        previous_action = node.prev_action
        node.prev_action = int(action)

        if previous_action < 0 or action == previous_action:
            return current_phase

        previous_phase = self.phase_map.get_phase(
            node.phase_id,
            previous_action,
        )

        if len(previous_phase) != len(current_phase):
            raise ValueError(
                f"Phase length mismatch at node {node_name}."
            )

        switch_reds = []
        switch_greens = []

        for index, (old, new) in enumerate(
            zip(previous_phase, current_phase)
        ):
            if old in ("G", "g") and new == "r":
                switch_reds.append(index)
            elif old == "r" and new in ("G", "g"):
                switch_greens.append(index)

        if not switch_reds:
            return current_phase

        yellow_phase = list(current_phase)

        for index in switch_reds:
            yellow_phase[index] = "y"

        for index in switch_greens:
            yellow_phase[index] = "r"

        return "".join(yellow_phase)

    def _set_phase(
        self,
        action: Sequence[int],
        phase_type: str,
        phase_duration: int,
    ) -> None:
        if self.sim is None:
            raise RuntimeError("SUMO is not connected.")

        actions = list(action)

        if len(actions) != len(self.node_names):
            raise ValueError(
                f"Expected {len(self.node_names)} actions, "
                f"received {len(actions)}."
            )

        for node_name, current_action in zip(
            self.node_names,
            actions,
        ):
            node = self.nodes[node_name]

            phase = self._get_node_phase(
                int(current_action),
                node_name,
                phase_type,
            )

            self.sim.trafficlight.setRedYellowGreenState(
                node_name,
                phase,
            )

            self.sim.trafficlight.setPhaseDuration(
                node_name,
                phase_duration,
            )

    def _transfer_action(self, action: int) -> list[int]:
        """Convert a global discrete action into local node actions."""

        action = int(action)

        if not 0 <= action < self.n_a:
            raise ValueError(
                f"Global action must be in [0, {self.n_a - 1}]."
            )

        remaining = action
        action_list = []

        for phase_count in self.n_a_ls[:-1]:
            remaining, local_action = divmod(
                remaining,
                phase_count,
            )
            action_list.append(local_action)

        action_list.append(remaining)

        return action_list

    # 
    # State measurement
    # ------------------------------------------------------------------

    def _get_state(self) -> Any:
        self._measure_state_step()

        state = []

        for node_name in self.node_names:
            node = self.nodes[node_name]

            if self.agent == "greedy":
                state.append(node.wave_state)

            elif self.agent == "a2c":
                if "wait" in self.state_names:
                    state.append(
                        np.concatenate(
                            [
                                node.wave_state,
                                node.wait_state,
                            ]
                        )
                    )
                else:
                    state.append(node.wave_state)

            else:
                current_state = [node.wave_state]

                for neighbor_name in node.neighbor:
                    neighbor_wave = self.nodes[
                        neighbor_name
                    ].wave_state

                    if self.agent == "ma2c":
                        neighbor_wave = (
                            neighbor_wave * self.coop_gamma
                        )

                    current_state.append(neighbor_wave)

                if "wait" in self.state_names:
                    current_state.append(node.wait_state)

                if self.agent == "ma2c":
                    for neighbor_name in node.neighbor:
                        current_state.append(
                            self.nodes[
                                neighbor_name
                            ].fingerprint
                        )

                state.append(
                    np.concatenate(current_state)
                )

        if self.agent == "a2c":
            return (
                np.concatenate(state)
                if state
                else np.array([], dtype=np.float32)
            )

        return state

    def _measure_state_step(self) -> None:
        if self.sim is None:
            raise RuntimeError("SUMO is not connected.")

        for node_name in self.node_names:
            node = self.nodes[node_name]

            for state_name in self.state_names:
                current_state = []

                for lane_id in node.ilds_in:
                    if state_name == "wave":
                        if self.name == "real_net":
                            value = (
                                self.sim.lane
                                .getLastStepVehicleNumber(lane_id)
                            )
                        else:
                            value = (
                                self.sim.lanearea
                                .getLastStepVehicleNumber(lane_id)
                            )

                    elif state_name == "wait":
                        value = self._get_lane_max_wait(lane_id)

                    else:
                        raise ValueError(
                            f"Unsupported state name: {state_name}"
                        )

                    current_state.append(value)

                current_state = np.asarray(
                    current_state,
                    dtype=np.float32,
                )

                if self.record_stats:
                    self.state_stat[state_name].extend(
                        current_state.tolist()
                    )

                normalized = self._norm_clip_state(
                    current_state,
                    self.norms[state_name],
                    self.clips[state_name],
                )

                if state_name == "wave":
                    node.wave_state = normalized
                elif state_name == "wait":
                    node.wait_state = normalized

    def _get_lane_max_wait(self, lane_id: str) -> float:
        """Return the waiting time of the vehicle furthest along a lane."""

        if self.name == "real_net":
            vehicle_ids = (
                self.sim.lane.getLastStepVehicleIDs(lane_id)
            )
        else:
            vehicle_ids = (
                self.sim.lanearea.getLastStepVehicleIDs(lane_id)
            )

        max_position = -np.inf
        max_wait = 0.0

        for vehicle_id in vehicle_ids:
            position = self.sim.vehicle.getLanePosition(
                vehicle_id
            )

            if position > max_position:
                max_position = position
                max_wait = self.sim.vehicle.getWaitingTime(
                    vehicle_id
                )

        return max_wait

    @staticmethod
    def _norm_clip_state(
        x: np.ndarray,
        norm: float,
        clip: float = -1,
    ) -> np.ndarray:
        if norm == 0:
            raise ValueError("Normalization factor cannot be zero.")

        normalized = x / norm

        if clip < 0:
            return normalized

        return np.clip(normalized, 0, clip)

    # ------------------------------------------------------------------
    # Reward measurement
    # ------------------------------------------------------------------

    def _measure_reward_step(self) -> np.ndarray:
        if self.sim is None:
            raise RuntimeError("SUMO is not connected.")

        rewards = []

        for node_name in self.node_names:
            queues = []
            waits = []

            for lane_id in self.nodes[node_name].ilds_in:
                if self.obj in ("queue", "hybrid"):
                    if self.name == "real_net":
                        queue = min(
                            10,
                            self.sim.lane
                            .getLastStepHaltingNumber(lane_id),
                        )
                    else:
                        queue = (
                            self.sim.lanearea
                            .getLastStepHaltingNumber(lane_id)
                        )

                    queues.append(queue)

                if self.obj in ("wait", "hybrid"):
                    waits.append(
                        self._get_lane_max_wait(lane_id)
                    )

            total_queue = float(np.sum(queues))
            total_wait = float(np.sum(waits))

            if self.obj == "queue":
                reward = -total_queue
            elif self.obj == "wait":
                reward = -total_wait
            elif self.obj == "hybrid":
                reward = (
                    -total_queue
                    - self.coef_wait * total_wait
                )
            else:
                raise ValueError(
                    f"Unsupported objective: {self.obj}"
                )

            rewards.append(reward)

        return np.asarray(rewards, dtype=np.float32)

    # ------------------------------------------------------------------
    # Simulation and traffic measurements
    # ------------------------------------------------------------------

    def _simulate(self, num_step: int) -> None:
        if self.sim is None:
            raise RuntimeError("SUMO is not connected.")

        for _ in range(int(num_step)):
            self.sim.simulationStep()
            self.cur_sec += 1

            if self.is_record:
                self._measure_traffic_step()

    def _init_sim_traffic(self) -> None:
        """Optional subclass hook for episode-specific traffic setup."""
        return

    def _measure_traffic_step(self) -> None:
        if self.sim is None:
            return

        vehicle_ids = self.sim.vehicle.getIDList()

        total_cars = len(vehicle_ids)
        departed_cars = (
            self.sim.simulation.getDepartedNumber()
        )
        arrived_cars = (
            self.sim.simulation.getArrivedNumber()
        )

        if total_cars:
            waiting_times = [
                self.sim.vehicle.getWaitingTime(vehicle_id)
                for vehicle_id in vehicle_ids
            ]
            speeds = [
                self.sim.vehicle.getSpeed(vehicle_id)
                for vehicle_id in vehicle_ids
            ]

            avg_waiting_time = float(np.mean(waiting_times))
            avg_speed = float(np.mean(speeds))
        else:
            avg_waiting_time = 0.0
            avg_speed = 0.0

        queues = []

        for node_name in self.node_names:
            for lane_id in self.nodes[node_name].ilds_in:
                queues.append(
                    self.sim.lane.getLastStepHaltingNumber(
                        lane_id
                    )
                )

        if queues:
            avg_queue = float(np.mean(queues))
            std_queue = float(np.std(queues))
        else:
            avg_queue = 0.0
            std_queue = 0.0

        self.traffic_data.append(
            {
                "episode": self.cur_episode,
                "time_sec": self.cur_sec,
                "number_total_car": total_cars,
                "number_departed_car": departed_cars,
                "number_arrived_car": arrived_cars,
                "avg_wait_sec": avg_waiting_time,
                "avg_speed_mps": avg_speed,
                "std_queue": std_queue,
                "avg_queue": avg_queue,
            }
        )

    def _debug_traffic_step(self) -> None:
        """Record per-node lane-level debugging information."""

        if self.sim is None:
            return

        for node_name in self.node_names:
            node = self.nodes[node_name]

            phase = (
                self.sim.trafficlight
                .getRedYellowGreenState(node_name)
            )

            traffic_record = {
                "episode": self.cur_episode,
                "time_sec": self.cur_sec,
                "node": node_name,
                "action": node.prev_action,
                "phase": phase,
            }

            for index, lane_id in enumerate(node.ilds_in):
                prefix = f"lane{index}_"

                traffic_record[prefix + "queue"] = (
                    self.sim.lane.getLastStepHaltingNumber(
                        lane_id
                    )
                )

                traffic_record[prefix + "flow"] = (
                    self.sim.lane.getLastStepVehicleNumber(
                        lane_id
                    )
                )

            self.traffic_data.append(traffic_record)

    # ------------------------------------------------------------------
    # Fingerprints and policies
    # ------------------------------------------------------------------

    def _init_policy(self) -> list[np.ndarray]:
        policy = []

        for node_name in self.node_names:
            phase_count = self.nodes[node_name].n_a
            probability = 1.0 / phase_count

            policy.append(
                np.full(
                    phase_count,
                    probability,
                    dtype=np.float32,
                )
            )

        return policy

    def update_fingerprint(
        self,
        policy: Sequence[Sequence[float]],
    ) -> None:
        if len(policy) != len(self.node_names):
            raise ValueError(
                "Policy count does not match the number of nodes."
            )

        for node_name, node_policy in zip(
            self.node_names,
            policy,
        ):
            self.nodes[node_name].fingerprint = np.asarray(
                node_policy,
                dtype=np.float32,
            )[:-1]

    # ------------------------------------------------------------------
    # Episode management
    # ------------------------------------------------------------------

    def reset(
        self,
        gui: bool = False,
        test_ind: int = 0,
    ) -> Any:
        """Start a new simulation episode and return its initial state."""

        if self.train_mode:
            seed = self.seed
        else:
            if not self.test_seeds:
                raise ValueError(
                    "No test seeds are configured."
                )

            if not 0 <= test_ind < len(self.test_seeds):
                raise IndexError(
                    f"test_ind must be between 0 and "
                    f"{len(self.test_seeds) - 1}."
                )

            seed = self.test_seeds[test_ind]

        self._init_sim(seed, gui=gui)

        self.cur_sec = 0
        self.cur_episode += 1

        try:
            self._reset_state()

            if self.agent == "ma2c":
                self.update_fingerprint(
                    self._init_policy()
                )

            self._init_sim_traffic()

            if self.train_mode:
                self.seed += 1

            return self._get_state()

        except Exception:
            self.terminate()
            raise

    def step(
        self,
        action: Sequence[int] | int,
    ) -> tuple[Any, Any, bool, float]:
        """Advance the simulation by one control interval."""

        if self.sim is None:
            raise RuntimeError(
                "SUMO is not running. Call reset() first."
            )

        if self.agent == "a2c":
            action = self._transfer_action(int(action))
        else:
            action = list(action)

        if len(action) != len(self.node_names):
            raise ValueError(
                f"Expected {len(self.node_names)} local actions, "
                f"received {len(action)}."
            )

        for node_name, current_action in zip(
            self.node_names,
            action,
        ):
            phase_count = self.nodes[node_name].n_a

            if not 0 <= int(current_action) < phase_count:
                raise ValueError(
                    f"Invalid action {current_action} for "
                    f"node {node_name}; expected 0 to "
                    f"{phase_count - 1}."
                )

        self._set_phase(
            action,
            "yellow",
            self.yellow_interval_sec,
        )

        self._simulate(self.yellow_interval_sec)

        remaining_interval = (
            self.control_interval_sec
            - self.yellow_interval_sec
        )

        self._set_phase(
            action,
            "green",
            remaining_interval,
        )

        self._simulate(remaining_interval)

        state = self._get_state()
        local_reward = self._measure_reward_step()

        done = (
            self.cur_sec >= self.episode_length_sec
        )

        global_reward = float(np.sum(local_reward))

        if self.is_record:
            action_string = ",".join(
                str(int(value))
                for value in action
            )

            self.control_data.append(
                {
                    "episode": self.cur_episode,
                    "time_sec": self.cur_sec,
                    "step": (
                        self.cur_sec
                        / self.control_interval_sec
                    ),
                    "action": action_string,
                    "reward": global_reward,
                }
            )

        # return  rewards during evaluation.
        if not self.train_mode:
            return (
                state,
                local_reward,
                done,
                global_reward,
            )

        if self.agent in ("a2c", "greedy"):
            reward = global_reward

        elif self.agent != "ma2c":
            # Shared global reward for independent RL agents.
            reward = np.full(
                len(local_reward),
                global_reward,
                dtype=np.float32,
            )

            if self.name == "real_net":
                reward /= (
                    len(self.node_names)
                    * REALNET_REWARD_NORM
                )

        else:
            # reward for MA2C.
            reward_list = []

            for node_name, current_reward in zip(
                self.node_names,
                local_reward,
            ):
                combined_reward = float(current_reward)

                for neighbor_name in self.nodes[
                    node_name
                ].neighbor:
                    neighbor_reward = local_reward[
                        self.node_names.index(neighbor_name)
                    ]

                    combined_reward += (
                        self.coop_gamma
                        * neighbor_reward
                    )

                if self.name == "real_net":
                    node_count = (
                        1
                        + len(
                            self.nodes[node_name].neighbor
                        )
                    )

                    combined_reward /= (
                        node_count * REALNET_REWARD_NORM
                    )

                reward_list.append(combined_reward)

            reward = np.asarray(
                reward_list,
                dtype=np.float32,
            )

        return state, reward, done, global_reward

    # ------------------------------------------------------------------
    # Data and statistics


    def init_data(
        self,
        is_record: bool,
        record_stats: bool,
        output_path: str | Path,
    ) -> None:
        self.is_record = bool(is_record)
        self.record_stats = bool(record_stats)

        self.output_path = str(
            Path(output_path)
        )

        Path(self.output_path).mkdir(
            parents=True,
            exist_ok=True,
        )

        if self.is_record:
            self.traffic_data = []
            self.control_data = []
            self.trip_data = []

        if self.record_stats:
            self.state_stat = {
                state_name: []
                for state_name in self.state_names
            }

    def init_test_seeds(
        self,
        test_seeds: Sequence[int],
    ) -> None:
        self.test_seeds = list(test_seeds)
        self.test_num = len(self.test_seeds)

    def collect_tripinfo(self) -> None:
        """Read SUMO tripinfo XML into self.trip_data."""

        if not self.is_record:
            logging.warning(
                "Trip information is unavailable because recording "
                "is disabled."
            )
            return

        trip_file = (
            Path(self.output_path)
            / f"{self.name}_{self.agent}_trip.xml"
        )

        if not trip_file.exists():
            logging.warning(
                "Tripinfo file does not exist: %s",
                trip_file,
            )
            return

        tree = ET.parse(trip_file)

        for trip in tree.getroot():
            attributes = trip.attrib

            self.trip_data.append(
                {
                    "episode": self.cur_episode,
                    "id": attributes.get("id"),
                    "depart_sec": attributes.get("depart"),
                    "arrival_sec": attributes.get("arrival"),
                    "duration_sec": attributes.get("duration"),
                    "wait_step": attributes.get("waitingCount"),
                    "wait_sec": attributes.get("waitingTime"),
                }
            )

        trip_file.unlink(missing_ok=True)

    def output_data(self) -> None:
        """Save recorded control, traffic, and trip data as CSV files."""

        if not self.is_record:
            logging.warning(
                "No recording data available to output."
            )
            return

        output_dir = Path(self.output_path)
        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        data_frames = {
            "control": pd.DataFrame(self.control_data),
            "traffic": pd.DataFrame(self.traffic_data),
            "trip": pd.DataFrame(self.trip_data),
        }

        for data_name, data_frame in data_frames.items():
            output_file = (
                output_dir
                / f"{self.name}_{self.agent}_{data_name}.csv"
            )

            data_frame.to_csv(
                output_file,
                index=False,
            )

            logging.info(
                "Saved %s data to %s",
                data_name,
                output_file,
            )
