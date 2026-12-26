
"""
Particular class of real traffic network
Performance-optimized implementation.

@author: Tianshu Chu
Optimization: Python controller and result processing
"""

import configparser
import logging
import os
import time

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from envs.env import PhaseMap, PhaseSet, TrafficSimulator
from real_net.data.build_file import gen_rou_file


sns.set_color_codes()

STATE_NAMES = ['wave']

# PHASE MAP
# 

class RealNetPhase(PhaseMap):

    def __init__(self):
        self.phases = {
            key: PhaseSet(value)
            for key, value in PHASES.items()
        }


# ============================================================
# OPTIMIZED GREEDY CONTROLLER
# ============================================================

class RealNetController:

    def __init__(self, node_names, nodes):

        self.name = 'greedy'
        self.node_names = list(node_names)
        self.nodes = nodes

        # Precomputed lane indices for every intersection.
        self.phase_indices = {}

        self._precompute_phase_indices()

    def _precompute_phase_indices(self):

        for node_name in self.node_names:

            node = self.nodes[node_name]

            phase_key = NODES[node_name][0]
            phases = PHASES[phase_key]

            # Map lane IDs to observation indices once.
            ild_index = {
                ild: index
                for index, ild in enumerate(node.ilds_in)
            }

            node_phase_indices = []

            for phase in phases:

                visited = set()
                indices = []

                for i, signal in enumerate(phase):

                    # Preserve original behavior:
                    # Only uppercase G contributes to traffic wave.
                    if signal != 'G':
                        continue

                    lane = node.lanes_in[i]

                    if lane in visited:
                        continue

                    visited.add(lane)

                    # Same lane-to-observation mapping as original.
                    indices.append(ild_index[lane])

                node_phase_indices.append(
                    np.asarray(indices, dtype=np.intp)
                )

            self.phase_indices[node_name] = tuple(
                node_phase_indices
            )

    def forward(self, obs):

        # Preserve the original node ordering.
        return [
            self.greedy(ob, node_name)
            for ob, node_name in zip(obs, self.node_names)
        ]

    def greedy(self, ob, node_name):

        ob = np.asarray(ob)

        phase_indices = self.phase_indices[node_name]

        # Calculate phase traffic waves using precomputed indices.
        flows = np.fromiter(
            (
                np.sum(ob[indices])
                for indices in phase_indices
            ),
            dtype=np.float64,
            count=len(phase_indices)
        )

        # First maximum wins, as in the original implementation.
        return int(np.argmax(flows))


# ============================================================
# OPTIMIZED REAL NETWORK ENVIRONMENT
# ============================================================

class RealNetEnv(TrafficSimulator):

    def __init__(
        self,
        config,
        port=0,
        output_path='',
        is_record=False,
        record_stat=False
    ):

        self.flow_rate = config.getint('flow_rate')

        super().__init__(
            config,
            output_path,
            is_record,
            record_stat,
            port=port
        )

    def _get_node_phase_id(self, node_name):

        return self.phase_node_map[node_name]

    def _init_neighbor_map(self):

        return {
            key: value[1]
            for key, value in NODES.items()
        }

    def _init_map(self):

        self.neighbor_map = self._init_neighbor_map()

        self.phase_map = RealNetPhase()

        self.phase_node_map = {
            key: value[0]
            for key, value in NODES.items()
        }

        self.state_names = STATE_NAMES

    def _init_sim_config(self, seed):

        return gen_rou_file(
            self.data_path,
            self.flow_rate,
            seed=seed,
            thread=self.sim_thread
        )

    def plot_stat(self, rewards):

        self.state_stat['reward'] = rewards

        for name, data in self.state_stat.items():

            data = np.asarray(data)

            if data.size == 0:
                logging.warning(
                    'Skipping empty statistic: %s',
                    name
                )
                continue

            fig, ax = plt.subplots(figsize=(8, 6))

            plot_cdf(data, ax=ax)

            ax.set_ylabel(name)
            ax.set_xlabel('Value')
            ax.grid(alpha=0.2)

            output_file = os.path.join(
                self.output_path,
                f'{self.name}_{name}.png'
            )

            fig.savefig(
                output_file,
                dpi=120,
                bbox_inches='tight'
            )

            plt.close(fig)


# ============================================================
# OPTIMIZED CDF PLOTTING
# ============================================================

def plot_cdf(X, c='b', label=None, ax=None):

    X = np.asarray(X)

    if X.size == 0:
        return

    if ax is None:
        ax = plt.gca()

    sorted_data = np.sort(X)

    # Avoid division by zero .
    if sorted_data.size == 1:
        yvals = np.array([1.0])
    else:
        yvals = (
            np.arange(sorted_data.size)
            / float(sorted_data.size - 1)
        )

    ax.plot(
        sorted_data,
        yvals,
        color=c,
        label=label
    )


# ============================================================
# SIMULATION RUNNER
# ============================================================

def run_simulation():

    logging.basicConfig(
        format='%(asctime)s [%(levelname)s] %(message)s',
        level=logging.INFO
    )

    config = configparser.ConfigParser()

    config.read('./config/config_test_real.ini')

    if 'ENV_CONFIG' not in config:
        raise KeyError(
            'ENV_CONFIG not found in config_test_real.ini'
        )

    base_dir = './output_result/'

    os.makedirs(
        base_dir,
        exist_ok=True
    )

    env = RealNetEnv(
        config['ENV_CONFIG'],
        port=2,
        output_path=base_dir,
        is_record=True,
        record_stat=True
    )

    env.train_mode = False

    # Construct controller once.
    controller = RealNetController(
        env.node_names,
        env.nodes
    )

    # Preserve original test seeds.
    test_seeds = list(
        range(10000, 100001, 10000)
    )

    env.init_test_seeds(test_seeds)

    # Store reward batches instead of repeatedly extending lists.
    reward_batches = []

    try:

        for episode in range(len(test_seeds)):

            start_time = time.perf_counter()

            ob = env.reset(test_ind=episode)

            global_rewards = []

            cur_step = 0

            while True:

                actions = controller.forward(ob)

                next_ob, reward, done, global_reward = (
                    env.step(actions)
                )

                global_rewards.append(global_reward)

                reward_batches.append(
                    np.asarray(reward)
                )

                cur_step += 1

                if done:
                    break

                ob = next_ob

            elapsed = time.perf_counter() - start_time

            avg_reward = (
                np.mean(global_rewards)
                if global_rewards
                else 0.0
            )

            logging.info(
                'Episode: %d | Steps: %d | '
                'Average reward: %.2f | '
                'Time: %.2f seconds',
                episode + 1,
                cur_step,
                avg_reward,
                elapsed
            )

            env.terminate()

       
        if reward_batches:

            rewards = np.concatenate(
                reward_batches
            )

            env.plot_stat(rewards)

        logging.info('Collecting trip information...')

        env.collect_tripinfo()

        env.output_data()

        logging.info('Simulation completed successfully.')

    finally:

        #simulator released.
        env.terminate()


if __name__ == '__main__':

    run_simulation()
