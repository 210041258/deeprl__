#!/usr/bin/env python3
"""Training / evaluation loops for traffic-signal RL agents.

Compatible with TensorFlow 1.x graph mode (uses tf.placeholder / tf.summary).

Fixes over the previous revision:
  - Tester no longer crashes on construction (run_test default, summary init).
  - perform()/explore() return values are unpacked consistently by callers.
  - output_path is treated as a directory and joined with os.path.join.
  - Empty reward lists no longer produce NaN summaries.
  - Evaluator initializes the attributes its inherited methods expect.
  - init_log uses a unique filename per call and forces reconfiguration.
  - find_file / init_dir are robust to missing parents and use os.path.join.
"""
import itertools
import logging
import os
import shutil
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf


# --------------------------------------------------------------------------
# Filesystem helpers
# --------------------------------------------------------------------------
def check_dir(cur_dir: str) -> bool:
    """Return True if cur_dir is an existing directory."""
    return os.path.isdir(cur_dir)


def copy_file(src: str, dst: str) -> None:
    """Copy file src into directory dst (creating dst if necessary)."""
    os.makedirs(dst, exist_ok=True)
    shutil.copy(src, dst)


def find_file(cur_dir: str, suffix: str = ".ini") -> Optional[str]:
    """Return the lexicographically first file in cur_dir ending with suffix."""
    if not os.path.isdir(cur_dir):
        logging.error("Directory does not exist: %s", cur_dir)
        return None
    matches = sorted(
        os.path.join(cur_dir, name)
        for name in os.listdir(cur_dir)
        if name.endswith(suffix)
    )
    if not matches:
        logging.error("Cannot find %s file in %s", suffix, cur_dir)
        return None
    return matches[0]


def init_dir(
    base_dir: str,
    pathes: Sequence[str] = ("log", "data", "model"),
) -> Dict[str, str]:
    """Create base_dir and each named subdirectory; return a name -> path map."""
    os.makedirs(base_dir, exist_ok=True)
    dirs: Dict[str, str] = {}
    for path in pathes:
        cur_dir = os.path.join(base_dir, path)
        os.makedirs(cur_dir, exist_ok=True)
        dirs[path] = cur_dir
    return dirs


def init_log(log_dir: str) -> str:
    """Configure the root logger to write to a unique file under log_dir."""
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{int(time.time())}.log")
    handlers = [logging.FileHandler(log_path), logging.StreamHandler()]
    try:
        logging.basicConfig(
            format="%(asctime)s [%(levelname)s] %(message)s",
            level=logging.INFO,
            handlers=handlers,
            force=True,  # Python 3.8+
        )
    except TypeError:
        logging.basicConfig(
            format="%(asctime)s [%(levelname)s] %(message)s",
            level=logging.INFO,
            handlers=handlers,
        )
    return log_path


_TEST_FLAGS = {
    "no_test": (False, False),
    "in_train_test": (True, False),
    "after_train_test": (False, True),
    "all_test": (True, True),
}


def init_test_flag(test_mode: str) -> Tuple[bool, bool]:
    """Map a test_mode string to (run_test, test_after_training)."""
    if test_mode not in _TEST_FLAGS:
        raise ValueError(
            f"Unknown test_mode {test_mode!r}; expected one of {sorted(_TEST_FLAGS)}"
        )
    return _TEST_FLAGS[test_mode]


def plot_train(data_dirs: Sequence[str], labels: Sequence[str]) -> None:
    """Reserved for future plotting; intentionally a no-op."""


def plot_evaluation(data_dirs: Sequence[str], labels: Sequence[str]) -> None:
    """Reserved for future plotting; intentionally a no-op."""


# --------------------------------------------------------------------------
# Step / stopping counter
# --------------------------------------------------------------------------
class Counter:
    def __init__(self, total_step: int, test_step: int, log_step: int) -> None:
        self.counter = itertools.count(1)
        self.cur_step = 0
        self.cur_test_step = 0
        self.total_step = total_step
        self.test_step = test_step
        self.log_step = log_step
        self.stop = False

    def next(self) -> int:
        self.cur_step = next(self.counter)
        return self.cur_step

    def should_test(self) -> bool:
        if self.test_step <= 0:
            return False
        if (self.cur_step - self.cur_test_step) >= self.test_step:
            self.cur_test_step = self.cur_step
            return True
        return False

    def should_log(self) -> bool:
        return self.log_step > 0 and (self.cur_step % self.log_step == 0)

    def should_stop(self) -> bool:
        return self.cur_step >= self.total_step or self.stop


# --------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------
class Trainer:
    def __init__(
        self,
        env,
        model,
        global_counter: Counter,
        summary_writer,
        run_test: bool = False,
        output_path: Optional[str] = None,
    ) -> None:
        self.cur_step = 0
        self.global_counter = global_counter
        self.env = env
        self.agent = self.env.agent
        self.model = model
        self.sess = self.model.sess
        self.n_step = self.model.n_step
        self.summary_writer = summary_writer
        self.run_test = run_test

        if self.n_step <= 0 or self.env.T % self.n_step != 0:
            raise ValueError(
                f"env.T ({self.env.T}) must be a positive multiple of n_step ({self.n_step})"
            )

        self.data: List[Dict[str, object]] = []
        self.output_path = output_path

        if run_test:
            self.test_num = self.env.test_num
            logging.info("Testing: total test num: %d", self.test_num)

        self._init_summary()

    # -- summaries ---------------------------------------------------------
    def _init_summary(self) -> None:
        self.train_reward = tf.placeholder(tf.float32, [])
        self.train_summary = tf.summary.scalar("train_reward", self.train_reward)
        self.test_reward = tf.placeholder(tf.float32, [])
        self.test_summary = tf.summary.scalar("test_reward", self.test_reward)

    def _add_summary(self, reward, global_step: int, is_train: bool = True) -> None:
        if is_train:
            summ = self.sess.run(self.train_summary, {self.train_reward: reward})
        else:
            summ = self.sess.run(self.test_summary, {self.test_reward: reward})
        self.summary_writer.add_summary(summ, global_step=global_step)

    # -- rollouts ----------------------------------------------------------
    def explore(self, prev_ob, prev_done, cum_reward: float = 0.0):
        """Run up to n_step steps and add transitions to the model.

        Returns (last_ob, done, bootstrap_value, per_step_global_rewards).
        """
        ob = prev_ob
        done = prev_done
        rewards: List[float] = []

        for _ in range(self.n_step):
            if self.agent.endswith("a2c"):
                policy, value = self.model.forward(ob, done)
                if self.agent == "ma2c":
                    self.env.update_fingerprint(policy)
                if self.agent == "a2c":
                    action = np.random.choice(np.arange(len(policy)), p=policy)
                else:
                    action = [
                        np.random.choice(np.arange(len(pi)), p=pi)
                        for pi in policy
                    ]
            else:
                action, policy = self.model.forward(ob, mode="explore")

            next_ob, reward, done, global_reward = self.env.step(action)
            rewards.append(global_reward)

            global_step = self.global_counter.next()
            self.cur_step += 1

            if self.agent.endswith("a2c"):
                self.model.add_transition(ob, action, reward, value, done)
            else:
                self.model.add_transition(ob, action, reward, next_ob, done)

            if self.global_counter.should_log():
                logging.info(
                    "Training: global step %d, episode step %d, "
                    "ob: %s, a: %s, pi: %s, r: %.2f, train r: %.2f, done: %r",
                    global_step,
                    self.cur_step,
                    str(ob),
                    str(action),
                    str(policy),
                    float(global_reward),
                    float(np.mean(reward)),
                    done,
                )

            if done:
                break
            ob = next_ob

        if self.agent.endswith("a2c"):
            if done:
                R = 0 if self.agent == "a2c" else [0] * self.model.n_agent
            else:
                R = self.model.forward(ob, False, "v")
        else:
            R = 0

        return ob, done, R, rewards

    def perform(
        self,
        test_ind: int,
        demo: bool = False,
        policy_type: str = "default",
    ) -> Tuple[float, float]:
        """Run one episode and return (mean_reward, std_reward)."""
        ob = self.env.reset(gui=demo, test_ind=test_ind)
        # Pre-decision done=True resets LSTM state before the first decision.
        done = True
        self.model.reset()
        rewards: List[float] = []

        while True:
            if self.agent == "greedy":
                action = self.model.forward(ob)
            elif self.agent.endswith("a2c"):
                policy = self.model.forward(ob, done, "p")
                if self.agent == "ma2c":
                    self.env.update_fingerprint(policy)
                if self.agent == "a2c":
                    if policy_type != "deterministic":
                        action = np.random.choice(np.arange(len(policy)), p=policy)
                    else:
                        action = int(np.argmax(np.asarray(policy)))
                else:
                    action = []
                    for pi in policy:
                        if policy_type != "deterministic":
                            action.append(
                                np.random.choice(np.arange(len(pi)), p=pi)
                            )
                        else:
                            action.append(int(np.argmax(np.asarray(pi))))
            else:
                if policy_type != "stochastic":
                    action, _ = self.model.forward(ob)
                else:
                    action, _ = self.model.forward(ob, stochastic=True)

            next_ob, reward, done, global_reward = self.env.step(action)
            rewards.append(float(global_reward))
            if done:
                break
            ob = next_ob

        arr = np.asarray(rewards, dtype=np.float64)
        if arr.size == 0:
            return 0.0, 0.0
        return float(arr.mean()), float(arr.std())

    # -- threading entry point (kept for API compatibility) ----------------
    def run_thread(self, coord) -> None:
        """Deprecated: multi-threading is currently disabled."""
        ob = self.env.reset()
        done = False
        while not coord.should_stop():
            ob, done, R, _ = self.explore(ob, done)
            global_step = self.global_counter.cur_step
            if self.agent.endswith("a2c"):
                self.model.backward(R, self.summary_writer, global_step)
            else:
                self.model.backward(self.summary_writer, global_step)
            self.summary_writer.flush()
            if self.global_counter.should_stop() and not coord.should_stop():
                self.env.terminate()
                coord.request_stop()
                logging.info("Training: stop condition reached!")
                return

    # -- main loop ---------------------------------------------------------
    def run(self) -> None:
        if not self.output_path:
            raise ValueError("output_path must be set before calling Trainer.run()")

        while not self.global_counter.should_stop():
            # --- periodic test -------------------------------------------
            if self.run_test and self.global_counter.should_test():
                rewards: List[float] = []
                global_step = self.global_counter.cur_step
                self.env.train_mode = False
                for test_ind in range(self.test_num):
                    mean_reward, std_reward = self.perform(test_ind)
                    self.env.terminate()
                    rewards.append(mean_reward)
                    self.data.append(
                        {
                            "agent": self.agent,
                            "step": global_step,
                            "test_id": test_ind,
                            "avg_reward": mean_reward,
                            "std_reward": std_reward,
                        }
                    )
                avg_reward = float(np.mean(rewards)) if rewards else 0.0
                self._add_summary(avg_reward, global_step, is_train=False)
                logging.info(
                    "Testing: global step %d, avg R: %.2f", global_step, avg_reward
                )

            # --- training episode ----------------------------------------
            self.env.train_mode = True
            ob = self.env.reset()
            done = True
            self.model.reset()
            self.cur_step = 0
            rewards = []
            global_step = self.global_counter.cur_step

            while True:
                ob, done, R, cur_rewards = self.explore(ob, done)
                rewards += cur_rewards
                global_step = self.global_counter.cur_step
                if self.agent.endswith("a2c"):
                    self.model.backward(R, self.summary_writer, global_step)
                else:
                    self.model.backward(self.summary_writer, global_step)
                if done:
                    self.env.terminate()
                    break

            arr = np.asarray(rewards, dtype=np.float64)
            mean_reward = float(arr.mean()) if arr.size else 0.0
            std_reward = float(arr.std()) if arr.size else 0.0
            self.data.append(
                {
                    "agent": self.agent,
                    "step": global_step,
                    "test_id": -1,
                    "avg_reward": mean_reward,
                    "std_reward": std_reward,
                }
            )
            self._add_summary(mean_reward, global_step)
            self.summary_writer.flush()

        self._save_rewards()

    def _save_rewards(self) -> None:
        df = pd.DataFrame(self.data)
        df.to_csv(os.path.join(self.output_path, "train_reward.csv"))


# --------------------------------------------------------------------------
# Tester
# --------------------------------------------------------------------------
class Tester(Trainer):
    def __init__(self, env, model, global_counter, summary_writer, output_path) -> None:
        super().__init__(
            env,
            model,
            global_counter,
            summary_writer,
            run_test=False,
            output_path=output_path,
        )
        self.env.train_mode = False
        self.test_num = self.env.test_num
        logging.info("Testing: total test num: %d", self.test_num)

    def run_offline(self) -> None:
        is_record, record_stats = True, False
        self.env.cur_episode = 0
        self.env.init_data(is_record, record_stats, self.output_path)
        rewards: List[float] = []
        for test_ind in range(self.test_num):
            mean_reward, _ = self.perform(test_ind)
            rewards.append(mean_reward)
            self.env.terminate()
            time.sleep(2)
            self.env.collect_tripinfo()
        avg_reward = float(np.mean(rewards)) if rewards else 0.0
        logging.info("Offline testing: avg R: %.2f", avg_reward)
        self.env.output_data()

    def run_online(self, coord) -> None:
        self.env.cur_episode = 0
        while not coord.should_stop():
            time.sleep(30)
            if not self.global_counter.should_test():
                continue

            rewards: List[float] = []
            global_step = self.global_counter.cur_step
            for test_ind in range(self.test_num):
                cur_reward, _ = self.perform(test_ind)
                self.env.terminate()
                rewards.append(cur_reward)
                self.data.append(
                    {
                        "agent": self.agent,
                        "step": global_step,
                        "test_id": test_ind,
                        "reward": cur_reward,
                    }
                )
            avg_reward = float(np.mean(rewards)) if rewards else 0.0
            self._add_summary(avg_reward, global_step, is_train=False)
            logging.info(
                "Testing: global step %d, avg R: %.2f", global_step, avg_reward
            )

        df = pd.DataFrame(self.data)
        df.to_csv(os.path.join(self.output_path, "train_reward.csv"))


# --------------------------------------------------------------------------
# Evaluator
# --------------------------------------------------------------------------
class Evaluator(Tester):
    def __init__(
        self,
        env,
        model,
        output_path,
        demo: bool = False,
        policy_type: str = "default",
    ) -> None:
        # Evaluator intentionally does not run training or write summaries, so
        # it does not call Tester.__init__ (which requires a global counter and
        # summary writer). The attributes below cover what inherited methods
        # (perform/run) actually touch, plus the ones other callers may probe.
        self.env = env
        self.model = model
        self.agent = self.env.agent
        self.env.train_mode = False
        self.test_num = self.env.test_num
        self.output_path = output_path
        self.demo = demo
        self.policy_type = policy_type

        self.data: List[Dict[str, object]] = []
        self.cur_step = 0
        self.global_counter = None
        self.summary_writer = None
        self.run_test = False
        self.sess = getattr(self.model, "sess", None)
        self.n_step = getattr(self.model, "n_step", 1)

    def run(self) -> None:
        is_record, record_stats = True, False
        self.env.cur_episode = 0
        self.env.init_data(is_record, record_stats, self.output_path)
        time.sleep(1)
        for test_ind in range(self.test_num):
            reward, _ = self.perform(
                test_ind, demo=self.demo, policy_type=self.policy_type
            )
            self.env.terminate()
            logging.info("test %i, avg reward %.2f", test_ind, reward)
            time.sleep(2)
            self.env.collect_tripinfo()
        self.env.output_data()