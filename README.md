# Deep Reinforcement Learning for Traffic Signal Control

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A research codebase for multi-agent deep reinforcement learning (DRL) for traffic-signal control in SUMO. It contains agent models, traffic environments, scenario data, configuration files, historical experiment artifacts, and utilities for inspecting and comparing results.

> **Repository status:** The current checkout does not contain the root-level `main.py` entry point used by the original training and evaluation workflow. As a result, training and evaluation commands cannot run from this checkout until that entry point is restored. The analysis tools described below can be used independently with existing artifacts or supplied result files.

## Methods and scenarios

The code and configurations cover:

- **Greedy** action selection and independent Q-learning variants (**IQL-L** and **IQL-D**).
- **IA2C** (Independent Advantage Actor-Critic) and **MA2C** (Multi-Agent Advantage Actor-Critic).
- SUMO environments for a small grid, a larger grid, and a real-world network.

Relevant directories include [`agents/`](agents/), [`envs/`](envs/), [`config/`](config/), [`small_grid/`](small_grid/), [`large_grid/`](large_grid/), and [`real_net/`](real_net/). Configuration files specify the agent, scenario, model settings, traffic demand, and evaluation seeds.

## Requirements

The original implementation uses a legacy software stack: Python 3.5, TensorFlow 1.12, and SUMO 1.1 or later. These versions may require an isolated environment and are not recommended for a system-wide installation. The historical setup scripts are [`setup_ubuntu.sh`](setup_ubuntu.sh) and [`setup_mac.sh`](setup_mac.sh); review them and your platform's SUMO installation instructions before running them. SUMO's `tools` directory must be available through `SUMO_HOME` and `PYTHONPATH` for code that imports SUMO tools.

The experiment-analysis Python scripts use modern Python features and should be run with Python 3.9 or newer. Some plotting utilities optionally use Matplotlib. See [`experiments/README.md`](experiments/README.md) for analysis-script requirements and workflows.

## Training and evaluation

The original workflow expects a root-level `main.py`, which is absent from this repository's current checkout. Once that entry point and a compatible legacy environment are available, the documented invocation pattern is:

```bash
# Train an agent using the selected configuration directory
python main.py --base-dir ./runs/ma2c train \
  --config-dir ./config --test-mode no_test

# Evaluate a trained agent on held-out seeds
python main.py --base-dir ./runs evaluate \
  --agents ma2c --evaluation-seeds 10000 20000
```

Choose a configuration that matches the agent and scenario you intend to run. Keep evaluation seeds separate from training seeds. The example commands are included to document the original interface; they are not runnable in this checkout until `main.py` is restored.

## Analyze existing results

Audit artifacts without launching training or evaluation:

```bash
python experiments/run_experiment.py \
  --base-dir experiments --skip-train --skip-evaluate
```

Compare a learned controller against baseline results from a CSV containing **actual per-seed measurements**:

```bash
python experiments/compare_baselines.py --input evaluation.csv \
  --learned ma2c --baselines fixed_time adaptive maxpressure
```

The comparison tool pairs rows by seed and available context, then writes paired results, a summary, and a report. Its default metrics are travel time, waiting time, queue length, and throughput. Lower is treated as better for the first three and higher as better for throughput. Provide matching scenario, demand, network, simulator/version, and configuration metadata wherever possible. Missing baseline results are never fabricated; the report's metadata checks do not prove that an experiment was fair or correctly executed.

For input validation, environment summaries, and other analysis workflows, see [`experiments/README.md`](experiments/README.md). Analysis scripts inspect supplied files; they do not create missing experiment evidence or establish scientific conclusions on their own.

## Reproducibility

For meaningful comparisons, keep the network, traffic demand, simulator and version, controller settings, metric definitions, and evaluation seeds consistent. Preserve configuration files, checkpoints, logs, and per-seed results, and document metric units and aggregation methods. Inspect the underlying runs before interpreting summary statistics or making performance claims.

The repository includes historical experiment artifacts. They are not results of new runs, and filenames, plots, or aggregate values alone are not proof of improved traffic performance or statistical significance.

## Citation

If you use this project in research, cite the paper:

> T. Chu, J. Wang, L. Codecà, and Z. Li, “Multi-Agent Deep Reinforcement Learning for Large-Scale Traffic Signal Control,” *IEEE Transactions on Intelligent Transportation Systems*, 2019.

```bibtex
@article{chu2019multi,
  title={Multi-Agent Deep Reinforcement Learning for Large-Scale Traffic Signal Control},
  author={Chu, Tianshu and Wang, Jie and Codec{\`a}, Lara and Li, Zhaojian},
  journal={IEEE Transactions on Intelligent Transportation Systems},
  year={2019},
  publisher={IEEE}
}
```

This project is distributed under the [MIT License](LICENSE).