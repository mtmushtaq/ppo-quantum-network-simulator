# PPO-Based Entanglement Scheduler for LEO Satellite Quantum Networks

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-red?logo=pytorch)](https://pytorch.org/)
[![Stable-Baselines3](https://img.shields.io/badge/SB3-MaskablePPO-purple)](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib)
[![License: CC0--1.0](https://img.shields.io/badge/License-CC0--1.0-green.svg)](LICENSE)

## Overview

This repository is a research simulator for training and evaluating a constrained reinforcement-learning scheduler in a LEO satellite quantum-network setting. The reference implementation uses a **single MaskablePPO agent** to make sequential scheduling decisions for requests drawn from dynamic sender queues. It is not a multi-agent RL implementation and it does not represent an on-device or hardware deployment.

The recommended implementation is [`PPO3V3/`](PPO3V3/). It models dynamic per-sender queues and evaluates one active request at a time within a 22 ms physical macro-step. [`PPO3/`](PPO3/) is retained as an earlier fixed-queue implementation.

The environment combines:

- visibility intervals from an externally supplied satellite/ground-station CSV;
- free-space diffraction and atmospheric attenuation;
- link-fidelity calculation and iterative purification;
- a constrained action space with dynamic masking for unavailable or already allocated satellites;
- PPO training and a fidelity-greedy baseline evaluated over the same visibility data.

## Important reproducibility note

The source archive does **not** include:

- `data/simultaneous_visibility_3_stations_19-20_train.csv`;
- `data/simultaneous_visibility_3_stations_20-21_test.csv`;
- trained model checkpoints under `PPO3V3/models/`; or
- generated `results_ppo.json` and `results_greedy.json` files.

Consequently, this repository is not executable immediately after cloning. To reproduce a training or evaluation run, obtain or generate the two visibility CSV files described below, then train a checkpoint locally before running the test script. The figures in [`images/`](images/) are archived outputs from prior experiments; this archive alone cannot regenerate them.

## What the policy learns

At each micro-step, the policy chooses one of the five highest-fidelity visible satellites or a **defer** action. Dynamic action masking prevents selection of satellites that are unavailable for the current source-destination request or have already been allocated within the active macro-step.

The environment state is a 59-dimensional vector:

- current request: source ground station, destination ground station, normalized waiting time, and generated-pair count (14 values for a six-station topology);
- candidate satellites: elevation, distance, estimated fidelity, and a six-bit ground-station visibility mask for each of the top five satellites (45 values).

The reward used by `PPO3V3/quantum_env.py` is:

```math
R_t = \alpha \frac{N_{\mathrm{served},t}}{N_{\mathrm{active},t}}
      + \beta F_{\mathrm{avg},t}
      - \delta N_{\mathrm{expired},t},
```

where the default weights are `alpha = 0.45`, `beta = 0.30`, and `delta = 0.25`.

## Requirements

- Python 3.9 or newer;
- a CUDA-capable PyTorch installation. The training script explicitly uses `device="cuda"`;
- NumPy, pandas, Gymnasium, Stable-Baselines3, SB3-Contrib, TensorBoard, and Matplotlib.

Create and activate an environment, then install the Python packages:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Install the CUDA-enabled PyTorch build appropriate for your platform:
# https://pytorch.org/get-started/locally/
pip install torch

pip install numpy pandas matplotlib gymnasium stable-baselines3 sb3-contrib tensorboard
```

> On a machine without CUDA, `train_ppo.py` will require a small source change from `device="cuda"` to `device="cpu"` or `device="auto"`. This README intentionally does not modify the experiment code.

## Visibility-data contract

Create a `data/` directory at the repository root and supply the following files:

```text
data/
├── simultaneous_visibility_3_stations_19-20_train.csv
└── simultaneous_visibility_3_stations_20-21_test.csv
```

Each CSV must provide these columns:

```text
Name_sat
Start_Time_UTC, End_Time_UTC
GS_1, GS_2, GS_3
Start_angle_GS_1, End_angle_GS_1
Start_angle_GS_2, End_angle_GS_2
Start_angle_GS_3, End_angle_GS_3
Start_Distance_to_1, End_Distance_to_1
Start_Distance_to_2, End_Distance_to_2
Start_Distance_to_3, End_Distance_to_3
```

`Start_Time_UTC` and `End_Time_UTC` must be parseable by pandas. Angles are interpreted as degrees and distances as kilometres. The code assumes a six-ground-station topology, split randomly into three source and three destination stations at reset. The test CSV must include the interval from `2026-02-19 20:05:00` to `2026-02-19 20:17:00`, because that window is hard-coded in the evaluation scripts.

## Run the current implementation

All commands below assume the repository root is the current directory.

### 1. Train the PPO policy

```bash
cd PPO3V3
python train_ppo.py
```

The script trains `MaskablePPO` for 100,000 timesteps with seed 42 and saves the checkpoint as:

```text
PPO3V3/models/ppo_trained_maskable.zip
```

TensorBoard logs are written to `PPO3V3/ppo_tensorboard/`.

### 2. Evaluate the trained policy

```bash
python test_ppo.py
```

The script loads `models/ppo_trained_maskable`, evaluates the hard-coded test interval with deterministic policy actions, and writes `results_ppo.json`.

### 3. Run the aligned greedy baseline

```bash
python SimulatorGreedy_alignedToPPO3.py
```

This baseline applies the same visibility CSV and queue logic, selecting the highest-fidelity currently valid satellite. It writes `results_greedy.json`.

### 4. Plot the comparison

```bash
python plot_results.py
```

The plotting script reads `results_ppo.json` and `results_greedy.json` from the current `PPO3V3/` directory. Run it only after both evaluation outputs have been created.

## Repository layout

```text
PPO3V3/                         Current dynamic-queue implementation
├── quantum_env.py               Gymnasium environment, state, reward, and action masks
├── physics_engine.py            Link attenuation, fidelity, and purification calculations
├── train_ppo.py                 MaskablePPO training entry point
├── test_ppo.py                  Deterministic PPO evaluation entry point
├── SimulatorGreedy_alignedToPPO3.py
│                                 Fidelity-greedy baseline
└── plot_results.py              PPO-versus-greedy plotting

PPO3/                            Earlier fixed-queue implementation
images/                          Archived benchmark figures
CITATION.Cff                     Citation metadata
LICENSE                          CC0 1.0 Universal
```

## Scope and limitations

- This is a simulation-based research implementation, not a flight-qualified, embedded, or real-time deployment.
- Satellite visibility is read from CSV files; this repository does not generate orbital ephemerides or visibility intervals.
- The `PhysicsEngine` exposes an end-to-end-probability helper, but the current environment's scheduling transition uses the deterministic three-pair update implemented in `quantum_env.py`.
- The provided archive contains no package lockfile or fixed dependency versions. Record your Python, PyTorch, CUDA, and package versions when reproducing an experiment.
- The extended research work associated with this project remains confidential pending publication. This repository should be treated as a public preliminary implementation.

## Archived benchmark figures

The following figures are retained as reported experimental outputs. Because the source archive omits the visibility data, checkpoint, and result JSON files, they should not be interpreted as independently reproducible from this release alone.

![Throughput versus TTL](images/ieee_throughput_vs_ttl.png)

![Expired requests versus TTL](images/ieee_expired_vs_ttl.png)

## Citation

If you use this software, please cite it using the metadata in [`CITATION.Cff`](CITATION.Cff).

## License

This project is released under [CC0 1.0 Universal](LICENSE).
