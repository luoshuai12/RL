# Unitree Go2 Formation Control

MuJoCo physics simulation of **two Unitree Go2 quadruped robots** executing a
**leader-follower formation trot**.

## Overview

| Component | Description |
|-----------|-------------|
| `models/go2/go2.xml` | Official Unitree Go2 MJCF model (from MuJoCo Menagerie) |
| `models/go2/assets/` | Go2 mesh assets (OBJ files) |
| `create_scene.py` | Generates `formation_scene.xml` with two prefixed Go2 instances |
| `formation/gait.py` | CPG-based trot gait controller with analytic 2-D IK |
| `formation/formation.py` | Leader trajectory planner + PD follower controller |
| `simulate.py` | Main simulation entry point |

## Gait Controller

`TrotGaitController` implements a phase-oscillator trot gait:

* **Trot pattern** – diagonal pairs (FL + RR) and (FR + RL) alternate at 180° phase.
* **Foot trajectory** – swing phase uses a half-sine lift profile; stance phase
  pushes backward to propel the body forward.
* **Velocity interface** – accepts `(vx, vy, wz)` commands and converts them
  to per-leg joint targets via analytic inverse kinematics.
* **PD control** – joint-level position PD with per-joint gains:
  `kp = [20, 40, 40]`, `kd = [0.5, 1.5, 1.5]` (hip, thigh, knee).

## Formation Controller

`FollowerController` implements leader-follower formation keeping:

* Target position computed from the **leader's body frame** plus a fixed offset
  (default: 1.8 m behind the leader).
* **Proportional heading control** – follower aligns with the vector toward its
  target when far away; matches the leader's heading when close.
* Output velocity commands `(vx, vy, wz)` are forwarded to the follower's gait
  controller.

## Installation

```bash
pip install -r requirements.txt
```

## Running

```bash
# Circle trajectory (default)
python3 simulate.py

# Straight line
python3 simulate.py --mode straight --duration 15

# Figure-8
python3 simulate.py --mode figure8 --duration 25
```

The simulation saves `formation_result.png` with three panels:
1. Top-down robot trajectories with formation links.
2. Formation error (leader–follower distance error) over time.
3. Robot base heights (diagnostic for gait stability).

## Robot Model

The Unitree Go2 MJCF model is sourced from
[google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2).

Key specs:
* Mass: ~15 kg (body + legs)
* 12 actuated DOF (3 per leg: abduction, flexion, knee)
* Torque limits: ±23.7 Nm (hip/thigh), ±45.43 Nm (knee)

## Architecture

```
simulate.py
  ├─ create_scene.py          → formation_scene.xml (two Go2 instances)
  ├─ formation/gait.py        → TrotGaitController, pd_torques
  └─ formation/formation.py   → LeaderTrajectory, FollowerController
```
