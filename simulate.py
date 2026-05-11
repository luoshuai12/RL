#!/usr/bin/env python3
"""
Two Unitree Go2 robots executing a leader-follower formation trot.

What this script does
---------------------
1. Generates (or reuses) the two-robot MuJoCo scene XML.
2. Runs a physics simulation where:
   - Robot 1 (leader)  follows a pre-defined circular trajectory using a
     trot gait with velocity commands from :class:`LeaderTrajectory`.
   - Robot 2 (follower) uses :class:`FollowerController` to maintain a
     1.8 m offset behind the leader, with its own trot gait.
3. Records robot positions over time and saves:
   - ``formation_result.png`` – trajectory + formation-error plot.

Usage
-----
    python3 simulate.py [--mode circle|straight|figure8] [--duration 20]

Requirements
------------
    pip install mujoco numpy matplotlib
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless rendering
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Auto-generate scene XML if it doesn't exist ───────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from create_scene import generate_scene, SCENE_XML

if not SCENE_XML.exists():
    print("Generating formation scene XML …")
    generate_scene()

import mujoco

from formation.gait import TrotGaitController, pd_torques
from formation.formation import LeaderTrajectory, FollowerController


# ──────────────────────────────────────────────────────────────────────────────
# Simulation parameters
# ──────────────────────────────────────────────────────────────────────────────

CTRL_HZ       = 50          # Control-loop frequency (Hz)
PHYS_HZ       = 500         # Physics step frequency (Hz)
SUBSTEPS      = PHYS_HZ // CTRL_HZ   # MuJoCo steps per control step

WARMUP_S      = 2.0         # Seconds to stand still before moving
GAIT_FREQ     = 1.5         # Trot cycle frequency (Hz)
LEADER_SPEED  = 0.5         # Leader forward speed (m/s)
LEADER_RADIUS = 3.0         # Circle radius (m)

# Per-robot DOF counts (freejoint gives 7 pos + 6 vel; 12 leg joints each)
NQ = 7 + 12   # = 19  position dof
NV = 6 + 12   # = 18  velocity dof
N_CTRL = 12   # actuators per robot


# ──────────────────────────────────────────────────────────────────────────────
# Helper: extract robot state
# ──────────────────────────────────────────────────────────────────────────────

def _get_state(
    data: "mujoco.MjData",
    robot_idx: int,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """
    Return (pos_xy, yaw, q_legs, dq_legs) for robot at *robot_idx*.

    The freejoint qpos layout is [x, y, z, qw, qx, qy, qz].
    Yaw is extracted via the standard quaternion → ZYX formula.
    """
    q0 = robot_idx * NQ
    v0 = robot_idx * NV

    pos_xyz = data.qpos[q0 : q0 + 3]
    qw, qx, qy, qz = data.qpos[q0 + 3 : q0 + 7]
    yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy),
                            1.0 - 2.0 * (qy ** 2 + qz ** 2)))

    q_legs  = data.qpos[q0 + 7 : q0 + NQ].copy()
    dq_legs = data.qvel[v0 + 6 : v0 + NV].copy()

    return pos_xyz[:2].copy(), yaw, q_legs, dq_legs


def _set_ctrl(data: "mujoco.MjData", torques: np.ndarray, robot_idx: int) -> None:
    c0 = robot_idx * N_CTRL
    data.ctrl[c0 : c0 + N_CTRL] = torques


# ──────────────────────────────────────────────────────────────────────────────
# Main simulation loop
# ──────────────────────────────────────────────────────────────────────────────

def run(mode: str = "circle", duration: float = 20.0) -> None:
    # ── Load model ────────────────────────────────────────────────────────────
    print(f"Loading scene: {SCENE_XML}")
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data  = mujoco.MjData(model)
    model.opt.timestep = 1.0 / PHYS_HZ

    # Reset to home keyframe (index 0 = 'formation_home')
    mujoco.mj_resetDataKeyframe(model, data, 0)

    # ── Controllers ───────────────────────────────────────────────────────────
    gait_leader   = TrotGaitController(frequency=GAIT_FREQ)
    gait_follower = TrotGaitController(frequency=GAIT_FREQ)
    leader_traj   = LeaderTrajectory(mode=mode, radius=LEADER_RADIUS,
                                     speed=LEADER_SPEED)
    follower_ctrl = FollowerController(offset=(-1.8, 0.0))

    # ── Recording buffers ─────────────────────────────────────────────────────
    steps_total   = int(duration * CTRL_HZ)
    traj_leader   = np.zeros((steps_total, 2))
    traj_follower = np.zeros((steps_total, 2))
    ferror        = np.zeros(steps_total)
    timestamps    = np.zeros(steps_total)
    heights       = np.zeros((steps_total, 2))   # base z for both robots

    home_targets = gait_leader.get_home_targets()

    print(f"Simulating {duration} s  |  mode={mode}  |  ctrl={CTRL_HZ} Hz  |"
          f"  phys={PHYS_HZ} Hz  |  warmup={WARMUP_S} s")

    # ── Simulation ────────────────────────────────────────────────────────────
    for step in range(steps_total):
        t = data.time

        l_pos, l_yaw, l_q, l_dq = _get_state(data, 0)
        f_pos, f_yaw, f_q, f_dq = _get_state(data, 1)

        if t < WARMUP_S:
            # Stand still: track home targets to let physics settle
            l_torques = pd_torques(home_targets, l_q, l_dq)
            f_torques = pd_torques(home_targets, f_q, f_dq)
        else:
            # Leader: commanded by trajectory planner
            l_vx, l_vy, l_wz = leader_traj.get_velocity(t, l_pos, l_yaw)
            l_targets = gait_leader.get_targets(t, l_vx, l_vy, l_wz)
            l_torques = pd_torques(l_targets, l_q, l_dq)

            # Follower: commanded by formation controller
            f_vx, f_vy, f_wz = follower_ctrl.get_velocity(
                l_pos, l_yaw, f_pos, f_yaw
            )
            f_targets = gait_follower.get_targets(t, f_vx, f_vy, f_wz)
            f_torques = pd_torques(f_targets, f_q, f_dq)

        _set_ctrl(data, l_torques, 0)
        _set_ctrl(data, f_torques, 1)

        # Advance physics
        for _ in range(SUBSTEPS):
            mujoco.mj_step(model, data)

        # Record
        traj_leader[step]   = l_pos
        traj_follower[step] = f_pos
        ferror[step]        = follower_ctrl.formation_error(l_pos, l_yaw, f_pos)
        timestamps[step]    = t
        heights[step, 0]    = data.qpos[2]        # leader base z
        heights[step, 1]    = data.qpos[NQ + 2]   # follower base z

        if step % (CTRL_HZ * 2) == 0:
            print(f"  t={t:5.1f} s | leader=({l_pos[0]:+.2f}, {l_pos[1]:+.2f}) "
                  f"| follower=({f_pos[0]:+.2f}, {f_pos[1]:+.2f}) "
                  f"| formation_err={ferror[step]:.3f} m")

    print("Simulation complete.")

    # ── Visualisation ─────────────────────────────────────────────────────────
    _plot(traj_leader, traj_follower, ferror, timestamps, heights, mode)


def _plot(
    traj_leader:   np.ndarray,
    traj_follower: np.ndarray,
    ferror:        np.ndarray,
    timestamps:    np.ndarray,
    heights:       np.ndarray,
    mode:          str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        f"Unitree Go2 – Leader-Follower Formation Trot  (trajectory: {mode})",
        fontsize=13, fontweight="bold",
    )

    # ── Panel 1: top-down trajectories ────────────────────────────────────────
    ax = axes[0]
    ax.plot(traj_leader[:, 0],   traj_leader[:, 1],
            color="royalblue", lw=2.0, label="Leader (robot 1)")
    ax.plot(traj_follower[:, 0], traj_follower[:, 1],
            color="tomato", lw=2.0, ls="--", label="Follower (robot 2)")

    # Start squares, end triangles
    ax.plot(*traj_leader[0],   "bs", ms=8)
    ax.plot(*traj_follower[0], "rs", ms=8)
    ax.plot(*traj_leader[-1],  "b^", ms=8)
    ax.plot(*traj_follower[-1],"r^", ms=8)

    # Formation links every N steps
    N_LINKS = max(1, len(timestamps) // 12)
    for i in range(0, len(timestamps), N_LINKS):
        ax.plot(
            [traj_leader[i, 0], traj_follower[i, 0]],
            [traj_leader[i, 1], traj_follower[i, 1]],
            color="gray", lw=0.8, alpha=0.6,
        )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Robot Trajectories (top-down)")
    ax.legend(loc="upper right")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    # ── Panel 2: formation error ──────────────────────────────────────────────
    ax2 = axes[1]
    ax2.plot(timestamps, ferror, color="darkorange", lw=1.5, label="Formation error")
    ax2.axhline(0.0, color="gray", ls=":", lw=1.0, label="Ideal (0 m error)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Formation Error (m)")
    ax2.set_title("Leader–Follower Distance Error")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # ── Panel 3: base heights ─────────────────────────────────────────────────
    ax3 = axes[2]
    ax3.plot(timestamps, heights[:, 0], color="royalblue", lw=1.5, label="Leader base z")
    ax3.plot(timestamps, heights[:, 1], color="tomato",    lw=1.5, ls="--",
             label="Follower base z")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Base Height (m)")
    ax3.set_title("Robot Base Heights")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    out = Path(__file__).parent / "formation_result.png"
    plt.savefig(str(out), dpi=150, bbox_inches="tight")
    print(f"Plot saved → {out}")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Go2 formation simulation")
    parser.add_argument(
        "--mode", choices=["circle", "straight", "figure8"],
        default="circle", help="Leader trajectory type (default: circle)",
    )
    parser.add_argument(
        "--duration", type=float, default=20.0,
        help="Simulation duration in seconds (default: 20)",
    )
    args = parser.parse_args()
    run(mode=args.mode, duration=args.duration)
