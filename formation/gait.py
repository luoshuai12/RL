"""
Trot gait controller for Unitree Go2.

Architecture
------------
* Phase-based Central Pattern Generator (CPG) with fixed trot phasing:
    - Diagonal pair A (FL + RR): phase 0
    - Diagonal pair B (FR + RL): phase π
* Per-leg foot trajectory computed in the 2-D sagittal plane:
    - Swing: cubic lift + linear forward sweep
    - Stance: linear backward sweep (reaction to body motion)
* Analytic 2-D inverse kinematics maps foot targets → joint angles.
* PD torques are computed externally via :func:`pd_torques`.

Go2 joint order (matches go2.xml actuator order and qpos layout)
-----------------------------------------------------------------
Index | Name
  0   | FL_hip_joint   (abduction, x-axis)
  1   | FL_thigh_joint (flexion,   y-axis)
  2   | FL_calf_joint  (knee,      y-axis)
  3   | FR_hip_joint
  4   | FR_thigh_joint
  5   | FR_calf_joint
  6   | RL_hip_joint
  7   | RL_thigh_joint
  8   | RL_calf_joint
  9   | RR_hip_joint
 10   | RR_thigh_joint
 11   | RR_calf_joint
"""

import numpy as np

# ── Geometry ──────────────────────────────────────────────────────────────────
_L1 = 0.213   # Thigh length (m)
_L2 = 0.213   # Calf  length (m)

# ── Trot phase offsets (radians) – indexed as [FL, FR, RL, RR] ───────────────
_TROT_PHASES = np.array([0.0, np.pi, np.pi, 0.0])

# ── Leg lateral sign for hip abduction (+1 = left, -1 = right) ───────────────
_HIP_LATERAL = np.array([1, -1, 1, -1], dtype=float)

# ── Shoulder fore-aft offset from robot centroid (m) ─────────────────────────
_SHOULDER_X = np.array([0.1934, 0.1934, -0.1934, -0.1934])

# ── PD gains (position, velocity) ────────────────────────────────────────────
# [hip_abduction, thigh_flexion, knee] × 4 legs
KP = np.tile([20.0, 40.0, 40.0], 4)   # Nm / rad
KD = np.tile([0.5,  1.5,  1.5], 4)    # Nm / (rad/s)

# ── Actuator torque limits (Nm) from go2.xml ─────────────────────────────────
TORQUE_LIMITS = np.tile([23.7, 23.7, 45.43], 4)


# ──────────────────────────────────────────────────────────────────────────────
# Inverse kinematics
# ──────────────────────────────────────────────────────────────────────────────

def _leg_ik(px: float, pz: float) -> tuple[float, float]:
    """
    2-D analytic IK for one leg in the sagittal (x-z) plane.

    Convention
    ----------
    * Origin at the thigh-joint (hip flexion pivot).
    * x positive forward, z positive upward.
    * At q_thigh=0, q_knee=0 the leg points straight down (-z).

    Parameters
    ----------
    px : Foot x-position relative to hip pivot (m).
    pz : Foot z-position relative to hip pivot (m), typically negative.

    Returns
    -------
    q_thigh, q_knee : joint angles in radians.
    """
    L = np.sqrt(px ** 2 + pz ** 2)
    # Clamp to reachable range
    L = np.clip(L, 0.02, _L1 + _L2 - 0.003)

    # Cosine rule → knee angle (negative = knee bends backward on Go2)
    cos_q2 = (L ** 2 - _L1 ** 2 - _L2 ** 2) / (2.0 * _L1 * _L2)
    cos_q2 = np.clip(cos_q2, -1.0, 1.0)
    q2 = -np.arccos(cos_q2)

    # Two-link IK for thigh angle
    beta = np.arctan2(_L2 * np.sin(q2), _L1 + _L2 * np.cos(q2))
    alpha = np.arctan2(px, -pz)
    q1 = alpha - beta

    return q1, q2


# ──────────────────────────────────────────────────────────────────────────────
# Gait controller
# ──────────────────────────────────────────────────────────────────────────────

class TrotGaitController:
    """
    Phase-based trot gait with velocity-command interface.

    Parameters
    ----------
    frequency : Gait cycle frequency (Hz). Typical: 1.0 – 2.5 Hz.
    stance_height : Nominal foot height below hip pivot (m), negative value.
                    Calibrated to match Go2 natural standing posture:
                    ``-2 * L1 * cos(0.9) ≈ -0.265 m``.
    lift_height : Peak foot clearance above stance height during swing (m).
    swing_ratio : Fraction [0, 1] of each cycle spent in swing phase.
    """

    def __init__(
        self,
        frequency: float = 1.5,
        stance_height: float = -0.265,
        lift_height: float = 0.065,
        swing_ratio: float = 0.4,
    ):
        self.frequency = frequency
        self.stance_height = stance_height
        self.lift_height = lift_height
        self.swing_ratio = swing_ratio
        self._omega = 2.0 * np.pi * frequency

    def get_targets(
        self,
        t: float,
        vx: float = 0.0,
        vy: float = 0.0,
        wz: float = 0.0,
    ) -> np.ndarray:
        """
        Compute 12 joint-position targets for all legs at time *t*.

        Parameters
        ----------
        t  : Simulation time (s).
        vx : Desired forward speed (m/s).
        vy : Desired lateral speed (m/s).
        wz : Desired yaw rate (rad/s).

        Returns
        -------
        targets : (12,) array in [FL_hip, FL_thigh, FL_calf, FR_..., RL_..., RR_...] order.
        """
        targets = np.zeros(12)

        # Stride length: how far the foot travels fore/aft per gait cycle
        stride = np.clip(vx / self.frequency, -0.35, 0.35)

        for i, (phase_offset, lat_sign, shoulder_x) in enumerate(
            zip(_TROT_PHASES, _HIP_LATERAL, _SHOULDER_X)
        ):
            phi = (self._omega * t + phase_offset) % (2.0 * np.pi)
            norm = phi / (2.0 * np.pi)  # normalised phase in [0, 1)

            if norm < self.swing_ratio:
                frac = norm / self.swing_ratio  # 0 → 1 during swing
                px = stride * (frac - 0.5)
                # Smooth half-sine lift profile
                pz = self.stance_height + self.lift_height * np.sin(np.pi * frac)
            else:
                frac = (norm - self.swing_ratio) / (1.0 - self.swing_ratio)  # 0 → 1
                px = stride * (0.5 - frac)
                pz = self.stance_height

            q_thigh, q_knee = _leg_ik(px, pz)

            # Hip abduction: small corrections for lateral / turning commands
            q_hip = lat_sign * vy * 0.06 + lat_sign * wz * abs(shoulder_x) * 0.03
            # Clamp within joint limits (±1.047 rad)
            q_hip = np.clip(q_hip, -0.4, 0.4)

            idx = i * 3
            targets[idx]     = q_hip
            targets[idx + 1] = q_thigh
            targets[idx + 2] = q_knee

        return targets

    def get_home_targets(self) -> np.ndarray:
        """Return joint targets for the static home (standing) pose."""
        targets = np.zeros(12)
        for i in range(4):
            q_thigh, q_knee = _leg_ik(0.0, self.stance_height)
            targets[i * 3]     = 0.0
            targets[i * 3 + 1] = q_thigh
            targets[i * 3 + 2] = q_knee
        return targets


# ──────────────────────────────────────────────────────────────────────────────
# PD torque computation
# ──────────────────────────────────────────────────────────────────────────────

def pd_torques(
    targets: np.ndarray,
    q: np.ndarray,
    dq: np.ndarray,
) -> np.ndarray:
    """
    Compute PD torques and clamp to actuator limits.

    Parameters
    ----------
    targets : Desired joint positions (12,).
    q       : Current joint positions (12,).
    dq      : Current joint velocities (12,).

    Returns
    -------
    torques : (12,) clamped torque commands.
    """
    raw = KP * (targets - q) - KD * dq
    return np.clip(raw, -TORQUE_LIMITS, TORQUE_LIMITS)
