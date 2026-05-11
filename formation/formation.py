"""
Leader-follower formation controller for two Unitree Go2 robots.

Roles
-----
* **Leader**   – follows a smooth pre-programmed trajectory (circle, straight,
                 or figure-8) at a constant forward speed.
* **Follower** – uses proportional-derivative control to maintain a fixed
                 spatial offset relative to the leader's body frame.

Both controllers output (vx, vy, wz) velocity commands in the *robot's own
body frame*, which are then passed to the gait controller to generate joint
targets.
"""

import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────────────────────

def _wrap(angle: float) -> float:
    """Wrap *angle* to the interval (-π, π]."""
    return np.arctan2(np.sin(angle), np.cos(angle))


def _rot2d(heading: float) -> np.ndarray:
    """2-D rotation matrix (counter-clockwise by *heading* radians)."""
    c, s = np.cos(heading), np.sin(heading)
    return np.array([[c, -s], [s, c]])


# ──────────────────────────────────────────────────────────────────────────────
# Leader trajectory
# ──────────────────────────────────────────────────────────────────────────────

class LeaderTrajectory:
    """
    Pre-programmed leader trajectories.

    Parameters
    ----------
    mode   : ``'circle'``, ``'straight'``, or ``'figure8'``.
    radius : Circle radius (m) or figure-8 half-amplitude.
    speed  : Tangential / forward speed (m/s).
    """

    MODES = ("circle", "straight", "figure8")

    def __init__(
        self,
        mode: str = "circle",
        radius: float = 3.0,
        speed: float = 0.5,
    ):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        self.mode = mode
        self.radius = radius
        self.speed = speed
        self._omega = speed / max(radius, 0.1)

    def get_velocity(
        self,
        t: float,
        pos: np.ndarray,
        heading: float,
    ) -> tuple[float, float, float]:
        """
        Return (vx, vy, wz) velocity commands in the leader's body frame.

        Parameters
        ----------
        t       : Current simulation time (s).
        pos     : Leader world-frame position [x, y].
        heading : Leader yaw angle (rad).

        Returns
        -------
        vx, vy, wz
        """
        if self.mode == "circle":
            return self.speed, 0.0, self._omega

        elif self.mode == "straight":
            return self.speed, 0.0, 0.0

        elif self.mode == "figure8":
            # Sinusoidal yaw superimposed on forward motion
            wz = self._omega * np.sin(self._omega * t * 0.5)
            return self.speed, 0.0, float(np.clip(wz, -1.0, 1.0))

        # Unreachable (validated in __init__)
        return 0.0, 0.0, 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Follower controller
# ──────────────────────────────────────────────────────────────────────────────

class FollowerController:
    """
    PD-based leader-follower formation controller.

    The follower maintains a fixed offset in the *leader's body frame*.
    The heading controller aligns the follower's heading with the vector
    toward its target position (or the leader's heading when already close).

    Parameters
    ----------
    offset     : Desired follower position in leader body frame [dx, dy] (m).
                 Negative dx = behind the leader.
    kp_linear  : Position proportional gain (s⁻¹).
    kp_heading : Heading proportional gain.
    v_max      : Maximum forward speed command (m/s).
    vy_max     : Maximum lateral speed command (m/s).
    wz_max     : Maximum yaw-rate command (rad/s).
    align_dist : Distance threshold (m) for switching from
                 "point toward target" to "match leader heading".
    """

    def __init__(
        self,
        offset: tuple[float, float] = (-1.8, 0.0),
        kp_linear: float = 1.2,
        kp_heading: float = 2.0,
        v_max: float = 1.0,
        vy_max: float = 0.25,
        wz_max: float = 1.2,
        align_dist: float = 0.5,
    ):
        self.offset = np.asarray(offset, dtype=float)
        self.kp_linear = kp_linear
        self.kp_heading = kp_heading
        self.v_max = v_max
        self.vy_max = vy_max
        self.wz_max = wz_max
        self.align_dist = align_dist

    def get_velocity(
        self,
        leader_pos: np.ndarray,
        leader_heading: float,
        follower_pos: np.ndarray,
        follower_heading: float,
    ) -> tuple[float, float, float]:
        """
        Compute follower velocity commands.

        Parameters
        ----------
        leader_pos      : Leader world-frame [x, y] (m).
        leader_heading  : Leader yaw angle (rad).
        follower_pos    : Follower world-frame [x, y] (m).
        follower_heading: Follower yaw angle (rad).

        Returns
        -------
        vx, vy, wz  – commands in the follower's body frame.
        """
        # ── Target position in world frame ────────────────────────────────────
        R_leader = _rot2d(leader_heading)
        target_world = leader_pos + R_leader @ self.offset

        # ── Position error in world frame ────────────────────────────────────
        error_world = target_world - follower_pos
        dist = float(np.linalg.norm(error_world))

        # ── Transform error into follower body frame ──────────────────────────
        R_f_inv = _rot2d(follower_heading).T   # inverse rotation
        error_body = R_f_inv @ error_world

        vx = float(np.clip(self.kp_linear * error_body[0], -self.v_max, self.v_max))
        vy = float(np.clip(self.kp_linear * error_body[1] * 0.4, -self.vy_max, self.vy_max))

        # ── Heading control ───────────────────────────────────────────────────
        if dist > self.align_dist:
            # Point toward the target
            desired_heading = float(np.arctan2(error_world[1], error_world[0]))
        else:
            # Close enough – match the leader's heading
            desired_heading = leader_heading

        heading_err = _wrap(desired_heading - follower_heading)
        wz = float(np.clip(self.kp_heading * heading_err, -self.wz_max, self.wz_max))

        return vx, vy, wz

    def formation_error(
        self,
        leader_pos: np.ndarray,
        leader_heading: float,
        follower_pos: np.ndarray,
    ) -> float:
        """Euclidean distance between follower and its target position (m)."""
        R_leader = _rot2d(leader_heading)
        target_world = leader_pos + R_leader @ self.offset
        return float(np.linalg.norm(target_world - follower_pos))
