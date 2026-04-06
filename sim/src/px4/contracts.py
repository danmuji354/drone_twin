"""Explicit PX4-side state and reference contracts for the 6DoF adapter path."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Px4Raw6DoFState:
    """Raw PX4 telemetry in PX4-native conventions.

    Frame conventions:
    - position/velocity: local NED world frame
    - attitude: PX4 FRD-in-NED Euler angles
    - angular rates: FRD body rates
    """

    timestamp_s: float | None
    north_m: float | None
    east_m: float | None
    down_m: float | None
    roll_rad: float | None
    pitch_rad: float | None
    yaw_rad: float | None
    north_m_s: float | None
    east_m_s: float | None
    down_m_s: float | None
    roll_rad_s: float | None
    pitch_rad_s: float | None
    yaw_rad_s: float | None
    armed: bool | None
    flight_mode: str | None
    local_position_ok: bool | None
    global_position_ok: bool | None


@dataclass(frozen=True)
class Controller6DoFState:
    """Controller-facing hover-state contract.

    Frame conventions:
    - world frame: x forward/north, y left/west, z up
    - body frame: x forward, y left, z up
    - Euler convention: ZYX (phi roll, theta pitch, psi yaw)
    """

    timestamp_s: float | None
    x: float
    y: float
    z: float
    phi: float
    theta: float
    psi: float
    vx: float
    vy: float
    vz: float
    p: float
    q: float
    r: float
    armed: bool
    flight_mode: str
    local_position_ok: bool
    global_position_ok: bool


@dataclass(frozen=True)
class PositionYawTarget:
    """Controller-frame position + yaw target."""

    x: float
    y: float
    z: float
    yaw: float


@dataclass(frozen=True)
class VelocityYawReference:
    """Reference-level hover output.

    The PX4 path remains reference-level in this phase:
    - translational command in controller-world coordinates
    - yaw heading reference that is updated internally from a bounded yaw-rate law
    """

    vx: float
    vy: float
    vz: float
    yaw: float
