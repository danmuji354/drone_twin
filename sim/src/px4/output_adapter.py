"""Adapt controller-frame references into PX4 offboard-safe commands."""

from __future__ import annotations

import math
from dataclasses import dataclass

from px4.contracts import VelocityYawReference


@dataclass(frozen=True)
class Px4VelocityNedYawCommand:
    north_m_s: float
    east_m_s: float
    down_m_s: float
    yaw_deg: float


def adapt_velocity_reference_to_px4(reference: VelocityYawReference) -> Px4VelocityNedYawCommand:
    """Convert controller-frame velocity+yaw into PX4 NED velocity+yaw command."""

    vx = _finite_or_zero(reference.vx)
    vy = _finite_or_zero(reference.vy)
    vz = _finite_or_zero(reference.vz)
    yaw_deg = math.degrees(-_finite_or_zero(reference.yaw))
    return Px4VelocityNedYawCommand(
        north_m_s=vx,
        east_m_s=-vy,
        down_m_s=-vz,
        yaw_deg=_wrap_degrees(yaw_deg),
    )


def _wrap_degrees(angle_deg: float) -> float:
    return math.degrees(math.atan2(math.sin(math.radians(angle_deg)), math.cos(math.radians(angle_deg))))


def _finite_or_zero(value: float) -> float:
    value = float(value)
    return value if math.isfinite(value) else 0.0
