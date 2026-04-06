"""Convert PX4-native telemetry into the controller-facing 6DoF state contract."""

from __future__ import annotations

import math

from px4.contracts import Controller6DoFState, Px4Raw6DoFState


def adapt_px4_state_to_controller(raw_state: Px4Raw6DoFState) -> Controller6DoFState:
    """Convert PX4 NED/FRD telemetry into x-forward, y-left, z-up controller state.

    Conversion contract:
    - x = north
    - y = -east
    - z = -down
    - phi = roll
    - theta = -pitch
    - psi = -yaw
    - vx = north_dot
    - vy = -east_dot
    - vz = -down_dot
    - p = roll_rate
    - q = -pitch_rate
    - r = -yaw_rate
    """

    _require_complete_state(raw_state)

    return Controller6DoFState(
        timestamp_s=raw_state.timestamp_s,
        x=float(raw_state.north_m),
        y=float(-raw_state.east_m),
        z=float(-raw_state.down_m),
        phi=float(raw_state.roll_rad),
        theta=float(-raw_state.pitch_rad),
        psi=float(-raw_state.yaw_rad),
        vx=float(raw_state.north_m_s),
        vy=float(-raw_state.east_m_s),
        vz=float(-raw_state.down_m_s),
        p=float(raw_state.roll_rad_s),
        q=float(-raw_state.pitch_rad_s),
        r=float(-raw_state.yaw_rad_s),
        armed=bool(raw_state.armed),
        flight_mode=raw_state.flight_mode or "UNKNOWN",
        local_position_ok=bool(raw_state.local_position_ok),
        global_position_ok=bool(raw_state.global_position_ok),
    )


def _require_complete_state(raw_state: Px4Raw6DoFState) -> None:
    required_fields = (
        "north_m",
        "east_m",
        "down_m",
        "roll_rad",
        "pitch_rad",
        "yaw_rad",
        "north_m_s",
        "east_m_s",
        "down_m_s",
        "roll_rad_s",
        "pitch_rad_s",
        "yaw_rad_s",
    )
    missing = [name for name in required_fields if getattr(raw_state, name) is None]
    if missing:
        raise ValueError(f"PX4 6DoF state is missing required fields: {', '.join(missing)}")

    for name in required_fields:
        value = float(getattr(raw_state, name))
        if not math.isfinite(value):
            raise ValueError(f"PX4 6DoF state field '{name}' is not finite: {value}")
