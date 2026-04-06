"""Minimal PX4 telemetry helpers for state reads."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Any

from px4.contracts import Px4Raw6DoFState


@dataclass(frozen=True)
class BasicPx4State:
    is_connected: bool
    is_armed: bool | None
    flight_mode: str | None
    local_position_ok: bool | None
    global_position_ok: bool | None
    north_m: float | None
    east_m: float | None
    down_m: float | None
    roll_deg: float | None
    pitch_deg: float | None
    yaw_deg: float | None


async def _maybe_first(async_iterable: Any, timeout_s: float):
    async def _inner():
        iterator = async_iterable.__aiter__()
        return await iterator.__anext__()

    try:
        return await asyncio.wait_for(_inner(), timeout=timeout_s)
    except (asyncio.TimeoutError, StopAsyncIteration):
        return None


async def wait_for_local_position_estimate(system: Any, timeout_s: float) -> Any:
    async def _inner():
        async for health in system.telemetry.health():
            if _is_local_estimate_ready(health):
                return health

    return await asyncio.wait_for(_inner(), timeout=timeout_s)


async def read_basic_state(system: Any, timeout_s: float) -> BasicPx4State:
    connection_state = await _maybe_first(system.core.connection_state(), timeout_s)
    armed_state = await _maybe_first(system.telemetry.armed(), timeout_s)
    flight_mode = await _maybe_first(system.telemetry.flight_mode(), timeout_s)
    health = await _maybe_first(system.telemetry.health(), timeout_s)
    position_velocity_ned = await _maybe_first(system.telemetry.position_velocity_ned(), timeout_s)
    attitude_euler = await _maybe_first(system.telemetry.attitude_euler(), timeout_s)

    return BasicPx4State(
        is_connected=bool(getattr(connection_state, "is_connected", False)),
        is_armed=armed_state if isinstance(armed_state, bool) else None,
        flight_mode=str(flight_mode) if flight_mode is not None else None,
        local_position_ok=_read_bool_attr(health, "is_local_position_ok"),
        global_position_ok=_read_bool_attr(health, "is_global_position_ok"),
        north_m=_read_nested_float(position_velocity_ned, "position", "north_m"),
        east_m=_read_nested_float(position_velocity_ned, "position", "east_m"),
        down_m=_read_nested_float(position_velocity_ned, "position", "down_m"),
        roll_deg=_read_float_attr(attitude_euler, "roll_deg"),
        pitch_deg=_read_float_attr(attitude_euler, "pitch_deg"),
        yaw_deg=_read_float_attr(attitude_euler, "yaw_deg"),
    )


async def read_px4_6dof_state(system: Any, timeout_s: float) -> Px4Raw6DoFState:
    armed_state = await _maybe_first(system.telemetry.armed(), timeout_s)
    flight_mode = await _maybe_first(system.telemetry.flight_mode(), timeout_s)
    health = await _maybe_first(system.telemetry.health(), timeout_s)
    position_velocity_ned = await _maybe_first(system.telemetry.position_velocity_ned(), timeout_s)
    velocity_ned = await _maybe_first(system.telemetry.velocity_ned(), timeout_s)
    attitude_euler = await _maybe_first(system.telemetry.attitude_euler(), timeout_s)
    angular_velocity_body = await _maybe_first(system.telemetry.attitude_angular_velocity_body(), timeout_s)
    odometry = await _maybe_first(system.telemetry.odometry(), timeout_s)

    return Px4Raw6DoFState(
        timestamp_s=_read_timestamp_seconds(odometry, "time_usec"),
        north_m=_read_nested_float(position_velocity_ned, "position", "north_m"),
        east_m=_read_nested_float(position_velocity_ned, "position", "east_m"),
        down_m=_read_nested_float(position_velocity_ned, "position", "down_m"),
        roll_rad=_read_deg_attr_as_rad(attitude_euler, "roll_deg"),
        pitch_rad=_read_deg_attr_as_rad(attitude_euler, "pitch_deg"),
        yaw_rad=_read_deg_attr_as_rad(attitude_euler, "yaw_deg"),
        north_m_s=_read_float_attr(velocity_ned, "north_m_s"),
        east_m_s=_read_float_attr(velocity_ned, "east_m_s"),
        down_m_s=_read_float_attr(velocity_ned, "down_m_s"),
        roll_rad_s=_read_float_attr(angular_velocity_body, "roll_rad_s"),
        pitch_rad_s=_read_float_attr(angular_velocity_body, "pitch_rad_s"),
        yaw_rad_s=_read_float_attr(angular_velocity_body, "yaw_rad_s"),
        armed=armed_state if isinstance(armed_state, bool) else None,
        flight_mode=str(flight_mode) if flight_mode is not None else None,
        local_position_ok=_read_bool_attr(health, "is_local_position_ok"),
        global_position_ok=_read_bool_attr(health, "is_global_position_ok"),
    )


def _is_local_estimate_ready(health: Any) -> bool:
    return bool(
        _read_bool_attr(health, "is_local_position_ok")
        or _read_bool_attr(health, "is_global_position_ok")
    )


def _read_bool_attr(value: Any, name: str) -> bool | None:
    if value is None or not hasattr(value, name):
        return None
    attr = getattr(value, name)
    return bool(attr)


def _read_float_attr(value: Any, name: str) -> float | None:
    if value is None or not hasattr(value, name):
        return None
    attr = getattr(value, name)
    try:
        return float(attr)
    except (TypeError, ValueError):
        return None


def _read_deg_attr_as_rad(value: Any, name: str) -> float | None:
    degrees = _read_float_attr(value, name)
    if degrees is None:
        return None
    radians = math.radians(degrees)
    if not math.isfinite(radians):
        return None
    return radians


def _read_timestamp_seconds(value: Any, name: str) -> float | None:
    raw = _read_float_attr(value, name)
    if raw is None:
        return None
    return raw / 1_000_000.0


def _read_nested_float(value: Any, parent_name: str, child_name: str) -> float | None:
    if value is None or not hasattr(value, parent_name):
        return None
    nested = getattr(value, parent_name)
    return _read_float_attr(nested, child_name)
