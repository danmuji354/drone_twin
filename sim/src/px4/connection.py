"""PX4 connection configuration and MAVSDK system bootstrap helpers."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, fields
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Px4ConnectionConfig:
    system_address: str = "udpin://0.0.0.0:14540"
    px4_source_dir: Path = Path("/workspace/vendor/PX4-Autopilot")
    sitl_make_target: str = "px4_sitl"
    sitl_model: str = "jmavsim"
    sitl_headless: bool = True
    sitl_startup_wait_s: float = 8.0
    connect_timeout_s: float = 20.0
    state_timeout_s: float = 5.0
    health_timeout_s: float = 20.0
    offboard_hold_s: float = 3.0
    arm_before_offboard: bool = False
    offboard_yaw_deg: float = 0.0


def _require_mavsdk():
    try:
        from mavsdk import System
    except ImportError as exc:
        raise RuntimeError(
            "mavsdk is not installed. Rebuild the sim image after updating requirements.txt "
            "or install it inside the running container with `pip install mavsdk`."
        ) from exc
    return System


def _first_async_value(async_iterable: Any, timeout_s: float):
    async def _inner():
        iterator = async_iterable.__aiter__()
        return await iterator.__anext__()

    return asyncio.wait_for(_inner(), timeout=timeout_s)


def load_px4_connection_config(config_path: str | Path | None) -> Px4ConnectionConfig:
    if config_path is None:
        return Px4ConnectionConfig()

    path = Path(config_path)
    payload = json.loads(path.read_text())
    allowed = {field.name for field in fields(Px4ConnectionConfig)}
    overrides = {key: value for key, value in payload.items() if key in allowed}
    if "px4_source_dir" in overrides:
        overrides["px4_source_dir"] = Path(overrides["px4_source_dir"])
    return Px4ConnectionConfig(**overrides)


async def connect_system(config: Px4ConnectionConfig):
    System = _require_mavsdk()
    system = System()
    await system.connect(system_address=config.system_address)
    await wait_for_connection(system, timeout_s=config.connect_timeout_s)
    return system


async def wait_for_connection(system: Any, timeout_s: float) -> Any:
    state = await _first_async_value(
        _iter_until_connected(system.core.connection_state()),
        timeout_s=timeout_s,
    )
    return state


async def _iter_until_connected(connection_state_stream: Any):
    async for state in connection_state_stream:
        if getattr(state, "is_connected", False):
            yield state
            return
