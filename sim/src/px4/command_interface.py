"""Minimal PX4 command helpers built on MAVSDK offboard primitives."""

from __future__ import annotations

from typing import Any


def _require_offboard_types():
    try:
        from mavsdk.offboard import OffboardError, VelocityNedYaw
    except ImportError as exc:
        raise RuntimeError(
            "mavsdk offboard support is unavailable. Install `mavsdk` in the sim environment first."
        ) from exc
    return OffboardError, VelocityNedYaw


class Px4CommandInterface:
    """Thin wrapper around MAVSDK action/offboard APIs."""

    def __init__(self, system: Any) -> None:
        self._system = system

    async def arm(self) -> None:
        await self._system.action.arm()

    async def disarm(self) -> None:
        await self._system.action.disarm()

    async def hold_velocity_ned(self, yaw_deg: float = 0.0) -> None:
        _, VelocityNedYaw = _require_offboard_types()
        await self._system.offboard.set_velocity_ned(VelocityNedYaw(0.0, 0.0, 0.0, yaw_deg))

    async def set_velocity_ned(self, north_m_s: float, east_m_s: float, down_m_s: float, yaw_deg: float) -> None:
        _, VelocityNedYaw = _require_offboard_types()
        await self._system.offboard.set_velocity_ned(
            VelocityNedYaw(north_m_s, east_m_s, down_m_s, yaw_deg)
        )

    async def start_offboard(self) -> None:
        OffboardError, _ = _require_offboard_types()
        try:
            await self._system.offboard.start()
        except OffboardError as exc:
            raise RuntimeError(f"Failed to start PX4 offboard mode: {exc}") from exc

    async def stop_offboard(self) -> None:
        OffboardError, _ = _require_offboard_types()
        try:
            await self._system.offboard.stop()
        except OffboardError as exc:
            raise RuntimeError(f"Failed to stop PX4 offboard mode: {exc}") from exc
