"""Coordinate and unit transforms for Unreal consumers."""

from __future__ import annotations

from dataclasses import dataclass
import math

from bridge.contracts import (
    DroneStatePacket,
    PoseState,
    SIM_TO_UNREAL_COORDINATE_MODE,
)


CENTIMETERS_PER_METER = 100.0
DEGREES_PER_RADIAN = 180.0 / math.pi


@dataclass(frozen=True)
class UnrealLocation:
    x_cm: float
    y_cm: float
    z_cm: float


@dataclass(frozen=True)
class UnrealRotation:
    roll_deg: float
    pitch_deg: float
    yaw_deg: float


@dataclass(frozen=True)
class UnrealTransform:
    location: UnrealLocation
    rotation: UnrealRotation


def pose_to_unreal_transform(
    pose: PoseState,
    coordinate_mode: str = SIM_TO_UNREAL_COORDINATE_MODE,
) -> UnrealTransform:
    if coordinate_mode != SIM_TO_UNREAL_COORDINATE_MODE:
        raise ValueError(f"unsupported coordinate_mode={coordinate_mode}")

    location = UnrealLocation(
        x_cm=pose.x * CENTIMETERS_PER_METER,
        y_cm=-pose.y * CENTIMETERS_PER_METER,
        z_cm=pose.z * CENTIMETERS_PER_METER,
    )
    rotation = UnrealRotation(
        roll_deg=-(pose.roll * DEGREES_PER_RADIAN),
        pitch_deg=pose.pitch * DEGREES_PER_RADIAN,
        yaw_deg=-(pose.yaw * DEGREES_PER_RADIAN),
    )
    return UnrealTransform(location=location, rotation=rotation)


def packet_to_unreal_transform(
    packet: DroneStatePacket,
    coordinate_mode: str = SIM_TO_UNREAL_COORDINATE_MODE,
) -> UnrealTransform:
    return pose_to_unreal_transform(packet.pose, coordinate_mode=coordinate_mode)
