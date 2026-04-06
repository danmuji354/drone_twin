"""State packet builders for sim-to-Unreal transport."""

from __future__ import annotations

from typing import Protocol

from bridge.contracts import (
    BiasState,
    DRONE_STATE_SCHEMA_VERSION,
    DroneStatePacket,
    HealthState,
    PoseState,
    TwistState,
)


class QuadStateLike(Protocol):
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    phi: float
    theta: float
    psi: float
    p: float
    q: float
    r: float


class HealthLike(Protocol):
    lambda_1: float
    lambda_2: float
    lambda_3: float
    lambda_4: float


def build_drone_state_packet(
    *,
    session_id: str,
    t_sim: float,
    frame: int,
    state: QuadStateLike,
    health: HealthLike | None = None,
    d_phi: float | None = None,
    d_theta: float | None = None,
) -> DroneStatePacket:
    pose = PoseState(
        x=float(state.x),
        y=float(state.y),
        z=float(state.z),
        roll=float(state.phi),
        pitch=float(state.theta),
        yaw=float(state.psi),
    )
    twist = TwistState(
        vx=float(state.vx),
        vy=float(state.vy),
        vz=float(state.vz),
        p=float(state.p),
        q=float(state.q),
        r=float(state.r),
    )
    packet_health = None
    if health is not None:
        packet_health = HealthState(
            lambda_1=float(health.lambda_1),
            lambda_2=float(health.lambda_2),
            lambda_3=float(health.lambda_3),
            lambda_4=float(health.lambda_4),
        )
    packet_bias = None
    if d_phi is not None and d_theta is not None:
        packet_bias = BiasState(d_phi=float(d_phi), d_theta=float(d_theta))
    return DroneStatePacket(
        schema_version=DRONE_STATE_SCHEMA_VERSION,
        session_id=session_id,
        t_sim=float(t_sim),
        frame=int(frame),
        pose=pose,
        twist=twist,
        health=packet_health,
        bias=packet_bias,
    )
