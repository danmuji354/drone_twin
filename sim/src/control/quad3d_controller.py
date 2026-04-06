"""Exact nonlinear altitude and attitude controller for a 3D quadrotor."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Quad3DParams:
    m: float = 1.0
    g: float = 9.81
    l: float = 0.2
    c_tau: float = 0.02
    Jx: float = 0.02
    Jy: float = 0.02
    Jz: float = 0.04
    c_x: float = 0.1
    c_y: float = 0.1
    c_z: float = 0.2
    c_p: float = 0.02
    c_q: float = 0.02
    c_r: float = 0.02
    dt: float = 0.01
    F_max: float = 15.0
    # Exact thrust command divides by cos(theta) * cos(phi). Near 90 deg roll/pitch
    # that term approaches zero, so we clamp its magnitude to keep the simulation finite.
    thrust_projection_min_abs: float = 0.25
    # Euler-angle kinematics are singular when cos(theta) -> 0. We warn before that point
    # and use a safe denominator clamp in the plant to avoid blowing up numerically.
    euler_warning_cos_abs: float = 0.2
    euler_cos_min_abs: float = 0.1


@dataclass
class Quad3DControllerGains:
    k_pz: float = 4.0
    k_dz: float = 4.0
    k_pphi: float = 20.0
    k_dphi: float = 8.0
    k_ptheta: float = 20.0
    k_dtheta: float = 8.0
    k_ppsi: float = 10.0
    k_dpsi: float = 4.0


@dataclass
class MotorCommand:
    f1: float
    f2: float
    f3: float
    f4: float
    T: float
    tau_phi: float
    tau_theta: float
    tau_psi: float
    safe_thrust_projection: float


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class Quad3DController:
    """Altitude + attitude hold controller with four-motor allocation."""

    def __init__(
        self,
        params: Quad3DParams | None = None,
        gains: Quad3DControllerGains | None = None,
    ) -> None:
        self.params = params or Quad3DParams()
        self.gains = gains or Quad3DControllerGains()

        # Motor convention (+ configuration):
        # motor 1 = front, motor 2 = right, motor 3 = rear, motor 4 = left
        # T         = f1 + f2 + f3 + f4
        # tau_phi   = l * (f2 - f4)
        # tau_theta = l * (f3 - f1)
        # tau_psi   = c_tau * (f1 - f2 + f3 - f4)
        self.allocation_matrix = np.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                [0.0, self.params.l, 0.0, -self.params.l],
                [-self.params.l, 0.0, self.params.l, 0.0],
                [self.params.c_tau, -self.params.c_tau, self.params.c_tau, -self.params.c_tau],
            ],
            dtype=float,
        )
        self.allocation_matrix_inv = np.linalg.inv(self.allocation_matrix)

    def compute_control(
        self,
        z_ref: float,
        phi_ref: float,
        theta_ref: float,
        psi_ref: float,
        z: float,
        vz: float,
        phi: float,
        theta: float,
        psi: float,
        p: float,
        q: float,
        r: float,
        vz_ref: float = 0.0,
        p_ref: float = 0.0,
        q_ref: float = 0.0,
        r_ref: float = 0.0,
    ) -> MotorCommand:
        a_z_des = self.gains.k_pz * (z_ref - z) + self.gains.k_dz * (vz_ref - vz)

        raw_projection = math.cos(theta) * math.cos(phi)
        safe_projection = math.copysign(
            max(abs(raw_projection), self.params.thrust_projection_min_abs),
            raw_projection if raw_projection != 0.0 else 1.0,
        )
        T = (self.params.m * (self.params.g + a_z_des) + self.params.c_z * vz) / safe_projection

        tau_phi = self.gains.k_pphi * wrap_angle(phi_ref - phi) + self.gains.k_dphi * (p_ref - p)
        tau_theta = self.gains.k_ptheta * wrap_angle(theta_ref - theta) + self.gains.k_dtheta * (q_ref - q)
        tau_psi = self.gains.k_ppsi * wrap_angle(psi_ref - psi) + self.gains.k_dpsi * (r_ref - r)

        desired_wrench = np.array([T, tau_phi, tau_theta, tau_psi], dtype=float)
        motor_thrusts = self.allocation_matrix_inv @ desired_wrench
        motor_thrusts = np.clip(motor_thrusts, 0.0, self.params.F_max)

        return MotorCommand(
            f1=float(motor_thrusts[0]),
            f2=float(motor_thrusts[1]),
            f3=float(motor_thrusts[2]),
            f4=float(motor_thrusts[3]),
            T=T,
            tau_phi=tau_phi,
            tau_theta=tau_theta,
            tau_psi=tau_psi,
            safe_thrust_projection=safe_projection,
        )
