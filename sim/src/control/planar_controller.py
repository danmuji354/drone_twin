"""Planar altitude and attitude controller for a 2D drone model."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class PlanarVehicleParams:
    m: float = 1.0
    g: float = 9.81
    l: float = 0.2
    Iyy: float = 0.02
    c_z: float = 0.2
    c_theta: float = 0.02
    c_x: float = 0.1
    dt: float = 0.01
    F_max: float = 15.0
    # Protect U1 against near-90-degree pitch angles where cos(theta) approaches zero.
    cos_theta_min_abs: float = 0.2


@dataclass
class PlanarControllerGains:
    k_pz: float = 4.0
    k_dz: float = 4.0
    k_ptheta: float = 30.0
    k_dtheta: float = 10.0


@dataclass
class RotorCommand:
    F_L: float
    F_R: float
    U1: float
    U2: float
    safe_cos_theta: float


class PlanarController:
    """Compute rotor commands for altitude and pitch tracking."""

    def __init__(
        self,
        params: PlanarVehicleParams | None = None,
        gains: PlanarControllerGains | None = None,
    ) -> None:
        self.params = params or PlanarVehicleParams()
        self.gains = gains or PlanarControllerGains()

    def compute_control(
        self,
        z_ref: float,
        theta_ref: float,
        z: float,
        vz: float,
        theta: float,
        omega: float,
    ) -> RotorCommand:
        raw_cos_theta = math.cos(theta)
        safe_cos_theta = math.copysign(
            max(abs(raw_cos_theta), self.params.cos_theta_min_abs),
            raw_cos_theta if raw_cos_theta != 0.0 else 1.0,
        )

        # Altitude channel:
        # a_z_des = k_pz * (z_ref - z) - k_dz * vz
        # U1 = (m * (g + a_z_des) + c_z * vz) / cos(theta)
        a_z_des = self.gains.k_pz * (z_ref - z) - self.gains.k_dz * vz
        U1 = (self.params.m * (self.params.g + a_z_des) + self.params.c_z * vz) / safe_cos_theta

        # Pitch channel:
        # U2 = k_ptheta * (theta_ref - theta) - k_dtheta * omega
        U2 = self.gains.k_ptheta * (theta_ref - theta) - self.gains.k_dtheta * omega

        F_L = (U1 - U2 / self.params.l) / 2.0
        F_R = (U1 + U2 / self.params.l) / 2.0

        F_L = min(max(F_L, 0.0), self.params.F_max)
        F_R = min(max(F_R, 0.0), self.params.F_max)

        return RotorCommand(F_L=F_L, F_R=F_R, U1=U1, U2=U2, safe_cos_theta=safe_cos_theta)
