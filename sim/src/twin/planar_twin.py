"""Planar 2D digital twin with altitude and pitch control."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_SRC = Path(__file__).resolve().parents[1]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from control.planar_controller import (  # noqa: E402
    PlanarController,
    PlanarControllerGains,
    PlanarVehicleParams,
)


@dataclass
class PlanarState:
    x: float = 0.0
    vx: float = 0.0
    z: float = 0.0
    vz: float = 0.0
    theta: float = 0.0
    omega: float = 0.0


class PlanarQuadrotorTwin:
    """Euler-integrated planar drone model."""

    def __init__(self, params: PlanarVehicleParams | None = None) -> None:
        self.params = params or PlanarVehicleParams()
        self.state = PlanarState()

    def step(self, F_L: float, F_R: float) -> tuple[PlanarState, float, float, float]:
        thrust_sum = F_L + F_R

        x_ddot = (
            -(thrust_sum * math.sin(self.state.theta)) - self.params.c_x * self.state.vx
        ) / self.params.m
        z_ddot = (
            (thrust_sum * math.cos(self.state.theta))
            - (self.params.m * self.params.g)
            - (self.params.c_z * self.state.vz)
        ) / self.params.m
        theta_ddot = (
            self.params.l * (F_R - F_L) - self.params.c_theta * self.state.omega
        ) / self.params.Iyy

        self.state.vx += x_ddot * self.params.dt
        self.state.x += self.state.vx * self.params.dt
        self.state.vz += z_ddot * self.params.dt
        self.state.z += self.state.vz * self.params.dt
        self.state.omega += theta_ddot * self.params.dt
        self.state.theta += self.state.omega * self.params.dt

        if self.state.z < 0.0:
            self.state.z = 0.0
            self.state.vz = max(0.0, self.state.vz)

        return PlanarState(**vars(self.state)), x_ddot, z_ddot, theta_ddot


def reference_trajectory(time_s: float) -> tuple[float, float]:
    z_ref = 1.0
    theta_ref = math.radians(30.0)
    return z_ref, theta_ref


def save_plot(
    times: list[float],
    x_hist: list[float],
    z_hist: list[float],
    theta_hist: list[float],
    z_ref_hist: list[float],
    theta_ref_hist: list[float],
    left_hist: list[float],
    right_hist: list[float],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)

    axes[0].plot(times, z_hist, label="z")
    axes[0].plot(times, z_ref_hist, "--", label="z_ref")
    axes[0].set_ylabel("z [m]")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(times, theta_hist, label="theta")
    axes[1].plot(times, theta_ref_hist, "--", label="theta_ref")
    axes[1].set_ylabel("theta [rad]")
    axes[1].grid(True)
    axes[1].legend()

    axes[2].plot(times, left_hist, label="F_L")
    axes[2].plot(times, right_hist, label="F_R")
    axes[2].set_ylabel("thrust [N]")
    axes[2].grid(True)
    axes[2].legend()

    axes[3].plot(times, x_hist, label="x")
    axes[3].set_ylabel("x [m]")
    axes[3].set_xlabel("time [s]")
    axes[3].grid(True)
    axes[3].legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_simulation(duration_s: float = 6.0) -> Path:
    params = PlanarVehicleParams()
    gains = PlanarControllerGains(k_pz=3.0, k_dz=2.5, k_ptheta=4.0, k_dtheta=1.5)
    controller = PlanarController(params=params, gains=gains)
    twin = PlanarQuadrotorTwin(params=params)
    twin.state.z = 0.8

    step_count = int(duration_s / params.dt)
    log_interval = 50

    times: list[float] = []
    x_hist: list[float] = []
    vx_hist: list[float] = []
    z_hist: list[float] = []
    vz_hist: list[float] = []
    theta_hist: list[float] = []
    omega_hist: list[float] = []
    z_ref_hist: list[float] = []
    theta_ref_hist: list[float] = []
    left_hist: list[float] = []
    right_hist: list[float] = []

    print("time_s,x_m,vx_mps,z_m,vz_mps,theta_rad,omega_radps,F_L_n,F_R_n")
    for step_idx in range(step_count + 1):
        time_s = step_idx * params.dt
        z_ref, theta_ref = reference_trajectory(time_s)
        state = twin.state
        rotor_command = controller.compute_control(
            z_ref=z_ref,
            theta_ref=theta_ref,
            z=state.z,
            vz=state.vz,
            theta=state.theta,
            omega=state.omega,
        )

        state_after_step, _, _, _ = twin.step(rotor_command.F_L, rotor_command.F_R)

        times.append(time_s)
        x_hist.append(state_after_step.x)
        vx_hist.append(state_after_step.vx)
        z_hist.append(state_after_step.z)
        vz_hist.append(state_after_step.vz)
        theta_hist.append(state_after_step.theta)
        omega_hist.append(state_after_step.omega)
        z_ref_hist.append(z_ref)
        theta_ref_hist.append(theta_ref)
        left_hist.append(rotor_command.F_L)
        right_hist.append(rotor_command.F_R)

        if step_idx % log_interval == 0 or step_idx == step_count:
            print(
                f"{time_s:0.2f},{state_after_step.x:0.3f},{state_after_step.vx:0.3f},"
                f"{state_after_step.z:0.3f},{state_after_step.vz:0.3f},"
                f"{state_after_step.theta:0.3f},{state_after_step.omega:0.3f},"
                f"{rotor_command.F_L:0.3f},{rotor_command.F_R:0.3f}"
            )

    output_path = Path(__file__).resolve().parents[2] / "data" / "logs" / "planar_twin_run.png"
    save_plot(
        times=times,
        x_hist=x_hist,
        z_hist=z_hist,
        theta_hist=theta_hist,
        z_ref_hist=z_ref_hist,
        theta_ref_hist=theta_ref_hist,
        left_hist=left_hist,
        right_hist=right_hist,
        output_path=output_path,
    )
    print(f"saved_plot={output_path}")
    return output_path


if __name__ == "__main__":
    run_simulation()
