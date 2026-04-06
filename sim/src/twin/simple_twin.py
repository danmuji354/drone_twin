"""Minimal vertical digital twin for a quadrotor with thrust degradation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VerticalState:
    z: float = 0.0
    vz: float = 0.0


class SimpleQuadrotorTwin:
    """Simple 1D vertical dynamics model with drag and actuator effectiveness."""

    def __init__(
        self,
        mass: float = 1.0,
        gravity: float = 9.81,
        damping: float = 0.15,
        dt: float = 0.05,
    ) -> None:
        self.mass = mass
        self.gravity = gravity
        self.damping = damping
        self.dt = dt
        self.state = VerticalState()

    def step(self, commanded_thrust: float, lambda_efficiency: float = 1.0) -> tuple[VerticalState, float, float]:
        """Advance the model by one timestep with a degraded thrust input."""
        actual_thrust = max(0.0, lambda_efficiency) * commanded_thrust
        acceleration = (
            actual_thrust
            - (self.mass * self.gravity)
            - (self.damping * self.state.vz)
        ) / self.mass
        self.state.vz += acceleration * self.dt
        self.state.z += self.state.vz * self.dt

        if self.state.z < 0.0:
            self.state.z = 0.0
            self.state.vz = max(0.0, self.state.vz)

        return VerticalState(z=self.state.z, vz=self.state.vz), actual_thrust, acceleration


def lambda_schedule(step_idx: int) -> float:
    """Piecewise actuator effectiveness profile."""
    if step_idx < 12:
        return 1.0
    if step_idx < 20:
        return 0.75
    if step_idx < 26:
        return 0.55
    return 0.85


def run_simulation() -> None:
    twin = SimpleQuadrotorTwin(mass=1.1, damping=0.35, dt=0.1)
    hover_thrust = twin.mass * twin.gravity
    commanded_thrust = hover_thrust + 2.0

    print("time_s,z_m,vz_mps,lambda,thrust_cmd_n,thrust_actual_n,accel_mps2")
    for step_idx in range(40):
        if step_idx > 24:
            commanded_thrust = hover_thrust - 1.0

        lambda_efficiency = lambda_schedule(step_idx)
        state, actual_thrust, acceleration = twin.step(commanded_thrust, lambda_efficiency)
        time_s = step_idx * twin.dt
        print(
            f"{time_s:0.2f},{state.z:0.3f},{state.vz:0.3f},"
            f"{lambda_efficiency:0.2f},{commanded_thrust:0.3f},"
            f"{actual_thrust:0.3f},{acceleration:0.3f}"
        )


if __name__ == "__main__":
    run_simulation()
