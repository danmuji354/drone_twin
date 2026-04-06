"""Basic proportional altitude controller."""

from __future__ import annotations


class AltitudeController:
    def __init__(self, kp: float = 4.0, mass: float = 1.0, gravity: float = 9.81) -> None:
        self.kp = kp
        self.mass = mass
        self.gravity = gravity

    def compute_thrust(self, target_altitude: float, current_altitude: float) -> float:
        altitude_error = target_altitude - current_altitude
        commanded_acceleration = self.kp * altitude_error
        thrust = self.mass * (self.gravity + commanded_acceleration)
        return max(0.0, thrust)


def main() -> None:
    controller = AltitudeController(kp=3.5, mass=1.1)
    target_altitude = 2.0

    for current_altitude in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        thrust = controller.compute_thrust(target_altitude, current_altitude)
        print(
            f"target_altitude={target_altitude:0.2f} m, "
            f"current_altitude={current_altitude:0.2f} m, "
            f"thrust={thrust:0.3f} N"
        )


if __name__ == "__main__":
    main()
