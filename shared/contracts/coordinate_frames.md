# Coordinate Frames

This document makes the `sim -> Unreal` transform explicit.

## Canonical Simulation Frame

The canonical packet uses the simulation's world/body conventions as they exist
today in `sim`.

World frame:

- right-handed
- `+x`: forward
- `+y`: left
- `+z`: up

Attitude convention:

- ZYX Euler order
- `roll = phi`
- `pitch = theta`
- `yaw = psi`

Operational meaning from the current dynamics:

- zero attitude aligns body and world axes
- positive pitch tilts thrust toward `+x`
- positive roll tilts thrust toward `-y`
- gravity acts along `-z`

## Unreal Frame

Unreal world frame:

- left-handed
- `+X`: forward
- `+Y`: right
- `+Z`: up

Unreal transform application uses:

- location in centimeters
- rotation in degrees

## Position Mapping

Canonical simulation position in meters:

- `x_s`
- `y_s`
- `z_s`

Unreal position in centimeters:

- `X_u = 100 * x_s`
- `Y_u = -100 * y_s`
- `Z_u = 100 * z_s`

The sign flip on `y` converts the canonical right-handed frame into Unreal's
left-handed frame while preserving forward and up.

## Rotation Mapping

Canonical simulation Euler angles in radians:

- `roll_s`
- `pitch_s`
- `yaw_s`

Unreal rotator angles in degrees:

- `Roll_u = -deg(roll_s)`
- `Pitch_u = deg(pitch_s)`
- `Yaw_u = -deg(yaw_s)`

Where `deg(a) = a * 180 / pi`.

This mirrors the handedness change across the `y` axis. The sign choices must
remain paired with the position transform above.

## Angular Velocity And Twist

The canonical packet keeps angular velocity in simulation/body units:

- `p`
- `q`
- `r`

These are not applied directly to Unreal in the first milestone. Unreal uses
pose interpolation between received packets instead of trying to integrate the
twist locally.

## Validation Procedure

Before trusting perception or dataset generation, validate the transform with
three manual checks:

1. Positive `x` in `sim` moves the DroneProxy forward in Unreal.
2. Positive `z` in `sim` moves the DroneProxy upward in Unreal.
3. A positive yaw sweep in `sim` rotates the DroneProxy in the documented
   direction in Unreal.

If a visual mismatch is found, update this contract and the shared transform
helper together. Do not apply undocumented sign fixes inside a Blueprint.
