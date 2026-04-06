# Unreal Receiver Integration Plan

This document describes the first concrete Unreal-side implementation expected
by the new bridge contract.

## Scope

Unreal remains:

- visualization engine
- sensor engine
- dataset engine

Unreal is not the physics authority.

The first milestone is:

- receive canonical state packets
- convert them using the shared frame contract
- update a `DroneProxy` actor transform

## Recommended Unreal Structure

### `ADroneProxy`

Responsibilities:

- own the visible drone mesh
- own future camera components
- expose a single method such as `ApplyCanonicalState(...)` or
  `ApplyUnrealTransform(...)`
- stay render-focused, with no local flight dynamics

Suggested contents:

- root scene component
- static mesh or skeletal mesh for the drone body
- optional spring arm / spectator camera
- future RGB/depth/mask capture components

### `UDroneStateReceiverComponent` or `UDroneStateReceiverSubsystem`

Responsibilities:

- bind a UDP socket
- receive JSON packets
- parse and validate `schema_version`
- keep `previous_packet` and `latest_packet`
- track packet arrival time
- expose stale status
- provide interpolated transform samples for the `DroneProxy`

If the project will eventually support multiple proxy actors or multiple
streams, prefer a subsystem. If only a single drone is expected in the near
term, a receiver component attached to a manager actor is acceptable.

## Packet Handling

### Input

The incoming JSON packet is canonical simulation state:

- position in meters
- Euler angles in radians
- velocities in SI units
- optional health/bias

### Validation

On receive:

1. parse JSON
2. verify `schema_version == "drone_state.v1"`
3. reject packets with missing `session_id`, `t_sim`, `frame`, `pose`, or `twist`
4. reject packets that are not strictly newer in both `frame` and `t_sim`
   within the active session
5. ignore unknown extra fields

### State Storage

Keep at least:

- `PreviousPacket`
- `LatestPacket`
- `LatestReceiveWallTime`
- `SessionId`
- `IsStale`

## Transform Application

Use the shared mapping from
[coordinate_frames.md](/Users/moo/Desktop/Projects/drone-twin/shared/contracts/coordinate_frames.md):

- `X_u = 100 * x_s`
- `Y_u = -100 * y_s`
- `Z_u = 100 * z_s`
- `Roll_u = -deg(roll_s)`
- `Pitch_u = deg(pitch_s)`
- `Yaw_u = -deg(yaw_s)`

Apply the result with `SetActorLocationAndRotation`.

Recommended usage:

- location: world-space centimeters
- rotation: `FRotator(Pitch_u, Yaw_u, Roll_u)`

Keep the conversion in one place. Do not scatter sign flips across multiple
Blueprint nodes.

## Interpolation Design

Do not integrate the physics locally in Unreal.

Instead:

1. receive packet `N`
2. receive packet `N+1`
3. on each Unreal tick, interpolate between them based on local receive time
   with a small render delay buffer

Recommended approach:

- interpolate position linearly
- interpolate rotation with quaternion slerp or rotator interpolation
- target a short interpolation delay buffer, for example 1 packet interval
- if packet timing is degenerate, stale, or otherwise unsafe, fall back to the
  latest valid pose instead of forcing interpolation

This makes 30 Hz network packets look smooth at the engine render rate without
promoting Unreal into a second physics engine.

## Stale Packet Handling

Treat the stream as stale when no packet has arrived for longer than the bridge
stale timeout planning value. The current sim-side default is `0.25 s`.

When stale:

- stop advancing interpolation
- hold the last valid transform
- mark the receiver status as stale
- optionally change material/UI state for debugging
- accept a new session cleanly once the old session has actually gone stale

Do not invent local extrapolated flight motion in the first version.

## Suggested Implementation Order

1. Add a C++ or Blueprint-friendly receiver manager.
2. Receive UDP JSON on `127.0.0.1:9900` first.
3. Parse into a packet struct matching the shared schema.
4. Apply the shared sim-to-Unreal transform.
5. Drive one `ADroneProxy`.
6. Add interpolation and stale-state debug UI.

## Future Hooks

This structure supports future work without redesign:

- replay by feeding logged JSONL packets instead of live UDP
- dataset generation by letting `DroneProxy` own capture components
- perception-in-the-loop by adding a reverse command channel later
- multiple scenarios by keeping scenario/session metadata outside the proxy

## Practical Notes

- If `sim` runs inside Docker on the same machine, use `host.docker.internal`
  as the sender host in the sim bridge config and bind the Unreal receiver on
  the host.
- Keep the packet schema authoritative in `shared/contracts/`.
- If the transform looks wrong, fix the shared contract and receiver helper
  together rather than adding undocumented Blueprint offsets.
