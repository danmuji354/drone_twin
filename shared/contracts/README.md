# Drone Twin Shared Contracts

This folder defines the stable integration contract between `sim/` and
`unreal/`.

## Purpose

- Keep the simulation state contract explicit and versioned.
- Make coordinate and unit conventions visible instead of implicit.
- Let Unreal, replay tools, and future dataset/export tooling consume the same
  canonical packet format.

## Canonical State Packet

The canonical on-wire packet is described by
[drone_state.schema.json](/Users/moo/Desktop/Projects/drone-twin/shared/contracts/drone_state.schema.json).

Required top-level fields:

- `schema_version`
- `session_id`
- `t_sim`
- `frame`
- `pose`
- `twist`

Optional top-level fields:

- `health`
- `bias`

## Versioning Rules

- `schema_version` is required on every packet.
- Consumers must reject unknown major schema versions.
- Consumers should ignore additional unknown fields when the schema version is
  otherwise compatible.

Current version:

- `drone_state.v1`

## Units

Canonical packet units stay in simulation SI units:

- position: meters
- attitude: radians
- linear velocity: meters / second
- angular velocity: radians / second
- timestamps: seconds in simulation time

Unreal does not become the source of truth. Unreal converts the canonical
packet into Unreal-native units just before transform application:

- position: centimeters
- rotation: degrees

## Frames

The detailed frame contract is documented in
[coordinate_frames.md](/Users/moo/Desktop/Projects/drone-twin/shared/contracts/coordinate_frames.md).

In short:

- canonical simulation/world frame is right-handed and z-up
- Unreal world frame is left-handed and z-up
- the bridge preserves the canonical packet and applies a documented transform
  for Unreal consumption

## Timestamps And Frames

- `t_sim` is simulation time, not wall-clock time.
- `frame` is a monotonic simulation frame index.
- Packet decimation for streaming does not change the underlying simulation
  frame numbering.
- Within one `session_id`, consumers should treat both `frame` and `t_sim` as
  strictly increasing. Late, duplicate, or non-monotonic packets should be
  ignored rather than allowed to overwrite newer state.
- Unreal interpolation should use local receive time for render smoothing, while
  `t_sim` remains the simulation-truth timestamp carried by the packet.

## Session Rules

- `session_id` is required from the first packet onward.
- One `session_id` maps to one simulation run.
- Replays, captures, labels, and future camera metadata should all use the same
  `session_id`.

Recommended format:

- UTC timestamp prefix plus a short unique suffix
- example: `20260402T183045Z_hover_fault1_a1b2c3`

## Future Extension Guidance

The current packet is state-only, but future additions should extend the root
object rather than inventing parallel packet types for every tool.

Planned extension areas:

- scenario metadata
- fault schedule metadata
- camera metadata
- labels and dataset annotations
- replay markers
- command stream correlation
