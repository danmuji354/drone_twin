# Unreal Receiver Setup

The Unreal runtime receiver is implemented with a thin C++ foundation:

- `ADroneProxy`
- `UDroneStateReceiverComponent`
- `FDroneStateTransformUtils`
- `FDroneStateJsonParser`

## What Exists In Code

Source lives under:

- `/Users/moo/Desktop/Projects/drone-twin/unreal/unreal_sim/Source/unreal_sim/Public`
- `/Users/moo/Desktop/Projects/drone-twin/unreal/unreal_sim/Source/unreal_sim/Private`

The receiver expects the canonical sim packet:

- schema version: `drone_state.v1`
- UDP + JSON
- sim-space SI units from `shared/contracts`

## Editor Wiring

1. Open `/Users/moo/Desktop/Projects/drone-twin/unreal/unreal_sim/unreal_sim.uproject`.
2. Let Unreal generate/compile the new C++ module.
3. Create a Blueprint class derived from `ADroneProxy`.
4. Name it something like `BP_DroneProxy`.
5. Assign a visible mesh to the `VisualMesh` component.
6. Place `BP_DroneProxy` in the level.
7. On its `DroneStateReceiver` component, set:
   - `Bind Address = 0.0.0.0`
   - `Bind Port = 9900`
   - `Stale Timeout Seconds = 0.25`
   - `Enable Interpolation = true`
   - `Interpolation Back Time Seconds = 0.05`
8. Make sure the visual mesh is not simulating physics.

## Sim-Side Pairing

From the sim side, stream to the Unreal host:

```bash
python src/bridge/live_run.py \
  --config data/configs/quad3d_live_bridge.example.json \
  --bridge-enabled
```

If `sim` is inside Docker and Unreal runs on the host, use:

- `host = host.docker.internal`
- `port = 9900`

## Expected Runtime Behavior

- The receiver binds once at `BeginPlay`.
- Valid packets update `previous/latest` snapshots only when they are strictly
  newer in both `frame` and `t_sim` within the active session.
- While a session is fresh, packets from a different `session_id` are ignored so
  late old-session traffic cannot hijack the actor.
- Interpolation uses local receive time, not `t_sim`, for render smoothing.
- If packets stop, the actor holds the last pose and becomes stale.
- When fresh packets resume after a stale gap, the receiver resumes from the new
  latest pose without trying to interpolate across the stale gap.

## Future Extension Point

`ADroneProxy` is the intended place to attach:

- RGB camera components
- depth capture components
- segmentation/mask capture components

The receiver component should remain transport-focused and should not absorb
camera or dataset export responsibilities.
