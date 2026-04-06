# Drone Twin

`drone-twin` is a Docker-first robotics development environment for quadrotor digital twin work. It provides a reproducible Ubuntu 22.04 container with ROS 2 Humble, Gazebo headless simulation support, PX4 SITL-oriented build dependencies, and lightweight Python modules for twin dynamics, estimation, and control.

## Project Layout

- `docker/Dockerfile`: Container image definition for ROS 2, Gazebo, PX4 SITL dependencies, and Python tooling
- `docker-compose.yml`: Local runtime entrypoint for the full environment
- `.devcontainer/devcontainer.json`: VS Code devcontainer attachment configuration
- `src/twin/simple_twin.py`: Minimal vertical quadrotor twin
- `src/estimator/estimator.py`: Residual-based estimator example
- `src/control/controller.py`: Proportional altitude controller
- `src/ros2_ws`: ROS 2 workspace root for future packages and launch files
- `scripts/build.sh`: Image build helper
- `scripts/run.sh`: Runtime helper
- `data/logs`: Container-persisted log output directory
- `data/configs`: Configuration storage for future models and experiments

## Setup

The host requirement is Docker Desktop on macOS. No local ROS, Gazebo, PX4, or Python installation is needed.

Build and start the environment:

```bash
docker-compose up --build
```

If your Docker installation exposes Compose as `docker compose`, the helper scripts handle that automatically:

```bash
./scripts/build.sh
./scripts/run.sh
```

Open a shell in the running container:

```bash
docker-compose exec drone-twin bash
```

Inside the container, source ROS 2 when working with ROS tools:

```bash
source /opt/ros/humble/setup.bash
```

## Running the Twin

From inside the running container:

```bash
python src/twin/simple_twin.py
python src/estimator/estimator.py
python src/control/controller.py
```

The `simple_twin.py` module simulates vertical-only motion with position and velocity states, aerodynamic damping, and a time-varying thrust effectiveness factor `lambda` so actuator degradation can be exercised directly in the twin. The estimator computes a residual against a noisy measurement, and the controller generates thrust commands with a proportional altitude loop.

## Unreal Bridge

The long-term sim-to-Unreal integration uses a canonical state contract under
`../shared/contracts` and a separate bridge package under `src/bridge`.

Key architectural rule:

- `sim` owns dynamics, controller, estimator, actuator health, and structural
  bias.
- `unreal` consumes the streamed state for visualization and future sensor /
  dataset work.

### Live Stream Runner

Run the live 3D case without UDP:

```bash
python src/bridge/live_run.py --duration-s 5 --no-pace-realtime
```

Run the same case with UDP streaming enabled:

```bash
python src/bridge/live_run.py \
  --config data/configs/quad3d_live_bridge.example.json \
  --bridge-enabled
```

If `sim` is running inside Docker and Unreal runs on the host machine, set the
bridge host to `host.docker.internal`.

### What Gets Sent

The bridge sends canonical JSON packets with:

- `schema_version`
- `session_id`
- `t_sim`
- `frame`
- `pose`
- `twist`
- optional `health`
- optional `bias`

Canonical packet units remain in SI units. Unreal converts them into
centimeters and degrees according to the shared coordinate-frame contract.

### Session Outputs

The bridge is session-aware from the start. A live run can create:

- `../shared/sessions/<session_id>/telemetry/drone_state_stream.jsonl`
- `../shared/sessions/<session_id>/metadata/session_manifest.json`

These outputs are intended to become the basis for replay, scenario metadata,
camera export metadata, and dataset generation later.

### Unreal Receiver Expectations

The Unreal-side implementation plan lives in:

- `../unreal/INTEGRATION_PLAN.md`

The intended first Unreal milestone is:

- receive UDP packet
- validate schema version
- convert sim coordinates into Unreal coordinates
- interpolate between packets
- update a `DroneProxy` actor transform

## ROS 2 and Simulation

The ROS 2 workspace lives in `src/ros2_ws`. After entering the container:

```bash
cd /workspace/src/ros2_ws
source /opt/ros/humble/setup.bash
colcon build
```

Gazebo and ROS integration packages are preinstalled in the image so future quadrotor worlds, sensors, and bridge nodes can be added without changing the host machine.

## Future Extensions

- Add actuator and battery fault detection on top of the residual pipeline
- Introduce control reallocation for rotor loss and degraded actuation cases
- Expand the twin from vertical motion to full 6-DoF rigid body dynamics
- Add PX4 SITL launch orchestration and ROS 2 bridge nodes for closed-loop testing

## PX4 SITL Foothold

The current repository now includes a minimal PX4 integration package under
`src/px4`. This is intentionally a foothold, not a controller migration.

Architectural rule for this phase:

- PX4 SITL owns the autopilot loop and estimator/stabilization stack.
- Python under `src/px4` acts as an external offboard/reference client.
- The existing structured quadrotor logic is not ported yet. It will later
  attach at the state-in / command-out boundary documented below.

### Project-Local PX4 Source Location

Place a PX4 source checkout in:

- `vendor/PX4-Autopilot`

The compose file mounts this into the running container as:

- `/workspace/vendor/PX4-Autopilot`

### Python Interface Files

- `src/px4/connection.py`: load config, connect MAVSDK, wait for system presence
- `src/px4/state_interface.py`: read basic PX4 telemetry state
- `src/px4/command_interface.py`: send minimal offboard/reference commands
- `src/px4/sitl.py`: launch a local PX4 SITL process from the configured source tree
- `src/px4/minimal_offboard.py`: end-to-end example for connection + state + command
- `src/px4/contracts.py`: explicit PX4-raw / controller-facing 6DoF state contracts
- `src/px4/state_adapter.py`: one-place frame/sign conversion from PX4 NED/FRD into controller-facing state
- `src/px4/output_adapter.py`: convert controller-frame references into PX4 velocity NED + yaw commands
- `src/px4/supervisor_6dof.py`: minimal 6DoF supervisor loop and future insertion point for structured logic

### Example Config

See:

- `data/configs/px4_sitl.example.json`

The defaults assume MAVSDK listens on `udpin://0.0.0.0:14540`, which matches
the common PX4 offboard API UDP port documented by PX4. The default SITL model
is `jmavsim`, because it is the smaller first foothold for the current image:
it only needs Java + `ant`, while `gz_x500` requires a broader Gazebo/GZ runtime.

### Minimal Workflow

1. Ensure the container is running:

```bash
docker compose up -d
```

2. Clone PX4 into the project-local vendor path:

```bash
cd vendor
git clone --recursive https://github.com/PX4/PX4-Autopilot.git
```

3. Rebuild the image so `mavsdk` is installed from `requirements.txt`:

```bash
docker compose build
docker compose up -d
```

4. Run the minimal Python foothold without launching SITL:

```bash
docker compose exec drone-twin bash -lc \
  "cd /workspace && python src/px4/minimal_offboard.py --config data/configs/px4_sitl.example.json"
```

5. Run the same script and let it launch PX4 SITL from the local checkout:

```bash
docker compose exec drone-twin bash -lc \
  "cd /workspace && python src/px4/minimal_offboard.py --config data/configs/px4_sitl.example.json --launch-sitl"
```

6. If you want the example to arm and briefly enter offboard hold:

```bash
docker compose exec drone-twin bash -lc \
  "cd /workspace && python src/px4/minimal_offboard.py --config data/configs/px4_sitl.example.json --launch-sitl --arm-before-offboard"
```

### 6DoF Adapter Contract

The current PX4 adapter path intentionally does **not** push the existing
motor-level controller straight into PX4. The existing controller is a
`z + attitude -> motor thrust` inner loop, while the current PX4 foothold is a
reference-level offboard path. Forcing them together immediately would create
the wrong abstraction boundary.

Instead, the repo now exposes a controller-facing 6DoF state contract:

- world frame: `x` forward/north, `y` left/west, `z` up
- attitude: `phi, theta, psi` in ZYX Euler angles
- translational velocity: `vx, vy, vz`
- angular rates: `p, q, r`

PX4-to-controller conversion is centralized in `src/px4/state_adapter.py`:

- `x = north`
- `y = -east`
- `z = -down`
- `phi = roll`
- `theta = -pitch`
- `psi = -yaw`
- `vx = north_dot`
- `vy = -east_dot`
- `vz = -down_dot`
- `p = roll_rate`
- `q = -pitch_rate`
- `r = -yaw_rate`

This matches the existing sim-side hover conventions (`x-forward, y-left, z-up`)
without scattering sign flips across the codebase.

### Structured Hover Supervisor Path

The first PX4-facing execution path is:

- `read_px4_6dof_state(...)` in `src/px4/state_interface.py`
- `adapt_px4_state_to_controller(...)` in `src/px4/state_adapter.py`
- `Px4Supervisor6DoF.step(...)` in `src/px4/supervisor_6dof.py`
- `adapt_velocity_reference_to_px4(...)` in `src/px4/output_adapter.py`
- `Px4CommandInterface.set_velocity_ned(...)` in `src/px4/command_interface.py`

The current output contract is deliberately conservative and remains
reference-level:

- controller-side output: controller-frame velocity + yaw heading
- PX4-side output: `velocity NED + yaw`

The supervisor now implements a first structured hover policy:

- position PD in `x/y/z`
- conservative yaw regulation with wrapped error
- hover-priority yaw gating when position/altitude error is still large
- low-bandwidth bounded hover trim for persistent small drift
- proxy-driven authority shaping from supervisor-level signals only
- explicit command bounds on horizontal velocity, vertical velocity, and yaw rate
- slew limits on velocity/yaw-rate changes to avoid aggressive transients

This is safer and lower-risk than trying to jump directly to actuator or
motor-level control before the PX4 insertion point is stable.

### Minimal 6DoF Supervisor Workflow

Run the minimal 6DoF supervisor against an already running PX4 SITL:

```bash
docker compose exec drone-twin bash -lc \
  "cd /workspace && python src/px4/supervisor_6dof.py --config data/configs/px4_supervisor_6dof.example.json"
```

Or launch SITL and arm/offboard from the same script:

```bash
docker compose exec drone-twin bash -lc \
  "cd /workspace && python src/px4/supervisor_6dof.py --config data/configs/px4_supervisor_6dof.example.json --launch-sitl --arm-before-offboard"
```

By default the supervisor latches the current 6DoF state as its target
(`hold_current_on_start=true`) so the first end-to-end path is hover-safe.

Important boundary:

- this supervisor is a **reference-level** hover regulator
- it does **not** do motor allocation
- its bounds are reference bounds, not motor thrust bounds
- the hover trim is also reference-level drift correction, not a motor-fault allocator

Current fault-aware foothold at the PX4 layer:

- usable proxies come from PX4 state plus supervisor-internal signals
- examples: persistent command-vs-response shortfall, trim accumulation, offboard drops
- these proxies only shape authority/gating
- they do **not** estimate per-motor health and do **not** bypass PX4 stabilization

Current bias-aware foothold at the PX4 layer:

- the supervisor treats persistent signed trim as a bounded bias-like proxy
- that proxy is used only for **directional** horizontal reference moderation
- if one horizontal axis keeps needing trim in the same direction, commands in that
  same direction are slightly attenuated
- corrective commands in the opposite direction are left intact

This keeps the PX4 layer reference-level and explainable:
it is not a motor bias estimator, and it is not a low-level compensator.

Current yaw-aware foothold at the PX4 layer:

- the supervisor tracks persistent signed yaw-rate shortfall
- if commanded yaw progression keeps outrunning achieved yaw response in one direction,
  same-direction yaw progression is attenuated
- opposite-direction corrective yaw remains available

This is still supervisor-level shaping only. It is not a yaw torque estimator and
it does not inject low-level motor compensation into the PX4 path.

Current multi-axis conservative shaping foothold:

- the supervisor computes a small combined stress proxy from
  `degradation_proxy * abs(yaw_bias_proxy)`
- this only matters when horizontal stress and yaw-side stress are both elevated
- under that condition, horizontal and yaw authority are tightened a little more

This keeps the logic bounded and explainable:
healthy operation is mostly unchanged, and the extra conservatism only appears
when both axes already look stressed.

Current stressed-SITL observability foothold:

- the supervisor now prints a `stress_summary` after each run
- that summary reports which proxy activated first, how long each proxy stayed
  elevated, how long horizontal/yaw authority stayed reduced, and the minimum
  authority scales actually reached
- it also reports activation ratios for horizontal shortfall, trim usage, and
  yaw shortfall, so a stressed run can show whether proxies stayed quiet because
  the vehicle remained healthy or simply because thresholds were not approached
- for yaw-focused runs, it also reports the signed peak yaw shortfall and the
  first step where yaw authority was actually reduced
- the default yaw-shortfall activation/full range is intentionally narrower than
  before (`0.015 / 0.06 rad/s`), based on a tiny in-repo tuning study, so
  yaw-focused stress can cross activation without making healthy runs noisy
- a follow-up micro-sweep over `yaw_directional_floor` kept the current
  `0.45` setting: it stayed quiet in healthy runs and remained more visible
  under yaw stress than nearby weaker attenuation settings
- horizontal-side validation now also compares a small `pressure` proxy:
  large horizontal error combined with high horizontal reference usage,
  which is often more informative in PX4 reference-level operation than
  pure `||v_ref - v_actual||` shortfall alone
- a follow-up micro-sweep over the horizontal pressure activation/full range
  selected a slightly more aggressive `0.15 / 0.8 m` setting: it stayed quiet
  in healthy runs while making the large/asymmetric horizontal stress cases
  visibly reduce horizontal authority without harsh collapse
- a longer horizontal-hold check then kept that setting as a provisional
  baseline: asymmetric and horizontal+yaw holds stayed clearly informative,
  while healthy long holds only showed a tiny startup transient rather than
  sustained horizontal stress
- a first mixed-stress long-hold comparison with the combined gate enabled
  and disabled showed that the combined proxy does appear, but only briefly
  and at very small magnitudes; for now it is better treated as a frozen,
  low-confidence conservative extra rather than a decision-driving feature
- the next supervisor-level signal candidate is a small attitude-side
  imbalance proxy: persistent signed roll/pitch posture under low horizontal
  reference usage and low p/q rates, intended only as a bounded hover-side
  asymmetry signal rather than a physical `d_phi` / `d_theta` estimate
- this is intended to answer practical questions such as:
  "did horizontal stress appear before yaw stress?" and
  "did the combined gate ever matter in this run?"

Two small stressed scenarios are enough to exercise the current layer:

- asymmetric offset + yaw hold:
  use a moderate `x/y/z` offset together with a nonzero yaw target
- longer trim-heavy hold:
  use a smaller but persistent horizontal offset for longer duration to see
  whether degradation proxy or signed trim bias appears first

These are still reference-level validation scenarios.
They do not require motor-level fault injection and they do not bypass PX4.

### PX4 To Unreal Preview

The Unreal receiver and UDP packet format already exist in-repo, so the
smallest PX4 visual preview path is a thin stream-only bridge:

```bash
docker compose exec drone-twin bash -lc "cd /workspace && python src/px4/live_unreal_stream.py \
  --px4-config data/configs/px4_supervisor_6dof.example.json \
  --bridge-config data/configs/quad3d_live_bridge.example.json"
```

This does not replace the PX4 supervisor. It only mirrors the current PX4
6DoF state into the existing Unreal UDP receiver on port `9900`.

To see active hover motion in Unreal, run:

1. Unreal receiver in the editor.
2. The PX4 supervisor loop.
3. This PX4-to-Unreal stream helper.

### Where The Existing Controller Fits Later

The intended next insertion point is:

- PX4 telemetry state read in `src/px4/state_interface.py`
- one-place frame conversion in `src/px4/state_adapter.py`
- supervisor/controller step in `src/px4/supervisor_6dof.py`
- reference adaptation in `src/px4/output_adapter.py`
- final PX4 command send in `src/px4/command_interface.py`

The current structured controller can attach at the `supervisor_6dof.py`
boundary once the reference-level PX4 path is ready for a richer policy.

### Current Feasibility Notes

- MAVSDK-Python is the preferred client layer here because it gives a simpler
  and safer offboard foothold than hand-rolling MAVLink messages for the first
  integration step.
- The current container, as audited, can host the Python client and PX4 source
  checkout with minimal changes.
- `gz_x500` was not available in the current image because `gz-*` CMake/runtime
  dependencies were not installed.
- `jMAVSim` is the smaller next SITL target for this repo. The Dockerfile now
  includes `openjdk-17-jdk-headless` and `ant` so the image can be rebuilt for
  that path.
