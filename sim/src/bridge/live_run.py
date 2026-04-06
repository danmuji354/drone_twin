"""Live sim-to-Unreal stream runner built on the existing quad3d core."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_SRC = Path(__file__).resolve().parents[1]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from bridge.contracts import BridgeConfig, SessionPaths
from bridge.session_logger import TelemetryJsonlWriter, write_session_manifest
from bridge.state_packet import build_drone_state_packet
from bridge.unreal_udp_sender import UnrealUdpSender
from control.quad3d_controller import Quad3DController, Quad3DControllerGains, Quad3DParams
from twin.quad3d_twin import SimulationStepSnapshot, simulate_case


@dataclass(frozen=True)
class LiveSimConfig:
    duration_s: float = 12.0
    case_name: str = "live_unreal_hover"
    compensation_mode: str = "estimated_lambda1234_dphidtheta_hover_full_symmetric"
    lambda_floor: float = 0.2
    fault_enabled: bool = False
    fault_severity: float = 0.6
    faulty_motors: tuple[int, ...] = (1,)
    use_measurement_noise: bool = False
    random_seed: int = 0
    verbose: bool = False
    initial_psi: float = 0.15
    hover_psi_target: float | None = 0.0
    yaw_hold_profile: str = "hover_priority"


class LiveBridgeRuntime:
    """Own transport, logging, and pacing while the core sim loop runs unchanged."""

    def __init__(
        self,
        *,
        bridge_config: BridgeConfig,
        session_paths: SessionPaths,
    ) -> None:
        self.bridge_config = bridge_config
        self.session_paths = session_paths
        self.sender = UnrealUdpSender(bridge_config) if bridge_config.enabled else None
        telemetry_path = session_paths.telemetry_dir / "drone_state_stream.jsonl"
        self.telemetry_writer = TelemetryJsonlWriter(telemetry_path) if bridge_config.record_telemetry else None
        self._wall_start: float | None = None

    def handle_snapshot(self, snapshot: SimulationStepSnapshot) -> None:
        packet = build_drone_state_packet(
            session_id=self.session_paths.session_id,
            t_sim=snapshot.t_sim,
            frame=snapshot.frame,
            state=snapshot.state,
            health=snapshot.health,
            d_phi=snapshot.d_phi,
            d_theta=snapshot.d_theta,
        )
        sent = False
        if self.sender is not None:
            sent = self.sender.send_if_due(packet)
        if self.telemetry_writer is not None and (self.sender is None or sent):
            self.telemetry_writer.write_packet(packet)
        if self.bridge_config.pace_realtime:
            self._pace(snapshot.t_sim)

    def _pace(self, t_sim: float) -> None:
        if self._wall_start is None:
            self._wall_start = time.monotonic()
            return
        deadline = self._wall_start + t_sim
        remaining = deadline - time.monotonic()
        if remaining > 0.0:
            time.sleep(remaining)

    def close(self) -> None:
        if self.sender is not None:
            self.sender.close()
        if self.telemetry_writer is not None:
            self.telemetry_writer.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the 3D quad sim with an optional Unreal UDP bridge.")
    parser.add_argument("--config", type=str, help="Optional JSON file containing BridgeConfig fields.")
    parser.add_argument("--bridge-enabled", action="store_true", help="Enable UDP streaming to Unreal.")
    parser.add_argument("--bridge-host", type=str, default=None, help="Unreal receiver host.")
    parser.add_argument("--bridge-port", type=int, default=None, help="Unreal receiver port.")
    parser.add_argument("--stream-rate-hz", type=float, default=None, help="Outgoing packet rate.")
    parser.add_argument("--session-id", type=str, default=None, help="Use an existing or explicit session id.")
    parser.add_argument("--session-root", type=str, default=None, help="Override the shared session root.")
    parser.add_argument("--record-telemetry", action="store_true", help="Write streamed packets to session JSONL.")
    parser.add_argument("--no-record-telemetry", action="store_true", help="Disable JSONL telemetry logging.")
    parser.add_argument("--pace-realtime", action="store_true", help="Run wall time in sync with sim time.")
    parser.add_argument("--no-pace-realtime", action="store_true", help="Disable wall-time pacing.")
    parser.add_argument("--duration-s", type=float, default=None, help="Simulation duration in seconds.")
    parser.add_argument("--fault-enabled", action="store_true", help="Enable the configured motor fault schedule.")
    parser.add_argument("--fault-severity", type=float, default=None, help="Fault lambda value after activation.")
    parser.add_argument(
        "--faulty-motors",
        type=str,
        default=None,
        help="Comma-separated motor indices, for example 1 or 1,3.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print the detailed sim CSV stream.")
    return parser.parse_args()


def merge_bridge_config(args: argparse.Namespace) -> BridgeConfig:
    config = BridgeConfig.from_json_file(args.config) if args.config else BridgeConfig()
    overrides: dict[str, Any] = {}
    if args.bridge_enabled:
        overrides["enabled"] = True
    if args.bridge_host is not None:
        overrides["host"] = args.bridge_host
    if args.bridge_port is not None:
        overrides["port"] = args.bridge_port
    if args.stream_rate_hz is not None:
        overrides["stream_rate_hz"] = args.stream_rate_hz
    if args.session_id is not None:
        overrides["session_id"] = args.session_id
    if args.session_root is not None:
        overrides["session_root"] = Path(args.session_root)
    if args.record_telemetry:
        overrides["record_telemetry"] = True
    if args.no_record_telemetry:
        overrides["record_telemetry"] = False
    if args.pace_realtime:
        overrides["pace_realtime"] = True
    if args.no_pace_realtime:
        overrides["pace_realtime"] = False
    return BridgeConfig(**(asdict(config) | overrides))


def merge_live_sim_config(args: argparse.Namespace) -> LiveSimConfig:
    config = LiveSimConfig()
    overrides: dict[str, Any] = {}
    if args.duration_s is not None:
        overrides["duration_s"] = args.duration_s
    if args.fault_enabled:
        overrides["fault_enabled"] = True
    if args.fault_severity is not None:
        overrides["fault_severity"] = args.fault_severity
    if args.faulty_motors is not None:
        overrides["faulty_motors"] = tuple(int(part.strip()) for part in args.faulty_motors.split(",") if part.strip())
    if args.verbose:
        overrides["verbose"] = True
    return LiveSimConfig(**(asdict(config) | overrides))


def write_runtime_manifest(
    *,
    session_paths: SessionPaths,
    bridge_config: BridgeConfig,
    live_sim_config: LiveSimConfig,
) -> None:
    write_session_manifest(
        session_paths.metadata_dir / "session_manifest.json",
        {
            "session_id": session_paths.session_id,
            "bridge": {
                "enabled": bridge_config.enabled,
                "host": bridge_config.host,
                "port": bridge_config.port,
                "stream_rate_hz": bridge_config.stream_rate_hz,
                "coordinate_mode": bridge_config.coordinate_mode,
                "record_telemetry": bridge_config.record_telemetry,
                "pace_realtime": bridge_config.pace_realtime,
                "stale_timeout_s": bridge_config.stale_timeout_s,
            },
            "live_sim": asdict(live_sim_config),
            "outputs": {
                "telemetry_dir": str(session_paths.telemetry_dir),
                "captures_dir": str(session_paths.captures_dir),
                "metadata_dir": str(session_paths.metadata_dir),
            },
        },
    )


def main() -> None:
    args = parse_args()
    bridge_config = merge_bridge_config(args)
    live_sim_config = merge_live_sim_config(args)
    session_id = bridge_config.resolve_session_id(fallback_label=live_sim_config.case_name)
    session_paths = SessionPaths.create(bridge_config.session_root, session_id)
    write_runtime_manifest(
        session_paths=session_paths,
        bridge_config=bridge_config,
        live_sim_config=live_sim_config,
    )

    gains = Quad3DControllerGains(
        k_pz=2.5,
        k_dz=3.0,
        k_pphi=8.0,
        k_dphi=3.0,
        k_ptheta=8.0,
        k_dtheta=3.0,
        k_ppsi=4.0,
        k_dpsi=2.0,
    )
    params = Quad3DParams()
    controller = Quad3DController(params=params, gains=gains)
    runtime = LiveBridgeRuntime(bridge_config=bridge_config, session_paths=session_paths)

    try:
        simulate_case(
            case_name=live_sim_config.case_name,
            controller=controller,
            params=params,
            duration_s=live_sim_config.duration_s,
            compensation_mode=live_sim_config.compensation_mode,
            lambda_floor=live_sim_config.lambda_floor,
            fault_severity=live_sim_config.fault_severity,
            faulty_motors=live_sim_config.faulty_motors,
            fault_enabled=live_sim_config.fault_enabled,
            use_measurement_noise=live_sim_config.use_measurement_noise,
            random_seed=live_sim_config.random_seed,
            verbose=live_sim_config.verbose,
            initial_psi=live_sim_config.initial_psi,
            hover_psi_target=live_sim_config.hover_psi_target,
            yaw_hold_profile=live_sim_config.yaw_hold_profile,
            step_callback=runtime.handle_snapshot,
        )
    finally:
        runtime.close()

    print(f"session_id={session_paths.session_id}")
    print(f"session_root={session_paths.root}")
    print(f"bridge_enabled={bridge_config.enabled}")
    print(f"telemetry_jsonl={session_paths.telemetry_dir / 'drone_state_stream.jsonl'}")


if __name__ == "__main__":
    main()
