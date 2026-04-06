"""Minimal PX4-to-Unreal UDP stream runner."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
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
from px4.connection import Px4ConnectionConfig, connect_system, load_px4_connection_config
from px4.sitl import launch_px4_sitl
from px4.state_adapter import adapt_px4_state_to_controller
from px4.state_interface import read_px4_6dof_state, wait_for_local_position_estimate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream PX4 state to the existing Unreal UDP receiver.")
    parser.add_argument(
        "--px4-config",
        default="data/configs/px4_supervisor_6dof.example.json",
        help="PX4 connection config path, relative to sim/ root.",
    )
    parser.add_argument(
        "--bridge-config",
        default="data/configs/quad3d_live_bridge.example.json",
        help="Bridge config path, relative to sim/ root.",
    )
    parser.add_argument("--launch-sitl", action="store_true", help="Launch PX4 SITL before connecting.")
    parser.add_argument("--duration-s", type=float, default=15.0, help="Stream duration in seconds.")
    parser.add_argument("--bridge-enabled", action="store_true", help="Force-enable UDP streaming.")
    parser.add_argument("--bridge-host", type=str, default=None, help="Override Unreal receiver host.")
    parser.add_argument("--bridge-port", type=int, default=None, help="Override Unreal receiver port.")
    parser.add_argument("--session-id", type=str, default=None, help="Use an explicit session id.")
    parser.add_argument("--record-telemetry", action="store_true", help="Write streamed packets to session JSONL.")
    parser.add_argument("--no-record-telemetry", action="store_true", help="Disable JSONL telemetry logging.")
    parser.add_argument("--log-every-n-frames", type=int, default=60, help="Print every N transmitted frames.")
    return parser.parse_args()


def merge_bridge_config(args: argparse.Namespace) -> BridgeConfig:
    config = BridgeConfig.from_json_file(args.bridge_config) if args.bridge_config else BridgeConfig()
    overrides: dict[str, Any] = {}
    if args.bridge_enabled:
        overrides["enabled"] = True
    if args.bridge_host is not None:
        overrides["host"] = args.bridge_host
    if args.bridge_port is not None:
        overrides["port"] = args.bridge_port
    if args.session_id is not None:
        overrides["session_id"] = args.session_id
    if args.record_telemetry:
        overrides["record_telemetry"] = True
    if args.no_record_telemetry:
        overrides["record_telemetry"] = False
    return BridgeConfig(**(asdict(config) | overrides))


def write_runtime_manifest(
    *,
    session_paths: SessionPaths,
    bridge_config: BridgeConfig,
    px4_config: Px4ConnectionConfig,
    duration_s: float,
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
            "px4_stream": {
                "duration_s": duration_s,
                "system_address": px4_config.system_address,
                "sitl_make_target": px4_config.sitl_make_target,
                "sitl_model": px4_config.sitl_model,
            },
            "outputs": {
                "telemetry_dir": str(session_paths.telemetry_dir),
                "captures_dir": str(session_paths.captures_dir),
                "metadata_dir": str(session_paths.metadata_dir),
            },
        },
    )


async def run_stream_loop(
    *,
    px4_config: Px4ConnectionConfig,
    bridge_config: BridgeConfig,
    duration_s: float,
    launch_sitl_process: bool,
    log_every_n_frames: int,
) -> None:
    sitl_process = launch_px4_sitl(px4_config) if launch_sitl_process else None
    session_id = bridge_config.resolve_session_id(fallback_label="px4_unreal_stream")
    session_paths = SessionPaths.create(bridge_config.session_root, session_id)
    write_runtime_manifest(
        session_paths=session_paths,
        bridge_config=bridge_config,
        px4_config=px4_config,
        duration_s=duration_s,
    )

    sender = UnrealUdpSender(bridge_config) if bridge_config.enabled else None
    telemetry_path = session_paths.telemetry_dir / "drone_state_stream.jsonl"
    telemetry_writer = TelemetryJsonlWriter(telemetry_path) if bridge_config.record_telemetry else None
    frame = 0
    first_timestamp_s: float | None = None
    wall_start = time.monotonic()
    poll_period_s = min(0.02, 1.0 / max(bridge_config.stream_rate_hz * 2.0, 1.0))

    try:
        if sitl_process is not None:
            await asyncio.sleep(px4_config.sitl_startup_wait_s)

        system = await connect_system(px4_config)
        await wait_for_local_position_estimate(system, timeout_s=px4_config.health_timeout_s)

        print(f"session_id={session_paths.session_id}")
        print(f"session_root={session_paths.root}")
        print(f"bridge_enabled={bridge_config.enabled}")
        print(f"telemetry_jsonl={telemetry_path}")

        end_time = asyncio.get_running_loop().time() + duration_s
        while asyncio.get_running_loop().time() < end_time:
            raw_state = await read_px4_6dof_state(system, timeout_s=px4_config.state_timeout_s)
            state = adapt_px4_state_to_controller(raw_state)

            if raw_state.timestamp_s is not None:
                if first_timestamp_s is None:
                    first_timestamp_s = raw_state.timestamp_s
                t_sim = max(0.0, raw_state.timestamp_s - first_timestamp_s)
            else:
                t_sim = max(0.0, time.monotonic() - wall_start)

            packet = build_drone_state_packet(
                session_id=session_paths.session_id,
                t_sim=t_sim,
                frame=frame,
                state=state,
            )

            sent = False
            if sender is not None:
                sent = sender.send_if_due(packet)
            if telemetry_writer is not None and (sender is None or sent):
                telemetry_writer.write_packet(packet)

            if sent and frame % max(1, log_every_n_frames) == 0:
                print(
                    "px4_unreal_frame="
                    f"frame={frame}, t_sim={t_sim:.3f}, x={state.x:.3f}, y={state.y:.3f}, z={state.z:.3f}, "
                    f"phi={state.phi:.3f}, theta={state.theta:.3f}, psi={state.psi:.3f}, "
                    f"vx={state.vx:.3f}, vy={state.vy:.3f}, vz={state.vz:.3f}, "
                    f"armed={state.armed}, mode={state.flight_mode}"
                )

            frame += 1
            await asyncio.sleep(poll_period_s)
    finally:
        if sender is not None:
            sender.close()
        if telemetry_writer is not None:
            telemetry_writer.close()
        if sitl_process is not None:
            sitl_process.terminate()
            try:
                await asyncio.to_thread(sitl_process.wait, timeout=5)
            except Exception:
                sitl_process.kill()


def main() -> None:
    args = parse_args()
    px4_config = load_px4_connection_config(args.px4_config)
    bridge_config = merge_bridge_config(args)
    asyncio.run(
        run_stream_loop(
            px4_config=px4_config,
            bridge_config=bridge_config,
            duration_s=args.duration_s,
            launch_sitl_process=args.launch_sitl,
            log_every_n_frames=args.log_every_n_frames,
        )
    )


if __name__ == "__main__":
    main()
