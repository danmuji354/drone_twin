"""Minimal PX4 SITL + MAVSDK foothold example for this repository."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace
from pathlib import Path
import sys

PROJECT_SRC = Path(__file__).resolve().parents[1]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from px4.command_interface import Px4CommandInterface
from px4.connection import Px4ConnectionConfig, connect_system, load_px4_connection_config
from px4.sitl import launch_px4_sitl
from px4.state_interface import read_basic_state, wait_for_local_position_estimate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal PX4 SITL + MAVSDK offboard foothold.")
    parser.add_argument("--config", type=str, default="data/configs/px4_sitl.example.json")
    parser.add_argument("--launch-sitl", action="store_true", help="Launch PX4 SITL from the configured source dir.")
    parser.add_argument(
        "--arm-before-offboard",
        action="store_true",
        help="Arm before starting offboard hold. Default behavior remains read/connect only.",
    )
    return parser.parse_args()


async def run_minimal_offboard(config: Px4ConnectionConfig, launch_sitl_process: bool, arm_before_offboard: bool) -> None:
    sitl_process = launch_px4_sitl(config) if launch_sitl_process else None
    try:
        if sitl_process is not None:
            await asyncio.sleep(config.sitl_startup_wait_s)

        system = await connect_system(config)
        state = await read_basic_state(system, timeout_s=config.state_timeout_s)
        print(f"connected={state.is_connected}")
        print(f"armed={state.is_armed}")
        print(f"flight_mode={state.flight_mode}")
        print(
            "local_position_ned="
            f"({state.north_m}, {state.east_m}, {state.down_m})"
        )
        print(f"attitude_deg=({state.roll_deg}, {state.pitch_deg}, {state.yaw_deg})")

        try:
            await wait_for_local_position_estimate(system, timeout_s=config.health_timeout_s)
            print("local_position_estimate_ready=True")
        except asyncio.TimeoutError:
            print("local_position_estimate_ready=False")

        commander = Px4CommandInterface(system)
        await commander.hold_velocity_ned(yaw_deg=config.offboard_yaw_deg)
        print("reference_command_sent=velocity_ned_hold")

        if arm_before_offboard:
            await commander.arm()
            print("armed_command_sent=True")
            await commander.start_offboard()
            print("offboard_started=True")
            await asyncio.sleep(0.5)
            offboard_state = await read_basic_state(system, timeout_s=config.state_timeout_s)
            print(f"armed_after_offboard={offboard_state.is_armed}")
            print(f"flight_mode_after_offboard={offboard_state.flight_mode}")
            print(
                "local_position_ned_after_offboard="
                f"({offboard_state.north_m}, {offboard_state.east_m}, {offboard_state.down_m})"
            )

            end_time = asyncio.get_running_loop().time() + config.offboard_hold_s
            while asyncio.get_running_loop().time() < end_time:
                await commander.hold_velocity_ned(yaw_deg=config.offboard_yaw_deg)
                await asyncio.sleep(0.1)

            await commander.stop_offboard()
            print("offboard_stopped=True")
    finally:
        if sitl_process is not None:
            sitl_process.terminate()
            try:
                await asyncio.to_thread(sitl_process.wait, timeout=5)
            except Exception:
                sitl_process.kill()


def main() -> None:
    args = parse_args()
    config = load_px4_connection_config(args.config)
    if args.arm_before_offboard:
        config = replace(config, arm_before_offboard=True)
    asyncio.run(run_minimal_offboard(config, args.launch_sitl, config.arm_before_offboard))


if __name__ == "__main__":
    main()
