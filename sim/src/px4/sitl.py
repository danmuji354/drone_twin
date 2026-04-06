"""Helpers for launching a local PX4 SITL process from the existing sim environment."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

from px4.connection import Px4ConnectionConfig


def ensure_px4_source_dir(px4_source_dir: str | Path) -> Path:
    source_dir = Path(px4_source_dir)
    if not source_dir.exists():
        raise FileNotFoundError(
            f"PX4 source directory was not found at {source_dir}. "
            "Clone PX4-Autopilot into sim/vendor/PX4-Autopilot first."
        )
    if not (source_dir / "Makefile").exists():
        raise FileNotFoundError(f"PX4 source directory at {source_dir} does not look like a PX4 checkout.")
    return source_dir


def build_sitl_command(config: Px4ConnectionConfig) -> list[str]:
    return ["make", config.sitl_make_target, config.sitl_model]


def launch_px4_sitl(config: Px4ConnectionConfig) -> subprocess.Popen[str]:
    source_dir = ensure_px4_source_dir(config.px4_source_dir)
    env = os.environ.copy()
    env["PX4_SIM_MODEL"] = config.sitl_model
    if config.sitl_headless:
        env["HEADLESS"] = "1"
    return subprocess.Popen(
        build_sitl_command(config),
        cwd=source_dir,
        env=env,
        stdout=None,
        stderr=None,
    )
