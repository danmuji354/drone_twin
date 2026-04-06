"""Tiny horizontal-side proxy validation study for the PX4 supervisor."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUPERVISOR_SCRIPT = PROJECT_ROOT / "src/px4/supervisor_6dof.py"


@dataclass(frozen=True)
class Scenario:
    name: str
    overrides: dict[str, object]


DEFAULT_SCENARIOS = [
    Scenario(
        name="healthy_hold",
        overrides={
            "duration_s": 8.0,
            "hold_current_on_start": True,
            "target_x_m": None,
            "target_y_m": None,
            "target_z_m": None,
            "target_yaw_deg": None,
            "log_every_n_steps": 100,
        },
    ),
    Scenario(
        name="large_horizontal_hold",
        overrides={
            "duration_s": 12.0,
            "hold_current_on_start": False,
            "target_x_m": 0.0,
            "target_y_m": 0.0,
            "target_z_m": 0.20,
            "target_yaw_deg": 0.0,
            "log_every_n_steps": 120,
        },
    ),
    Scenario(
        name="asymmetric_horizontal_hold",
        overrides={
            "duration_s": 12.0,
            "hold_current_on_start": False,
            "target_x_m": -0.5,
            "target_y_m": -3.0,
            "target_z_m": 0.20,
            "target_yaw_deg": 0.0,
            "log_every_n_steps": 120,
        },
    ),
    Scenario(
        name="horizontal_plus_modest_yaw",
        overrides={
            "duration_s": 12.0,
            "hold_current_on_start": False,
            "target_x_m": 0.0,
            "target_y_m": 0.0,
            "target_z_m": 0.20,
            "target_yaw_deg": 45.0,
            "log_every_n_steps": 120,
        },
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a tiny horizontal-side proxy validation study.")
    parser.add_argument(
        "--base-config",
        default="data/configs/px4_supervisor_6dof.example.json",
        help="Base supervisor config path, relative to sim/ root.",
    )
    parser.add_argument(
        "--arm-before-offboard",
        action="store_true",
        help="Pass through to supervisor_6dof.py for the validation runs.",
    )
    return parser.parse_args()


def _parse_scalar(value: str) -> object:
    if value == "None":
        return None
    if value == "True":
        return True
    if value == "False":
        return False
    try:
        if any(ch in value for ch in (".", "e", "E")):
            return float(value)
        return int(value)
    except ValueError:
        return value


def _parse_summary_line(line: str) -> dict[str, object]:
    _, payload = line.split("=", maxsplit=1)
    parsed: dict[str, object] = {}
    for chunk in payload.split(", "):
        key, value = chunk.split("=", maxsplit=1)
        parsed[key] = _parse_scalar(value)
    return parsed


def _extract_run_metrics(stdout: str) -> dict[str, dict[str, object]]:
    hover_summary: dict[str, object] | None = None
    stress_summary: dict[str, object] | None = None
    for line in stdout.splitlines():
        if line.startswith("hover_summary="):
            hover_summary = _parse_summary_line(line)
        elif line.startswith("stress_summary="):
            stress_summary = _parse_summary_line(line)
    if hover_summary is None or stress_summary is None:
        raise RuntimeError("Failed to parse hover/stress summaries from supervisor output")
    return {"hover": hover_summary, "stress": stress_summary}


def _run_scenario(
    base_config: dict[str, object],
    scenario: Scenario,
    arm_before_offboard: bool,
) -> dict[str, dict[str, object]]:
    config_payload = dict(base_config)
    config_payload.update(scenario.overrides)

    with tempfile.TemporaryDirectory(prefix="horizontal_probe_", dir="/tmp") as temp_dir:
        config_path = Path(temp_dir) / f"{scenario.name}.json"
        config_path.write_text(json.dumps(config_payload, indent=2))
        cmd = [sys.executable, str(SUPERVISOR_SCRIPT), "--config", str(config_path)]
        if arm_before_offboard:
            cmd.append("--arm-before-offboard")
        result = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            check=False,
            capture_output=True,
            text=True,
            timeout=float(config_payload.get("duration_s", 12.0)) + 25.0,
        )
    if result.returncode != 0:
        raise RuntimeError(
            f"Supervisor run failed for scenario={scenario.name}\n"
            f"stdout:\n{result.stdout}\n\nstderr:\n{result.stderr}"
        )
    metrics = _extract_run_metrics(result.stdout)
    metrics["stdout"] = {"raw": result.stdout}
    return metrics


def _healthy_quiet(run: dict[str, dict[str, object]]) -> bool:
    hover = run["hover"]
    stress = run["stress"]
    return (
        hover["offboard_drop_count"] == 0
        and stress["first_degradation_proxy_step"] is None
        and float(stress["horizontal_authority_reduced_s"]) == 0.0
    )


def _dominant_horizontal_source(run: dict[str, dict[str, object]]) -> str:
    hover = run["hover"]
    shortfall_proxy = float(hover["max_horizontal_shortfall_proxy"])
    trim_proxy = float(hover["max_horizontal_trim_proxy"])
    pressure_proxy = float(hover["max_horizontal_pressure_proxy"])
    if shortfall_proxy >= trim_proxy and shortfall_proxy >= pressure_proxy:
        return "shortfall"
    if trim_proxy >= shortfall_proxy and trim_proxy >= pressure_proxy:
        return "trim"
    if pressure_proxy >= shortfall_proxy and pressure_proxy >= trim_proxy:
        return "pressure"
    return "tied"


def main() -> None:
    args = parse_args()
    base_config_path = PROJECT_ROOT / args.base_config
    base_config = json.loads(base_config_path.read_text())

    print("horizontal_proxy_validation_start=True")
    for scenario in DEFAULT_SCENARIOS:
        metrics = _run_scenario(
            base_config=base_config,
            scenario=scenario,
            arm_before_offboard=args.arm_before_offboard,
        )
        hover = metrics["hover"]
        stress = metrics["stress"]
        print(
            "horizontal_proxy_case="
            f"scenario={scenario.name}, "
            f"healthy_quiet={_healthy_quiet(metrics) if scenario.name == 'healthy_hold' else 'n/a'}, "
            f"max_abs_x_error={hover['max_abs_x_error']}, "
            f"max_abs_y_error={hover['max_abs_y_error']}, "
            f"first_degradation_step={stress['first_degradation_proxy_step']}, "
            f"degradation_active_s={stress['degradation_proxy_active_s']}, "
            f"horizontal_reduced_s={stress['horizontal_authority_reduced_s']}, "
            f"horizontal_shortfall_ratio={stress['horizontal_shortfall_activation_ratio']}, "
            f"trim_usage_ratio={stress['trim_usage_activation_ratio']}, "
            f"shortfall_proxy={hover['max_horizontal_shortfall_proxy']}, "
            f"trim_proxy={hover['max_horizontal_trim_proxy']}, "
            f"pressure_proxy={hover['max_horizontal_pressure_proxy']}, "
            f"dominant_source={_dominant_horizontal_source(metrics)}, "
            f"min_horizontal_scale={stress['min_horizontal_authority_scale']}, "
            f"max_degradation_proxy={hover['max_degradation_proxy']}, "
            f"max_combined_stress_proxy={hover['max_combined_stress_proxy']}, "
            f"offboard_drop_count={hover['offboard_drop_count']}"
        )


if __name__ == "__main__":
    main()
