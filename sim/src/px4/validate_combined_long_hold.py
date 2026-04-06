"""Longer mixed-stress validation study for the PX4 combined stress gate."""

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
        name="horizontal_plus_modest_yaw_long_hold",
        overrides={
            "duration_s": 18.0,
            "hold_current_on_start": False,
            "target_x_m": 0.0,
            "target_y_m": 0.0,
            "target_z_m": 0.20,
            "target_yaw_deg": 45.0,
            "log_every_n_steps": 240,
        },
    ),
    Scenario(
        name="asymmetric_horizontal_plus_yaw_long_hold",
        overrides={
            "duration_s": 18.0,
            "hold_current_on_start": False,
            "target_x_m": -0.5,
            "target_y_m": -3.0,
            "target_z_m": 0.20,
            "target_yaw_deg": 45.0,
            "log_every_n_steps": 240,
        },
    ),
    Scenario(
        name="stronger_mixed_long_hold",
        overrides={
            "duration_s": 18.0,
            "hold_current_on_start": False,
            "target_x_m": 1.0,
            "target_y_m": -2.0,
            "target_z_m": 0.20,
            "target_yaw_deg": 90.0,
            "log_every_n_steps": 240,
        },
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a longer mixed-stress validation study.")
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
    enable_combined_stress_gate: bool,
    arm_before_offboard: bool,
) -> dict[str, dict[str, object]]:
    config_payload = dict(base_config)
    config_payload.update(scenario.overrides)
    config_payload["enable_combined_stress_gate"] = enable_combined_stress_gate

    with tempfile.TemporaryDirectory(prefix="combined_long_", dir="/tmp") as temp_dir:
        config_path = Path(temp_dir) / f"{scenario.name}_{'gate_on' if enable_combined_stress_gate else 'gate_off'}.json"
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
            timeout=float(config_payload.get("duration_s", 18.0)) + 30.0,
        )
    if result.returncode != 0:
        raise RuntimeError(
            f"Supervisor run failed for scenario={scenario.name}, combined_gate={enable_combined_stress_gate}\n"
            f"stdout:\n{result.stdout}\n\nstderr:\n{result.stderr}"
        )
    metrics = _extract_run_metrics(result.stdout)
    metrics["stdout"] = {"raw": result.stdout}
    return metrics


def main() -> None:
    args = parse_args()
    base_config_path = PROJECT_ROOT / args.base_config
    base_config = json.loads(base_config_path.read_text())

    print("combined_long_validation_start=True")
    for scenario in DEFAULT_SCENARIOS:
        runs: dict[bool, dict[str, dict[str, object]]] = {}
        for gate_enabled in (False, True):
            metrics = _run_scenario(
                base_config=base_config,
                scenario=scenario,
                enable_combined_stress_gate=gate_enabled,
                arm_before_offboard=args.arm_before_offboard,
            )
            runs[gate_enabled] = metrics
            hover = metrics["hover"]
            stress = metrics["stress"]
            print(
                "combined_long_case="
                f"scenario={scenario.name}, "
                f"gate_enabled={gate_enabled}, "
                f"first_combined_step={stress['first_combined_stress_step']}, "
                f"combined_active_s={stress['combined_stress_active_s']}, "
                f"max_combined_proxy={hover['max_combined_stress_proxy']}, "
                f"min_horizontal_scale={stress['min_horizontal_authority_scale']}, "
                f"min_yaw_scale={stress['min_yaw_authority_scale']}, "
                f"yaw_directional_reduced_s={stress['yaw_directional_reduced_s']}, "
                f"offboard_drop_count={hover['offboard_drop_count']}"
            )

        gate_off = runs[False]
        gate_on = runs[True]
        delta_horizontal = float(gate_off["stress"]["min_horizontal_authority_scale"]) - float(
            gate_on["stress"]["min_horizontal_authority_scale"]
        )
        delta_yaw = float(gate_off["stress"]["min_yaw_authority_scale"]) - float(
            gate_on["stress"]["min_yaw_authority_scale"]
        )
        print(
            "combined_long_compare="
            f"scenario={scenario.name}, "
            f"combined_present={float(gate_on['hover']['max_combined_stress_proxy']) > 0.0}, "
            f"combined_active_s={gate_on['stress']['combined_stress_active_s']}, "
            f"delta_min_horizontal_scale={delta_horizontal:.3f}, "
            f"delta_min_yaw_scale={delta_yaw:.3f}, "
            f"offboard_drop_count_gate_on={gate_on['hover']['offboard_drop_count']}, "
            f"offboard_drop_count_gate_off={gate_off['hover']['offboard_drop_count']}"
        )


if __name__ == "__main__":
    main()
