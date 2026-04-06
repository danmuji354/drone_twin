"""Tiny horizontal-pressure tuning study for the PX4 supervisor."""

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
class PressureCandidate:
    name: str
    activation_m: float
    full_m: float


@dataclass(frozen=True)
class Scenario:
    name: str
    overrides: dict[str, object]


DEFAULT_CANDIDATES = [
    PressureCandidate(name="conservative", activation_m=0.30, full_m=1.20),
    PressureCandidate(name="current", activation_m=0.25, full_m=1.00),
    PressureCandidate(name="slightly_aggressive", activation_m=0.20, full_m=0.90),
    PressureCandidate(name="aggressive", activation_m=0.15, full_m=0.80),
]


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
    parser = argparse.ArgumentParser(description="Run a tiny horizontal-pressure tuning study.")
    parser.add_argument(
        "--base-config",
        default="data/configs/px4_supervisor_6dof.example.json",
        help="Base supervisor config path, relative to sim/ root.",
    )
    parser.add_argument(
        "--arm-before-offboard",
        action="store_true",
        help="Pass through to supervisor_6dof.py for the tuning runs.",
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


def _run_candidate(
    base_config: dict[str, object],
    candidate: PressureCandidate,
    scenario: Scenario,
    arm_before_offboard: bool,
) -> dict[str, dict[str, object]]:
    config_payload = dict(base_config)
    config_payload.update(
        {
            "horizontal_pressure_error_activation_m": candidate.activation_m,
            "horizontal_pressure_error_full_m": candidate.full_m,
        }
    )
    config_payload.update(scenario.overrides)

    with tempfile.TemporaryDirectory(prefix="horizontal_tune_", dir="/tmp") as temp_dir:
        config_path = Path(temp_dir) / f"{candidate.name}_{scenario.name}.json"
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
            f"Supervisor run failed for candidate={candidate.name}, scenario={scenario.name}\n"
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
        and float(hover["max_horizontal_pressure_proxy"]) == 0.0
    )


def _stressed_useful(run: dict[str, dict[str, object]]) -> bool:
    hover = run["hover"]
    stress = run["stress"]
    min_scale = float(stress["min_horizontal_authority_scale"])
    return (
        hover["offboard_drop_count"] == 0
        and stress["first_degradation_proxy_step"] is not None
        and float(stress["horizontal_authority_reduced_s"]) > 0.0
        and min_scale <= 0.99
        and min_scale >= 0.90
    )


def _candidate_sort_key(
    healthy_run: dict[str, dict[str, object]],
    stressed_runs: list[dict[str, dict[str, object]]],
) -> tuple[float, ...]:
    healthy_quiet = _healthy_quiet(healthy_run)
    useful_count = sum(1 for run in stressed_runs if _stressed_useful(run))
    bounded_count = sum(
        1
        for run in stressed_runs
        if float(run["hover"]["offboard_drop_count"]) == 0
        and float(run["stress"]["min_horizontal_authority_scale"]) >= 0.85
    )
    average_stressed_scale = sum(float(run["stress"]["min_horizontal_authority_scale"]) for run in stressed_runs) / len(
        stressed_runs
    )
    average_stressed_proxy = sum(float(run["hover"]["max_horizontal_pressure_proxy"]) for run in stressed_runs) / len(
        stressed_runs
    )
    healthy_proxy = float(healthy_run["hover"]["max_horizontal_pressure_proxy"])
    return (
        1.0 if healthy_quiet else 0.0,
        float(useful_count),
        float(bounded_count),
        average_stressed_scale,
        average_stressed_proxy,
        -healthy_proxy,
    )


def main() -> None:
    args = parse_args()
    base_config_path = PROJECT_ROOT / args.base_config
    base_config = json.loads(base_config_path.read_text())

    results: list[tuple[PressureCandidate, dict[str, dict[str, dict[str, object]]]]] = []
    print("horizontal_pressure_study_start=True")
    for candidate in DEFAULT_CANDIDATES:
        scenario_results: dict[str, dict[str, dict[str, object]]] = {}
        for scenario in DEFAULT_SCENARIOS:
            metrics = _run_candidate(
                base_config=base_config,
                candidate=candidate,
                scenario=scenario,
                arm_before_offboard=args.arm_before_offboard,
            )
            scenario_results[scenario.name] = metrics
            print(
                "horizontal_pressure_case="
                f"candidate={candidate.name}, "
                f"activation_m={candidate.activation_m}, "
                f"full_m={candidate.full_m}, "
                f"scenario={scenario.name}, "
                f"healthy_quiet={_healthy_quiet(metrics) if scenario.name == 'healthy_hold' else 'n/a'}, "
                f"pressure_proxy={metrics['hover']['max_horizontal_pressure_proxy']}, "
                f"degradation_step={metrics['stress']['first_degradation_proxy_step']}, "
                f"horizontal_reduced_s={metrics['stress']['horizontal_authority_reduced_s']}, "
                f"min_horizontal_scale={metrics['stress']['min_horizontal_authority_scale']}, "
                f"offboard_drop_count={metrics['hover']['offboard_drop_count']}"
            )
        results.append((candidate, scenario_results))

    ranked = sorted(
        results,
        key=lambda item: _candidate_sort_key(
            item[1]["healthy_hold"],
            [
                item[1]["large_horizontal_hold"],
                item[1]["asymmetric_horizontal_hold"],
                item[1]["horizontal_plus_modest_yaw"],
            ],
        ),
        reverse=True,
    )
    best_candidate, best_results = ranked[0]
    healthy = best_results["healthy_hold"]
    large = best_results["large_horizontal_hold"]
    asymmetric = best_results["asymmetric_horizontal_hold"]
    horizontal_yaw = best_results["horizontal_plus_modest_yaw"]
    print(
        "horizontal_pressure_best="
        f"candidate={best_candidate.name}, "
        f"activation_m={best_candidate.activation_m}, "
        f"full_m={best_candidate.full_m}, "
        f"healthy_quiet={_healthy_quiet(healthy)}, "
        f"healthy_pressure_proxy={healthy['hover']['max_horizontal_pressure_proxy']}, "
        f"large_useful={_stressed_useful(large)}, "
        f"large_min_scale={large['stress']['min_horizontal_authority_scale']}, "
        f"asymmetric_useful={_stressed_useful(asymmetric)}, "
        f"asymmetric_min_scale={asymmetric['stress']['min_horizontal_authority_scale']}, "
        f"horizontal_yaw_useful={_stressed_useful(horizontal_yaw)}, "
        f"horizontal_yaw_min_scale={horizontal_yaw['stress']['min_horizontal_authority_scale']}"
    )


if __name__ == "__main__":
    main()
