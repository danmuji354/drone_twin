"""Tiny yaw-directional-floor tuning study for the PX4 supervisor."""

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
class YawCandidate:
    name: str
    directional_floor: float


@dataclass(frozen=True)
class Scenario:
    name: str
    overrides: dict[str, object]


DEFAULT_CANDIDATES = [
    YawCandidate(name="floor_0p40", directional_floor=0.40),
    YawCandidate(name="floor_0p45", directional_floor=0.45),
    YawCandidate(name="floor_0p50", directional_floor=0.50),
    YawCandidate(name="floor_0p55", directional_floor=0.55),
]


DEFAULT_SCENARIOS = [
    Scenario(
        name="healthy_hold",
        overrides={
            "duration_s": 6.0,
            "hold_current_on_start": True,
            "target_x_m": None,
            "target_y_m": None,
            "target_z_m": None,
            "target_yaw_deg": None,
            "log_every_n_steps": 100,
        },
    ),
    Scenario(
        name="yaw_only_step",
        overrides={
            "duration_s": 8.0,
            "hold_current_on_start": True,
            "target_x_m": None,
            "target_y_m": None,
            "target_z_m": None,
            "target_yaw_deg": 90.0,
            "log_every_n_steps": 100,
        },
    ),
    Scenario(
        name="yaw_plus_modest_xy",
        overrides={
            "duration_s": 8.0,
            "hold_current_on_start": False,
            "target_x_m": 1.95,
            "target_y_m": -2.35,
            "target_z_m": 0.19,
            "target_yaw_deg": 120.0,
            "log_every_n_steps": 100,
        },
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a tiny yaw-proxy tuning study.")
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
    candidate: YawCandidate,
    scenario: Scenario,
    arm_before_offboard: bool,
) -> dict[str, dict[str, object]]:
    config_payload = dict(base_config)
    config_payload.update(
        {"yaw_directional_floor": candidate.directional_floor}
    )
    config_payload.update(scenario.overrides)

    with tempfile.TemporaryDirectory(prefix="yaw_tune_", dir="/tmp") as temp_dir:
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
            timeout=float(config_payload.get("duration_s", 10.0)) + 20.0,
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
        and stress["first_yaw_bias_proxy_step"] is None
        and float(stress["yaw_directional_reduced_s"]) == 0.0
    )


def _stressed_useful(run: dict[str, dict[str, object]]) -> bool:
    hover = run["hover"]
    stress = run["stress"]
    return (
        hover["offboard_drop_count"] == 0
        and stress["first_yaw_bias_proxy_step"] is not None
        and float(stress["yaw_directional_reduced_s"]) > 0.0
        and float(stress["min_yaw_directional_scale"]) <= 0.98
    )


def _candidate_sort_key(
    healthy_run: dict[str, dict[str, object]],
    yaw_only_run: dict[str, dict[str, object]],
    yaw_plus_xy_run: dict[str, dict[str, object]],
) -> tuple[float, ...]:
    healthy_quiet = _healthy_quiet(healthy_run)
    yaw_only_useful = _stressed_useful(yaw_only_run)
    yaw_plus_xy_useful = _stressed_useful(yaw_plus_xy_run)
    yaw_only_scale = float(yaw_only_run["stress"]["min_yaw_directional_scale"])
    yaw_plus_xy_scale = float(yaw_plus_xy_run["stress"]["min_yaw_directional_scale"])
    bounded = yaw_only_scale >= 0.90 and yaw_plus_xy_scale >= 0.80
    yaw_only_ratio = float(yaw_only_run["stress"]["yaw_shortfall_activation_ratio"])
    yaw_plus_xy_ratio = float(yaw_plus_xy_run["stress"]["yaw_shortfall_activation_ratio"])
    healthy_ratio = float(healthy_run["stress"]["yaw_shortfall_activation_ratio"])
    return (
        1.0 if healthy_quiet else 0.0,
        1.0 if yaw_only_useful else 0.0,
        1.0 if yaw_plus_xy_useful else 0.0,
        1.0 if bounded else 0.0,
        yaw_only_scale,
        yaw_plus_xy_scale,
        yaw_only_ratio,
        yaw_plus_xy_ratio,
        -healthy_ratio,
    )


def main() -> None:
    args = parse_args()
    base_config_path = PROJECT_ROOT / args.base_config
    base_config = json.loads(base_config_path.read_text())

    results: list[tuple[YawCandidate, dict[str, dict[str, dict[str, object]]]]] = []
    print("yaw_directional_floor_study_start=True")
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
                "yaw_directional_floor_case="
                f"candidate={candidate.name}, scenario={scenario.name}, "
                f"healthy_quiet={_healthy_quiet(metrics) if scenario.name == 'healthy_hold' else 'n/a'}, "
                f"yaw_ratio={metrics['stress']['yaw_shortfall_activation_ratio']}, "
                f"yaw_bias_step={metrics['stress']['first_yaw_bias_proxy_step']}, "
                f"yaw_directional_reduced_s={metrics['stress']['yaw_directional_reduced_s']}, "
                f"min_yaw_directional_scale={metrics['stress']['min_yaw_directional_scale']}, "
                f"offboard_drop_count={metrics['hover']['offboard_drop_count']}"
            )
        results.append((candidate, scenario_results))

    ranked = sorted(
        results,
        key=lambda item: _candidate_sort_key(
            item[1]["healthy_hold"],
            item[1]["yaw_only_step"],
            item[1]["yaw_plus_modest_xy"],
        ),
        reverse=True,
    )
    best_candidate, best_results = ranked[0]
    healthy = best_results["healthy_hold"]
    yaw_only = best_results["yaw_only_step"]
    yaw_plus_xy = best_results["yaw_plus_modest_xy"]
    print(
        "yaw_directional_floor_best="
        f"candidate={best_candidate.name}, "
        f"yaw_directional_floor={best_candidate.directional_floor}, "
        f"healthy_yaw_ratio={healthy['stress']['yaw_shortfall_activation_ratio']}, "
        f"healthy_quiet={_healthy_quiet(healthy)}, "
        f"yaw_only_ratio={yaw_only['stress']['yaw_shortfall_activation_ratio']}, "
        f"yaw_only_useful={_stressed_useful(yaw_only)}, "
        f"yaw_only_min_scale={yaw_only['stress']['min_yaw_directional_scale']}, "
        f"yaw_plus_xy_ratio={yaw_plus_xy['stress']['yaw_shortfall_activation_ratio']}, "
        f"yaw_plus_xy_useful={_stressed_useful(yaw_plus_xy)}, "
        f"yaw_plus_xy_min_scale={yaw_plus_xy['stress']['min_yaw_directional_scale']}"
    )


if __name__ == "__main__":
    main()
