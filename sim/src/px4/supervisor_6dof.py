"""Minimal PX4-facing structured hover supervisor."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, fields, replace
import json
import math
from pathlib import Path
import sys

PROJECT_SRC = Path(__file__).resolve().parents[1]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from control.quad3d_controller import wrap_angle
from px4.command_interface import Px4CommandInterface
from px4.connection import Px4ConnectionConfig, connect_system, load_px4_connection_config
from px4.contracts import Controller6DoFState, PositionYawTarget, VelocityYawReference
from px4.output_adapter import adapt_velocity_reference_to_px4
from px4.sitl import launch_px4_sitl
from px4.state_adapter import adapt_px4_state_to_controller
from px4.state_interface import read_px4_6dof_state, wait_for_local_position_estimate


@dataclass(frozen=True)
class Px4Supervisor6DoFConfig:
    loop_rate_hz: float = 20.0
    duration_s: float = 5.0
    hold_current_on_start: bool = True
    target_x_m: float | None = None
    target_y_m: float | None = None
    target_z_m: float | None = None
    target_yaw_deg: float | None = None
    k_px: float = 0.8
    k_dx: float = 0.4
    k_py: float = 0.8
    k_dy: float = 0.4
    k_pz: float = 1.2
    k_dz: float = 0.5
    k_ix: float = 0.08
    k_iy: float = 0.08
    k_iz: float = 0.12
    k_ppsi: float = 1.0
    k_dpsi: float = 0.15
    yaw_gate_error_scale: float = 0.6
    yaw_gate_min: float = 0.2
    enable_degradation_proxy: bool = True
    shortfall_beta: float = 0.08
    shortfall_activation_m_s: float = 0.08
    shortfall_full_m_s: float = 0.25
    trim_usage_activation: float = 0.4
    trim_usage_full: float = 0.9
    horizontal_pressure_error_activation_m: float = 0.15
    horizontal_pressure_error_full_m: float = 0.8
    horizontal_authority_floor: float = 0.55
    yaw_authority_floor: float = 0.30
    enable_bias_proxy: bool = True
    bias_trim_activation: float = 0.45
    bias_trim_full: float = 0.95
    bias_directional_floor: float = 0.55
    enable_attitude_imbalance_proxy: bool = True
    attitude_imbalance_beta: float = 0.08
    attitude_imbalance_activation_rad: float = 0.02
    attitude_imbalance_full_rad: float = 0.08
    attitude_imbalance_usage_full: float = 0.35
    attitude_imbalance_rate_quiet_rad_s: float = 0.25
    enable_yaw_bias_proxy: bool = True
    yaw_shortfall_beta: float = 0.10
    yaw_shortfall_activation_rad_s: float = 0.015
    yaw_shortfall_full_rad_s: float = 0.06
    yaw_directional_floor: float = 0.45
    enable_combined_stress_gate: bool = True
    combined_stress_horizontal_floor: float = 0.80
    combined_stress_yaw_floor: float = 0.70
    trim_activation_error_m: float = 0.35
    trim_vx_max_m_s: float = 0.12
    trim_vy_max_m_s: float = 0.12
    trim_vz_max_m_s: float = 0.10
    max_vx_m_s: float = 0.6
    max_vy_m_s: float = 0.6
    max_vz_m_s: float = 0.35
    psi_rate_max_rad_s: float = 0.35
    max_horizontal_accel_m_s2: float = 0.75
    max_vertical_accel_m_s2: float = 0.5
    max_yaw_accel_rad_s2: float = 0.6
    log_every_n_steps: int = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the minimal PX4 6DoF adapter supervisor.")
    parser.add_argument("--config", type=str, default="data/configs/px4_supervisor_6dof.example.json")
    parser.add_argument("--launch-sitl", action="store_true", help="Launch PX4 SITL before connecting.")
    parser.add_argument(
        "--arm-before-offboard",
        action="store_true",
        help="Arm and enter offboard before starting the 6DoF supervisor loop.",
    )
    return parser.parse_args()


def load_supervisor_config(config_path: str | Path | None) -> Px4Supervisor6DoFConfig:
    if config_path is None:
        return Px4Supervisor6DoFConfig()

    path = Path(config_path)
    payload = json.loads(path.read_text())
    allowed = {field.name for field in fields(Px4Supervisor6DoFConfig)}
    overrides = {key: value for key, value in payload.items() if key in allowed}
    return Px4Supervisor6DoFConfig(**overrides)


class Px4Supervisor6DoF:
    """Structured hover supervisor with conservative reference-level outputs."""

    def __init__(self, config: Px4Supervisor6DoFConfig) -> None:
        self._config = config
        self._target: PositionYawTarget | None = None
        self._commanded_yaw: float | None = None
        self._last_reference = VelocityYawReference(vx=0.0, vy=0.0, vz=0.0, yaw=0.0)
        self._last_yaw_rate_cmd = 0.0
        self._trim_vx = 0.0
        self._trim_vy = 0.0
        self._trim_vz = 0.0
        self._horizontal_shortfall_lpf = 0.0
        self._horizontal_shortfall_proxy = 0.0
        self._horizontal_trim_proxy = 0.0
        self._horizontal_pressure_proxy = 0.0
        self._degradation_proxy = 0.0
        self._bias_proxy_vx = 0.0
        self._bias_proxy_vy = 0.0
        self._roll_imbalance_lpf = 0.0
        self._pitch_imbalance_lpf = 0.0
        self._roll_imbalance_proxy = 0.0
        self._pitch_imbalance_proxy = 0.0
        self._attitude_imbalance_proxy = 0.0
        self._attitude_imbalance_context_weight = 0.0
        self._yaw_shortfall_lpf = 0.0
        self._yaw_bias_proxy = 0.0
        self._combined_stress_proxy = 0.0
        self._last_horizontal_authority_scale = 1.0
        self._last_yaw_authority_scale = 1.0
        self._last_yaw_directional_scale = 1.0

    def initialize_target(self, state: Controller6DoFState) -> PositionYawTarget:
        if self._target is not None:
            return self._target

        self._target = PositionYawTarget(
            x=self._config.target_x_m if self._config.target_x_m is not None else (state.x if self._config.hold_current_on_start else 0.0),
            y=self._config.target_y_m if self._config.target_y_m is not None else (state.y if self._config.hold_current_on_start else 0.0),
            z=self._config.target_z_m if self._config.target_z_m is not None else (state.z if self._config.hold_current_on_start else 0.0),
            yaw=math.radians(self._config.target_yaw_deg)
            if self._config.target_yaw_deg is not None
            else (state.psi if self._config.hold_current_on_start else 0.0),
        )
        self.reset_runtime_state(state)
        return self._target

    def reset_runtime_state(self, state: Controller6DoFState) -> None:
        self._commanded_yaw = state.psi
        self._last_reference = VelocityYawReference(vx=0.0, vy=0.0, vz=0.0, yaw=state.psi)
        self._last_yaw_rate_cmd = 0.0
        self._trim_vx = 0.0
        self._trim_vy = 0.0
        self._trim_vz = 0.0
        self._horizontal_shortfall_lpf = 0.0
        self._horizontal_shortfall_proxy = 0.0
        self._horizontal_trim_proxy = 0.0
        self._horizontal_pressure_proxy = 0.0
        self._degradation_proxy = 0.0
        self._bias_proxy_vx = 0.0
        self._bias_proxy_vy = 0.0
        self._roll_imbalance_lpf = 0.0
        self._pitch_imbalance_lpf = 0.0
        self._roll_imbalance_proxy = 0.0
        self._pitch_imbalance_proxy = 0.0
        self._attitude_imbalance_proxy = 0.0
        self._attitude_imbalance_context_weight = 0.0
        self._yaw_shortfall_lpf = 0.0
        self._yaw_bias_proxy = 0.0
        self._combined_stress_proxy = 0.0
        self._last_horizontal_authority_scale = 1.0
        self._last_yaw_authority_scale = 1.0
        self._last_yaw_directional_scale = 1.0

    def step(self, state: Controller6DoFState, dt: float) -> VelocityYawReference:
        if dt <= 0.0 or not math.isfinite(dt):
            raise ValueError(f"supervisor dt must be positive and finite, got {dt}")

        target = self.initialize_target(state)
        if not state.local_position_ok:
            self.reset_runtime_state(state)
            return self._last_reference

        x_error = target.x - state.x
        y_error = target.y - state.y
        z_error = target.z - state.z

        trim_enabled = state.armed and state.flight_mode == "OFFBOARD"
        self._update_hover_trim(x_error=x_error, y_error=y_error, z_error=z_error, dt=dt, enabled=trim_enabled)
        self._update_degradation_proxy(state=state, x_error=x_error, y_error=y_error, enabled=trim_enabled)
        self._update_bias_proxy(enabled=trim_enabled)
        self._update_attitude_imbalance_proxy(state=state, enabled=trim_enabled)
        self._update_yaw_bias_proxy(state=state, enabled=trim_enabled)
        self._update_combined_stress_proxy()

        authority_scale, yaw_authority_scale = self._compute_authority_scales()

        vx_desired = _clip(
            self._config.k_px * x_error + self._config.k_dx * (0.0 - state.vx) + self._trim_vx,
            self._config.max_vx_m_s,
        ) * authority_scale
        vy_desired = _clip(
            self._config.k_py * y_error + self._config.k_dy * (0.0 - state.vy) + self._trim_vy,
            self._config.max_vy_m_s,
        ) * authority_scale
        vx_desired = self._apply_directional_bias_shaping(vx_desired, self._bias_proxy_vx)
        vy_desired = self._apply_directional_bias_shaping(vy_desired, self._bias_proxy_vy)
        vz_desired = _clip(
            self._config.k_pz * z_error + self._config.k_dz * (0.0 - state.vz) + self._trim_vz,
            self._config.max_vz_m_s,
        )

        vx = _slew_limit(
            current=self._last_reference.vx,
            target=vx_desired,
            max_delta=self._config.max_horizontal_accel_m_s2 * dt,
        )
        vy = _slew_limit(
            current=self._last_reference.vy,
            target=vy_desired,
            max_delta=self._config.max_horizontal_accel_m_s2 * dt,
        )
        vz = _slew_limit(
            current=self._last_reference.vz,
            target=vz_desired,
            max_delta=self._config.max_vertical_accel_m_s2 * dt,
        )

        hover_error = max(abs(x_error), abs(y_error), 2.0 * abs(z_error))
        yaw_error = wrap_angle(target.yaw - state.psi)
        raw_yaw_rate_cmd = self._config.k_ppsi * yaw_error + self._config.k_dpsi * (0.0 - state.r)
        yaw_gate = float(
            _clip(
                1.0 - hover_error / max(self._config.yaw_gate_error_scale, 1e-6),
                1.0,
                symmetric=False,
                lower=self._config.yaw_gate_min,
            )
        )
        gated_yaw_rate_cmd = _clip(raw_yaw_rate_cmd, self._config.psi_rate_max_rad_s) * yaw_gate * yaw_authority_scale
        gated_yaw_rate_cmd = self._apply_directional_yaw_shaping(gated_yaw_rate_cmd, self._yaw_bias_proxy)
        yaw_rate_cmd = _slew_limit(
            current=self._last_yaw_rate_cmd,
            target=gated_yaw_rate_cmd,
            max_delta=self._config.max_yaw_accel_rad_s2 * dt,
        )
        self._last_yaw_rate_cmd = yaw_rate_cmd
        self._commanded_yaw = wrap_angle((self._commanded_yaw if self._commanded_yaw is not None else state.psi) + yaw_rate_cmd * dt)

        reference = VelocityYawReference(
            vx=_finite_or_zero(vx),
            vy=_finite_or_zero(vy),
            vz=_finite_or_zero(vz),
            yaw=_finite_or_zero(self._commanded_yaw),
        )
        self._last_reference = reference
        return reference

    def _update_hover_trim(self, x_error: float, y_error: float, z_error: float, dt: float, enabled: bool) -> None:
        if not enabled:
            self._trim_vx = 0.0
            self._trim_vy = 0.0
            self._trim_vz = 0.0
            return

        if abs(x_error) <= self._config.trim_activation_error_m:
            self._trim_vx = _clip(
                self._trim_vx + self._config.k_ix * x_error * dt,
                self._config.trim_vx_max_m_s,
            )
        if abs(y_error) <= self._config.trim_activation_error_m:
            self._trim_vy = _clip(
                self._trim_vy + self._config.k_iy * y_error * dt,
                self._config.trim_vy_max_m_s,
            )
        if abs(z_error) <= self._config.trim_activation_error_m:
            self._trim_vz = _clip(
                self._trim_vz + self._config.k_iz * z_error * dt,
                self._config.trim_vz_max_m_s,
            )

    def _update_degradation_proxy(self, state: Controller6DoFState, x_error: float, y_error: float, enabled: bool) -> None:
        if not self._config.enable_degradation_proxy or not enabled:
            self._horizontal_shortfall_lpf = 0.0
            self._horizontal_shortfall_proxy = 0.0
            self._horizontal_trim_proxy = 0.0
            self._horizontal_pressure_proxy = 0.0
            self._degradation_proxy = 0.0
            return

        horizontal_shortfall = math.hypot(
            self._last_reference.vx - state.vx,
            self._last_reference.vy - state.vy,
        )
        self._horizontal_shortfall_lpf = (
            (1.0 - self._config.shortfall_beta) * self._horizontal_shortfall_lpf
            + self._config.shortfall_beta * horizontal_shortfall
        )

        trim_usage = max(
            _safe_usage(self._trim_vx, self._config.trim_vx_max_m_s),
            _safe_usage(self._trim_vy, self._config.trim_vy_max_m_s),
            _safe_usage(self._trim_vz, self._config.trim_vz_max_m_s),
        )

        self._horizontal_shortfall_proxy = _normalize_proxy(
            self._horizontal_shortfall_lpf,
            self._config.shortfall_activation_m_s,
            self._config.shortfall_full_m_s,
        )
        self._horizontal_trim_proxy = _normalize_proxy(
            trim_usage,
            self._config.trim_usage_activation,
            self._config.trim_usage_full,
        )
        horizontal_error_norm = math.hypot(x_error, y_error)
        horizontal_command_usage = min(
            math.hypot(self._last_reference.vx, self._last_reference.vy)
            / max(math.hypot(self._config.max_vx_m_s, self._config.max_vy_m_s), 1e-6),
            1.0,
        )
        horizontal_error_proxy = _normalize_proxy(
            horizontal_error_norm,
            self._config.horizontal_pressure_error_activation_m,
            self._config.horizontal_pressure_error_full_m,
        )
        self._horizontal_pressure_proxy = horizontal_error_proxy * horizontal_command_usage

        self._degradation_proxy = max(
            self._horizontal_shortfall_proxy,
            self._horizontal_trim_proxy,
            self._horizontal_pressure_proxy,
        )

    def _update_bias_proxy(self, enabled: bool) -> None:
        if not self._config.enable_bias_proxy or not enabled:
            self._bias_proxy_vx = 0.0
            self._bias_proxy_vy = 0.0
            return

        self._bias_proxy_vx = _signed_normalize_proxy(
            self._trim_vx,
            self._config.trim_vx_max_m_s,
            self._config.bias_trim_activation,
            self._config.bias_trim_full,
        )
        self._bias_proxy_vy = _signed_normalize_proxy(
            self._trim_vy,
            self._config.trim_vy_max_m_s,
            self._config.bias_trim_activation,
            self._config.bias_trim_full,
        )

    def _update_attitude_imbalance_proxy(self, state: Controller6DoFState, enabled: bool) -> None:
        if not self._config.enable_attitude_imbalance_proxy or not enabled:
            self._roll_imbalance_lpf = 0.0
            self._pitch_imbalance_lpf = 0.0
            self._roll_imbalance_proxy = 0.0
            self._pitch_imbalance_proxy = 0.0
            self._attitude_imbalance_proxy = 0.0
            self._attitude_imbalance_context_weight = 0.0
            return

        horizontal_usage = min(
            math.hypot(self._last_reference.vx, self._last_reference.vy)
            / max(math.hypot(self._config.max_vx_m_s, self._config.max_vy_m_s), 1e-6),
            1.0,
        )
        hover_context = max(0.0, 1.0 - horizontal_usage / max(self._config.attitude_imbalance_usage_full, 1e-6))
        quiet_rate_weight = max(
            0.0,
            1.0
            - max(abs(state.p), abs(state.q)) / max(self._config.attitude_imbalance_rate_quiet_rad_s, 1e-6),
        )
        self._attitude_imbalance_context_weight = hover_context * quiet_rate_weight

        weighted_phi = state.phi * self._attitude_imbalance_context_weight
        weighted_theta = state.theta * self._attitude_imbalance_context_weight
        self._roll_imbalance_lpf = (
            (1.0 - self._config.attitude_imbalance_beta) * self._roll_imbalance_lpf
            + self._config.attitude_imbalance_beta * weighted_phi
        )
        self._pitch_imbalance_lpf = (
            (1.0 - self._config.attitude_imbalance_beta) * self._pitch_imbalance_lpf
            + self._config.attitude_imbalance_beta * weighted_theta
        )
        self._roll_imbalance_proxy = _signed_normalize_absolute_proxy(
            self._roll_imbalance_lpf,
            self._config.attitude_imbalance_activation_rad,
            self._config.attitude_imbalance_full_rad,
        )
        self._pitch_imbalance_proxy = _signed_normalize_absolute_proxy(
            self._pitch_imbalance_lpf,
            self._config.attitude_imbalance_activation_rad,
            self._config.attitude_imbalance_full_rad,
        )
        self._attitude_imbalance_proxy = max(abs(self._roll_imbalance_proxy), abs(self._pitch_imbalance_proxy))

    def _apply_directional_bias_shaping(self, command: float, signed_bias_proxy: float) -> float:
        if not self._config.enable_bias_proxy:
            return command
        if command == 0.0 or signed_bias_proxy == 0.0:
            return command
        if math.copysign(1.0, command) != math.copysign(1.0, signed_bias_proxy):
            return command
        attenuation = 1.0 - abs(signed_bias_proxy) * (1.0 - self._config.bias_directional_floor)
        return command * attenuation

    def _compute_authority_scales(self) -> tuple[float, float]:
        if self._config.enable_degradation_proxy:
            authority_scale = 1.0 - self._degradation_proxy * (1.0 - self._config.horizontal_authority_floor)
            yaw_authority_scale = 1.0 - self._degradation_proxy * (1.0 - self._config.yaw_authority_floor)
        else:
            authority_scale = 1.0
            yaw_authority_scale = 1.0

        if self._config.enable_combined_stress_gate:
            combined_horizontal_scale = (
                1.0 - self._combined_stress_proxy * (1.0 - self._config.combined_stress_horizontal_floor)
            )
            combined_yaw_scale = (
                1.0 - self._combined_stress_proxy * (1.0 - self._config.combined_stress_yaw_floor)
            )
            authority_scale *= combined_horizontal_scale
            yaw_authority_scale *= combined_yaw_scale
        self._last_horizontal_authority_scale = authority_scale
        self._last_yaw_authority_scale = yaw_authority_scale
        return authority_scale, yaw_authority_scale

    def _update_yaw_bias_proxy(self, state: Controller6DoFState, enabled: bool) -> None:
        if not self._config.enable_yaw_bias_proxy or not enabled:
            self._yaw_shortfall_lpf = 0.0
            self._yaw_bias_proxy = 0.0
            return

        yaw_shortfall = self._last_yaw_rate_cmd - state.r
        self._yaw_shortfall_lpf = (
            (1.0 - self._config.yaw_shortfall_beta) * self._yaw_shortfall_lpf
            + self._config.yaw_shortfall_beta * yaw_shortfall
        )
        self._yaw_bias_proxy = _signed_normalize_absolute_proxy(
            self._yaw_shortfall_lpf,
            self._config.yaw_shortfall_activation_rad_s,
            self._config.yaw_shortfall_full_rad_s,
        )

    def _apply_directional_yaw_shaping(self, yaw_rate_cmd: float, signed_yaw_bias_proxy: float) -> float:
        if not self._config.enable_yaw_bias_proxy:
            self._last_yaw_directional_scale = 1.0
            return yaw_rate_cmd
        if yaw_rate_cmd == 0.0 or signed_yaw_bias_proxy == 0.0:
            self._last_yaw_directional_scale = 1.0
            return yaw_rate_cmd
        if math.copysign(1.0, yaw_rate_cmd) != math.copysign(1.0, signed_yaw_bias_proxy):
            self._last_yaw_directional_scale = 1.0
            return yaw_rate_cmd
        attenuation = 1.0 - abs(signed_yaw_bias_proxy) * (1.0 - self._config.yaw_directional_floor)
        self._last_yaw_directional_scale = attenuation
        return yaw_rate_cmd * attenuation

    def _update_combined_stress_proxy(self) -> None:
        if not self._config.enable_combined_stress_gate:
            self._combined_stress_proxy = 0.0
            return
        self._combined_stress_proxy = self._degradation_proxy * abs(self._yaw_bias_proxy)


async def run_supervisor_loop(
    connection_config: Px4ConnectionConfig,
    supervisor_config: Px4Supervisor6DoFConfig,
    launch_sitl_process: bool,
) -> None:
    sitl_process = launch_px4_sitl(connection_config) if launch_sitl_process else None
    commander_started = False
    offboard_drop_count = 0
    max_abs_x_error = 0.0
    max_abs_y_error = 0.0
    max_abs_z_error = 0.0
    max_abs_yaw_error = 0.0
    max_abs_phi = 0.0
    max_abs_theta = 0.0
    max_abs_p = 0.0
    max_abs_q = 0.0
    max_abs_vx_cmd = 0.0
    max_abs_vy_cmd = 0.0
    max_abs_vz_cmd = 0.0
    max_abs_yaw_cmd_deg = 0.0
    max_abs_yaw_rate_cmd = 0.0
    max_horizontal_shortfall = 0.0
    max_trim_usage = 0.0
    max_horizontal_shortfall_proxy = 0.0
    max_horizontal_trim_proxy = 0.0
    max_horizontal_pressure_proxy = 0.0
    max_degradation_proxy = 0.0
    max_abs_bias_proxy_vx = 0.0
    max_abs_bias_proxy_vy = 0.0
    max_abs_roll_imbalance_proxy = 0.0
    max_abs_pitch_imbalance_proxy = 0.0
    max_attitude_imbalance_proxy = 0.0
    max_attitude_imbalance_context_weight = 0.0
    max_abs_yaw_bias_proxy = 0.0
    max_abs_yaw_shortfall = 0.0
    max_positive_yaw_shortfall = 0.0
    max_negative_yaw_shortfall = 0.0
    max_combined_stress_proxy = 0.0
    min_horizontal_authority_scale = 1.0
    min_yaw_authority_scale = 1.0
    min_yaw_directional_scale = 1.0
    degradation_proxy_active_steps = 0
    yaw_bias_proxy_active_steps = 0
    attitude_imbalance_proxy_active_steps = 0
    combined_stress_active_steps = 0
    horizontal_authority_reduced_steps = 0
    yaw_authority_reduced_steps = 0
    yaw_directional_reduced_steps = 0
    first_degradation_proxy_step: int | None = None
    first_yaw_bias_proxy_step: int | None = None
    first_attitude_imbalance_proxy_step: int | None = None
    first_combined_stress_step: int | None = None
    first_yaw_authority_reduction_step: int | None = None
    first_yaw_directional_reduction_step: int | None = None
    try:
        if sitl_process is not None:
            await asyncio.sleep(connection_config.sitl_startup_wait_s)

        system = await connect_system(connection_config)
        await wait_for_local_position_estimate(system, timeout_s=connection_config.health_timeout_s)

        commander = Px4CommandInterface(system)
        supervisor = Px4Supervisor6DoF(supervisor_config)
        loop_period_s = 1.0 / supervisor_config.loop_rate_hz

        initial_raw = await read_px4_6dof_state(system, timeout_s=connection_config.state_timeout_s)
        initial_state = adapt_px4_state_to_controller(initial_raw)
        target = supervisor.initialize_target(initial_state)
        initial_reference = supervisor.step(initial_state, dt=loop_period_s)
        initial_command = adapt_velocity_reference_to_px4(initial_reference)

        print(
            "controller_state_initial="
            f"x={initial_state.x:.3f}, y={initial_state.y:.3f}, z={initial_state.z:.3f}, "
            f"phi={initial_state.phi:.3f}, theta={initial_state.theta:.3f}, psi={initial_state.psi:.3f}, "
            f"vx={initial_state.vx:.3f}, vy={initial_state.vy:.3f}, vz={initial_state.vz:.3f}, "
            f"p={initial_state.p:.3f}, q={initial_state.q:.3f}, r={initial_state.r:.3f}, "
            f"armed={initial_state.armed}, flight_mode={initial_state.flight_mode}"
        )
        print(
            "controller_target="
            f"x={target.x:.3f}, y={target.y:.3f}, z={target.z:.3f}, yaw={target.yaw:.3f}"
        )
        print(
            "px4_command_initial="
            f"north_m_s={initial_command.north_m_s:.3f}, east_m_s={initial_command.east_m_s:.3f}, "
            f"down_m_s={initial_command.down_m_s:.3f}, yaw_deg={initial_command.yaw_deg:.3f}"
        )

        await commander.set_velocity_ned(
            initial_command.north_m_s,
            initial_command.east_m_s,
            initial_command.down_m_s,
            initial_command.yaw_deg,
        )

        if connection_config.arm_before_offboard:
            await commander.arm()
            print("armed_command_sent=True")
            await commander.start_offboard()
            commander_started = True
            print("offboard_started=True")

        end_time = asyncio.get_running_loop().time() + supervisor_config.duration_s
        step_index = 0
        while asyncio.get_running_loop().time() < end_time:
            raw_state = await read_px4_6dof_state(system, timeout_s=connection_config.state_timeout_s)
            state = adapt_px4_state_to_controller(raw_state)
            if commander_started and state.flight_mode != "OFFBOARD":
                offboard_drop_count += 1
            reference = supervisor.step(state, dt=loop_period_s)
            px4_command = adapt_velocity_reference_to_px4(reference)
            target = supervisor.initialize_target(state)

            max_abs_x_error = max(max_abs_x_error, abs(target.x - state.x))
            max_abs_y_error = max(max_abs_y_error, abs(target.y - state.y))
            max_abs_z_error = max(max_abs_z_error, abs(target.z - state.z))
            max_abs_yaw_error = max(max_abs_yaw_error, abs(wrap_angle(target.yaw - state.psi)))
            max_abs_phi = max(max_abs_phi, abs(state.phi))
            max_abs_theta = max(max_abs_theta, abs(state.theta))
            max_abs_p = max(max_abs_p, abs(state.p))
            max_abs_q = max(max_abs_q, abs(state.q))
            max_abs_vx_cmd = max(max_abs_vx_cmd, abs(px4_command.north_m_s))
            max_abs_vy_cmd = max(max_abs_vy_cmd, abs(px4_command.east_m_s))
            max_abs_vz_cmd = max(max_abs_vz_cmd, abs(px4_command.down_m_s))
            max_abs_yaw_cmd_deg = max(max_abs_yaw_cmd_deg, abs(px4_command.yaw_deg))
            max_abs_yaw_rate_cmd = max(max_abs_yaw_rate_cmd, abs(supervisor._last_yaw_rate_cmd))
            max_horizontal_shortfall = max(max_horizontal_shortfall, supervisor._horizontal_shortfall_lpf)
            max_trim_usage = max(
                max_trim_usage,
                _safe_usage(supervisor._trim_vx, supervisor_config.trim_vx_max_m_s),
                _safe_usage(supervisor._trim_vy, supervisor_config.trim_vy_max_m_s),
                _safe_usage(supervisor._trim_vz, supervisor_config.trim_vz_max_m_s),
            )
            max_horizontal_shortfall_proxy = max(max_horizontal_shortfall_proxy, supervisor._horizontal_shortfall_proxy)
            max_horizontal_trim_proxy = max(max_horizontal_trim_proxy, supervisor._horizontal_trim_proxy)
            max_horizontal_pressure_proxy = max(max_horizontal_pressure_proxy, supervisor._horizontal_pressure_proxy)
            max_degradation_proxy = max(max_degradation_proxy, supervisor._degradation_proxy)
            max_abs_bias_proxy_vx = max(max_abs_bias_proxy_vx, abs(supervisor._bias_proxy_vx))
            max_abs_bias_proxy_vy = max(max_abs_bias_proxy_vy, abs(supervisor._bias_proxy_vy))
            max_abs_roll_imbalance_proxy = max(max_abs_roll_imbalance_proxy, abs(supervisor._roll_imbalance_proxy))
            max_abs_pitch_imbalance_proxy = max(max_abs_pitch_imbalance_proxy, abs(supervisor._pitch_imbalance_proxy))
            max_attitude_imbalance_proxy = max(max_attitude_imbalance_proxy, supervisor._attitude_imbalance_proxy)
            max_attitude_imbalance_context_weight = max(
                max_attitude_imbalance_context_weight,
                supervisor._attitude_imbalance_context_weight,
            )
            max_abs_yaw_bias_proxy = max(max_abs_yaw_bias_proxy, abs(supervisor._yaw_bias_proxy))
            max_abs_yaw_shortfall = max(max_abs_yaw_shortfall, abs(supervisor._yaw_shortfall_lpf))
            max_positive_yaw_shortfall = max(max_positive_yaw_shortfall, supervisor._yaw_shortfall_lpf)
            max_negative_yaw_shortfall = min(max_negative_yaw_shortfall, supervisor._yaw_shortfall_lpf)
            max_combined_stress_proxy = max(max_combined_stress_proxy, supervisor._combined_stress_proxy)
            min_horizontal_authority_scale = min(
                min_horizontal_authority_scale,
                supervisor._last_horizontal_authority_scale,
            )
            min_yaw_authority_scale = min(
                min_yaw_authority_scale,
                supervisor._last_yaw_authority_scale,
            )
            min_yaw_directional_scale = min(
                min_yaw_directional_scale,
                supervisor._last_yaw_directional_scale,
            )

            if supervisor._degradation_proxy > 0.0:
                degradation_proxy_active_steps += 1
                if first_degradation_proxy_step is None:
                    first_degradation_proxy_step = step_index
            if abs(supervisor._yaw_bias_proxy) > 0.0:
                yaw_bias_proxy_active_steps += 1
                if first_yaw_bias_proxy_step is None:
                    first_yaw_bias_proxy_step = step_index
            if supervisor._attitude_imbalance_proxy > 0.0:
                attitude_imbalance_proxy_active_steps += 1
                if first_attitude_imbalance_proxy_step is None:
                    first_attitude_imbalance_proxy_step = step_index
            if supervisor._combined_stress_proxy > 0.0:
                combined_stress_active_steps += 1
                if first_combined_stress_step is None:
                    first_combined_stress_step = step_index
            if supervisor._last_horizontal_authority_scale < (1.0 - 1e-6):
                horizontal_authority_reduced_steps += 1
            if supervisor._last_yaw_authority_scale < (1.0 - 1e-6):
                yaw_authority_reduced_steps += 1
                if first_yaw_authority_reduction_step is None:
                    first_yaw_authority_reduction_step = step_index
            if supervisor._last_yaw_directional_scale < (1.0 - 1e-6):
                yaw_directional_reduced_steps += 1
                if first_yaw_directional_reduction_step is None:
                    first_yaw_directional_reduction_step = step_index

            await commander.set_velocity_ned(
                px4_command.north_m_s,
                px4_command.east_m_s,
                px4_command.down_m_s,
                px4_command.yaw_deg,
            )

            if step_index % max(1, supervisor_config.log_every_n_steps) == 0:
                print(
                    "supervisor_step="
                    f"{step_index}, x={state.x:.3f}, y={state.y:.3f}, z={state.z:.3f}, "
                    f"psi={state.psi:.3f}, vx_ref={reference.vx:.3f}, vy_ref={reference.vy:.3f}, "
                    f"vz_ref={reference.vz:.3f}, yaw_ref={reference.yaw:.3f}, "
                    f"north_cmd={px4_command.north_m_s:.3f}, east_cmd={px4_command.east_m_s:.3f}, "
                    f"down_cmd={px4_command.down_m_s:.3f}, yaw_cmd_deg={px4_command.yaw_deg:.3f}, "
                    f"proxy={supervisor._degradation_proxy:.3f}, shortfall={supervisor._horizontal_shortfall_lpf:.3f}, "
                    f"bias_vx={supervisor._bias_proxy_vx:.3f}, bias_vy={supervisor._bias_proxy_vy:.3f}, "
                    f"att_roll={supervisor._roll_imbalance_proxy:.3f}, att_pitch={supervisor._pitch_imbalance_proxy:.3f}, "
                    f"yaw_shortfall={supervisor._yaw_shortfall_lpf:.3f}, yaw_bias={supervisor._yaw_bias_proxy:.3f}, "
                    f"combined={supervisor._combined_stress_proxy:.3f}, "
                    f"mode={state.flight_mode}, armed={state.armed}"
                )
            step_index += 1
            await asyncio.sleep(loop_period_s)

        final_state = adapt_px4_state_to_controller(
            await read_px4_6dof_state(system, timeout_s=connection_config.state_timeout_s)
        )
        print(
            "controller_state_final="
            f"x={final_state.x:.3f}, y={final_state.y:.3f}, z={final_state.z:.3f}, "
            f"phi={final_state.phi:.3f}, theta={final_state.theta:.3f}, psi={final_state.psi:.3f}, "
            f"vx={final_state.vx:.3f}, vy={final_state.vy:.3f}, vz={final_state.vz:.3f}, "
            f"p={final_state.p:.3f}, q={final_state.q:.3f}, r={final_state.r:.3f}, "
            f"armed={final_state.armed}, flight_mode={final_state.flight_mode}"
        )
        print(
            "hover_summary="
            f"max_abs_x_error={max_abs_x_error:.3f}, max_abs_y_error={max_abs_y_error:.3f}, "
            f"max_abs_z_error={max_abs_z_error:.3f}, max_abs_yaw_error={max_abs_yaw_error:.3f}, "
            f"max_abs_phi={max_abs_phi:.3f}, max_abs_theta={max_abs_theta:.3f}, "
            f"max_abs_p={max_abs_p:.3f}, max_abs_q={max_abs_q:.3f}, "
            f"max_abs_north_cmd={max_abs_vx_cmd:.3f}, max_abs_east_cmd={max_abs_vy_cmd:.3f}, "
            f"max_abs_down_cmd={max_abs_vz_cmd:.3f}, max_abs_yaw_cmd_deg={max_abs_yaw_cmd_deg:.3f}, "
            f"max_abs_yaw_rate_cmd={max_abs_yaw_rate_cmd:.3f}, "
            f"max_horizontal_shortfall={max_horizontal_shortfall:.3f}, max_trim_usage={max_trim_usage:.3f}, "
            f"max_horizontal_shortfall_proxy={max_horizontal_shortfall_proxy:.3f}, "
            f"max_horizontal_trim_proxy={max_horizontal_trim_proxy:.3f}, "
            f"max_horizontal_pressure_proxy={max_horizontal_pressure_proxy:.3f}, "
            f"max_degradation_proxy={max_degradation_proxy:.3f}, "
            f"max_abs_bias_proxy_vx={max_abs_bias_proxy_vx:.3f}, max_abs_bias_proxy_vy={max_abs_bias_proxy_vy:.3f}, "
            f"max_abs_roll_imbalance_proxy={max_abs_roll_imbalance_proxy:.3f}, "
            f"max_abs_pitch_imbalance_proxy={max_abs_pitch_imbalance_proxy:.3f}, "
            f"max_attitude_imbalance_proxy={max_attitude_imbalance_proxy:.3f}, "
            f"max_attitude_imbalance_context_weight={max_attitude_imbalance_context_weight:.3f}, "
            f"max_abs_yaw_shortfall={max_abs_yaw_shortfall:.3f}, max_abs_yaw_bias_proxy={max_abs_yaw_bias_proxy:.3f}, "
            f"max_combined_stress_proxy={max_combined_stress_proxy:.3f}, "
            f"offboard_drop_count={offboard_drop_count}"
        )
        print(
            "stress_summary="
            f"first_degradation_proxy_step={first_degradation_proxy_step}, "
            f"first_yaw_bias_proxy_step={first_yaw_bias_proxy_step}, "
            f"first_attitude_imbalance_proxy_step={first_attitude_imbalance_proxy_step}, "
            f"first_combined_stress_step={first_combined_stress_step}, "
            f"first_yaw_authority_reduction_step={first_yaw_authority_reduction_step}, "
            f"first_yaw_directional_reduction_step={first_yaw_directional_reduction_step}, "
            f"degradation_proxy_active_s={degradation_proxy_active_steps * loop_period_s:.2f}, "
            f"yaw_bias_proxy_active_s={yaw_bias_proxy_active_steps * loop_period_s:.2f}, "
            f"attitude_imbalance_proxy_active_s={attitude_imbalance_proxy_active_steps * loop_period_s:.2f}, "
            f"combined_stress_active_s={combined_stress_active_steps * loop_period_s:.2f}, "
            f"horizontal_authority_reduced_s={horizontal_authority_reduced_steps * loop_period_s:.2f}, "
            f"yaw_authority_reduced_s={yaw_authority_reduced_steps * loop_period_s:.2f}, "
            f"yaw_directional_reduced_s={yaw_directional_reduced_steps * loop_period_s:.2f}, "
            f"max_positive_yaw_shortfall={max_positive_yaw_shortfall:.3f}, "
            f"max_negative_yaw_shortfall={max_negative_yaw_shortfall:.3f}, "
            f"horizontal_shortfall_activation_ratio={_safe_ratio(max_horizontal_shortfall, supervisor_config.shortfall_activation_m_s):.3f}, "
            f"trim_usage_activation_ratio={_safe_ratio(max_trim_usage, supervisor_config.trim_usage_activation):.3f}, "
            f"yaw_shortfall_activation_ratio={_safe_ratio(max_abs_yaw_shortfall, supervisor_config.yaw_shortfall_activation_rad_s):.3f}, "
            f"min_horizontal_authority_scale={min_horizontal_authority_scale:.3f}, "
            f"min_yaw_authority_scale={min_yaw_authority_scale:.3f}, "
            f"min_yaw_directional_scale={min_yaw_directional_scale:.3f}"
        )
    finally:
        if commander_started:
            try:
                system = locals().get("system")
                if system is not None:
                    await Px4CommandInterface(system).stop_offboard()
                    print("offboard_stopped=True")
            except Exception as exc:
                print(f"offboard_stop_error={exc}")
        if sitl_process is not None:
            sitl_process.terminate()
            try:
                await asyncio.to_thread(sitl_process.wait, timeout=5)
            except Exception:
                sitl_process.kill()


def _clip(value: float, limit: float, symmetric: bool = True, lower: float | None = None) -> float:
    if symmetric:
        return max(-limit, min(limit, value))
    if lower is None:
        raise ValueError("lower must be provided for asymmetric clip")
    return max(lower, min(limit, value))


def _slew_limit(current: float, target: float, max_delta: float) -> float:
    delta = target - current
    if delta > max_delta:
        return current + max_delta
    if delta < -max_delta:
        return current - max_delta
    return target


def _finite_or_zero(value: float) -> float:
    value = float(value)
    return value if math.isfinite(value) else 0.0


def _normalize_proxy(value: float, activate_at: float, saturate_at: float) -> float:
    if saturate_at <= activate_at:
        raise ValueError("proxy saturation threshold must be greater than activation threshold")
    normalized = (value - activate_at) / (saturate_at - activate_at)
    return max(0.0, min(1.0, normalized))


def _safe_usage(value: float, limit: float) -> float:
    if limit <= 0.0:
        return 0.0
    return min(abs(value) / limit, 1.0)


def _safe_ratio(value: float, threshold: float) -> float:
    if threshold <= 0.0:
        return 0.0
    return value / threshold


def _signed_normalize_proxy(value: float, limit: float, activate_at: float, saturate_at: float) -> float:
    usage = _safe_usage(value, limit)
    magnitude = _normalize_proxy(usage, activate_at, saturate_at)
    if value == 0.0:
        return 0.0
    return math.copysign(magnitude, value)


def _signed_normalize_absolute_proxy(value: float, activate_at: float, saturate_at: float) -> float:
    magnitude = _normalize_proxy(abs(value), activate_at, saturate_at)
    if value == 0.0:
        return 0.0
    return math.copysign(magnitude, value)


def main() -> None:
    args = parse_args()
    connection_config = load_px4_connection_config(args.config)
    supervisor_config = load_supervisor_config(args.config)
    if args.arm_before_offboard:
        connection_config = replace(connection_config, arm_before_offboard=True)
    asyncio.run(run_supervisor_loop(connection_config, supervisor_config, args.launch_sitl))


if __name__ == "__main__":
    main()
