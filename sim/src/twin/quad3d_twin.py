"""Exact nonlinear 3D quadrotor simulation with Euler angles."""

from __future__ import annotations

import math
import sys
import csv
from itertools import combinations
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_SRC = Path(__file__).resolve().parents[1]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from control.quad3d_controller import (  # noqa: E402
    Quad3DController,
    Quad3DControllerGains,
    Quad3DParams,
    wrap_angle,
)


@dataclass
class Quad3DState:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    phi: float = 0.0
    theta: float = 0.0
    psi: float = 0.0
    p: float = 0.0
    q: float = 0.0
    r: float = 0.0


@dataclass
class MotorHealth:
    lambda_1: float = 1.0
    lambda_2: float = 1.0
    lambda_3: float = 1.0
    lambda_4: float = 1.0


@dataclass
class SimulationHistory:
    case_name: str
    yaw_command_label: str
    times: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    phi: np.ndarray
    theta: np.ndarray
    psi: np.ndarray
    z_ref: np.ndarray
    phi_ref: np.ndarray
    theta_ref: np.ndarray
    psi_ref: np.ndarray
    lambda_values: np.ndarray
    f_des: np.ndarray
    f_cmd: np.ndarray
    f_actual: np.ndarray
    T_des: np.ndarray
    T_cmd: np.ndarray
    T_actual: np.ndarray
    tau_des: np.ndarray
    tau_cmd: np.ndarray
    tau_actual: np.ndarray
    lambda_1_z: np.ndarray
    lambda_1_theta: np.ndarray
    lambda_1_hat: np.ndarray
    lambda_1_raw: np.ndarray
    lambda_2_hat: np.ndarray
    lambda_2_raw: np.ndarray
    lambda_3_hat: np.ndarray
    lambda_3_raw: np.ndarray
    lambda_4_hat: np.ndarray
    lambda_4_raw: np.ndarray
    d_phi_true: np.ndarray
    d_phi_hat: np.ndarray
    d_phi_raw: np.ndarray
    d_theta_true: np.ndarray
    d_theta_hat: np.ndarray
    d_theta_raw: np.ndarray
    T_est: np.ndarray
    yaw_command: np.ndarray


@dataclass
class SimulationStepSnapshot:
    frame: int
    t_sim: float
    state: "Quad3DState"
    health: "MotorHealth"
    d_phi: float
    d_theta: float


@dataclass
class LambdaEstimatorState:
    lambda_1_hat: float = 1.0
    lambda_2_hat: float = 1.0
    lambda_3_hat: float = 1.0
    lambda_4_hat: float = 1.0
    d_phi_hat: float = 0.0
    d_theta_hat: float = 0.0
    p_dot_filtered: float = 0.0
    z_ddot_filtered: float = 0.0
    q_dot_filtered: float = 0.0
    prev_p_measured: float | None = None
    prev_vz_measured: float | None = None
    prev_q_measured: float | None = None


class Quad3DTwin:
    """Exact nonlinear quadrotor plant using ZYX Euler angles and Euler integration."""

    def __init__(self, params: Quad3DParams | None = None) -> None:
        self.params = params or Quad3DParams()
        self.state = Quad3DState()

    def rotation_matrix_zyx(self, phi: float, theta: float, psi: float) -> np.ndarray:
        cphi = math.cos(phi)
        sphi = math.sin(phi)
        ctheta = math.cos(theta)
        stheta = math.sin(theta)
        cpsi = math.cos(psi)
        spsi = math.sin(psi)

        return np.array(
            [
                [
                    cpsi * ctheta,
                    cpsi * stheta * sphi - spsi * cphi,
                    cpsi * stheta * cphi + spsi * sphi,
                ],
                [
                    spsi * ctheta,
                    spsi * stheta * sphi + cpsi * cphi,
                    spsi * stheta * cphi - cpsi * sphi,
                ],
                [
                    -stheta,
                    ctheta * sphi,
                    ctheta * cphi,
                ],
            ],
            dtype=float,
        )

    def step(
        self,
        f1: float,
        f2: float,
        f3: float,
        f4: float,
        tau_phi_disturbance: float = 0.0,
        tau_theta_disturbance: float = 0.0,
        k_cg_pitch: float = 0.0,
    ) -> tuple[Quad3DState, np.ndarray, np.ndarray]:
        state = self.state
        params = self.params

        total_thrust = f1 + f2 + f3 + f4
        motor_tau = np.array(
            [
                params.l * (f2 - f4),
                params.l * (f3 - f1),
                params.c_tau * (f1 - f2 + f3 - f4),
            ],
            dtype=float,
        )
        # Positive bias terms are added in the same pitch-torque sign convention
        # already used by tau_theta = l * (f3 - f1).
        tau_theta_cg = k_cg_pitch * total_thrust
        tau = motor_tau + np.array(
            [tau_phi_disturbance, tau_theta_disturbance + tau_theta_cg, 0.0],
            dtype=float,
        )

        rotation_world_from_body = self.rotation_matrix_zyx(state.phi, state.theta, state.psi)
        thrust_world = rotation_world_from_body @ np.array([0.0, 0.0, total_thrust], dtype=float)
        linear_drag = np.array(
            [params.c_x * state.vx, params.c_y * state.vy, params.c_z * state.vz],
            dtype=float,
        )
        gravity_world = np.array([0.0, 0.0, -params.m * params.g], dtype=float)
        linear_accel = (thrust_world - linear_drag + gravity_world) / params.m

        p_dot = (tau[0] - (params.Jz - params.Jy) * state.q * state.r - params.c_p * state.p) / params.Jx
        q_dot = (tau[1] - (params.Jx - params.Jz) * state.p * state.r - params.c_q * state.q) / params.Jy
        r_dot = (tau[2] - (params.Jy - params.Jx) * state.p * state.q - params.c_r * state.r) / params.Jz

        raw_cos_theta = math.cos(state.theta)
        safe_cos_theta = math.copysign(
            max(abs(raw_cos_theta), params.euler_cos_min_abs),
            raw_cos_theta if raw_cos_theta != 0.0 else 1.0,
        )
        tan_theta_safe = math.sin(state.theta) / safe_cos_theta

        # Exact ZYX Euler-angle kinematics.
        # Warning: these equations are singular when cos(theta) approaches zero.
        phi_dot = state.p + state.q * math.sin(state.phi) * tan_theta_safe + state.r * math.cos(state.phi) * tan_theta_safe
        theta_dot = state.q * math.cos(state.phi) - state.r * math.sin(state.phi)
        psi_dot = (
            state.q * math.sin(state.phi) / safe_cos_theta
            + state.r * math.cos(state.phi) / safe_cos_theta
        )

        state.vx += linear_accel[0] * params.dt
        state.vy += linear_accel[1] * params.dt
        state.vz += linear_accel[2] * params.dt
        state.x += state.vx * params.dt
        state.y += state.vy * params.dt
        state.z += state.vz * params.dt

        state.p += p_dot * params.dt
        state.q += q_dot * params.dt
        state.r += r_dot * params.dt
        state.phi += phi_dot * params.dt
        state.theta += theta_dot * params.dt
        state.psi += psi_dot * params.dt

        if state.z < 0.0:
            state.z = 0.0
            state.vz = max(0.0, state.vz)

        return Quad3DState(**vars(state)), linear_accel, tau


def reference_trajectory(time_s: float) -> tuple[float, float, float, float]:
    return 1.0, 0.0, 0.0, 0.25


def compute_x_outer_loop_theta_ref(
    x: float,
    vx: float,
    x_ref: float,
    vx_ref: float,
    g: float,
    k_px: float,
    k_dx: float,
    theta_ref_max: float,
) -> float:
    """Generate a pitch reference from x-position error.

    The exact nonlinear plant is kept unchanged. This mapping is only a
    practical outer-loop reference generator: we convert desired horizontal
    acceleration into a bounded pitch command using the hover-region relation
    x_ddot ~= g * theta in the current near-hover convention, so positive
    desired x-acceleration maps to positive theta_ref.
    """
    e_x = x_ref - x
    e_vx = vx_ref - vx
    a_x_des = k_px * e_x + k_dx * e_vx
    return float(np.clip(a_x_des / g, -theta_ref_max, theta_ref_max))


def compute_xy_outer_loop_attitude_refs(
    x: float,
    vx: float,
    y: float,
    vy: float,
    x_ref: float,
    vx_ref: float,
    y_ref: float,
    vy_ref: float,
    psi_for_mapping: float,
    g: float,
    k_px: float,
    k_dx: float,
    k_py: float,
    k_dy: float,
    theta_ref_max: float,
    phi_ref_max: float,
) -> tuple[float, float]:
    """Generate roll/pitch references from planar position error.

    The exact nonlinear plant is left unchanged. These are practical
    outer-loop reference generators in the hover region. Desired world-frame
    accelerations are rotated through the current yaw angle so phi/theta are
    generated in the body-aligned hover coordinates:
    x_ddot / g ~= cos(psi) * theta + sin(psi) * phi
    y_ddot / g ~= sin(psi) * theta - cos(psi) * phi
    """
    e_x = x_ref - x
    e_vx = vx_ref - vx
    e_y = y_ref - y
    e_vy = vy_ref - vy
    a_x_des = k_px * e_x + k_dx * e_vx
    a_y_des = k_py * e_y + k_dy * e_vy
    cpsi = math.cos(psi_for_mapping)
    spsi = math.sin(psi_for_mapping)
    theta_ref = (a_x_des * cpsi + a_y_des * spsi) / g
    phi_ref = (a_x_des * spsi - a_y_des * cpsi) / g
    theta_ref = float(np.clip(theta_ref, -theta_ref_max, theta_ref_max))
    phi_ref = float(np.clip(phi_ref, -phi_ref_max, phi_ref_max))
    return phi_ref, theta_ref


def compute_yaw_outer_loop_reference(
    psi: float,
    r: float,
    psi_target: float,
    k_ppsi_outer: float,
    k_dpsi_outer: float,
    psi_rate_max: float,
    dt: float,
) -> float:
    """Generate a small wrapped yaw-reference increment for the inner loop.

    The plant and inner controller remain exact and unchanged. This outer-loop
    helper only rate-limits how quickly the commanded heading moves toward the
    target so the inner yaw loop does not demand an unrealistically large
    initial motor differential at hover.
    """
    e_psi = wrap_angle(psi_target - psi)
    e_r = -r
    psi_rate_cmd = k_ppsi_outer * e_psi + k_dpsi_outer * e_r
    psi_rate_cmd = float(np.clip(psi_rate_cmd, -psi_rate_max, psi_rate_max))
    return wrap_angle(psi + psi_rate_cmd * dt)


def compute_hover_priority_yaw_rate_ref(
    psi: float,
    psi_ref: float,
    x: float,
    y: float,
    z_error: float,
    k_ppsi_hover: float,
    psi_rate_max: float,
    yaw_gate_error_scale: float,
    yaw_gate_min: float,
) -> tuple[float, float]:
    """Generate a slow, hover-priority yaw-rate reference.

    Hover stabilization prioritizes z, then x/y, then attitude, and yaw last.
    We therefore:
    1) use a deliberately low-bandwidth yaw outer loop
    2) reduce yaw authority when position/altitude hover error is still large
    """
    e_psi = wrap_angle(psi_ref - psi)
    raw_r_ref = float(np.clip(k_ppsi_hover * e_psi, -psi_rate_max, psi_rate_max))
    hover_error = max(abs(x), abs(y), 2.0 * abs(z_error))
    yaw_gate = float(np.clip(1.0 - hover_error / yaw_gate_error_scale, yaw_gate_min, 1.0))
    return yaw_gate * raw_r_ref, yaw_gate


def motor_health_schedule(
    time_s: float,
    fault_severity: float = 0.6,
    faulty_motors: tuple[int, ...] = (1,),
) -> MotorHealth:
    """Step fault schedule for any selected subset of the 4 motors.

    Motor numbering is preserved throughout the project:
    motor 1 = front, motor 2 = right, motor 3 = rear, motor 4 = left.
    Selected motors switch from lambda_i = 1.0 to lambda_i = fault_severity at t = 2 s.
    """
    if time_s < 2.0:
        return MotorHealth()

    lambda_values = {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}
    for motor_index in faulty_motors:
        if motor_index not in lambda_values:
            raise ValueError(f"invalid motor index {motor_index}; expected 1..4")
        lambda_values[motor_index] = fault_severity
    return MotorHealth(
        lambda_1=lambda_values[1],
        lambda_2=lambda_values[2],
        lambda_3=lambda_values[3],
        lambda_4=lambda_values[4],
    )


def initialize_twin(params: Quad3DParams, initial_psi: float = 0.15) -> Quad3DTwin:
    twin = Quad3DTwin(params=params)
    twin.state.z = 0.98
    twin.state.phi = 0.03
    twin.state.theta = -0.02
    twin.state.psi = initial_psi
    return twin


def apply_initial_state_overrides(
    twin: Quad3DTwin,
    initial_state_overrides: dict[str, float] | None,
) -> None:
    if initial_state_overrides is None:
        return
    for field_name, value in initial_state_overrides.items():
        if not hasattr(twin.state, field_name):
            raise ValueError(f"unknown Quad3DState field: {field_name}")
        setattr(twin.state, field_name, float(value))


def hover_initial_condition_profile(group_name: str) -> tuple[float, dict[str, float] | None]:
    if group_name == "mild":
        return 0.0, None
    if group_name == "perturbed":
        return (
            0.15,
            {
                "x": 0.10,
                "y": -0.10,
                "z": 0.95,
                "vx": 0.05,
                "vy": -0.04,
                "vz": 0.02,
                "phi": 0.03,
                "theta": -0.02,
                "psi": 0.15,
                "p": 0.04,
                "q": -0.03,
                "r": 0.05,
            },
        )
    raise ValueError(f"unknown initial-condition group: {group_name}")


def health_to_array(health: MotorHealth) -> np.ndarray:
    return np.array([health.lambda_1, health.lambda_2, health.lambda_3, health.lambda_4], dtype=float)


def compute_actual_torque(params: Quad3DParams, thrusts: np.ndarray) -> np.ndarray:
    return np.array(
        [
            params.l * (thrusts[1] - thrusts[3]),
            params.l * (thrusts[2] - thrusts[0]),
            params.c_tau * (thrusts[0] - thrusts[1] + thrusts[2] - thrusts[3]),
        ],
        dtype=float,
    )


def allocate_wrench_to_motors(
    controller: Quad3DController,
    params: Quad3DParams,
    total_thrust: float,
    tau_phi: float,
    tau_theta: float,
    tau_psi: float,
) -> np.ndarray:
    desired_wrench = np.array([total_thrust, tau_phi, tau_theta, tau_psi], dtype=float)
    motor_thrusts = controller.allocation_matrix_inv @ desired_wrench
    return np.clip(motor_thrusts, 0.0, params.F_max)


def compensate_motor_commands(
    desired_thrusts: np.ndarray,
    lambda_values: np.ndarray,
    params: Quad3DParams,
    lambda_floor: float,
) -> np.ndarray:
    # Oracle compensation divides by the known health factor so that
    # lambda_i * f_i_cmd approximately recovers the desired thrust.
    # A small lambda floor is necessary because dividing by very small
    # lambda would cause unrealistically large commands or numerical blow-up.
    safe_lambda = np.maximum(lambda_values, lambda_floor)
    commanded_thrusts = desired_thrusts / safe_lambda
    return np.clip(commanded_thrusts, 0.0, params.F_max)


def estimate_lambda_1(
    measured_vz: float,
    prev_measured_vz: float,
    measured_phi: float,
    measured_theta: float,
    measured_p: float,
    measured_q: float,
    prev_measured_q: float,
    measured_r: float,
    f_cmd: np.ndarray,
    params: Quad3DParams,
    estimator_state: LambdaEstimatorState,
    estimator_mode: str,
    alpha_z: float,
    alpha_q: float,
    beta: float,
    lambda_floor: float,
    thrust_eps: float,
) -> tuple[float, float, float, float, float]:
    z_ddot = (measured_vz - prev_measured_vz) / params.dt
    z_ddot_filtered = alpha_z * z_ddot + (1.0 - alpha_z) * estimator_state.z_ddot_filtered
    q_dot = (measured_q - prev_measured_q) / params.dt
    q_dot_filtered = alpha_q * q_dot + (1.0 - alpha_q) * estimator_state.q_dot_filtered

    raw_projection = math.cos(measured_theta) * math.cos(measured_phi)
    safe_projection = math.copysign(
        max(abs(raw_projection), params.thrust_projection_min_abs),
        raw_projection if raw_projection != 0.0 else 1.0,
    )

    # Vertical-dynamics residual estimate:
    # m * z_ddot = T_actual * cos(phi) * cos(theta) - m g - c_z * vz
    T_est = (params.m * (z_ddot_filtered + params.g) + params.c_z * measured_vz) / safe_projection
    lambda_1_z = (T_est - (f_cmd[1] + f_cmd[2] + f_cmd[3])) / max(f_cmd[0], thrust_eps)

    # Pitch-torque residual estimate:
    # tau_theta_actual = Jy * q_dot + (Jx - Jz) * p * r + c_q * q
    # tau_theta_actual ~= l * (f3_cmd - lambda_1 * f1_cmd)
    tau_theta_est = (
        params.Jy * q_dot_filtered
        + (params.Jx - params.Jz) * measured_p * measured_r
        + params.c_q * measured_q
    )
    lambda_1_theta = (f_cmd[2] - tau_theta_est / params.l) / max(f_cmd[0], thrust_eps)

    if estimator_mode == "z_theta":
        lambda_1_raw = 0.5 * lambda_1_z + 0.5 * lambda_1_theta
    else:
        lambda_1_raw = lambda_1_z

    lambda_1_hat = (1.0 - beta) * estimator_state.lambda_1_hat + beta * lambda_1_raw
    lambda_1_hat = min(max(lambda_1_hat, lambda_floor), 1.2)

    estimator_state.z_ddot_filtered = z_ddot_filtered
    estimator_state.q_dot_filtered = q_dot_filtered
    estimator_state.lambda_1_hat = lambda_1_hat

    return lambda_1_z, lambda_1_theta, lambda_1_raw, lambda_1_hat, T_est


def estimate_lambda_and_dtheta(
    measured_vz: float,
    prev_measured_vz: float,
    measured_phi: float,
    measured_theta: float,
    measured_p: float,
    measured_q: float,
    prev_measured_q: float,
    measured_r: float,
    f_cmd: np.ndarray,
    params: Quad3DParams,
    estimator_state: LambdaEstimatorState,
    alpha_z: float,
    alpha_q: float,
    beta_lambda: float,
    beta_d: float,
    lambda_floor: float,
    thrust_eps: float,
) -> tuple[float, float, float, float, float]:
    z_ddot = (measured_vz - prev_measured_vz) / params.dt
    z_ddot_filtered = alpha_z * z_ddot + (1.0 - alpha_z) * estimator_state.z_ddot_filtered
    q_dot = (measured_q - prev_measured_q) / params.dt
    q_dot_filtered = alpha_q * q_dot + (1.0 - alpha_q) * estimator_state.q_dot_filtered

    raw_projection = math.cos(measured_theta) * math.cos(measured_phi)
    safe_projection = math.copysign(
        max(abs(raw_projection), params.thrust_projection_min_abs),
        raw_projection if raw_projection != 0.0 else 1.0,
    )

    # Stage 1: estimate motor-1 effectiveness from vertical dynamics only.
    T_est = (params.m * (z_ddot_filtered + params.g) + params.c_z * measured_vz) / safe_projection
    lambda_1_z = (T_est - (f_cmd[1] + f_cmd[2] + f_cmd[3])) / max(f_cmd[0], thrust_eps)
    lambda_1_hat = (1.0 - beta_lambda) * estimator_state.lambda_1_hat + beta_lambda * lambda_1_z
    lambda_1_hat = min(max(lambda_1_hat, lambda_floor), 1.2)

    # Stage 2: estimate additive structural pitch bias using the separated lambda_1_hat.
    tau_theta_est = (
        params.Jy * q_dot_filtered
        + (params.Jx - params.Jz) * measured_p * measured_r
        + params.c_q * measured_q
    )
    d_theta_raw = tau_theta_est - params.l * (f_cmd[2] - lambda_1_hat * f_cmd[0])
    d_theta_hat = (1.0 - beta_d) * estimator_state.d_theta_hat + beta_d * d_theta_raw

    estimator_state.z_ddot_filtered = z_ddot_filtered
    estimator_state.q_dot_filtered = q_dot_filtered
    estimator_state.lambda_1_hat = lambda_1_hat
    estimator_state.d_theta_hat = d_theta_hat

    return lambda_1_z, lambda_1_hat, d_theta_raw, d_theta_hat, T_est


def estimate_lambda13_and_dtheta(
    measured_vz: float,
    prev_measured_vz: float,
    measured_phi: float,
    measured_theta: float,
    measured_p: float,
    measured_q: float,
    prev_measured_q: float,
    measured_r: float,
    f_cmd: np.ndarray,
    params: Quad3DParams,
    estimator_state: LambdaEstimatorState,
    alpha_z: float,
    alpha_q: float,
    beta_lambda: float,
    beta_d: float,
    lambda_floor: float,
    thrust_eps: float,
) -> tuple[float, float, float, float, float, float, float]:
    z_ddot = (measured_vz - prev_measured_vz) / params.dt
    z_ddot_filtered = alpha_z * z_ddot + (1.0 - alpha_z) * estimator_state.z_ddot_filtered
    q_dot = (measured_q - prev_measured_q) / params.dt
    q_dot_filtered = alpha_q * q_dot + (1.0 - alpha_q) * estimator_state.q_dot_filtered

    raw_projection = math.cos(measured_theta) * math.cos(measured_phi)
    safe_projection = math.copysign(
        max(abs(raw_projection), params.thrust_projection_min_abs),
        raw_projection if raw_projection != 0.0 else 1.0,
    )

    # Vertical channel:
    # T_est ~= lambda_1 * f1_cmd + f2_cmd + lambda_3 * f3_cmd + f4_cmd
    T_est = (params.m * (z_ddot_filtered + params.g) + params.c_z * measured_vz) / safe_projection
    thrust_balance = T_est - (f_cmd[1] + f_cmd[3])

    # Pitch channel:
    # tau_theta_est ~= l * (lambda_3 * f3_cmd - lambda_1 * f1_cmd) + d_theta
    tau_theta_est = (
        params.Jy * q_dot_filtered
        + (params.Jx - params.Jz) * measured_p * measured_r
        + params.c_q * measured_q
    )
    pitch_balance = tau_theta_est - estimator_state.d_theta_hat

    f1_safe = max(abs(f_cmd[0]), thrust_eps)
    f3_safe = max(abs(f_cmd[2]), thrust_eps)

    # Practical algebraic split:
    # A = lambda_1 f1 + lambda_3 f3
    # B = -lambda_1 f1 + lambda_3 f3, where B = (tau_theta_est - d_theta_hat_prev) / l
    # => lambda_1 = (A - B) / (2 f1), lambda_3 = (A + B) / (2 f3)
    pitch_balance_scaled = pitch_balance / params.l
    if abs(f_cmd[0]) > thrust_eps:
        lambda_1_raw = (thrust_balance - pitch_balance_scaled) / (2.0 * f1_safe)
    else:
        lambda_1_raw = estimator_state.lambda_1_hat
    if abs(f_cmd[2]) > thrust_eps:
        lambda_3_raw = (thrust_balance + pitch_balance_scaled) / (2.0 * f3_safe)
    else:
        lambda_3_raw = estimator_state.lambda_3_hat

    lambda_1_hat = (1.0 - beta_lambda) * estimator_state.lambda_1_hat + beta_lambda * lambda_1_raw
    lambda_3_hat = (1.0 - beta_lambda) * estimator_state.lambda_3_hat + beta_lambda * lambda_3_raw
    lambda_1_hat = min(max(lambda_1_hat, lambda_floor), 1.2)
    lambda_3_hat = min(max(lambda_3_hat, lambda_floor), 1.2)

    d_theta_raw = tau_theta_est - params.l * (lambda_3_hat * f_cmd[2] - lambda_1_hat * f_cmd[0])
    d_theta_hat = (1.0 - beta_d) * estimator_state.d_theta_hat + beta_d * d_theta_raw

    estimator_state.z_ddot_filtered = z_ddot_filtered
    estimator_state.q_dot_filtered = q_dot_filtered
    estimator_state.lambda_1_hat = lambda_1_hat
    estimator_state.lambda_3_hat = lambda_3_hat
    estimator_state.d_theta_hat = d_theta_hat

    return lambda_1_raw, lambda_3_raw, lambda_1_hat, lambda_3_hat, d_theta_raw, d_theta_hat, T_est


def estimate_lambda13_and_dtheta_refined(
    measured_vz: float,
    prev_measured_vz: float,
    measured_phi: float,
    measured_theta: float,
    measured_p: float,
    measured_q: float,
    prev_measured_q: float,
    measured_r: float,
    f_cmd: np.ndarray,
    params: Quad3DParams,
    estimator_state: LambdaEstimatorState,
    alpha_z: float,
    alpha_q: float,
    beta_lambda: float,
    beta_d: float,
    lambda_floor: float,
    thrust_eps: float,
) -> tuple[float, float, float, float, float, float, float]:
    z_ddot = (measured_vz - prev_measured_vz) / params.dt
    z_ddot_filtered = alpha_z * z_ddot + (1.0 - alpha_z) * estimator_state.z_ddot_filtered
    q_dot = (measured_q - prev_measured_q) / params.dt
    q_dot_filtered = alpha_q * q_dot + (1.0 - alpha_q) * estimator_state.q_dot_filtered

    raw_projection = math.cos(measured_theta) * math.cos(measured_phi)
    safe_projection = math.copysign(
        max(abs(raw_projection), params.thrust_projection_min_abs),
        raw_projection if raw_projection != 0.0 else 1.0,
    )

    T_est = (params.m * (z_ddot_filtered + params.g) + params.c_z * measured_vz) / safe_projection
    thrust_balance = T_est - (f_cmd[1] + f_cmd[3])

    tau_theta_est = (
        params.Jy * q_dot_filtered
        + (params.Jx - params.Jz) * measured_p * measured_r
        + params.c_q * measured_q
    )
    pitch_balance_scaled = (tau_theta_est - estimator_state.d_theta_hat) / params.l

    f1_safe = max(abs(f_cmd[0]), thrust_eps)
    f3_safe = max(abs(f_cmd[2]), thrust_eps)

    lambda_1_raw = (thrust_balance - pitch_balance_scaled) / (2.0 * f1_safe)
    lambda_3_raw = (thrust_balance + pitch_balance_scaled) / (2.0 * f3_safe)

    lambda_1_hat = (1.0 - beta_lambda) * estimator_state.lambda_1_hat + beta_lambda * lambda_1_raw
    lambda_3_hat = (1.0 - beta_lambda) * estimator_state.lambda_3_hat + beta_lambda * lambda_3_raw
    lambda_1_hat = min(max(lambda_1_hat, lambda_floor), 1.2)
    lambda_3_hat = min(max(lambda_3_hat, lambda_floor), 1.2)

    # The refined variant only makes the structural-bias channel slower so the
    # additive pitch-bias estimate absorbs less single-fault residual.
    d_theta_raw = tau_theta_est - params.l * (lambda_3_hat * f_cmd[2] - lambda_1_hat * f_cmd[0])
    d_theta_beta = 0.5 * beta_d
    d_theta_hat = (1.0 - d_theta_beta) * estimator_state.d_theta_hat + d_theta_beta * d_theta_raw

    estimator_state.z_ddot_filtered = z_ddot_filtered
    estimator_state.q_dot_filtered = q_dot_filtered
    estimator_state.lambda_1_hat = lambda_1_hat
    estimator_state.lambda_3_hat = lambda_3_hat
    estimator_state.d_theta_hat = d_theta_hat

    return (
        lambda_1_raw,
        lambda_3_raw,
        lambda_1_hat,
        lambda_3_hat,
        d_theta_raw,
        d_theta_hat,
        T_est,
    )


def estimate_lambda24_and_dphi_refined(
    measured_vz: float,
    prev_measured_vz: float,
    measured_phi: float,
    measured_theta: float,
    measured_p: float,
    prev_measured_p: float,
    measured_q: float,
    measured_r: float,
    f_cmd: np.ndarray,
    params: Quad3DParams,
    estimator_state: LambdaEstimatorState,
    alpha_z: float,
    alpha_p: float,
    beta_lambda: float,
    beta_d: float,
    lambda_floor: float,
    thrust_eps: float,
) -> tuple[float, float, float, float, float, float, float]:
    z_ddot = (measured_vz - prev_measured_vz) / params.dt
    z_ddot_filtered = alpha_z * z_ddot + (1.0 - alpha_z) * estimator_state.z_ddot_filtered
    p_dot = (measured_p - prev_measured_p) / params.dt
    p_dot_filtered = alpha_p * p_dot + (1.0 - alpha_p) * estimator_state.p_dot_filtered

    raw_projection = math.cos(measured_theta) * math.cos(measured_phi)
    safe_projection = math.copysign(
        max(abs(raw_projection), params.thrust_projection_min_abs),
        raw_projection if raw_projection != 0.0 else 1.0,
    )

    # Vertical constraint for the roll-axis motor pair:
    # A ~= lambda_2 * f2 + lambda_4 * f4
    T_est = (params.m * (z_ddot_filtered + params.g) + params.c_z * measured_vz) / safe_projection
    thrust_balance = T_est - (f_cmd[0] + f_cmd[2])

    # Roll dynamics:
    # tau_phi_est ~= l * (lambda_2 * f2 - lambda_4 * f4) + d_phi
    tau_phi_est = (
        params.Jx * p_dot_filtered
        + (params.Jy - params.Jz) * measured_q * measured_r
        + params.c_p * measured_p
    )
    roll_balance = tau_phi_est - estimator_state.d_phi_hat

    f2_safe = max(abs(f_cmd[1]), thrust_eps)
    f4_safe = max(abs(f_cmd[3]), thrust_eps)
    roll_balance_scaled = roll_balance / params.l

    lambda_2_raw = (thrust_balance + roll_balance_scaled) / (2.0 * f2_safe)
    lambda_4_raw = (thrust_balance - roll_balance_scaled) / (2.0 * f4_safe)

    lambda_2_hat = (1.0 - beta_lambda) * estimator_state.lambda_2_hat + beta_lambda * lambda_2_raw
    lambda_4_hat = (1.0 - beta_lambda) * estimator_state.lambda_4_hat + beta_lambda * lambda_4_raw
    lambda_2_hat = min(max(lambda_2_hat, lambda_floor), 1.2)
    lambda_4_hat = min(max(lambda_4_hat, lambda_floor), 1.2)

    # Mirror the successful pitch-pair refinement: keep the actuator split unchanged
    # and make the additive structural-bias channel slower.
    d_phi_raw = tau_phi_est - params.l * (lambda_2_hat * f_cmd[1] - lambda_4_hat * f_cmd[3])
    d_phi_beta = 0.5 * beta_d
    d_phi_hat = (1.0 - d_phi_beta) * estimator_state.d_phi_hat + d_phi_beta * d_phi_raw

    estimator_state.z_ddot_filtered = z_ddot_filtered
    estimator_state.p_dot_filtered = p_dot_filtered
    estimator_state.lambda_2_hat = lambda_2_hat
    estimator_state.lambda_4_hat = lambda_4_hat
    estimator_state.d_phi_hat = d_phi_hat

    return lambda_2_raw, lambda_4_raw, lambda_2_hat, lambda_4_hat, d_phi_raw, d_phi_hat, T_est


def estimate_lambda1234_and_dphidtheta_refined(
    measured_vz: float,
    prev_measured_vz: float,
    measured_phi: float,
    measured_theta: float,
    measured_p: float,
    prev_measured_p: float,
    measured_q: float,
    prev_measured_q: float,
    measured_r: float,
    f_cmd: np.ndarray,
    params: Quad3DParams,
    estimator_state: LambdaEstimatorState,
    alpha_z: float,
    alpha_p: float,
    alpha_q: float,
    beta_lambda: float,
    beta_d: float,
    lambda_floor: float,
    thrust_eps: float,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float]:
    z_ddot = (measured_vz - prev_measured_vz) / params.dt
    z_ddot_filtered = alpha_z * z_ddot + (1.0 - alpha_z) * estimator_state.z_ddot_filtered
    p_dot = (measured_p - prev_measured_p) / params.dt
    p_dot_filtered = alpha_p * p_dot + (1.0 - alpha_p) * estimator_state.p_dot_filtered
    q_dot = (measured_q - prev_measured_q) / params.dt
    q_dot_filtered = alpha_q * q_dot + (1.0 - alpha_q) * estimator_state.q_dot_filtered

    raw_projection = math.cos(measured_theta) * math.cos(measured_phi)
    safe_projection = math.copysign(
        max(abs(raw_projection), params.thrust_projection_min_abs),
        raw_projection if raw_projection != 0.0 else 1.0,
    )
    T_est = (params.m * (z_ddot_filtered + params.g) + params.c_z * measured_vz) / safe_projection

    f1_safe = max(abs(f_cmd[0]), thrust_eps)
    f2_safe = max(abs(f_cmd[1]), thrust_eps)
    f3_safe = max(abs(f_cmd[2]), thrust_eps)
    f4_safe = max(abs(f_cmd[3]), thrust_eps)

    # Block-coordinate update:
    # 1) freeze the roll block and update the pitch block from shared thrust consistency + q dynamics
    # 2) freeze the updated pitch block and update the roll block from the same T_est + p dynamics
    # This keeps the estimator lightweight and axis-structured instead of turning it into a full free solve.
    roll_contribution_est = estimator_state.lambda_2_hat * f_cmd[1] + estimator_state.lambda_4_hat * f_cmd[3]
    pitch_thrust_balance = T_est - roll_contribution_est
    tau_theta_est = (
        params.Jy * q_dot_filtered
        + (params.Jx - params.Jz) * measured_p * measured_r
        + params.c_q * measured_q
    )
    pitch_balance_scaled = (tau_theta_est - estimator_state.d_theta_hat) / params.l

    lambda_1_raw = (pitch_thrust_balance - pitch_balance_scaled) / (2.0 * f1_safe)
    lambda_3_raw = (pitch_thrust_balance + pitch_balance_scaled) / (2.0 * f3_safe)
    lambda_1_hat = (1.0 - beta_lambda) * estimator_state.lambda_1_hat + beta_lambda * lambda_1_raw
    lambda_3_hat = (1.0 - beta_lambda) * estimator_state.lambda_3_hat + beta_lambda * lambda_3_raw
    lambda_1_hat = min(max(lambda_1_hat, lambda_floor), 1.2)
    lambda_3_hat = min(max(lambda_3_hat, lambda_floor), 1.2)
    d_theta_raw = tau_theta_est - params.l * (lambda_3_hat * f_cmd[2] - lambda_1_hat * f_cmd[0])
    d_theta_beta = 0.5 * beta_d
    d_theta_hat = (1.0 - d_theta_beta) * estimator_state.d_theta_hat + d_theta_beta * d_theta_raw

    pitch_contribution_est = lambda_1_hat * f_cmd[0] + lambda_3_hat * f_cmd[2]
    roll_thrust_balance = T_est - pitch_contribution_est
    tau_phi_est = (
        params.Jx * p_dot_filtered
        + (params.Jy - params.Jz) * measured_q * measured_r
        + params.c_p * measured_p
    )
    roll_balance_scaled = (tau_phi_est - estimator_state.d_phi_hat) / params.l

    lambda_2_raw = (roll_thrust_balance + roll_balance_scaled) / (2.0 * f2_safe)
    lambda_4_raw = (roll_thrust_balance - roll_balance_scaled) / (2.0 * f4_safe)
    lambda_2_hat = (1.0 - beta_lambda) * estimator_state.lambda_2_hat + beta_lambda * lambda_2_raw
    lambda_4_hat = (1.0 - beta_lambda) * estimator_state.lambda_4_hat + beta_lambda * lambda_4_raw
    lambda_2_hat = min(max(lambda_2_hat, lambda_floor), 1.2)
    lambda_4_hat = min(max(lambda_4_hat, lambda_floor), 1.2)
    d_phi_raw = tau_phi_est - params.l * (lambda_2_hat * f_cmd[1] - lambda_4_hat * f_cmd[3])
    d_phi_beta = 0.5 * beta_d
    d_phi_hat = (1.0 - d_phi_beta) * estimator_state.d_phi_hat + d_phi_beta * d_phi_raw

    estimator_state.z_ddot_filtered = z_ddot_filtered
    estimator_state.p_dot_filtered = p_dot_filtered
    estimator_state.q_dot_filtered = q_dot_filtered
    estimator_state.lambda_1_hat = lambda_1_hat
    estimator_state.lambda_2_hat = lambda_2_hat
    estimator_state.lambda_3_hat = lambda_3_hat
    estimator_state.lambda_4_hat = lambda_4_hat
    estimator_state.d_phi_hat = d_phi_hat
    estimator_state.d_theta_hat = d_theta_hat

    return (
        lambda_1_raw,
        lambda_2_raw,
        lambda_3_raw,
        lambda_4_raw,
        lambda_1_hat,
        lambda_2_hat,
        lambda_3_hat,
        lambda_4_hat,
        d_phi_raw,
        d_theta_raw,
        T_est,
    )


def estimate_lambda1234_and_dphidtheta_coupling_reduced(
    measured_vz: float,
    prev_measured_vz: float,
    measured_phi: float,
    measured_theta: float,
    measured_p: float,
    prev_measured_p: float,
    measured_q: float,
    prev_measured_q: float,
    measured_r: float,
    f_cmd: np.ndarray,
    params: Quad3DParams,
    estimator_state: LambdaEstimatorState,
    alpha_z: float,
    alpha_p: float,
    alpha_q: float,
    beta_lambda: float,
    beta_d: float,
    lambda_floor: float,
    thrust_eps: float,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float]:
    z_ddot = (measured_vz - prev_measured_vz) / params.dt
    z_ddot_filtered = alpha_z * z_ddot + (1.0 - alpha_z) * estimator_state.z_ddot_filtered
    p_dot = (measured_p - prev_measured_p) / params.dt
    p_dot_filtered = alpha_p * p_dot + (1.0 - alpha_p) * estimator_state.p_dot_filtered
    q_dot = (measured_q - prev_measured_q) / params.dt
    q_dot_filtered = alpha_q * q_dot + (1.0 - alpha_q) * estimator_state.q_dot_filtered

    raw_projection = math.cos(measured_theta) * math.cos(measured_phi)
    safe_projection = math.copysign(
        max(abs(raw_projection), params.thrust_projection_min_abs),
        raw_projection if raw_projection != 0.0 else 1.0,
    )
    T_est = (params.m * (z_ddot_filtered + params.g) + params.c_z * measured_vz) / safe_projection

    f1_safe = max(abs(f_cmd[0]), thrust_eps)
    f2_safe = max(abs(f_cmd[1]), thrust_eps)
    f3_safe = max(abs(f_cmd[2]), thrust_eps)
    f4_safe = max(abs(f_cmd[3]), thrust_eps)

    tau_theta_est = (
        params.Jy * q_dot_filtered
        + (params.Jx - params.Jz) * measured_p * measured_r
        + params.c_q * measured_q
    )
    tau_phi_est = (
        params.Jx * p_dot_filtered
        + (params.Jy - params.Jz) * measured_q * measured_r
        + params.c_p * measured_p
    )
    pitch_balance_scaled = (tau_theta_est - estimator_state.d_theta_hat) / params.l
    roll_balance_scaled = (tau_phi_est - estimator_state.d_phi_hat) / params.l

    pitch_excitation = abs(f_cmd[0]) + abs(f_cmd[2])
    roll_excitation = abs(f_cmd[1]) + abs(f_cmd[3])
    block_excitation_scale = 2.0
    confidence_pitch = float(np.clip(pitch_excitation / block_excitation_scale, 0.0, 1.0))
    confidence_roll = float(np.clip(roll_excitation / block_excitation_scale, 0.0, 1.0))

    prev_pitch_contribution = estimator_state.lambda_1_hat * f_cmd[0] + estimator_state.lambda_3_hat * f_cmd[2]
    prev_roll_contribution = estimator_state.lambda_2_hat * f_cmd[1] + estimator_state.lambda_4_hat * f_cmd[3]
    pitch_thrust_balance = T_est - prev_roll_contribution

    lambda_1_raw = (pitch_thrust_balance - pitch_balance_scaled) / (2.0 * f1_safe)
    lambda_3_raw = (pitch_thrust_balance + pitch_balance_scaled) / (2.0 * f3_safe)

    beta_pitch = beta_lambda * confidence_pitch
    beta_roll = beta_lambda * confidence_roll
    inactive_pitch_prior = 0.0
    inactive_roll_prior = 0.0
    activity_margin = 1.2
    activity_floor = 0.02
    opposite_block_slowdown = 0.25
    weak_prior_gain = 0.01
    pitch_activity = abs(pitch_balance_scaled) / max(pitch_excitation, thrust_eps)
    roll_activity = abs(roll_balance_scaled) / max(roll_excitation, thrust_eps)
    pair_fault_lambda_threshold = 0.75
    pair_fault_similarity_tol = 0.08
    pitch_pair_common_mode = (
        min(lambda_1_raw, lambda_3_raw) < pair_fault_lambda_threshold
        and abs(lambda_1_raw - lambda_3_raw) < pair_fault_similarity_tol
    )

    provisional_lambda_1 = min(max(lambda_1_raw, lambda_floor), 1.2)
    provisional_lambda_3 = min(max(lambda_3_raw, lambda_floor), 1.2)
    provisional_pitch_contribution = provisional_lambda_1 * f_cmd[0] + provisional_lambda_3 * f_cmd[2]
    provisional_roll_thrust_balance = T_est - provisional_pitch_contribution
    lambda_2_raw = (provisional_roll_thrust_balance + roll_balance_scaled) / (2.0 * f2_safe)
    lambda_4_raw = (provisional_roll_thrust_balance - roll_balance_scaled) / (2.0 * f4_safe)
    roll_pair_common_mode = (
        min(lambda_2_raw, lambda_4_raw) < pair_fault_lambda_threshold
        and abs(lambda_2_raw - lambda_4_raw) < pair_fault_similarity_tol
    )

    # Same-axis pair faults can look like a nearly pure common-mode thrust loss,
    # so they need to keep their own block active even when the torque residual
    # alone is small. Otherwise the single-fault drift reduction logic can
    # accidentally suppress the very block that should absorb the pair deficit.
    if pitch_pair_common_mode and not roll_pair_common_mode:
        beta_roll *= opposite_block_slowdown
        inactive_roll_prior = weak_prior_gain
    elif roll_pair_common_mode and not pitch_pair_common_mode:
        beta_pitch *= opposite_block_slowdown
        inactive_pitch_prior = weak_prior_gain
    elif max(pitch_activity, roll_activity) > activity_floor:
        if pitch_activity > activity_margin * max(roll_activity, activity_floor):
            beta_roll *= opposite_block_slowdown
            inactive_roll_prior = weak_prior_gain
        elif roll_activity > activity_margin * max(pitch_activity, activity_floor):
            beta_pitch *= opposite_block_slowdown
            inactive_pitch_prior = weak_prior_gain

    lambda_1_hat = (1.0 - beta_pitch) * estimator_state.lambda_1_hat + beta_pitch * lambda_1_raw
    lambda_3_hat = (1.0 - beta_pitch) * estimator_state.lambda_3_hat + beta_pitch * lambda_3_raw
    lambda_1_hat = (1.0 - inactive_pitch_prior) * lambda_1_hat + inactive_pitch_prior * 1.0
    lambda_3_hat = (1.0 - inactive_pitch_prior) * lambda_3_hat + inactive_pitch_prior * 1.0

    updated_pitch_contribution = lambda_1_hat * f_cmd[0] + lambda_3_hat * f_cmd[2]
    roll_thrust_balance = T_est - updated_pitch_contribution
    lambda_2_raw = (roll_thrust_balance + roll_balance_scaled) / (2.0 * f2_safe)
    lambda_4_raw = (roll_thrust_balance - roll_balance_scaled) / (2.0 * f4_safe)
    lambda_2_hat = (1.0 - beta_roll) * estimator_state.lambda_2_hat + beta_roll * lambda_2_raw
    lambda_4_hat = (1.0 - beta_roll) * estimator_state.lambda_4_hat + beta_roll * lambda_4_raw
    lambda_2_hat = (1.0 - inactive_roll_prior) * lambda_2_hat + inactive_roll_prior * 1.0
    lambda_4_hat = (1.0 - inactive_roll_prior) * lambda_4_hat + inactive_roll_prior * 1.0

    lambda_1_hat = min(max(lambda_1_hat, lambda_floor), 1.2)
    lambda_2_hat = min(max(lambda_2_hat, lambda_floor), 1.2)
    lambda_3_hat = min(max(lambda_3_hat, lambda_floor), 1.2)
    lambda_4_hat = min(max(lambda_4_hat, lambda_floor), 1.2)

    d_theta_raw = tau_theta_est - params.l * (lambda_3_hat * f_cmd[2] - lambda_1_hat * f_cmd[0])
    d_phi_raw = tau_phi_est - params.l * (lambda_2_hat * f_cmd[1] - lambda_4_hat * f_cmd[3])
    d_bias_beta = 0.5 * beta_d
    d_theta_hat = (1.0 - d_bias_beta) * estimator_state.d_theta_hat + d_bias_beta * d_theta_raw
    d_phi_hat = (1.0 - d_bias_beta) * estimator_state.d_phi_hat + d_bias_beta * d_phi_raw

    estimator_state.z_ddot_filtered = z_ddot_filtered
    estimator_state.p_dot_filtered = p_dot_filtered
    estimator_state.q_dot_filtered = q_dot_filtered
    estimator_state.lambda_1_hat = lambda_1_hat
    estimator_state.lambda_2_hat = lambda_2_hat
    estimator_state.lambda_3_hat = lambda_3_hat
    estimator_state.lambda_4_hat = lambda_4_hat
    estimator_state.d_phi_hat = d_phi_hat
    estimator_state.d_theta_hat = d_theta_hat

    return (
        lambda_1_raw,
        lambda_2_raw,
        lambda_3_raw,
        lambda_4_raw,
        lambda_1_hat,
        lambda_2_hat,
        lambda_3_hat,
        lambda_4_hat,
        d_phi_raw,
        d_theta_raw,
        T_est,
    )


def estimate_lambda1234_and_dphidtheta_symmetric(
    measured_vz: float,
    prev_measured_vz: float,
    measured_phi: float,
    measured_theta: float,
    measured_p: float,
    prev_measured_p: float,
    measured_q: float,
    prev_measured_q: float,
    measured_r: float,
    f_cmd: np.ndarray,
    params: Quad3DParams,
    estimator_state: LambdaEstimatorState,
    alpha_z: float,
    alpha_p: float,
    alpha_q: float,
    beta_lambda: float,
    beta_d: float,
    lambda_floor: float,
    thrust_eps: float,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float]:
    z_ddot = (measured_vz - prev_measured_vz) / params.dt
    z_ddot_filtered = alpha_z * z_ddot + (1.0 - alpha_z) * estimator_state.z_ddot_filtered
    p_dot = (measured_p - prev_measured_p) / params.dt
    p_dot_filtered = alpha_p * p_dot + (1.0 - alpha_p) * estimator_state.p_dot_filtered
    q_dot = (measured_q - prev_measured_q) / params.dt
    q_dot_filtered = alpha_q * q_dot + (1.0 - alpha_q) * estimator_state.q_dot_filtered

    raw_projection = math.cos(measured_theta) * math.cos(measured_phi)
    safe_projection = math.copysign(
        max(abs(raw_projection), params.thrust_projection_min_abs),
        raw_projection if raw_projection != 0.0 else 1.0,
    )
    T_est = (params.m * (z_ddot_filtered + params.g) + params.c_z * measured_vz) / safe_projection

    f1_safe = max(abs(f_cmd[0]), thrust_eps)
    f2_safe = max(abs(f_cmd[1]), thrust_eps)
    f3_safe = max(abs(f_cmd[2]), thrust_eps)
    f4_safe = max(abs(f_cmd[3]), thrust_eps)

    tau_theta_est = (
        params.Jy * q_dot_filtered
        + (params.Jx - params.Jz) * measured_p * measured_r
        + params.c_q * measured_q
    )
    tau_phi_est = (
        params.Jx * p_dot_filtered
        + (params.Jy - params.Jz) * measured_q * measured_r
        + params.c_p * measured_p
    )
    pitch_balance_scaled = (tau_theta_est - estimator_state.d_theta_hat) / params.l
    roll_balance_scaled = (tau_phi_est - estimator_state.d_phi_hat) / params.l

    pitch_contribution_est = estimator_state.lambda_1_hat * f_cmd[0] + estimator_state.lambda_3_hat * f_cmd[2]
    roll_contribution_est = estimator_state.lambda_2_hat * f_cmd[1] + estimator_state.lambda_4_hat * f_cmd[3]
    pitch_excitation = abs(f_cmd[0]) + abs(f_cmd[2])
    roll_excitation = abs(f_cmd[1]) + abs(f_cmd[3])
    total_excitation = max(pitch_excitation + roll_excitation, thrust_eps)
    base_w_pitch = pitch_excitation / total_excitation
    base_w_roll = roll_excitation / total_excitation

    block_excitation_scale = 2.0
    confidence_pitch = float(np.clip(pitch_excitation / block_excitation_scale, 0.0, 1.0))
    confidence_roll = float(np.clip(roll_excitation / block_excitation_scale, 0.0, 1.0))
    beta_pitch = beta_lambda * confidence_pitch
    beta_roll = beta_lambda * confidence_roll
    d_bias_beta = 0.5 * beta_d

    def clamp_lambda(value: float) -> float:
        return min(max(value, lambda_floor), 1.2)

    # Use symmetric block scores to decide which block gets first access to the
    # shared thrust residual in this timestep. The score uses only:
    # - commanded thrust contribution of the block
    # - the block's own torque-consistent full-residual hypothesis
    # This keeps the estimator lightweight and symmetric without collapsing into
    # a free 4-motor solve.
    pitch_full_balance = T_est - roll_contribution_est
    roll_full_balance = T_est - pitch_contribution_est
    lambda_1_full = clamp_lambda((pitch_full_balance - pitch_balance_scaled) / (2.0 * f1_safe))
    lambda_3_full = clamp_lambda((pitch_full_balance + pitch_balance_scaled) / (2.0 * f3_safe))
    lambda_2_full = clamp_lambda((roll_full_balance + roll_balance_scaled) / (2.0 * f2_safe))
    lambda_4_full = clamp_lambda((roll_full_balance - roll_balance_scaled) / (2.0 * f4_safe))

    pitch_deficit = max(0.0, 1.0 - 0.5 * (lambda_1_full + lambda_3_full))
    roll_deficit = max(0.0, 1.0 - 0.5 * (lambda_2_full + lambda_4_full))
    shared_partition_floor = 0.25
    pitch_score = base_w_pitch * (shared_partition_floor + pitch_deficit)
    roll_score = base_w_roll * (shared_partition_floor + roll_deficit)
    partition_total = max(pitch_score + roll_score, thrust_eps)
    w_pitch = pitch_score / partition_total
    w_roll = roll_score / partition_total

    second_block_slowdown_min = 0.5
    inactive_block_prior_gain = 0.01 * max(abs(w_pitch - w_roll), 0.0)
    if w_pitch >= w_roll:
        second_block_scale = second_block_slowdown_min + (1.0 - second_block_slowdown_min) * (
            w_roll / max(w_pitch, thrust_eps)
        )
        pitch_thrust_balance = T_est - roll_contribution_est
        lambda_1_raw = (pitch_thrust_balance - pitch_balance_scaled) / (2.0 * f1_safe)
        lambda_3_raw = (pitch_thrust_balance + pitch_balance_scaled) / (2.0 * f3_safe)
        lambda_1_hat = clamp_lambda((1.0 - beta_pitch) * estimator_state.lambda_1_hat + beta_pitch * lambda_1_raw)
        lambda_3_hat = clamp_lambda((1.0 - beta_pitch) * estimator_state.lambda_3_hat + beta_pitch * lambda_3_raw)

        updated_pitch_contribution = lambda_1_hat * f_cmd[0] + lambda_3_hat * f_cmd[2]
        roll_thrust_balance = T_est - updated_pitch_contribution
        lambda_2_raw = (roll_thrust_balance + roll_balance_scaled) / (2.0 * f2_safe)
        lambda_4_raw = (roll_thrust_balance - roll_balance_scaled) / (2.0 * f4_safe)
        beta_roll_second = beta_roll * second_block_scale
        lambda_2_hat = clamp_lambda(
            (1.0 - beta_roll_second) * estimator_state.lambda_2_hat + beta_roll_second * lambda_2_raw
        )
        lambda_4_hat = clamp_lambda(
            (1.0 - beta_roll_second) * estimator_state.lambda_4_hat + beta_roll_second * lambda_4_raw
        )
        lambda_2_hat = clamp_lambda((1.0 - inactive_block_prior_gain) * lambda_2_hat + inactive_block_prior_gain)
        lambda_4_hat = clamp_lambda((1.0 - inactive_block_prior_gain) * lambda_4_hat + inactive_block_prior_gain)
    else:
        second_block_scale = second_block_slowdown_min + (1.0 - second_block_slowdown_min) * (
            w_pitch / max(w_roll, thrust_eps)
        )
        roll_thrust_balance = T_est - pitch_contribution_est
        lambda_2_raw = (roll_thrust_balance + roll_balance_scaled) / (2.0 * f2_safe)
        lambda_4_raw = (roll_thrust_balance - roll_balance_scaled) / (2.0 * f4_safe)
        lambda_2_hat = clamp_lambda((1.0 - beta_roll) * estimator_state.lambda_2_hat + beta_roll * lambda_2_raw)
        lambda_4_hat = clamp_lambda((1.0 - beta_roll) * estimator_state.lambda_4_hat + beta_roll * lambda_4_raw)

        updated_roll_contribution = lambda_2_hat * f_cmd[1] + lambda_4_hat * f_cmd[3]
        pitch_thrust_balance = T_est - updated_roll_contribution
        lambda_1_raw = (pitch_thrust_balance - pitch_balance_scaled) / (2.0 * f1_safe)
        lambda_3_raw = (pitch_thrust_balance + pitch_balance_scaled) / (2.0 * f3_safe)
        beta_pitch_second = beta_pitch * second_block_scale
        lambda_1_hat = clamp_lambda(
            (1.0 - beta_pitch_second) * estimator_state.lambda_1_hat + beta_pitch_second * lambda_1_raw
        )
        lambda_3_hat = clamp_lambda(
            (1.0 - beta_pitch_second) * estimator_state.lambda_3_hat + beta_pitch_second * lambda_3_raw
        )
        lambda_1_hat = clamp_lambda((1.0 - inactive_block_prior_gain) * lambda_1_hat + inactive_block_prior_gain)
        lambda_3_hat = clamp_lambda((1.0 - inactive_block_prior_gain) * lambda_3_hat + inactive_block_prior_gain)

    d_theta_raw = tau_theta_est - params.l * (lambda_3_hat * f_cmd[2] - lambda_1_hat * f_cmd[0])
    d_phi_raw = tau_phi_est - params.l * (lambda_2_hat * f_cmd[1] - lambda_4_hat * f_cmd[3])
    d_theta_hat = (1.0 - d_bias_beta) * estimator_state.d_theta_hat + d_bias_beta * d_theta_raw
    d_phi_hat = (1.0 - d_bias_beta) * estimator_state.d_phi_hat + d_bias_beta * d_phi_raw

    estimator_state.z_ddot_filtered = z_ddot_filtered
    estimator_state.p_dot_filtered = p_dot_filtered
    estimator_state.q_dot_filtered = q_dot_filtered
    estimator_state.lambda_1_hat = lambda_1_hat
    estimator_state.lambda_2_hat = lambda_2_hat
    estimator_state.lambda_3_hat = lambda_3_hat
    estimator_state.lambda_4_hat = lambda_4_hat
    estimator_state.d_phi_hat = d_phi_hat
    estimator_state.d_theta_hat = d_theta_hat

    return (
        lambda_1_raw,
        lambda_2_raw,
        lambda_3_raw,
        lambda_4_raw,
        lambda_1_hat,
        lambda_2_hat,
        lambda_3_hat,
        lambda_4_hat,
        d_phi_raw,
        d_theta_raw,
        T_est,
    )


def simulate_case(
    case_name: str,
    controller: Quad3DController,
    params: Quad3DParams,
    duration_s: float,
    compensation_mode: str,
    lambda_floor: float,
    fault_severity: float = 0.6,
    faulty_motors: tuple[int, ...] = (1,),
    fault_enabled: bool = True,
    tau_phi_disturbance: float = 0.0,
    tau_theta_disturbance: float = 0.0,
    k_cg_pitch: float = 0.0,
    use_measurement_noise: bool = False,
    random_seed: int = 0,
    verbose: bool = True,
    initial_psi: float = 0.15,
    initial_state_overrides: dict[str, float] | None = None,
    hover_psi_target: float | None = None,
    yaw_hold_profile: str = "default",
    step_callback: Callable[[SimulationStepSnapshot], None] | None = None,
) -> SimulationHistory:
    twin = initialize_twin(params, initial_psi=initial_psi)
    apply_initial_state_overrides(twin=twin, initial_state_overrides=initial_state_overrides)
    step_count = int(duration_s / params.dt)
    log_interval = 50
    singularity_warning_emitted = False
    estimator_state = LambdaEstimatorState()
    estimator_alpha_z = 0.3
    estimator_alpha_q = 0.3
    estimator_beta = 0.1
    thrust_eps = 1e-3
    outer_loop_k_px = 1.0
    outer_loop_k_dx = 1.5
    outer_loop_k_py = 1.0
    outer_loop_k_dy = 1.5
    outer_loop_theta_ref_max = 0.2
    outer_loop_phi_ref_max = 0.2
    outer_loop_k_ppsi = 2.0
    outer_loop_k_dpsi = 0.6
    outer_loop_psi_rate_max = 0.4
    hover_k_ppsi = 0.8
    hover_psi_rate_max = 0.12
    hover_yaw_gate_error_scale = 0.25
    hover_yaw_gate_min = 0.2
    basic_motor_blend_gamma = 1.0
    basic_dtheta_comp_gain = 1.0
    refined_motor_blend_gamma = 0.8
    refined_dtheta_comp_gain = 0.7
    rng = np.random.default_rng(random_seed)
    noise_std = {
        "z": 0.002,
        "vz": 0.01,
        "p": 0.01,
        "phi": 0.002,
        "theta": 0.002,
        "q": 0.01,
    }

    times: list[float] = []
    x_hist: list[float] = []
    y_hist: list[float] = []
    z_hist: list[float] = []
    phi_hist: list[float] = []
    theta_hist: list[float] = []
    psi_hist: list[float] = []
    z_ref_hist: list[float] = []
    phi_ref_hist: list[float] = []
    theta_ref_hist: list[float] = []
    psi_ref_hist: list[float] = []
    lambda_hist: list[np.ndarray] = []
    f_des_hist: list[np.ndarray] = []
    f_cmd_hist: list[np.ndarray] = []
    f_actual_hist: list[np.ndarray] = []
    T_des_hist: list[float] = []
    T_cmd_hist: list[float] = []
    T_actual_hist: list[float] = []
    tau_des_hist: list[np.ndarray] = []
    tau_cmd_hist: list[np.ndarray] = []
    tau_actual_hist: list[np.ndarray] = []
    lambda_1_z_hist: list[float] = []
    lambda_1_theta_hist: list[float] = []
    lambda_1_hat_hist: list[float] = []
    lambda_1_raw_hist: list[float] = []
    lambda_2_hat_hist: list[float] = []
    lambda_2_raw_hist: list[float] = []
    lambda_3_hat_hist: list[float] = []
    lambda_3_raw_hist: list[float] = []
    lambda_4_hat_hist: list[float] = []
    lambda_4_raw_hist: list[float] = []
    d_phi_true_hist: list[float] = []
    d_phi_hat_hist: list[float] = []
    d_phi_raw_hist: list[float] = []
    d_theta_true_hist: list[float] = []
    d_theta_hat_hist: list[float] = []
    d_theta_raw_hist: list[float] = []
    T_est_hist: list[float] = []
    yaw_command_hist: list[float] = []
    yaw_command_label = "tau_psi_des"

    if verbose:
        print(f"case={case_name}")
        print(
            "time_s,x_m,y_m,z_m,vx_mps,vy_mps,vz_mps,phi_rad,theta_rad,psi_rad,"
            "p_radps,q_radps,r_radps,"
            "lambda_1,lambda_2,lambda_3,lambda_4,"
            "f1_des_n,f2_des_n,f3_des_n,f4_des_n,"
            "f1_cmd_n,f2_cmd_n,f3_cmd_n,f4_cmd_n,"
            "f1_actual_n,f2_actual_n,f3_actual_n,f4_actual_n,"
            "T_des_n,T_cmd_n,T_actual_n,"
            "tau_phi_des,tau_theta_des,tau_psi_des,"
            "tau_phi_cmd,tau_theta_cmd,tau_psi_cmd,"
            "tau_phi_actual,tau_theta_actual,tau_psi_actual,"
            "lambda_1_z,lambda_1_theta,lambda_1_raw,lambda_1_hat,"
            "lambda_2_raw,lambda_2_hat,lambda_3_raw,lambda_3_hat,lambda_4_raw,lambda_4_hat,"
            "d_phi_true,d_phi_raw,d_phi_hat,d_theta_true,d_theta_raw,d_theta_hat,T_est"
        )

    for step_idx in range(step_count + 1):
        time_s = step_idx * params.dt
        z_ref, phi_ref, theta_ref, psi_ref = reference_trajectory(time_s)
        if hover_psi_target is not None:
            psi_ref = hover_psi_target
        state = twin.state
        psi_controller_ref = psi_ref
        r_ref_cmd = 0.0
        yaw_command = 0.0
        if compensation_mode in {
            "estimated_lambda_dtheta_outerloop",
            "estimated_lambda_dtheta_outerloop_x",
        }:
            theta_ref = compute_x_outer_loop_theta_ref(
                x=state.x,
                vx=state.vx,
                x_ref=0.0,
                vx_ref=0.0,
                g=params.g,
                k_px=outer_loop_k_px,
                k_dx=outer_loop_k_dx,
                theta_ref_max=outer_loop_theta_ref_max,
            )
        elif compensation_mode == "estimated_lambda_dtheta_outerloop_xy":
            phi_ref, theta_ref = compute_xy_outer_loop_attitude_refs(
                x=state.x,
                vx=state.vx,
                y=state.y,
                vy=state.vy,
                x_ref=0.0,
                vx_ref=0.0,
                y_ref=0.0,
                vy_ref=0.0,
                psi_for_mapping=state.psi,
                g=params.g,
                k_px=outer_loop_k_px,
                k_dx=outer_loop_k_dx,
                k_py=outer_loop_k_py,
                k_dy=outer_loop_k_dy,
                theta_ref_max=outer_loop_theta_ref_max,
                phi_ref_max=outer_loop_phi_ref_max,
            )
        elif compensation_mode == "estimated_lambda_dtheta_outerloop_xyzpsi":
            psi_ref = 0.0
            psi_controller_ref = compute_yaw_outer_loop_reference(
                psi=state.psi,
                r=state.r,
                psi_target=psi_ref,
                k_ppsi_outer=outer_loop_k_ppsi,
                k_dpsi_outer=outer_loop_k_dpsi,
                psi_rate_max=outer_loop_psi_rate_max,
                dt=params.dt,
            )
            phi_ref, theta_ref = compute_xy_outer_loop_attitude_refs(
                x=state.x,
                vx=state.vx,
                y=state.y,
                vy=state.vy,
                x_ref=0.0,
                vx_ref=0.0,
                y_ref=0.0,
                vy_ref=0.0,
                psi_for_mapping=state.psi,
                g=params.g,
                k_px=outer_loop_k_px,
                k_dx=outer_loop_k_dx,
                k_py=outer_loop_k_py,
                k_dy=outer_loop_k_dy,
                theta_ref_max=outer_loop_theta_ref_max,
                phi_ref_max=outer_loop_phi_ref_max,
            )
        elif compensation_mode == "estimated_lambda_dtheta_hover_full":
            phi_ref, theta_ref = compute_xy_outer_loop_attitude_refs(
                x=state.x,
                vx=state.vx,
                y=state.y,
                vy=state.vy,
                x_ref=0.0,
                vx_ref=0.0,
                y_ref=0.0,
                vy_ref=0.0,
                psi_for_mapping=state.psi,
                g=params.g,
                k_px=outer_loop_k_px,
                k_dx=outer_loop_k_dx,
                k_py=outer_loop_k_py,
                k_dy=outer_loop_k_dy,
                theta_ref_max=outer_loop_theta_ref_max,
                phi_ref_max=outer_loop_phi_ref_max,
            )
        elif compensation_mode in {
            "estimated_lambda13_dtheta_hover_full",
            "estimated_lambda13_dtheta_hover_full_refined",
            "estimated_lambda24_dphi_hover_full",
            "estimated_lambda1234_dphidtheta_hover_full",
            "estimated_lambda1234_dphidtheta_hover_full_refined",
            "estimated_lambda1234_dphidtheta_hover_full_symmetric",
        }:
            phi_ref, theta_ref = compute_xy_outer_loop_attitude_refs(
                x=state.x,
                vx=state.vx,
                y=state.y,
                vy=state.vy,
                x_ref=0.0,
                vx_ref=0.0,
                y_ref=0.0,
                vy_ref=0.0,
                psi_for_mapping=state.psi,
                g=params.g,
                k_px=outer_loop_k_px,
                k_dx=outer_loop_k_dx,
                k_py=outer_loop_k_py,
                k_dy=outer_loop_k_dy,
                theta_ref_max=outer_loop_theta_ref_max,
                phi_ref_max=outer_loop_phi_ref_max,
            )

        if yaw_hold_profile == "passive":
            psi_controller_ref = state.psi
            r_ref_cmd = 0.0
            yaw_command = r_ref_cmd
            yaw_command_label = "r_ref"
        elif yaw_hold_profile == "aggressive_direct":
            psi_controller_ref = psi_ref
            r_ref_cmd = 0.0
            yaw_command_label = "tau_psi_des"
        elif yaw_hold_profile == "hover_priority":
            psi_controller_ref = state.psi
            r_ref_cmd, _ = compute_hover_priority_yaw_rate_ref(
                psi=state.psi,
                psi_ref=psi_ref,
                x=state.x,
                y=state.y,
                z_error=z_ref - state.z,
                k_ppsi_hover=hover_k_ppsi,
                psi_rate_max=hover_psi_rate_max,
                yaw_gate_error_scale=hover_yaw_gate_error_scale,
                yaw_gate_min=hover_yaw_gate_min,
            )
            yaw_command = r_ref_cmd
            yaw_command_label = "r_ref"
        elif compensation_mode == "estimated_lambda_dtheta_outerloop_xyzpsi":
            yaw_command_label = "psi_ref_cmd"
            yaw_command = psi_controller_ref
        else:
            yaw_command_label = "tau_psi_des"

        if not singularity_warning_emitted and abs(math.cos(state.theta)) < params.euler_warning_cos_abs:
            if verbose:
                print(
                    f"warning: case={case_name} approaching Euler singularity at t={time_s:0.2f}s "
                    f"with cos(theta)={math.cos(state.theta):0.3f}"
                )
            singularity_warning_emitted = True

        desired = controller.compute_control(
            z_ref=z_ref,
            phi_ref=phi_ref,
            theta_ref=theta_ref,
            psi_ref=psi_controller_ref,
            z=state.z,
            vz=state.vz,
            phi=state.phi,
            theta=state.theta,
            psi=state.psi,
            p=state.p,
            q=state.q,
            r=state.r,
            r_ref=r_ref_cmd,
        )
        desired_tau_phi = desired.tau_phi
        desired_tau_theta = desired.tau_theta
        desired_tau_psi = desired.tau_psi
        if yaw_command_label == "tau_psi_des":
            yaw_command = desired_tau_psi

        if fault_enabled:
            lambda_values = health_to_array(
                motor_health_schedule(
                    time_s,
                    fault_severity=fault_severity,
                    faulty_motors=faulty_motors,
                )
            )
        else:
            lambda_values = health_to_array(MotorHealth())
        desired_thrusts = np.array([desired.f1, desired.f2, desired.f3, desired.f4], dtype=float)
        tau_phi_cmd_new = desired_tau_phi
        tau_theta_cmd_new = desired_tau_theta
        desired_tau_cmd = np.array([tau_phi_cmd_new, tau_theta_cmd_new, desired_tau_psi], dtype=float)

        if compensation_mode == "oracle":
            commanded_thrusts = compensate_motor_commands(
                desired_thrusts=desired_thrusts,
                lambda_values=lambda_values,
                params=params,
                lambda_floor=lambda_floor,
            )
        elif compensation_mode in {
            "estimated_lambda_dtheta",
            "estimated_lambda_dtheta_basic",
            "estimated_lambda_dtheta_refined",
            "estimated_lambda_dtheta_outerloop",
            "estimated_lambda_dtheta_outerloop_x",
            "estimated_lambda_dtheta_outerloop_xy",
            "estimated_lambda_dtheta_hover_full",
            "estimated_lambda13_dtheta_hover_full",
            "estimated_lambda13_dtheta_hover_full_refined",
            "estimated_lambda24_dphi_hover_full",
            "estimated_lambda1234_dphidtheta_hover_full",
            "estimated_lambda1234_dphidtheta_hover_full_refined",
            "estimated_lambda1234_dphidtheta_hover_full_symmetric",
        }:
            is_refined = compensation_mode == "estimated_lambda_dtheta_refined"
            motor_blend_gamma = refined_motor_blend_gamma if is_refined else basic_motor_blend_gamma
            dtheta_comp_gain = refined_dtheta_comp_gain if is_refined else basic_dtheta_comp_gain

            tau_phi_cmd_new = desired_tau_phi
            tau_theta_cmd_new = desired_tau_theta
            # Compensation remains physically separated by axis:
            # pitch modes modify tau_theta + motors 1/3, roll mode modifies tau_phi + motors 2/4.
            if compensation_mode == "estimated_lambda24_dphi_hover_full":
                tau_phi_cmd_new = desired_tau_phi - estimator_state.d_phi_hat
            elif compensation_mode in {
                "estimated_lambda1234_dphidtheta_hover_full",
                "estimated_lambda1234_dphidtheta_hover_full_refined",
                "estimated_lambda1234_dphidtheta_hover_full_symmetric",
            }:
                tau_phi_cmd_new = desired_tau_phi - estimator_state.d_phi_hat
                tau_theta_cmd_new = desired_tau_theta - estimator_state.d_theta_hat
            else:
                tau_theta_cmd_new = desired_tau_theta - dtheta_comp_gain * estimator_state.d_theta_hat
            desired_tau_cmd = np.array([tau_phi_cmd_new, tau_theta_cmd_new, desired_tau_psi], dtype=float)
            desired_thrusts = allocate_wrench_to_motors(
                controller=controller,
                params=params,
                total_thrust=desired.T,
                tau_phi=tau_phi_cmd_new,
                tau_theta=tau_theta_cmd_new,
                tau_psi=desired_tau_psi,
            )
            commanded_thrusts = desired_thrusts.copy()
            if compensation_mode == "estimated_lambda24_dphi_hover_full":
                safe_lambda_2 = max(estimator_state.lambda_2_hat, lambda_floor)
                safe_lambda_4 = max(estimator_state.lambda_4_hat, lambda_floor)
                commanded_thrusts[1] = float(np.clip(desired_thrusts[1] / safe_lambda_2, 0.0, params.F_max))
                commanded_thrusts[3] = float(np.clip(desired_thrusts[3] / safe_lambda_4, 0.0, params.F_max))
            elif compensation_mode in {
                "estimated_lambda1234_dphidtheta_hover_full",
                "estimated_lambda1234_dphidtheta_hover_full_refined",
                "estimated_lambda1234_dphidtheta_hover_full_symmetric",
            }:
                safe_lambda_1 = max(estimator_state.lambda_1_hat, lambda_floor)
                safe_lambda_2 = max(estimator_state.lambda_2_hat, lambda_floor)
                safe_lambda_3 = max(estimator_state.lambda_3_hat, lambda_floor)
                safe_lambda_4 = max(estimator_state.lambda_4_hat, lambda_floor)
                commanded_thrusts[0] = float(np.clip(desired_thrusts[0] / safe_lambda_1, 0.0, params.F_max))
                commanded_thrusts[1] = float(np.clip(desired_thrusts[1] / safe_lambda_2, 0.0, params.F_max))
                commanded_thrusts[2] = float(np.clip(desired_thrusts[2] / safe_lambda_3, 0.0, params.F_max))
                commanded_thrusts[3] = float(np.clip(desired_thrusts[3] / safe_lambda_4, 0.0, params.F_max))
            else:
                safe_lambda_1 = max(estimator_state.lambda_1_hat, lambda_floor)
                full_motor_1_comp = desired_thrusts[0] / safe_lambda_1
                blended_motor_1_cmd = (
                    (1.0 - motor_blend_gamma) * desired_thrusts[0]
                    + motor_blend_gamma * full_motor_1_comp
                )
                commanded_thrusts[0] = float(np.clip(blended_motor_1_cmd, 0.0, params.F_max))
            if compensation_mode in {
                "estimated_lambda13_dtheta_hover_full",
                "estimated_lambda13_dtheta_hover_full_refined",
            }:
                safe_lambda_3 = max(estimator_state.lambda_3_hat, lambda_floor)
                full_motor_3_comp = desired_thrusts[2] / safe_lambda_3
                blended_motor_3_cmd = (
                    (1.0 - motor_blend_gamma) * desired_thrusts[2]
                    + motor_blend_gamma * full_motor_3_comp
                )
                commanded_thrusts[2] = float(np.clip(blended_motor_3_cmd, 0.0, params.F_max))
        elif compensation_mode in {"estimated_z_only", "estimated_z_theta"}:
            estimated_lambda_values = np.array(
                [estimator_state.lambda_1_hat, 1.0, 1.0, 1.0],
                dtype=float,
            )
            commanded_thrusts = compensate_motor_commands(
                desired_thrusts=desired_thrusts,
                lambda_values=estimated_lambda_values,
                params=params,
                lambda_floor=lambda_floor,
            )
        else:
            commanded_thrusts = desired_thrusts.copy()

        actual_thrusts = lambda_values * commanded_thrusts
        d_phi_true = tau_phi_disturbance
        d_theta_true = tau_theta_disturbance + k_cg_pitch * float(np.sum(actual_thrusts))
        tau_actual = compute_actual_torque(params=params, thrusts=actual_thrusts)
        tau_actual[0] += d_phi_true
        tau_actual[1] += d_theta_true
        state_after_step, _, _ = twin.step(
            float(actual_thrusts[0]),
            float(actual_thrusts[1]),
            float(actual_thrusts[2]),
            float(actual_thrusts[3]),
            tau_phi_disturbance=tau_phi_disturbance,
            tau_theta_disturbance=tau_theta_disturbance,
            k_cg_pitch=k_cg_pitch,
        )

        if compensation_mode in {
            "estimated_z_only",
            "estimated_z_theta",
            "estimated_lambda_dtheta",
            "estimated_lambda_dtheta_basic",
            "estimated_lambda_dtheta_refined",
            "estimated_lambda_dtheta_outerloop",
            "estimated_lambda_dtheta_outerloop_x",
            "estimated_lambda_dtheta_outerloop_xy",
            "estimated_lambda_dtheta_outerloop_xyzpsi",
            "estimated_lambda_dtheta_hover_full",
            "estimated_lambda13_dtheta_hover_full",
            "estimated_lambda13_dtheta_hover_full_refined",
            "estimated_lambda24_dphi_hover_full",
            "estimated_lambda1234_dphidtheta_hover_full",
            "estimated_lambda1234_dphidtheta_hover_full_refined",
            "estimated_lambda1234_dphidtheta_hover_full_symmetric",
        }:
            measured_z = state_after_step.z
            measured_vz = state_after_step.vz
            measured_phi = state_after_step.phi
            measured_theta = state_after_step.theta
            measured_p = state_after_step.p
            measured_q = state_after_step.q
            measured_r = state_after_step.r
            if use_measurement_noise:
                measured_z += rng.normal(0.0, noise_std["z"])
                measured_vz += rng.normal(0.0, noise_std["vz"])
                measured_p += rng.normal(0.0, noise_std["p"])
                measured_phi += rng.normal(0.0, noise_std["phi"])
                measured_theta += rng.normal(0.0, noise_std["theta"])
                measured_q += rng.normal(0.0, noise_std["q"])
            prev_measured_p = estimator_state.prev_p_measured
            if prev_measured_p is None:
                prev_measured_p = measured_p
            prev_measured_vz = estimator_state.prev_vz_measured
            if prev_measured_vz is None:
                prev_measured_vz = measured_vz
            prev_measured_q = estimator_state.prev_q_measured
            if prev_measured_q is None:
                prev_measured_q = measured_q
            if compensation_mode in {
                "estimated_lambda_dtheta",
                "estimated_lambda_dtheta_basic",
                "estimated_lambda_dtheta_refined",
                "estimated_lambda_dtheta_outerloop",
                "estimated_lambda_dtheta_outerloop_x",
                "estimated_lambda_dtheta_outerloop_xy",
                "estimated_lambda_dtheta_outerloop_xyzpsi",
                "estimated_lambda_dtheta_hover_full",
                "estimated_lambda13_dtheta_hover_full",
                "estimated_lambda13_dtheta_hover_full_refined",
                "estimated_lambda24_dphi_hover_full",
                "estimated_lambda1234_dphidtheta_hover_full",
                "estimated_lambda1234_dphidtheta_hover_full_refined",
                "estimated_lambda1234_dphidtheta_hover_full_symmetric",
            }:
                if compensation_mode == "estimated_lambda1234_dphidtheta_hover_full_refined":
                    (
                        lambda_1_raw,
                        lambda_2_raw,
                        lambda_3_raw,
                        lambda_4_raw,
                        lambda_1_hat,
                        lambda_2_hat,
                        lambda_3_hat,
                        lambda_4_hat,
                        d_phi_raw,
                        d_theta_raw,
                        T_est,
                    ) = estimate_lambda1234_and_dphidtheta_coupling_reduced(
                        measured_vz=measured_vz,
                        prev_measured_vz=prev_measured_vz,
                        measured_phi=measured_phi,
                        measured_theta=measured_theta,
                        measured_p=measured_p,
                        prev_measured_p=prev_measured_p,
                        measured_q=measured_q,
                        prev_measured_q=prev_measured_q,
                        measured_r=measured_r,
                        f_cmd=commanded_thrusts,
                        params=params,
                        estimator_state=estimator_state,
                        alpha_z=estimator_alpha_z,
                        alpha_p=estimator_alpha_q,
                        alpha_q=estimator_alpha_q,
                        beta_lambda=estimator_beta,
                        beta_d=estimator_beta,
                        lambda_floor=lambda_floor,
                        thrust_eps=thrust_eps,
                    )
                    lambda_1_z = lambda_1_raw
                    lambda_1_theta = float("nan")
                    d_phi_hat = estimator_state.d_phi_hat
                    d_theta_hat = estimator_state.d_theta_hat
                elif compensation_mode == "estimated_lambda1234_dphidtheta_hover_full_symmetric":
                    (
                        lambda_1_raw,
                        lambda_2_raw,
                        lambda_3_raw,
                        lambda_4_raw,
                        lambda_1_hat,
                        lambda_2_hat,
                        lambda_3_hat,
                        lambda_4_hat,
                        d_phi_raw,
                        d_theta_raw,
                        T_est,
                    ) = estimate_lambda1234_and_dphidtheta_symmetric(
                        measured_vz=measured_vz,
                        prev_measured_vz=prev_measured_vz,
                        measured_phi=measured_phi,
                        measured_theta=measured_theta,
                        measured_p=measured_p,
                        prev_measured_p=prev_measured_p,
                        measured_q=measured_q,
                        prev_measured_q=prev_measured_q,
                        measured_r=measured_r,
                        f_cmd=commanded_thrusts,
                        params=params,
                        estimator_state=estimator_state,
                        alpha_z=estimator_alpha_z,
                        alpha_p=estimator_alpha_q,
                        alpha_q=estimator_alpha_q,
                        beta_lambda=estimator_beta,
                        beta_d=estimator_beta,
                        lambda_floor=lambda_floor,
                        thrust_eps=thrust_eps,
                    )
                    lambda_1_z = lambda_1_raw
                    lambda_1_theta = float("nan")
                    d_phi_hat = estimator_state.d_phi_hat
                    d_theta_hat = estimator_state.d_theta_hat
                elif compensation_mode == "estimated_lambda1234_dphidtheta_hover_full":
                    (
                        lambda_1_raw,
                        lambda_2_raw,
                        lambda_3_raw,
                        lambda_4_raw,
                        lambda_1_hat,
                        lambda_2_hat,
                        lambda_3_hat,
                        lambda_4_hat,
                        d_phi_raw,
                        d_theta_raw,
                        T_est,
                    ) = estimate_lambda1234_and_dphidtheta_refined(
                        measured_vz=measured_vz,
                        prev_measured_vz=prev_measured_vz,
                        measured_phi=measured_phi,
                        measured_theta=measured_theta,
                        measured_p=measured_p,
                        prev_measured_p=prev_measured_p,
                        measured_q=measured_q,
                        prev_measured_q=prev_measured_q,
                        measured_r=measured_r,
                        f_cmd=commanded_thrusts,
                        params=params,
                        estimator_state=estimator_state,
                        alpha_z=estimator_alpha_z,
                        alpha_p=estimator_alpha_q,
                        alpha_q=estimator_alpha_q,
                        beta_lambda=estimator_beta,
                        beta_d=estimator_beta,
                        lambda_floor=lambda_floor,
                        thrust_eps=thrust_eps,
                    )
                    lambda_1_z = lambda_1_raw
                    lambda_1_theta = float("nan")
                    d_phi_hat = estimator_state.d_phi_hat
                    d_theta_hat = estimator_state.d_theta_hat
                elif compensation_mode == "estimated_lambda24_dphi_hover_full":
                    (
                        lambda_2_raw,
                        lambda_4_raw,
                        lambda_2_hat,
                        lambda_4_hat,
                        d_phi_raw,
                        d_phi_hat,
                        T_est,
                    ) = estimate_lambda24_and_dphi_refined(
                        measured_vz=measured_vz,
                        prev_measured_vz=prev_measured_vz,
                        measured_phi=measured_phi,
                        measured_theta=measured_theta,
                        measured_p=measured_p,
                        prev_measured_p=prev_measured_p,
                        measured_q=measured_q,
                        measured_r=measured_r,
                        f_cmd=commanded_thrusts,
                        params=params,
                        estimator_state=estimator_state,
                        alpha_z=estimator_alpha_z,
                        alpha_p=estimator_alpha_q,
                        beta_lambda=estimator_beta,
                        beta_d=estimator_beta,
                        lambda_floor=lambda_floor,
                        thrust_eps=thrust_eps,
                    )
                    lambda_1_z = float("nan")
                    lambda_1_theta = float("nan")
                    lambda_1_raw = estimator_state.lambda_1_hat
                    lambda_1_hat = estimator_state.lambda_1_hat
                    lambda_3_raw = estimator_state.lambda_3_hat
                    lambda_3_hat = estimator_state.lambda_3_hat
                    d_theta_raw = estimator_state.d_theta_hat
                    d_theta_hat = estimator_state.d_theta_hat
                elif compensation_mode == "estimated_lambda13_dtheta_hover_full":
                    (
                        lambda_1_raw,
                        lambda_3_raw,
                        lambda_1_hat,
                        lambda_3_hat,
                        d_theta_raw,
                        d_theta_hat,
                        T_est,
                    ) = estimate_lambda13_and_dtheta(
                        measured_vz=measured_vz,
                        prev_measured_vz=prev_measured_vz,
                        measured_phi=measured_phi,
                        measured_theta=measured_theta,
                        measured_p=measured_p,
                        measured_q=measured_q,
                        prev_measured_q=prev_measured_q,
                        measured_r=measured_r,
                        f_cmd=commanded_thrusts,
                        params=params,
                        estimator_state=estimator_state,
                        alpha_z=estimator_alpha_z,
                        alpha_q=estimator_alpha_q,
                        beta_lambda=estimator_beta,
                        beta_d=estimator_beta,
                        lambda_floor=lambda_floor,
                        thrust_eps=thrust_eps,
                    )
                    lambda_1_z = lambda_1_raw
                    lambda_1_theta = float("nan")
                    lambda_2_raw = estimator_state.lambda_2_hat
                    lambda_2_hat = estimator_state.lambda_2_hat
                    lambda_4_raw = estimator_state.lambda_4_hat
                    lambda_4_hat = estimator_state.lambda_4_hat
                    d_phi_raw = estimator_state.d_phi_hat
                    d_phi_hat = estimator_state.d_phi_hat
                elif compensation_mode == "estimated_lambda13_dtheta_hover_full_refined":
                    (
                        lambda_1_raw,
                        lambda_3_raw,
                        lambda_1_hat,
                        lambda_3_hat,
                        d_theta_raw,
                        d_theta_hat,
                        T_est,
                    ) = estimate_lambda13_and_dtheta_refined(
                        measured_vz=measured_vz,
                        prev_measured_vz=prev_measured_vz,
                        measured_phi=measured_phi,
                        measured_theta=measured_theta,
                        measured_p=measured_p,
                        measured_q=measured_q,
                        prev_measured_q=prev_measured_q,
                        measured_r=measured_r,
                        f_cmd=commanded_thrusts,
                        params=params,
                        estimator_state=estimator_state,
                        alpha_z=estimator_alpha_z,
                        alpha_q=estimator_alpha_q,
                        beta_lambda=estimator_beta,
                        beta_d=estimator_beta,
                        lambda_floor=lambda_floor,
                        thrust_eps=thrust_eps,
                    )
                    lambda_1_z = lambda_1_raw
                    lambda_1_theta = float("nan")
                    lambda_2_raw = estimator_state.lambda_2_hat
                    lambda_2_hat = estimator_state.lambda_2_hat
                    lambda_4_raw = estimator_state.lambda_4_hat
                    lambda_4_hat = estimator_state.lambda_4_hat
                    d_phi_raw = estimator_state.d_phi_hat
                    d_phi_hat = estimator_state.d_phi_hat
                else:
                    lambda_1_z, lambda_1_hat, d_theta_raw, d_theta_hat, T_est = estimate_lambda_and_dtheta(
                        measured_vz=measured_vz,
                        prev_measured_vz=prev_measured_vz,
                        measured_phi=measured_phi,
                        measured_theta=measured_theta,
                        measured_p=measured_p,
                        measured_q=measured_q,
                        prev_measured_q=prev_measured_q,
                        measured_r=measured_r,
                        f_cmd=commanded_thrusts,
                        params=params,
                        estimator_state=estimator_state,
                        alpha_z=estimator_alpha_z,
                        alpha_q=estimator_alpha_q,
                        beta_lambda=estimator_beta,
                        beta_d=estimator_beta,
                        lambda_floor=lambda_floor,
                        thrust_eps=thrust_eps,
                    )
                    lambda_1_theta = float("nan")
                    lambda_1_raw = lambda_1_z
                    lambda_2_raw = estimator_state.lambda_2_hat
                    lambda_2_hat = estimator_state.lambda_2_hat
                    lambda_3_raw = float("nan")
                    lambda_3_hat = estimator_state.lambda_3_hat
                    lambda_4_raw = estimator_state.lambda_4_hat
                    lambda_4_hat = estimator_state.lambda_4_hat
                    d_phi_raw = estimator_state.d_phi_hat
                    d_phi_hat = estimator_state.d_phi_hat
            else:
                estimator_mode = "z_theta" if compensation_mode == "estimated_z_theta" else "z_only"
                lambda_1_z, lambda_1_theta, lambda_1_raw, lambda_1_hat, T_est = estimate_lambda_1(
                    measured_vz=measured_vz,
                    prev_measured_vz=prev_measured_vz,
                    measured_phi=measured_phi,
                    measured_theta=measured_theta,
                    measured_p=measured_p,
                    measured_q=measured_q,
                    prev_measured_q=prev_measured_q,
                    measured_r=measured_r,
                    f_cmd=commanded_thrusts,
                    params=params,
                    estimator_state=estimator_state,
                    estimator_mode=estimator_mode,
                    alpha_z=estimator_alpha_z,
                    alpha_q=estimator_alpha_q,
                    beta=estimator_beta,
                    lambda_floor=lambda_floor,
                    thrust_eps=thrust_eps,
                )
                d_theta_raw = 0.0
                d_theta_hat = estimator_state.d_theta_hat
                lambda_2_raw = estimator_state.lambda_2_hat
                lambda_2_hat = estimator_state.lambda_2_hat
                lambda_3_raw = float("nan")
                lambda_3_hat = estimator_state.lambda_3_hat
                lambda_4_raw = estimator_state.lambda_4_hat
                lambda_4_hat = estimator_state.lambda_4_hat
                d_phi_raw = estimator_state.d_phi_hat
                d_phi_hat = estimator_state.d_phi_hat
            estimator_state.prev_p_measured = measured_p
            estimator_state.prev_vz_measured = measured_vz
            estimator_state.prev_q_measured = measured_q
        else:
            lambda_1_z = lambda_values[0]
            lambda_1_theta = lambda_values[0]
            lambda_1_raw = lambda_values[0]
            lambda_1_hat = lambda_values[0]
            lambda_2_raw = lambda_values[1]
            lambda_2_hat = lambda_values[1]
            lambda_3_raw = lambda_values[2]
            lambda_3_hat = lambda_values[2]
            lambda_4_raw = lambda_values[3]
            lambda_4_hat = lambda_values[3]
            d_phi_raw = d_phi_true
            d_phi_hat = 0.0
            d_theta_raw = d_theta_true
            d_theta_hat = 0.0
            T_est = float(np.sum(actual_thrusts))

        times.append(time_s)
        x_hist.append(state_after_step.x)
        y_hist.append(state_after_step.y)
        z_hist.append(state_after_step.z)
        phi_hist.append(state_after_step.phi)
        theta_hist.append(state_after_step.theta)
        psi_hist.append(state_after_step.psi)
        z_ref_hist.append(z_ref)
        phi_ref_hist.append(phi_ref)
        theta_ref_hist.append(theta_ref)
        psi_ref_hist.append(psi_ref)
        lambda_hist.append(lambda_values)
        f_des_hist.append(desired_thrusts)
        f_cmd_hist.append(commanded_thrusts)
        f_actual_hist.append(actual_thrusts)
        T_des_hist.append(float(np.sum(desired_thrusts)))
        T_cmd_hist.append(float(np.sum(commanded_thrusts)))
        T_actual_hist.append(float(np.sum(actual_thrusts)))
        tau_des_hist.append(np.array([desired_tau_phi, desired_tau_theta, desired_tau_psi], dtype=float))
        tau_cmd_hist.append(desired_tau_cmd)
        tau_actual_hist.append(tau_actual)
        lambda_1_z_hist.append(lambda_1_z)
        lambda_1_theta_hist.append(lambda_1_theta)
        lambda_1_hat_hist.append(lambda_1_hat)
        lambda_1_raw_hist.append(lambda_1_raw)
        lambda_2_hat_hist.append(lambda_2_hat)
        lambda_2_raw_hist.append(lambda_2_raw)
        lambda_3_hat_hist.append(lambda_3_hat)
        lambda_3_raw_hist.append(lambda_3_raw)
        lambda_4_hat_hist.append(lambda_4_hat)
        lambda_4_raw_hist.append(lambda_4_raw)
        d_phi_true_hist.append(d_phi_true)
        d_phi_hat_hist.append(d_phi_hat)
        d_phi_raw_hist.append(d_phi_raw)
        d_theta_true_hist.append(d_theta_true)
        d_theta_hat_hist.append(d_theta_hat)
        d_theta_raw_hist.append(d_theta_raw)
        T_est_hist.append(T_est)
        yaw_command_hist.append(yaw_command)

        if step_callback is not None:
            step_callback(
                SimulationStepSnapshot(
                    frame=step_idx,
                    t_sim=time_s,
                    state=Quad3DState(**vars(state_after_step)),
                    health=MotorHealth(
                        lambda_1=float(lambda_values[0]),
                        lambda_2=float(lambda_values[1]),
                        lambda_3=float(lambda_values[2]),
                        lambda_4=float(lambda_values[3]),
                    ),
                    d_phi=float(d_phi_true),
                    d_theta=float(d_theta_true),
                )
            )

        if verbose and (step_idx % log_interval == 0 or step_idx == step_count):
            print(
                f"{time_s:0.2f},{state_after_step.x:0.3f},{state_after_step.y:0.3f},"
                f"{state_after_step.z:0.3f},{state_after_step.vx:0.3f},{state_after_step.vy:0.3f},"
                f"{state_after_step.vz:0.3f},{state_after_step.phi:0.3f},{state_after_step.theta:0.3f},"
                f"{state_after_step.psi:0.3f},{state_after_step.p:0.3f},{state_after_step.q:0.3f},"
                f"{state_after_step.r:0.3f},"
                f"{lambda_values[0]:0.2f},{lambda_values[1]:0.2f},{lambda_values[2]:0.2f},{lambda_values[3]:0.2f},"
                f"{desired_thrusts[0]:0.3f},{desired_thrusts[1]:0.3f},{desired_thrusts[2]:0.3f},{desired_thrusts[3]:0.3f},"
                f"{commanded_thrusts[0]:0.3f},{commanded_thrusts[1]:0.3f},{commanded_thrusts[2]:0.3f},{commanded_thrusts[3]:0.3f},"
                f"{actual_thrusts[0]:0.3f},{actual_thrusts[1]:0.3f},{actual_thrusts[2]:0.3f},{actual_thrusts[3]:0.3f},"
                f"{np.sum(desired_thrusts):0.3f},{np.sum(commanded_thrusts):0.3f},{np.sum(actual_thrusts):0.3f},"
                f"{desired_tau_phi:0.3f},{desired_tau_theta:0.3f},{desired_tau_psi:0.3f},"
                f"{desired_tau_cmd[0]:0.3f},{desired_tau_cmd[1]:0.3f},{desired_tau_cmd[2]:0.3f},"
                f"{tau_actual[0]:0.3f},{tau_actual[1]:0.3f},{tau_actual[2]:0.3f},"
                f"{lambda_1_z:0.3f},{lambda_1_theta:0.3f},{lambda_1_raw:0.3f},{lambda_1_hat:0.3f},"
                f"{lambda_2_raw:0.3f},{lambda_2_hat:0.3f},{lambda_3_raw:0.3f},{lambda_3_hat:0.3f},{lambda_4_raw:0.3f},{lambda_4_hat:0.3f},"
                f"{d_phi_true:0.3f},{d_phi_raw:0.3f},{d_phi_hat:0.3f},{d_theta_true:0.3f},{d_theta_raw:0.3f},{d_theta_hat:0.3f},{T_est:0.3f}"
            )

    return SimulationHistory(
        case_name=case_name,
        yaw_command_label=yaw_command_label,
        times=np.asarray(times, dtype=float),
        x=np.asarray(x_hist, dtype=float),
        y=np.asarray(y_hist, dtype=float),
        z=np.asarray(z_hist, dtype=float),
        phi=np.asarray(phi_hist, dtype=float),
        theta=np.asarray(theta_hist, dtype=float),
        psi=np.asarray(psi_hist, dtype=float),
        z_ref=np.asarray(z_ref_hist, dtype=float),
        phi_ref=np.asarray(phi_ref_hist, dtype=float),
        theta_ref=np.asarray(theta_ref_hist, dtype=float),
        psi_ref=np.asarray(psi_ref_hist, dtype=float),
        lambda_values=np.asarray(lambda_hist, dtype=float),
        f_des=np.asarray(f_des_hist, dtype=float),
        f_cmd=np.asarray(f_cmd_hist, dtype=float),
        f_actual=np.asarray(f_actual_hist, dtype=float),
        T_des=np.asarray(T_des_hist, dtype=float),
        T_cmd=np.asarray(T_cmd_hist, dtype=float),
        T_actual=np.asarray(T_actual_hist, dtype=float),
        tau_des=np.asarray(tau_des_hist, dtype=float),
        tau_cmd=np.asarray(tau_cmd_hist, dtype=float),
        tau_actual=np.asarray(tau_actual_hist, dtype=float),
        lambda_1_z=np.asarray(lambda_1_z_hist, dtype=float),
        lambda_1_theta=np.asarray(lambda_1_theta_hist, dtype=float),
        lambda_1_hat=np.asarray(lambda_1_hat_hist, dtype=float),
        lambda_1_raw=np.asarray(lambda_1_raw_hist, dtype=float),
        lambda_2_hat=np.asarray(lambda_2_hat_hist, dtype=float),
        lambda_2_raw=np.asarray(lambda_2_raw_hist, dtype=float),
        lambda_3_hat=np.asarray(lambda_3_hat_hist, dtype=float),
        lambda_3_raw=np.asarray(lambda_3_raw_hist, dtype=float),
        lambda_4_hat=np.asarray(lambda_4_hat_hist, dtype=float),
        lambda_4_raw=np.asarray(lambda_4_raw_hist, dtype=float),
        d_phi_true=np.asarray(d_phi_true_hist, dtype=float),
        d_phi_hat=np.asarray(d_phi_hat_hist, dtype=float),
        d_phi_raw=np.asarray(d_phi_raw_hist, dtype=float),
        d_theta_true=np.asarray(d_theta_true_hist, dtype=float),
        d_theta_hat=np.asarray(d_theta_hat_hist, dtype=float),
        d_theta_raw=np.asarray(d_theta_raw_hist, dtype=float),
        T_est=np.asarray(T_est_hist, dtype=float),
        yaw_command=np.asarray(yaw_command_hist, dtype=float),
    )


def compute_case_metrics(history: SimulationHistory, params: Quad3DParams) -> dict[str, float | str | bool]:
    post_fault_mask = history.times >= 2.0
    late_mask = history.times >= max(2.0, history.times[-1] - 1.0)
    z_error = history.z - history.z_ref
    phi_error = history.phi - history.phi_ref
    theta_error = history.theta - history.theta_ref
    psi_error = np.array([wrap_angle(ref - psi) for ref, psi in zip(history.psi_ref, history.psi)], dtype=float)
    x_error = history.x
    y_error = history.y

    z_rmse = float(np.sqrt(np.mean(z_error**2)))
    z_rmse_post = float(np.sqrt(np.mean((z_error[post_fault_mask]) ** 2)))
    phi_rmse = float(np.sqrt(np.mean(phi_error**2)))
    phi_rmse_post = float(np.sqrt(np.mean((phi_error[post_fault_mask]) ** 2)))
    theta_rmse = float(np.sqrt(np.mean(theta_error**2)))
    theta_rmse_post = float(np.sqrt(np.mean((theta_error[post_fault_mask]) ** 2)))
    psi_rmse = float(np.sqrt(np.mean(psi_error**2)))
    psi_rmse_post = float(np.sqrt(np.mean((psi_error[post_fault_mask]) ** 2)))
    x_rmse = float(np.sqrt(np.mean(x_error**2)))
    x_rmse_post = float(np.sqrt(np.mean((x_error[post_fault_mask]) ** 2)))
    y_rmse = float(np.sqrt(np.mean(y_error**2)))
    y_rmse_post = float(np.sqrt(np.mean((y_error[post_fault_mask]) ** 2)))
    x_final_abs = float(abs(history.x[-1]))
    y_final_abs = float(abs(history.y[-1]))
    final_position_error = float(math.hypot(history.x[-1], history.y[-1]))
    z_final_abs_error = float(abs(z_error[-1]))
    psi_final_abs_error = float(abs(psi_error[-1]))
    final_phi_ref = float(history.phi_ref[-1])
    final_theta_ref = float(history.theta_ref[-1])
    max_phi_ref_abs = float(np.max(np.abs(history.phi_ref)))
    max_theta_ref_abs = float(np.max(np.abs(history.theta_ref)))
    max_tau_psi_des = float(np.max(np.abs(history.tau_des[:, 2])))
    max_yaw_command_abs = float(np.max(np.abs(history.yaw_command)))
    max_f1_cmd = float(np.max(history.f_cmd[post_fault_mask, 0]))
    max_f2_cmd = float(np.max(history.f_cmd[post_fault_mask, 1]))
    max_f3_cmd = float(np.max(history.f_cmd[post_fault_mask, 2]))
    max_f4_cmd = float(np.max(history.f_cmd[post_fault_mask, 3]))
    saturation_hit = bool(np.any(history.f_cmd[post_fault_mask] >= (params.F_max - 1e-9)))

    if "estimated_" in history.case_name:
        lambda_hat_rmse = float(
            np.sqrt(
                np.mean(
                    (
                        history.lambda_1_hat[post_fault_mask]
                        - history.lambda_values[post_fault_mask, 0]
                    )
                    ** 2
                )
            )
        )
        lambda_hat_bias = float(np.mean(history.lambda_1_hat[late_mask] - history.lambda_values[late_mask, 0]))
    else:
        lambda_hat_rmse = float("nan")
        lambda_hat_bias = float("nan")

    if (
        "estimated_lambda_dtheta" in history.case_name
        or "estimated_lambda13_dtheta" in history.case_name
        or "estimated_lambda1234_dphidtheta" in history.case_name
    ):
        d_theta_hat_rmse = float(
            np.sqrt(np.mean((history.d_theta_hat[post_fault_mask] - history.d_theta_true[post_fault_mask]) ** 2))
        )
        d_theta_hat_bias = float(np.mean(history.d_theta_hat[late_mask] - history.d_theta_true[late_mask]))
    else:
        d_theta_hat_rmse = float("nan")
        d_theta_hat_bias = float("nan")

    if "estimated_lambda13_dtheta" in history.case_name or "estimated_lambda1234_dphidtheta" in history.case_name:
        lambda_3_hat_rmse = float(
            np.sqrt(
                np.mean(
                    (
                        history.lambda_3_hat[post_fault_mask]
                        - history.lambda_values[post_fault_mask, 2]
                    )
                    ** 2
                )
            )
        )
        lambda_3_hat_bias = float(np.mean(history.lambda_3_hat[late_mask] - history.lambda_values[late_mask, 2]))
    else:
        lambda_3_hat_rmse = float("nan")
        lambda_3_hat_bias = float("nan")

    if "estimated_lambda24_dphi" in history.case_name or "estimated_lambda1234_dphidtheta" in history.case_name:
        lambda_2_hat_rmse = float(
            np.sqrt(
                np.mean(
                    (
                        history.lambda_2_hat[post_fault_mask]
                        - history.lambda_values[post_fault_mask, 1]
                    )
                    ** 2
                )
            )
        )
        lambda_2_hat_bias = float(np.mean(history.lambda_2_hat[late_mask] - history.lambda_values[late_mask, 1]))
        lambda_4_hat_rmse = float(
            np.sqrt(
                np.mean(
                    (
                        history.lambda_4_hat[post_fault_mask]
                        - history.lambda_values[post_fault_mask, 3]
                    )
                    ** 2
                )
            )
        )
        lambda_4_hat_bias = float(np.mean(history.lambda_4_hat[late_mask] - history.lambda_values[late_mask, 3]))
        d_phi_hat_rmse = float(
            np.sqrt(np.mean((history.d_phi_hat[post_fault_mask] - history.d_phi_true[post_fault_mask]) ** 2))
        )
        d_phi_hat_bias = float(np.mean(history.d_phi_hat[late_mask] - history.d_phi_true[late_mask]))
    else:
        lambda_2_hat_rmse = float("nan")
        lambda_2_hat_bias = float("nan")
        lambda_4_hat_rmse = float("nan")
        lambda_4_hat_bias = float("nan")
        d_phi_hat_rmse = float("nan")
        d_phi_hat_bias = float("nan")

    return {
        "case_name": history.case_name,
        "z_rmse": z_rmse,
        "z_rmse_postfault": z_rmse_post,
        "phi_rmse": phi_rmse,
        "phi_rmse_postfault": phi_rmse_post,
        "theta_rmse": theta_rmse,
        "theta_rmse_postfault": theta_rmse_post,
        "psi_rmse": psi_rmse,
        "psi_rmse_postfault": psi_rmse_post,
        "x_rmse": x_rmse,
        "x_rmse_postfault": x_rmse_post,
        "y_rmse": y_rmse,
        "y_rmse_postfault": y_rmse_post,
        "x_final_abs": x_final_abs,
        "y_final_abs": y_final_abs,
        "final_position_error": final_position_error,
        "z_final_abs_error": z_final_abs_error,
        "psi_final_abs_error": psi_final_abs_error,
        "final_phi_ref": final_phi_ref,
        "final_theta_ref": final_theta_ref,
        "max_phi_ref_abs": max_phi_ref_abs,
        "max_theta_ref_abs": max_theta_ref_abs,
        "max_tau_psi_des": max_tau_psi_des,
        "yaw_command_type": history.yaw_command_label,
        "max_yaw_command_abs": max_yaw_command_abs,
        "lambda_hat_rmse": lambda_hat_rmse,
        "lambda_hat_bias": lambda_hat_bias,
        "lambda_2_hat_rmse": lambda_2_hat_rmse,
        "lambda_2_hat_bias": lambda_2_hat_bias,
        "lambda_3_hat_rmse": lambda_3_hat_rmse,
        "lambda_3_hat_bias": lambda_3_hat_bias,
        "lambda_4_hat_rmse": lambda_4_hat_rmse,
        "lambda_4_hat_bias": lambda_4_hat_bias,
        "d_phi_hat_rmse": d_phi_hat_rmse,
        "d_phi_hat_bias": d_phi_hat_bias,
        "d_theta_hat_rmse": d_theta_hat_rmse,
        "d_theta_hat_bias": d_theta_hat_bias,
        "max_f1_cmd": max_f1_cmd,
        "max_f2_cmd": max_f2_cmd,
        "max_f3_cmd": max_f3_cmd,
        "max_f4_cmd": max_f4_cmd,
        "saturation_hit": saturation_hit,
    }


def compute_hover_robustness_flags(metrics: dict[str, float | str | bool]) -> dict[str, bool]:
    # Practical hover-success thresholds for the final sample of a hover-hold run.
    # These are intentionally simple engineering checks, not formal stability proofs.
    threshold_x = 0.02
    threshold_y = 0.02
    threshold_z = 0.02
    threshold_psi = 0.02
    lambda_hat_rmse_threshold = 0.08
    dtheta_hat_rmse_threshold = 0.03

    hover_success_flag = bool(
        float(metrics["x_final_abs"]) < threshold_x
        and float(metrics["y_final_abs"]) < threshold_y
        and float(metrics["z_final_abs_error"]) < threshold_z
    )
    yaw_success_flag = bool(float(metrics["psi_final_abs_error"]) < threshold_psi)

    lambda_rmse = float(metrics["lambda_hat_rmse"])
    dtheta_rmse = float(metrics["d_theta_hat_rmse"])
    estimator_success_flag = bool(lambda_rmse < lambda_hat_rmse_threshold)
    if not math.isnan(dtheta_rmse):
        estimator_success_flag = estimator_success_flag and dtheta_rmse < dtheta_hat_rmse_threshold

    return {
        "hover_success_flag": hover_success_flag,
        "yaw_success_flag": yaw_success_flag,
        "estimator_success_flag": estimator_success_flag,
    }


def run_hover_robustness_case(
    *,
    controller: Quad3DController,
    params: Quad3DParams,
    lambda_floor: float,
    duration_s: float,
    scenario_name: str,
    study_group: str,
    fault_enabled: bool,
    fault_severity: float,
    bias_type: str,
    tau_theta_disturbance: float,
    k_cg_pitch: float,
    use_measurement_noise: bool,
    init_group: str,
    random_seed: int,
) -> tuple[SimulationHistory, dict[str, object]]:
    initial_psi, initial_state_overrides = hover_initial_condition_profile(init_group)
    history = simulate_case(
        case_name=f"{scenario_name}__estimated_lambda_dtheta_hover_full",
        controller=controller,
        params=params,
        duration_s=duration_s,
        compensation_mode="estimated_lambda_dtheta_hover_full",
        lambda_floor=lambda_floor,
        fault_severity=fault_severity,
        fault_enabled=fault_enabled,
        tau_theta_disturbance=tau_theta_disturbance,
        k_cg_pitch=k_cg_pitch,
        use_measurement_noise=use_measurement_noise,
        random_seed=random_seed,
        verbose=False,
        initial_psi=initial_psi,
        initial_state_overrides=initial_state_overrides,
        hover_psi_target=0.0,
        yaw_hold_profile="hover_priority",
    )
    metrics = compute_case_metrics(history=history, params=params)
    flags = compute_hover_robustness_flags(metrics=metrics)
    row: dict[str, object] = {
        "study_group": study_group,
        "scenario_name": scenario_name,
        "case_name": "estimated_lambda_dtheta_hover_full",
        "fault_enabled": fault_enabled,
        "lambda_fault_value": fault_severity if fault_enabled else 1.0,
        "bias_type": bias_type,
        "bias_value": tau_theta_disturbance if bias_type == "pitch_torque" else k_cg_pitch,
        "noise_mode": "on" if use_measurement_noise else "off",
        "init_group": init_group,
    }
    row.update(metrics)
    row.update(flags)
    return history, row


def format_faulty_motor_set(faulty_motors: tuple[int, ...]) -> str:
    return "_".join(f"m{motor_index}" for motor_index in faulty_motors)


def run_multi_motor_experiment_case(
    *,
    controller: Quad3DController,
    params: Quad3DParams,
    lambda_floor: float,
    duration_s: float,
    faulty_motors: tuple[int, ...],
    lambda_fault: float,
    random_seed: int,
    controller_name: str = "estimated_lambda_dtheta_hover_full",
    compensation_mode: str = "estimated_lambda_dtheta_hover_full",
    lambda_hat_scope: str = "motor1_only",
) -> tuple[SimulationHistory, dict[str, object]]:
    history = simulate_case(
        case_name=f"fault_{format_faulty_motor_set(faulty_motors)}__{controller_name}",
        controller=controller,
        params=params,
        duration_s=duration_s,
        compensation_mode=compensation_mode,
        lambda_floor=lambda_floor,
        fault_severity=lambda_fault,
        faulty_motors=faulty_motors,
        fault_enabled=True,
        tau_theta_disturbance=0.0,
        k_cg_pitch=0.0,
        use_measurement_noise=False,
        random_seed=random_seed,
        verbose=False,
        initial_psi=0.0,
        hover_psi_target=0.0,
        yaw_hold_profile="hover_priority",
    )
    metrics = compute_case_metrics(history=history, params=params)
    flags = compute_hover_robustness_flags(metrics=metrics)
    row: dict[str, object] = {
        "case_name": history.case_name,
        "number_of_faulty_motors": len(faulty_motors),
        "faulty_motor_set": format_faulty_motor_set(faulty_motors),
        "lambda_fault": lambda_fault,
        "motor1_in_fault_set": 1 in faulty_motors,
        "lambda_hat_scope": lambda_hat_scope,
    }
    row.update(metrics)
    row.update(flags)
    return history, row


def sustained_threshold_crossing(
    times: np.ndarray,
    values: np.ndarray,
    threshold: float,
    window_s: float,
    start_time: float,
) -> bool:
    required_steps = max(1, int(window_s / max(times[1] - times[0], 1e-9)))
    consecutive = 0
    for time_s, value in zip(times, values):
        if time_s < start_time:
            continue
        if value < threshold:
            consecutive += 1
            if consecutive >= required_steps:
                return True
        else:
            consecutive = 0
    return False


def compute_bias_diagnostic_metrics(
    mode_name: str,
    estimator_name: str,
    history: SimulationHistory,
    fault_enabled: bool,
    bias_torque_enabled: bool,
    cg_bias_enabled: bool,
    lambda_true_after_fault: float,
) -> dict[str, object]:
    # Use t >= 2.0 s as the common evaluation window so no-fault bias-only runs
    # are judged in the same time region where the nominal fault would begin.
    eval_mask = history.times >= 2.0
    late_mask = history.times >= max(2.0, history.times[-1] - 1.0)
    lambda_true = history.lambda_values[:, 0]

    lambda_hat_bias = float(np.mean(history.lambda_1_hat[late_mask] - lambda_true[late_mask]))
    lambda_hat_rmse = float(
        np.sqrt(np.mean((history.lambda_1_hat[eval_mask] - lambda_true[eval_mask]) ** 2))
    )
    d_theta_hat_bias = float(np.mean(history.d_theta_hat[late_mask] - history.d_theta_true[late_mask]))
    d_theta_hat_rmse = float(
        np.sqrt(np.mean((history.d_theta_hat[eval_mask] - history.d_theta_true[eval_mask]) ** 2))
    )
    z_rmse = float(np.sqrt(np.mean((history.z - history.z_ref) ** 2)))
    theta_rmse = float(np.sqrt(np.mean((history.theta - history.theta_ref) ** 2)))
    x_final_abs = float(abs(history.x[-1]))

    false_fault_flag = False
    if not fault_enabled:
        false_fault_flag = sustained_threshold_crossing(
            times=history.times,
            values=history.lambda_1_hat,
            threshold=0.95,
            window_s=0.5,
            start_time=2.0,
        )

    return {
        "mode_name": mode_name,
        "estimator_name": estimator_name,
        "fault_enabled": fault_enabled,
        "bias_torque_enabled": bias_torque_enabled,
        "cg_bias_enabled": cg_bias_enabled,
        "lambda_true_after_fault": lambda_true_after_fault,
        "lambda_hat_bias": lambda_hat_bias,
        "lambda_hat_rmse": lambda_hat_rmse,
        "d_theta_hat_bias": d_theta_hat_bias,
        "d_theta_hat_rmse": d_theta_hat_rmse,
        "z_rmse": z_rmse,
        "theta_rmse": theta_rmse,
        "x_final_abs": x_final_abs,
        "false_fault_flag": false_fault_flag,
    }


def save_bias_diagnostic_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "mode_name",
        "estimator_name",
        "fault_enabled",
        "bias_torque_enabled",
        "cg_bias_enabled",
        "lambda_true_after_fault",
        "lambda_hat_bias",
        "lambda_hat_rmse",
        "d_theta_hat_bias",
        "d_theta_hat_rmse",
        "z_rmse",
        "theta_rmse",
        "x_final_abs",
        "false_fault_flag",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_bias_diagnostic_plot(
    histories: dict[str, SimulationHistory],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(5, 1, figsize=(11, 16), sharex=True)

    for mode_name, history in histories.items():
        label = mode_name.replace("_", " ")
        axes[0].plot(history.times, history.lambda_values[:, 0], "--", alpha=0.35, label=f"{label} lambda true")
        axes[0].plot(history.times, history.lambda_1_hat, label=f"{label} lambda hat")
        axes[1].plot(history.times, history.d_theta_true, "--", alpha=0.35, label=f"{label} d_theta true")
        axes[1].plot(history.times, history.d_theta_hat, label=f"{label} d_theta hat")
        axes[2].plot(history.times, history.theta, label=label)
        axes[3].plot(history.times, history.z, label=label)
        axes[4].plot(history.times, history.x, label=label)

    axes[0].set_title("Bias diagnostic: estimator response to structural pitch bias")
    axes[0].set_ylabel("lambda_1")
    axes[1].set_ylabel("d_theta [N m]")
    axes[2].set_ylabel("theta [rad]")
    axes[3].set_ylabel("z [m]")
    axes[4].set_ylabel("x [m]")
    axes[4].set_xlabel("time [s]")

    for axis in axes:
        axis.grid(True)
        axis.legend(fontsize=8, ncol=2)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_separated_estimator_comparison_plot(
    histories: dict[str, SimulationHistory],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(5, 1, figsize=(11, 16), sharex=True)
    selected_keys = [
        "bias_only_pitch_torque__estimated_z_theta",
        "bias_only_pitch_torque__estimated_lambda_dtheta_basic",
        "bias_only_pitch_torque__estimated_lambda_dtheta_refined",
        "fault_plus_pitch_torque_bias__estimated_z_theta",
        "fault_plus_pitch_torque_bias__estimated_lambda_dtheta_basic",
        "fault_plus_pitch_torque_bias__estimated_lambda_dtheta_refined",
        "fault_plus_cg_pitch_bias__estimated_z_theta",
        "fault_plus_cg_pitch_bias__estimated_lambda_dtheta_basic",
        "fault_plus_cg_pitch_bias__estimated_lambda_dtheta_refined",
    ]

    for key in selected_keys:
        history = histories[key]
        label = key.replace("__", " | ").replace("_", " ")
        axes[0].plot(history.times, history.lambda_1_hat, label=label)
        axes[1].plot(history.times, history.d_theta_hat, label=label)
        axes[2].plot(history.times, history.theta, label=label)
        axes[3].plot(history.times, history.z, label=label)
        axes[4].plot(history.times, history.x, label=label)

    reference_history = histories["fault_plus_pitch_torque_bias__estimated_lambda_dtheta_basic"]
    axes[0].plot(reference_history.times, reference_history.lambda_values[:, 0], "--", color="black", label="lambda_1 true")
    axes[1].plot(reference_history.times, reference_history.d_theta_true, "--", color="black", label="d_theta true")

    axes[0].set_title("Separated estimator comparison under structural bias")
    axes[0].set_ylabel("lambda_1")
    axes[1].set_ylabel("d_theta [N m]")
    axes[2].set_ylabel("theta [rad]")
    axes[3].set_ylabel("z [m]")
    axes[4].set_ylabel("x [m]")
    axes[4].set_xlabel("time [s]")

    for axis in axes:
        axis.grid(True)
        axis.legend(fontsize=8, ncol=2)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_compensator_refinement_summary_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "scenario_name",
        "case_name",
        "lambda_fault_value",
        "bias_type",
        "z_rmse",
        "theta_rmse",
        "x_rmse",
        "x_final_abs",
        "lambda_hat_rmse",
        "dtheta_hat_rmse",
        "max_theta_ref_abs",
        "max_f1_cmd",
        "saturation_hit",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_compensator_refinement_run_plot(
    basic_history: SimulationHistory,
    refined_history: SimulationHistory,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(5, 1, figsize=(11, 16), sharex=True)

    axes[0].plot(basic_history.times, basic_history.z, label="z basic")
    axes[0].plot(refined_history.times, refined_history.z, label="z refined")
    axes[0].plot(basic_history.times, basic_history.z_ref, "--", label="z_ref")
    axes[0].set_ylabel("z [m]")

    axes[1].plot(basic_history.times, basic_history.theta, label="theta basic")
    axes[1].plot(refined_history.times, refined_history.theta, label="theta refined")
    axes[1].plot(basic_history.times, basic_history.theta_ref, "--", label="theta_ref")
    axes[1].set_ylabel("theta [rad]")

    axes[2].plot(basic_history.times, basic_history.x, label="x basic")
    axes[2].plot(refined_history.times, refined_history.x, label="x refined")
    axes[2].set_ylabel("x [m]")

    axes[3].plot(refined_history.times, refined_history.f_des[:, 0], label="f1_des refined")
    axes[3].plot(basic_history.times, basic_history.f_cmd[:, 0], label="f1_cmd basic")
    axes[3].plot(refined_history.times, refined_history.f_cmd[:, 0], label="f1_cmd refined")
    axes[3].plot(refined_history.times, refined_history.f_actual[:, 0], label="f1_actual refined")
    axes[3].set_ylabel("motor 1 [N]")

    axes[4].plot(basic_history.times, basic_history.lambda_1_hat, label="lambda_1_hat basic")
    axes[4].plot(refined_history.times, refined_history.lambda_1_hat, label="lambda_1_hat refined")
    axes[4].plot(refined_history.times, refined_history.d_theta_hat, label="d_theta_hat refined")
    axes[4].plot(refined_history.times, refined_history.d_theta_true, "--", label="d_theta_true")
    axes[4].set_ylabel("estimates")
    axes[4].set_xlabel("time [s]")

    for axis in axes:
        axis.grid(True)
        axis.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_compensator_refinement_summary_plot(
    rows: list[dict[str, object]],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    scenario_order = ["fault_only", "fault_plus_pitch_torque_bias", "fault_plus_cg_pitch_bias"]
    labels = {
        "estimated_lambda_dtheta_basic": "basic",
        "estimated_lambda_dtheta_refined": "refined",
    }

    def metric_values(metric_name: str, case_name: str) -> list[float]:
        values: list[float] = []
        for scenario_name in scenario_order:
            row = next(
                row
                for row in rows
                if row["scenario_name"] == scenario_name and row["case_name"] == case_name
            )
            values.append(float(row[metric_name]))
        return values

    for case_name in ["estimated_lambda_dtheta_basic", "estimated_lambda_dtheta_refined"]:
        axes[0].plot(scenario_order, metric_values("z_rmse", case_name), marker="o", label=labels[case_name])
        axes[1].plot(scenario_order, metric_values("theta_rmse", case_name), marker="o", label=labels[case_name])
        axes[2].plot(scenario_order, metric_values("x_final_abs", case_name), marker="o", label=labels[case_name])

    axes[0].set_title("Compensator refinement summary")
    axes[0].set_ylabel("z RMSE [m]")
    axes[1].set_ylabel("theta RMSE [rad]")
    axes[2].set_ylabel("final |x| [m]")
    axes[2].set_xlabel("scenario")

    for axis in axes:
        axis.grid(True)
        axis.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_sweep_summary_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "noise_mode",
        "lambda_1_fault",
        "case_name",
        "z_rmse",
        "z_rmse_postfault",
        "theta_rmse",
        "theta_rmse_postfault",
        "psi_rmse",
        "psi_rmse_postfault",
        "phi_rmse",
        "phi_rmse_postfault",
        "x_rmse",
        "x_rmse_postfault",
        "y_rmse",
        "y_rmse_postfault",
        "x_final_abs",
        "y_final_abs",
        "psi_final_abs_error",
        "max_phi_ref_abs",
        "max_theta_ref_abs",
        "max_tau_psi_des",
        "lambda_hat_rmse",
        "lambda_hat_bias",
        "d_theta_hat_rmse",
        "d_theta_hat_bias",
        "max_f1_cmd",
        "saturation_hit",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_sweep_plot(
    rows: list[dict[str, object]],
    noise_mode: str,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(10, 13), sharex=True)
    severities = [0.9, 0.8, 0.7, 0.6, 0.5]
    case_names = [
        "baseline_fault_unaware",
        "oracle_fault_compensation",
        "estimated_z_only",
        "estimated_z_theta",
        "estimated_lambda_dtheta_basic",
        "estimated_lambda_dtheta_refined",
        "estimated_lambda_dtheta_outerloop",
        "estimated_lambda_dtheta_outerloop_x",
        "estimated_lambda_dtheta_outerloop_xy",
    ]
    labels = {
        "baseline_fault_unaware": "baseline",
        "oracle_fault_compensation": "oracle",
        "estimated_z_only": "estimated z-only",
        "estimated_z_theta": "estimated z+theta",
        "estimated_lambda_dtheta_basic": "lambda+dtheta basic",
        "estimated_lambda_dtheta_refined": "lambda+dtheta refined",
        "estimated_lambda_dtheta_outerloop": "lambda+dtheta outer-loop",
        "estimated_lambda_dtheta_outerloop_x": "lambda+dtheta outer-loop x",
        "estimated_lambda_dtheta_outerloop_xy": "lambda+dtheta outer-loop xy",
    }

    def y_values(metric_name: str, case_name: str) -> list[float]:
        values: list[float] = []
        for severity in severities:
            row = next(
                row
                for row in rows
                if row["noise_mode"] == noise_mode
                and float(row["lambda_1_fault"]) == severity
                and row["case_name"] == case_name
            )
            values.append(float(row[metric_name]))
        return values

    for case_name in case_names:
        axes[0].plot(severities, y_values("z_rmse", case_name), marker="o", label=labels[case_name])
        axes[1].plot(severities, y_values("theta_rmse", case_name), marker="o", label=labels[case_name])
        axes[2].plot(severities, y_values("x_final_abs", case_name), marker="o", label=labels[case_name])

    axes[3].plot(
        severities,
        y_values("lambda_hat_rmse", "estimated_z_only"),
        marker="o",
        label="estimated z-only",
    )
    axes[3].plot(
        severities,
        y_values("lambda_hat_rmse", "estimated_z_theta"),
        marker="o",
        label="estimated z+theta",
    )
    axes[3].plot(
        severities,
        y_values("lambda_hat_rmse", "estimated_lambda_dtheta_basic"),
        marker="o",
        label="lambda+dtheta basic",
    )
    axes[3].plot(
        severities,
        y_values("lambda_hat_rmse", "estimated_lambda_dtheta_refined"),
        marker="o",
        label="lambda+dtheta refined",
    )
    axes[3].plot(
        severities,
        y_values("lambda_hat_rmse", "estimated_lambda_dtheta_outerloop"),
        marker="o",
        label="lambda+dtheta outer-loop",
    )
    axes[3].plot(
        severities,
        y_values("lambda_hat_rmse", "estimated_lambda_dtheta_outerloop_xy"),
        marker="o",
        label="lambda+dtheta outer-loop xy",
    )

    axes[0].set_title(f"Quad3D estimator sweep ({noise_mode})")
    axes[0].set_ylabel("z RMSE [m]")
    axes[1].set_ylabel("theta RMSE [rad]")
    axes[2].set_ylabel("final |x| [m]")
    axes[3].set_ylabel("lambda_hat RMSE")
    axes[3].set_xlabel("motor-1 health after fault")

    for axis in axes:
        axis.grid(True)
        axis.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_comparison_plot(
    baseline: SimulationHistory,
    oracle: SimulationHistory,
    estimated_z_only: SimulationHistory,
    estimated_z_theta: SimulationHistory,
    estimated_lambda_dtheta_basic: SimulationHistory,
    estimated_lambda_dtheta_refined: SimulationHistory,
    estimated_lambda_dtheta_outerloop: SimulationHistory,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(6, 1, figsize=(11, 19), sharex=True)

    axes[0].plot(baseline.times, baseline.z, label="z baseline")
    axes[0].plot(oracle.times, oracle.z, label="z oracle")
    axes[0].plot(estimated_z_only.times, estimated_z_only.z, label="z estimated z-only")
    axes[0].plot(estimated_z_theta.times, estimated_z_theta.z, label="z estimated z+theta")
    axes[0].plot(estimated_lambda_dtheta_basic.times, estimated_lambda_dtheta_basic.z, label="z lambda+dtheta basic")
    axes[0].plot(estimated_lambda_dtheta_refined.times, estimated_lambda_dtheta_refined.z, label="z lambda+dtheta refined")
    axes[0].plot(estimated_lambda_dtheta_outerloop.times, estimated_lambda_dtheta_outerloop.z, label="z lambda+dtheta outer-loop")
    axes[0].plot(baseline.times, baseline.z_ref, "--", label="z_ref")
    axes[0].set_ylabel("z [m]")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(baseline.times, baseline.theta, label="theta baseline")
    axes[1].plot(oracle.times, oracle.theta, label="theta oracle")
    axes[1].plot(estimated_z_only.times, estimated_z_only.theta, label="theta estimated z-only")
    axes[1].plot(estimated_z_theta.times, estimated_z_theta.theta, label="theta estimated z+theta")
    axes[1].plot(estimated_lambda_dtheta_basic.times, estimated_lambda_dtheta_basic.theta, label="theta lambda+dtheta basic")
    axes[1].plot(estimated_lambda_dtheta_refined.times, estimated_lambda_dtheta_refined.theta, label="theta lambda+dtheta refined")
    axes[1].plot(estimated_lambda_dtheta_outerloop.times, estimated_lambda_dtheta_outerloop.theta, label="theta lambda+dtheta outer-loop")
    axes[1].plot(baseline.times, baseline.theta_ref, "--", label="theta_ref")
    axes[1].set_ylabel("theta [rad]")
    axes[1].grid(True)
    axes[1].legend()

    axes[2].plot(baseline.times, baseline.x, label="x baseline")
    axes[2].plot(oracle.times, oracle.x, label="x oracle")
    axes[2].plot(estimated_z_only.times, estimated_z_only.x, label="x estimated z-only")
    axes[2].plot(estimated_z_theta.times, estimated_z_theta.x, label="x estimated z+theta")
    axes[2].plot(estimated_lambda_dtheta_basic.times, estimated_lambda_dtheta_basic.x, label="x lambda+dtheta basic")
    axes[2].plot(estimated_lambda_dtheta_refined.times, estimated_lambda_dtheta_refined.x, label="x lambda+dtheta refined")
    axes[2].plot(estimated_lambda_dtheta_outerloop.times, estimated_lambda_dtheta_outerloop.x, label="x lambda+dtheta outer-loop")
    axes[2].set_ylabel("x [m]")
    axes[2].grid(True)
    axes[2].legend()

    axes[3].plot(estimated_z_only.times, estimated_z_only.lambda_values[:, 0], label="lambda_1 true")
    axes[3].plot(estimated_z_only.times, estimated_z_only.lambda_1_hat, label="lambda_1_hat z-only")
    axes[3].plot(estimated_z_theta.times, estimated_z_theta.lambda_1_hat, label="lambda_1_hat z+theta")
    axes[3].plot(estimated_lambda_dtheta_basic.times, estimated_lambda_dtheta_basic.lambda_1_hat, label="lambda_1_hat basic")
    axes[3].plot(estimated_lambda_dtheta_refined.times, estimated_lambda_dtheta_refined.lambda_1_hat, label="lambda_1_hat refined")
    axes[3].plot(estimated_lambda_dtheta_outerloop.times, estimated_lambda_dtheta_outerloop.lambda_1_hat, label="lambda_1_hat outer-loop")
    axes[3].plot(estimated_z_theta.times, estimated_z_theta.lambda_1_z, "--", label="lambda_1_z")
    axes[3].plot(estimated_z_theta.times, estimated_z_theta.lambda_1_theta, "--", label="lambda_1_theta")
    axes[3].set_ylabel("lambda")
    axes[3].grid(True)
    axes[3].legend()

    axes[4].plot(estimated_lambda_dtheta_basic.times, estimated_lambda_dtheta_basic.d_theta_true, label="d_theta true")
    axes[4].plot(estimated_lambda_dtheta_basic.times, estimated_lambda_dtheta_basic.d_theta_hat, label="d_theta_hat basic")
    axes[4].plot(estimated_lambda_dtheta_refined.times, estimated_lambda_dtheta_refined.d_theta_hat, label="d_theta_hat refined")
    axes[4].plot(estimated_lambda_dtheta_outerloop.times, estimated_lambda_dtheta_outerloop.d_theta_hat, label="d_theta_hat outer-loop")
    axes[4].plot(estimated_lambda_dtheta_refined.times, estimated_lambda_dtheta_refined.d_theta_raw, "--", label="d_theta_raw refined")
    axes[4].set_ylabel("d_theta [N m]")
    axes[4].grid(True)
    axes[4].legend()

    axes[5].plot(estimated_z_theta.times, estimated_z_theta.f_des[:, 0], label="f1_des z+theta")
    axes[5].plot(estimated_z_only.times, estimated_z_only.f_cmd[:, 0], label="f1_cmd z-only")
    axes[5].plot(estimated_z_theta.times, estimated_z_theta.f_cmd[:, 0], label="f1_cmd z+theta")
    axes[5].plot(estimated_lambda_dtheta_basic.times, estimated_lambda_dtheta_basic.f_cmd[:, 0], label="f1_cmd basic")
    axes[5].plot(estimated_lambda_dtheta_refined.times, estimated_lambda_dtheta_refined.f_cmd[:, 0], label="f1_cmd refined")
    axes[5].plot(estimated_lambda_dtheta_outerloop.times, estimated_lambda_dtheta_outerloop.f_cmd[:, 0], label="f1_cmd outer-loop")
    axes[5].plot(estimated_lambda_dtheta_outerloop.times, estimated_lambda_dtheta_outerloop.f_actual[:, 0], label="f1_actual outer-loop")
    axes[5].set_ylabel("motor 1 [N]")
    axes[5].grid(True)
    axes[5].legend()
    axes[5].set_xlabel("time [s]")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_outerloop_summary_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "scenario_name",
        "case_name",
        "lambda_fault_value",
        "bias_type",
        "z_rmse",
        "z_rmse_postfault",
        "theta_rmse",
        "theta_rmse_postfault",
        "x_rmse",
        "x_rmse_postfault",
        "x_final_abs",
        "lambda_hat_rmse",
        "dtheta_hat_rmse",
        "max_theta_ref_abs",
        "max_f1_cmd",
        "saturation_hit",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_outerloop_run_plot(
    basic_history: SimulationHistory,
    refined_history: SimulationHistory,
    outerloop_history: SimulationHistory,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(6, 1, figsize=(11, 18), sharex=True)

    axes[0].plot(basic_history.times, basic_history.x, label="x basic")
    axes[0].plot(refined_history.times, refined_history.x, label="x refined")
    axes[0].plot(outerloop_history.times, outerloop_history.x, label="x outer-loop")
    axes[0].set_ylabel("x [m]")

    axes[1].plot(basic_history.times, basic_history.z, label="z basic")
    axes[1].plot(refined_history.times, refined_history.z, label="z refined")
    axes[1].plot(outerloop_history.times, outerloop_history.z, label="z outer-loop")
    axes[1].plot(outerloop_history.times, outerloop_history.z_ref, "--", label="z_ref")
    axes[1].set_ylabel("z [m]")

    axes[2].plot(basic_history.times, basic_history.theta, label="theta basic")
    axes[2].plot(refined_history.times, refined_history.theta, label="theta refined")
    axes[2].plot(outerloop_history.times, outerloop_history.theta, label="theta outer-loop")
    axes[2].plot(outerloop_history.times, outerloop_history.theta_ref, "--", label="theta_ref outer-loop")
    axes[2].set_ylabel("theta [rad]")

    axes[3].plot(outerloop_history.times, outerloop_history.f_des[:, 0], label="f1_des outer-loop")
    axes[3].plot(basic_history.times, basic_history.f_cmd[:, 0], label="f1_cmd basic")
    axes[3].plot(refined_history.times, refined_history.f_cmd[:, 0], label="f1_cmd refined")
    axes[3].plot(outerloop_history.times, outerloop_history.f_cmd[:, 0], label="f1_cmd outer-loop")
    axes[3].plot(outerloop_history.times, outerloop_history.f_actual[:, 0], label="f1_actual outer-loop")
    axes[3].set_ylabel("motor 1 [N]")

    axes[4].plot(basic_history.times, basic_history.lambda_1_hat, label="lambda_1_hat basic")
    axes[4].plot(refined_history.times, refined_history.lambda_1_hat, label="lambda_1_hat refined")
    axes[4].plot(outerloop_history.times, outerloop_history.lambda_1_hat, label="lambda_1_hat outer-loop")
    axes[4].set_ylabel("lambda_1_hat")

    axes[5].plot(basic_history.times, basic_history.d_theta_hat, label="d_theta_hat basic")
    axes[5].plot(refined_history.times, refined_history.d_theta_hat, label="d_theta_hat refined")
    axes[5].plot(outerloop_history.times, outerloop_history.d_theta_hat, label="d_theta_hat outer-loop")
    axes[5].plot(outerloop_history.times, outerloop_history.d_theta_true, "--", label="d_theta_true")
    axes[5].set_ylabel("d_theta [N m]")
    axes[5].set_xlabel("time [s]")

    for axis in axes:
        axis.grid(True)
        axis.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_outerloop_summary_plot(rows: list[dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    scenario_order = ["fault_only", "fault_plus_pitch_bias", "fault_plus_cg_bias"]
    labels = {
        "estimated_lambda_dtheta_basic": "basic",
        "estimated_lambda_dtheta_refined": "refined",
        "estimated_lambda_dtheta_outerloop": "outer-loop",
    }

    def metric_values(metric_name: str, case_name: str) -> list[float]:
        values: list[float] = []
        for scenario_name in scenario_order:
            row = next(
                row
                for row in rows
                if row["scenario_name"] == scenario_name and row["case_name"] == case_name
            )
            values.append(float(row[metric_name]))
        return values

    for case_name in labels:
        axes[0].plot(scenario_order, metric_values("z_rmse", case_name), marker="o", label=labels[case_name])
        axes[1].plot(scenario_order, metric_values("theta_rmse", case_name), marker="o", label=labels[case_name])
        axes[2].plot(scenario_order, metric_values("x_rmse", case_name), marker="o", label=labels[case_name])

    axes[0].set_title("Outer-loop comparison across motor-1 fault scenarios")
    axes[0].set_ylabel("z RMSE [m]")
    axes[1].set_ylabel("theta RMSE [rad]")
    axes[2].set_ylabel("x RMSE [m]")
    axes[2].set_xlabel("scenario")

    for axis in axes:
        axis.grid(True)
        axis.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_xy_outerloop_summary_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "scenario_name",
        "case_name",
        "lambda_fault_value",
        "bias_type",
        "x_rmse",
        "y_rmse",
        "z_rmse",
        "phi_rmse",
        "theta_rmse",
        "x_final_abs",
        "y_final_abs",
        "max_phi_ref_abs",
        "max_theta_ref_abs",
        "lambda_hat_rmse",
        "dtheta_hat_rmse",
        "max_f1_cmd",
        "saturation_hit",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_xy_outerloop_run_plot(
    outerloop_x_history: SimulationHistory,
    outerloop_xy_history: SimulationHistory,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(5, 2, figsize=(14, 18), sharex=True)

    axes[0, 0].plot(outerloop_x_history.times, outerloop_x_history.x, label="x x-only")
    axes[0, 0].plot(outerloop_xy_history.times, outerloop_xy_history.x, label="x x+y")
    axes[0, 0].set_ylabel("x [m]")

    axes[0, 1].plot(outerloop_x_history.times, outerloop_x_history.y, label="y x-only")
    axes[0, 1].plot(outerloop_xy_history.times, outerloop_xy_history.y, label="y x+y")
    axes[0, 1].set_ylabel("y [m]")

    axes[1, 0].plot(outerloop_x_history.times, outerloop_x_history.z, label="z x-only")
    axes[1, 0].plot(outerloop_xy_history.times, outerloop_xy_history.z, label="z x+y")
    axes[1, 0].plot(outerloop_xy_history.times, outerloop_xy_history.z_ref, "--", label="z_ref")
    axes[1, 0].set_ylabel("z [m]")

    axes[1, 1].plot(outerloop_x_history.times, outerloop_x_history.phi, label="phi x-only")
    axes[1, 1].plot(outerloop_xy_history.times, outerloop_xy_history.phi, label="phi x+y")
    axes[1, 1].plot(outerloop_xy_history.times, outerloop_xy_history.phi_ref, "--", label="phi_ref x+y")
    axes[1, 1].set_ylabel("phi [rad]")

    axes[2, 0].plot(outerloop_x_history.times, outerloop_x_history.theta, label="theta x-only")
    axes[2, 0].plot(outerloop_xy_history.times, outerloop_xy_history.theta, label="theta x+y")
    axes[2, 0].plot(outerloop_x_history.times, outerloop_x_history.theta_ref, "--", label="theta_ref x-only")
    axes[2, 0].plot(outerloop_xy_history.times, outerloop_xy_history.theta_ref, "--", label="theta_ref x+y")
    axes[2, 0].set_ylabel("theta [rad]")

    axes[2, 1].plot(outerloop_x_history.times, outerloop_x_history.phi_ref, label="phi_ref x-only")
    axes[2, 1].plot(outerloop_xy_history.times, outerloop_xy_history.phi_ref, label="phi_ref x+y")
    axes[2, 1].plot(outerloop_x_history.times, outerloop_x_history.theta_ref, label="theta_ref x-only")
    axes[2, 1].plot(outerloop_xy_history.times, outerloop_xy_history.theta_ref, label="theta_ref x+y")
    axes[2, 1].set_ylabel("attitude refs [rad]")

    axes[3, 0].plot(outerloop_xy_history.times, outerloop_xy_history.f_des[:, 0], label="f1_des x+y")
    axes[3, 0].plot(outerloop_x_history.times, outerloop_x_history.f_cmd[:, 0], label="f1_cmd x-only")
    axes[3, 0].plot(outerloop_xy_history.times, outerloop_xy_history.f_cmd[:, 0], label="f1_cmd x+y")
    axes[3, 0].plot(outerloop_xy_history.times, outerloop_xy_history.f_actual[:, 0], label="f1_actual x+y")
    axes[3, 0].set_ylabel("motor 1 [N]")

    axes[3, 1].plot(outerloop_x_history.times, outerloop_x_history.lambda_1_hat, label="lambda_1_hat x-only")
    axes[3, 1].plot(outerloop_xy_history.times, outerloop_xy_history.lambda_1_hat, label="lambda_1_hat x+y")
    axes[3, 1].plot(outerloop_xy_history.times, outerloop_xy_history.lambda_values[:, 0], "--", label="lambda_1 true")
    axes[3, 1].set_ylabel("lambda_1")

    axes[4, 0].plot(outerloop_x_history.times, outerloop_x_history.d_theta_hat, label="d_theta_hat x-only")
    axes[4, 0].plot(outerloop_xy_history.times, outerloop_xy_history.d_theta_hat, label="d_theta_hat x+y")
    axes[4, 0].plot(outerloop_xy_history.times, outerloop_xy_history.d_theta_true, "--", label="d_theta_true")
    axes[4, 0].set_ylabel("d_theta [N m]")
    axes[4, 0].set_xlabel("time [s]")

    axes[4, 1].axis("off")

    for row in axes:
        for axis in row:
            if axis.has_data():
                axis.grid(True)
                axis.legend(fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_xy_outerloop_summary_plot(rows: list[dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(13, 14), sharex=True)
    scenario_order = ["fault_only", "fault_plus_pitch_bias", "fault_plus_cg_bias"]
    labels = {
        "estimated_lambda_dtheta_outerloop_x": "outer-loop x",
        "estimated_lambda_dtheta_outerloop_xy": "outer-loop x+y",
    }
    metrics = [
        ("x_rmse", "x RMSE [m]"),
        ("y_rmse", "y RMSE [m]"),
        ("z_rmse", "z RMSE [m]"),
        ("phi_rmse", "phi RMSE [rad]"),
        ("theta_rmse", "theta RMSE [rad]"),
        ("x_final_abs", "final |x| [m]"),
        ("y_final_abs", "final |y| [m]"),
    ]

    def metric_values(metric_name: str, case_name: str) -> list[float]:
        values: list[float] = []
        for scenario_name in scenario_order:
            row = next(
                row
                for row in rows
                if row["scenario_name"] == scenario_name and row["case_name"] == case_name
            )
            values.append(float(row[metric_name]))
        return values

    flat_axes = [axis for row in axes for axis in row]
    for axis, (metric_name, ylabel) in zip(flat_axes, metrics):
        for case_name, label in labels.items():
            axis.plot(scenario_order, metric_values(metric_name, case_name), marker="o", label=label)
        axis.set_ylabel(ylabel)
        axis.grid(True)
        axis.legend()

    flat_axes[0].set_title("x-only vs x+y outer-loop comparison")
    for axis in flat_axes[-2:]:
        axis.set_xlabel("scenario")
    flat_axes[-1].axis("off")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_full_hover_summary_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "scenario_name",
        "case_name",
        "lambda_fault_value",
        "bias_type",
        "x_rmse",
        "y_rmse",
        "z_rmse",
        "phi_rmse",
        "theta_rmse",
        "psi_rmse",
        "x_final_abs",
        "y_final_abs",
        "psi_final_abs_error",
        "max_phi_ref_abs",
        "max_theta_ref_abs",
        "max_tau_psi_des",
        "lambda_hat_rmse",
        "dtheta_hat_rmse",
        "max_f1_cmd",
        "saturation_hit",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_full_hover_run_plot(
    outerloop_xy_history: SimulationHistory,
    full_hover_history: SimulationHistory,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(6, 2, figsize=(14, 20), sharex=True)

    axes[0, 0].plot(outerloop_xy_history.times, outerloop_xy_history.x, label="x x+y")
    axes[0, 0].plot(full_hover_history.times, full_hover_history.x, label="x xyzpsi")
    axes[0, 0].set_ylabel("x [m]")

    axes[0, 1].plot(outerloop_xy_history.times, outerloop_xy_history.y, label="y x+y")
    axes[0, 1].plot(full_hover_history.times, full_hover_history.y, label="y xyzpsi")
    axes[0, 1].set_ylabel("y [m]")

    axes[1, 0].plot(outerloop_xy_history.times, outerloop_xy_history.z, label="z x+y")
    axes[1, 0].plot(full_hover_history.times, full_hover_history.z, label="z xyzpsi")
    axes[1, 0].plot(full_hover_history.times, full_hover_history.z_ref, "--", label="z_ref")
    axes[1, 0].set_ylabel("z [m]")

    axes[1, 1].plot(outerloop_xy_history.times, outerloop_xy_history.phi, label="phi x+y")
    axes[1, 1].plot(full_hover_history.times, full_hover_history.phi, label="phi xyzpsi")
    axes[1, 1].plot(full_hover_history.times, full_hover_history.phi_ref, "--", label="phi_ref")
    axes[1, 1].set_ylabel("phi [rad]")

    axes[2, 0].plot(outerloop_xy_history.times, outerloop_xy_history.theta, label="theta x+y")
    axes[2, 0].plot(full_hover_history.times, full_hover_history.theta, label="theta xyzpsi")
    axes[2, 0].plot(outerloop_xy_history.times, outerloop_xy_history.theta_ref, "--", label="theta_ref x+y")
    axes[2, 0].plot(full_hover_history.times, full_hover_history.theta_ref, "--", label="theta_ref xyzpsi")
    axes[2, 0].set_ylabel("theta [rad]")

    axes[2, 1].plot(outerloop_xy_history.times, outerloop_xy_history.psi, label="psi x+y")
    axes[2, 1].plot(full_hover_history.times, full_hover_history.psi, label="psi xyzpsi")
    axes[2, 1].plot(outerloop_xy_history.times, outerloop_xy_history.psi_ref, "--", label="psi_ref x+y")
    axes[2, 1].plot(full_hover_history.times, full_hover_history.psi_ref, "--", label="psi_ref xyzpsi")
    axes[2, 1].set_ylabel("psi [rad]")

    axes[3, 0].plot(outerloop_xy_history.times, outerloop_xy_history.phi_ref, label="phi_ref x+y")
    axes[3, 0].plot(full_hover_history.times, full_hover_history.phi_ref, label="phi_ref xyzpsi")
    axes[3, 0].plot(outerloop_xy_history.times, outerloop_xy_history.theta_ref, label="theta_ref x+y")
    axes[3, 0].plot(full_hover_history.times, full_hover_history.theta_ref, label="theta_ref xyzpsi")
    axes[3, 0].set_ylabel("attitude refs [rad]")

    axes[3, 1].plot(outerloop_xy_history.times, outerloop_xy_history.tau_des[:, 2], label="tau_psi_des x+y")
    axes[3, 1].plot(full_hover_history.times, full_hover_history.tau_des[:, 2], label="tau_psi_des xyzpsi")
    axes[3, 1].set_ylabel("tau_psi_des [N m]")

    axes[4, 0].plot(full_hover_history.times, full_hover_history.f_des[:, 0], label="f1_des xyzpsi")
    axes[4, 0].plot(outerloop_xy_history.times, outerloop_xy_history.f_cmd[:, 0], label="f1_cmd x+y")
    axes[4, 0].plot(full_hover_history.times, full_hover_history.f_cmd[:, 0], label="f1_cmd xyzpsi")
    axes[4, 0].plot(full_hover_history.times, full_hover_history.f_actual[:, 0], label="f1_actual xyzpsi")
    axes[4, 0].set_ylabel("motor 1 [N]")

    axes[4, 1].plot(outerloop_xy_history.times, outerloop_xy_history.lambda_1_hat, label="lambda_1_hat x+y")
    axes[4, 1].plot(full_hover_history.times, full_hover_history.lambda_1_hat, label="lambda_1_hat xyzpsi")
    axes[4, 1].plot(full_hover_history.times, full_hover_history.lambda_values[:, 0], "--", label="lambda_1 true")
    axes[4, 1].set_ylabel("lambda_1")

    axes[5, 0].plot(outerloop_xy_history.times, outerloop_xy_history.d_theta_hat, label="d_theta_hat x+y")
    axes[5, 0].plot(full_hover_history.times, full_hover_history.d_theta_hat, label="d_theta_hat xyzpsi")
    axes[5, 0].plot(full_hover_history.times, full_hover_history.d_theta_true, "--", label="d_theta_true")
    axes[5, 0].set_ylabel("d_theta [N m]")
    axes[5, 0].set_xlabel("time [s]")

    axes[5, 1].axis("off")

    for row in axes:
        for axis in row:
            if axis.has_data():
                axis.grid(True)
                axis.legend(fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_full_hover_summary_plot(rows: list[dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(13, 14), sharex=True)
    scenario_order = ["fault_only", "fault_plus_pitch_bias", "fault_plus_cg_bias"]
    labels = {
        "estimated_lambda_dtheta_outerloop_xy": "outer-loop x+y",
        "estimated_lambda_dtheta_outerloop_xyzpsi": "full hover xyzpsi",
    }
    metrics = [
        ("x_rmse", "x RMSE [m]"),
        ("y_rmse", "y RMSE [m]"),
        ("z_rmse", "z RMSE [m]"),
        ("psi_rmse", "psi RMSE [rad]"),
        ("x_final_abs", "final |x| [m]"),
        ("y_final_abs", "final |y| [m]"),
        ("psi_final_abs_error", "final |psi-psi_ref| [rad]"),
    ]

    def metric_values(metric_name: str, case_name: str) -> list[float]:
        values: list[float] = []
        for scenario_name in scenario_order:
            row = next(
                row
                for row in rows
                if row["scenario_name"] == scenario_name and row["case_name"] == case_name
            )
            values.append(float(row[metric_name]))
        return values

    flat_axes = [axis for row in axes for axis in row]
    for axis, (metric_name, ylabel) in zip(flat_axes, metrics):
        for case_name, label in labels.items():
            axis.plot(scenario_order, metric_values(metric_name, case_name), marker="o", label=label)
        axis.set_ylabel(ylabel)
        axis.grid(True)
        axis.legend()

    flat_axes[0].set_title("x+y outer-loop vs full xyzpsi hover-hold")
    for axis in flat_axes[-2:]:
        axis.set_xlabel("scenario")
    flat_axes[-1].axis("off")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_hover_mode_summary_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "scenario_name",
        "case_name",
        "lambda_fault_value",
        "bias_type",
        "x_rmse",
        "y_rmse",
        "z_rmse",
        "phi_rmse",
        "theta_rmse",
        "psi_rmse",
        "x_final_abs",
        "y_final_abs",
        "z_final_abs_error",
        "psi_final_abs_error",
        "final_phi_ref",
        "final_theta_ref",
        "max_phi_ref_abs",
        "max_theta_ref_abs",
        "yaw_command_type",
        "max_yaw_command_abs",
        "lambda_hat_rmse",
        "d_theta_hat_rmse",
        "max_f1_cmd",
        "saturation_hit",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_hover_mode_run_plot(
    xy_history: SimulationHistory,
    aggressive_history: SimulationHistory,
    hover_history: SimulationHistory,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(6, 2, figsize=(14, 20), sharex=True)
    histories = [
        (xy_history, "x+y hover"),
        (aggressive_history, "aggressive yaw"),
        (hover_history, "hover-priority yaw"),
    ]

    for history, label in histories:
        axes[0, 0].plot(history.times, history.x, label=label)
        axes[0, 1].plot(history.times, history.y, label=label)
        axes[1, 0].plot(history.times, history.z, label=label)
        axes[1, 1].plot(history.times, history.psi, label=label)
        axes[2, 0].plot(history.times, history.phi, label=f"phi {label}")
        axes[2, 0].plot(history.times, history.theta, "--", label=f"theta {label}")
        axes[2, 1].plot(history.times, history.phi_ref, label=f"phi_ref {label}")
        axes[2, 1].plot(history.times, history.theta_ref, "--", label=f"theta_ref {label}")
        axes[3, 0].plot(history.times, history.psi_ref, label=f"psi_ref {label}")
        axes[3, 1].plot(history.times, history.yaw_command, label=f"{history.yaw_command_label} {label}")
        axes[4, 0].plot(history.times, history.f_cmd[:, 0], label=f"f1_cmd {label}")
        axes[4, 0].plot(history.times, history.f_actual[:, 0], "--", label=f"f1_actual {label}")
        axes[4, 1].plot(history.times, history.lambda_1_hat, label=f"lambda hat {label}")
        axes[5, 0].plot(history.times, history.d_theta_hat, label=f"d_theta_hat {label}")

    axes[1, 0].plot(hover_history.times, hover_history.z_ref, "k--", label="z_ref")
    axes[3, 0].plot(hover_history.times, hover_history.psi_ref, "k--", label="psi_ref target")
    axes[4, 1].plot(hover_history.times, hover_history.d_theta_true, "k--", label="d_theta_true")

    axes[0, 0].set_ylabel("x [m]")
    axes[0, 1].set_ylabel("y [m]")
    axes[1, 0].set_ylabel("z [m]")
    axes[1, 1].set_ylabel("psi [rad]")
    axes[2, 0].set_ylabel("attitude [rad]")
    axes[2, 1].set_ylabel("attitude refs [rad]")
    axes[3, 0].set_ylabel("psi_ref [rad]")
    axes[3, 1].set_ylabel("yaw cmd")
    axes[4, 0].set_ylabel("motor 1 [N]")
    axes[4, 1].set_ylabel("lambda_1_hat")
    axes[5, 0].set_ylabel("d_theta [N m]")
    axes[5, 1].axis("off")

    axes[5, 0].set_xlabel("time [s]")

    for row in axes:
        for axis in row:
            if axis.has_data():
                axis.grid(True)
                axis.legend(fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_hover_mode_summary_plot(rows: list[dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(13, 14), sharex=True)
    scenario_order = ["fault_only", "fault_plus_pitch_bias", "fault_plus_cg_bias"]
    labels = {
        "estimated_lambda_dtheta_outerloop_xy": "x+y hover",
        "estimated_lambda_dtheta_outerloop_xyzpsi": "aggressive yaw",
        "estimated_lambda_dtheta_hover_full": "hover-priority yaw",
    }
    metrics = [
        ("x_rmse", "x RMSE [m]"),
        ("y_rmse", "y RMSE [m]"),
        ("z_rmse", "z RMSE [m]"),
        ("psi_rmse", "psi RMSE [rad]"),
        ("x_final_abs", "final |x| [m]"),
        ("y_final_abs", "final |y| [m]"),
        ("psi_final_abs_error", "final |psi-psi_ref| [rad]"),
    ]

    def metric_values(metric_name: str, case_name: str) -> list[float]:
        values: list[float] = []
        for scenario_name in scenario_order:
            row = next(
                row
                for row in rows
                if row["scenario_name"] == scenario_name and row["case_name"] == case_name
            )
            values.append(float(row[metric_name]))
        return values

    flat_axes = [axis for row in axes for axis in row]
    for axis, (metric_name, ylabel) in zip(flat_axes, metrics):
        for case_name, label in labels.items():
            axis.plot(scenario_order, metric_values(metric_name, case_name), marker="o", label=label)
        axis.set_ylabel(ylabel)
        axis.grid(True)
        axis.legend(fontsize=8)

    flat_axes[0].set_title("Hover-mode comparison under motor-1 fault and pitch bias")
    for axis in flat_axes[-2:]:
        axis.set_xlabel("scenario")
    flat_axes[-1].axis("off")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_hover_robustness_summary_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "study_group",
        "scenario_name",
        "case_name",
        "fault_enabled",
        "lambda_fault_value",
        "bias_type",
        "bias_value",
        "noise_mode",
        "init_group",
        "x_rmse",
        "y_rmse",
        "z_rmse",
        "phi_rmse",
        "theta_rmse",
        "psi_rmse",
        "x_rmse_postfault",
        "y_rmse_postfault",
        "z_rmse_postfault",
        "psi_rmse_postfault",
        "x_final_abs",
        "y_final_abs",
        "z_final_abs_error",
        "psi_final_abs_error",
        "final_phi_ref",
        "final_theta_ref",
        "max_phi_ref_abs",
        "max_theta_ref_abs",
        "yaw_command_type",
        "max_yaw_command_abs",
        "lambda_hat_rmse",
        "lambda_hat_bias",
        "d_theta_hat_rmse",
        "d_theta_hat_bias",
        "max_f1_cmd",
        "saturation_hit",
        "hover_success_flag",
        "yaw_success_flag",
        "estimator_success_flag",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_hover_robustness_fault_sweep_plot(rows: list[dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(5, 1, figsize=(10, 16), sharex=True)
    plot_rows = [row for row in rows if row["study_group"] == "fault_sweep"]
    severities = sorted({float(row["lambda_fault_value"]) for row in plot_rows}, reverse=True)
    metrics = [
        ("z_rmse", "z RMSE [m]"),
        ("psi_rmse", "psi RMSE [rad]"),
        ("x_final_abs", "final |x| [m]"),
        ("y_final_abs", "final |y| [m]"),
        ("lambda_hat_rmse", "lambda_1_hat RMSE"),
    ]

    for axis, (metric_name, ylabel) in zip(axes, metrics):
        values = []
        for severity in severities:
            row = next(row for row in plot_rows if float(row["lambda_fault_value"]) == severity)
            values.append(float(row[metric_name]))
        axis.plot(severities, values, marker="o")
        axis.set_ylabel(ylabel)
        axis.grid(True)

    axes[0].set_title("Hover robustness: motor-1 fault severity sweep")
    axes[-1].set_xlabel("post-fault motor-1 effectiveness")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_hover_robustness_bias_sweep_plot(rows: list[dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(5, 2, figsize=(14, 16), sharex="col")
    family_to_group = {
        "pitch_torque": "pitch_bias_sweep",
        "cg_pitch": "cg_bias_sweep",
    }
    metrics = [
        ("z_rmse", "z RMSE [m]"),
        ("theta_rmse", "theta RMSE [rad]"),
        ("x_final_abs", "final |x| [m]"),
        ("y_final_abs", "final |y| [m]"),
        ("d_theta_hat_rmse", "d_theta_hat RMSE [N m]"),
    ]

    for col_idx, (bias_type, study_group) in enumerate(family_to_group.items()):
        group_rows = [row for row in rows if row["study_group"] == study_group]
        bias_values = sorted(float(row["bias_value"]) for row in group_rows)
        for row_idx, (metric_name, ylabel) in enumerate(metrics):
            axis = axes[row_idx, col_idx]
            values = []
            for bias_value in bias_values:
                row = next(row for row in group_rows if float(row["bias_value"]) == bias_value)
                values.append(float(row[metric_name]))
            axis.plot(bias_values, values, marker="o")
            axis.set_ylabel(ylabel)
            axis.grid(True)
        axes[0, col_idx].set_title(f"{bias_type} bias sweep")

    axes[-1, 0].set_xlabel("pitch torque bias [N m]")
    axes[-1, 1].set_xlabel("CG-style pitch bias coefficient")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_hover_robustness_noise_plot(rows: list[dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(5, 1, figsize=(11, 16), sharex=True)
    plot_rows = [row for row in rows if row["study_group"] == "noise_compare"]
    scenario_order = ["fault_only", "fault_plus_pitch_bias", "fault_plus_cg_bias"]
    metrics = [
        ("x_rmse", "x RMSE [m]"),
        ("y_rmse", "y RMSE [m]"),
        ("z_rmse", "z RMSE [m]"),
        ("psi_rmse", "psi RMSE [rad]"),
        ("lambda_hat_rmse", "lambda_1_hat RMSE"),
    ]
    x_positions = np.arange(len(scenario_order))
    width = 0.35

    for axis, (metric_name, ylabel) in zip(axes, metrics):
        off_values = []
        on_values = []
        for scenario_name in scenario_order:
            off_row = next(
                row for row in plot_rows if row["scenario_name"] == scenario_name and row["noise_mode"] == "off"
            )
            on_row = next(
                row for row in plot_rows if row["scenario_name"] == scenario_name and row["noise_mode"] == "on"
            )
            off_values.append(float(off_row[metric_name]))
            on_values.append(float(on_row[metric_name]))
        axis.bar(x_positions - width / 2.0, off_values, width=width, label="noise off")
        axis.bar(x_positions + width / 2.0, on_values, width=width, label="noise on")
        axis.set_ylabel(ylabel)
        axis.grid(True, axis="y")
        axis.legend(fontsize=8)

    axes[0].set_title("Hover robustness: measurement noise comparison")
    axes[-1].set_xticks(x_positions, scenario_order)
    axes[-1].set_xlabel("scenario")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_hover_robustness_init_plot(rows: list[dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(5, 1, figsize=(11, 16), sharex=True)
    plot_rows = [row for row in rows if row["study_group"] == "init_compare"]
    scenario_order = ["fault_only", "fault_plus_pitch_bias", "fault_plus_cg_bias"]
    metrics = [
        ("x_rmse", "x RMSE [m]"),
        ("y_rmse", "y RMSE [m]"),
        ("z_rmse", "z RMSE [m]"),
        ("psi_rmse", "psi RMSE [rad]"),
        ("lambda_hat_rmse", "lambda_1_hat RMSE"),
    ]
    x_positions = np.arange(len(scenario_order))
    width = 0.35

    for axis, (metric_name, ylabel) in zip(axes, metrics):
        mild_values = []
        perturbed_values = []
        for scenario_name in scenario_order:
            mild_row = next(
                row for row in plot_rows if row["scenario_name"] == scenario_name and row["init_group"] == "mild"
            )
            perturbed_row = next(
                row
                for row in plot_rows
                if row["scenario_name"] == scenario_name and row["init_group"] == "perturbed"
            )
            mild_values.append(float(mild_row[metric_name]))
            perturbed_values.append(float(perturbed_row[metric_name]))
        axis.bar(x_positions - width / 2.0, mild_values, width=width, label="mild init")
        axis.bar(x_positions + width / 2.0, perturbed_values, width=width, label="perturbed init")
        axis.set_ylabel(ylabel)
        axis.grid(True, axis="y")
        axis.legend(fontsize=8)

    axes[0].set_title("Hover robustness: initial-condition sensitivity")
    axes[-1].set_xticks(x_positions, scenario_order)
    axes[-1].set_xlabel("scenario")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_multi_motor_experiment_summary_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_name",
        "number_of_faulty_motors",
        "faulty_motor_set",
        "lambda_fault",
        "motor1_in_fault_set",
        "lambda_hat_scope",
        "x_rmse",
        "y_rmse",
        "z_rmse",
        "phi_rmse",
        "theta_rmse",
        "psi_rmse",
        "x_final_abs",
        "y_final_abs",
        "final_position_error",
        "z_final_abs_error",
        "psi_final_abs_error",
        "max_f1_cmd",
        "max_f2_cmd",
        "max_f3_cmd",
        "max_f4_cmd",
        "lambda_hat_rmse",
        "d_theta_hat_rmse",
        "saturation_hit",
        "hover_success_flag",
        "yaw_success_flag",
        "estimator_success_flag",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_multi_motor_single_fault_plot(rows: list[dict[str, object]], output_path: Path) -> None:
    single_rows = sorted(
        [row for row in rows if int(row["number_of_faulty_motors"]) == 1],
        key=lambda row: str(row["faulty_motor_set"]),
    )
    label_order = [str(row["case_name"]) for row in single_rows]
    metrics = [
        ("z_rmse", "z RMSE [m]"),
        ("psi_rmse", "psi RMSE [rad]"),
        ("x_final_abs", "final |x| [m]"),
        ("y_final_abs", "final |y| [m]"),
        ("theta_rmse", "theta RMSE [rad]"),
        ("phi_rmse", "phi RMSE [rad]"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(13, 12))

    for axis, (metric_name, ylabel) in zip(axes.flatten(), metrics):
        values = [float(row[metric_name]) for row in single_rows]
        axis.bar(label_order, values)
        axis.set_ylabel(ylabel)
        axis.grid(True, axis="y")

    axes[0, 0].set_title("Single-motor fault comparison")
    for axis in axes[-1]:
        axis.set_xlabel("faulted motor")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_multi_motor_combo_summary_plot(rows: list[dict[str, object]], output_path: Path) -> None:
    sorted_rows = sorted(
        rows,
        key=lambda row: (int(row["number_of_faulty_motors"]), str(row["faulty_motor_set"])),
    )
    combo_labels = [str(row["faulty_motor_set"]) for row in sorted_rows]
    z_rmse_values = [float(row["z_rmse"]) for row in sorted_rows]
    final_position_values = [float(row["final_position_error"]) for row in sorted_rows]

    fig, axes = plt.subplots(3, 1, figsize=(16, 13), sharex=False)
    axes[0].bar(combo_labels, z_rmse_values)
    axes[0].set_ylabel("z RMSE [m]")
    axes[0].set_title("Multi-motor fault combinations")
    axes[0].grid(True, axis="y")

    axes[1].bar(combo_labels, final_position_values)
    axes[1].set_ylabel("final position error [m]")
    axes[1].grid(True, axis="y")

    fault_counts = [1, 2, 3, 4]
    hover_success_rates = []
    yaw_success_rates = []
    for fault_count in fault_counts:
        count_rows = [row for row in sorted_rows if int(row["number_of_faulty_motors"]) == fault_count]
        hover_success_rates.append(
            float(sum(row["hover_success_flag"] is True or row["hover_success_flag"] == "True" for row in count_rows))
            / max(len(count_rows), 1)
        )
        yaw_success_rates.append(
            float(sum(row["yaw_success_flag"] is True or row["yaw_success_flag"] == "True" for row in count_rows))
            / max(len(count_rows), 1)
        )

    x_positions = np.arange(len(fault_counts))
    width = 0.35
    axes[2].bar(x_positions - width / 2.0, hover_success_rates, width=width, label="hover success rate")
    axes[2].bar(x_positions + width / 2.0, yaw_success_rates, width=width, label="yaw success rate")
    axes[2].set_xticks(x_positions, [str(count) for count in fault_counts])
    axes[2].set_xlabel("number of faulty motors")
    axes[2].set_ylabel("success rate")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].grid(True, axis="y")
    axes[2].legend()

    for axis in axes[:2]:
        axis.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_pitch_pair_summary_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "scenario_name",
        "controller_name",
        "faulty_motor_set",
        "lambda_1_true",
        "lambda_3_true",
        "healthy_side_name",
        "healthy_side_drift_metric",
        "z_rmse",
        "psi_rmse",
        "phi_rmse",
        "theta_rmse",
        "x_final_abs",
        "y_final_abs",
        "z_final_abs_error",
        "psi_final_abs_error",
        "lambda_hat_rmse",
        "lambda_hat_bias",
        "lambda_3_hat_rmse",
        "lambda_3_hat_bias",
        "d_theta_hat_rmse",
        "d_theta_hat_bias",
        "max_f1_cmd",
        "max_f3_cmd",
        "saturation_hit",
        "hover_success_flag",
        "yaw_success_flag",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_pitch_pair_run_plot(history: SimulationHistory, output_path: Path) -> None:
    fig, axes = plt.subplots(5, 2, figsize=(14, 16), sharex=True)

    axes[0, 0].plot(history.times, history.x, label="x")
    axes[0, 1].plot(history.times, history.y, label="y")
    axes[1, 0].plot(history.times, history.z, label="z")
    axes[1, 0].plot(history.times, history.z_ref, "k--", label="z_ref")
    axes[1, 1].plot(history.times, history.theta, label="theta")
    axes[2, 0].plot(history.times, history.psi, label="psi")
    axes[2, 0].plot(history.times, history.psi_ref, "k--", label="psi_ref")
    axes[2, 1].plot(history.times, history.lambda_values[:, 0], "k--", label="lambda_1 true")
    axes[2, 1].plot(history.times, history.lambda_1_hat, label="lambda_1_hat")
    axes[2, 1].plot(history.times, history.lambda_values[:, 2], "k:", label="lambda_3 true")
    axes[2, 1].plot(history.times, history.lambda_3_hat, label="lambda_3_hat")
    axes[3, 0].plot(history.times, history.d_theta_true, "k--", label="d_theta true")
    axes[3, 0].plot(history.times, history.d_theta_hat, label="d_theta_hat")
    axes[3, 1].plot(history.times, history.f_cmd[:, 0], label="f1_cmd")
    axes[3, 1].plot(history.times, history.f_actual[:, 0], "--", label="f1_actual")
    axes[4, 0].plot(history.times, history.f_cmd[:, 2], label="f3_cmd")
    axes[4, 0].plot(history.times, history.f_actual[:, 2], "--", label="f3_actual")
    axes[4, 1].plot(history.times, history.yaw_command, label=history.yaw_command_label)

    axes[0, 0].set_ylabel("x [m]")
    axes[0, 1].set_ylabel("y [m]")
    axes[1, 0].set_ylabel("z [m]")
    axes[1, 1].set_ylabel("theta [rad]")
    axes[2, 0].set_ylabel("psi [rad]")
    axes[2, 1].set_ylabel("lambda hat")
    axes[3, 0].set_ylabel("d_theta [N m]")
    axes[3, 1].set_ylabel("motor 1 [N]")
    axes[4, 0].set_ylabel("motor 3 [N]")
    axes[4, 1].set_ylabel("yaw cmd")
    axes[4, 0].set_xlabel("time [s]")
    axes[4, 1].set_xlabel("time [s]")

    for row in axes:
        for axis in row:
            axis.grid(True)
            axis.legend(fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_pitch_pair_refined_comparison_plot(rows: list[dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(7, 1, figsize=(12, 22), sharex=True)
    scenario_order = ["fault_m1", "fault_m3", "fault_m1_m3"]
    labels = {
        "estimated_lambda13_dtheta_hover_full": "previous pitch-pair",
        "estimated_lambda13_dtheta_hover_full_refined": "refined pitch-pair",
    }
    metrics = [
        ("lambda_hat_rmse", "lambda_1 RMSE"),
        ("lambda_3_hat_rmse", "lambda_3 RMSE"),
        ("healthy_side_drift_metric", "healthy-side drift"),
        ("z_rmse", "z RMSE [m]"),
        ("theta_rmse", "theta RMSE [rad]"),
        ("x_final_abs", "final |x| [m]"),
    ]

    for axis, (metric_name, ylabel) in zip(axes[:6], metrics):
        for controller_name, label in labels.items():
            values = []
            for scenario_name in scenario_order:
                row = next(
                    row
                    for row in rows
                    if row["scenario_name"] == scenario_name and row["controller_name"] == controller_name
                )
                values.append(float(row[metric_name]))
            axis.plot(scenario_order, values, marker="o", label=label)
        axis.set_ylabel(ylabel)
        axis.grid(True)
        axis.legend(fontsize=8)

    x_positions = np.arange(len(scenario_order))
    width = 0.35
    prev_success = []
    refined_success = []
    for scenario_name in scenario_order:
        prev_row = next(
            row
            for row in rows
            if row["scenario_name"] == scenario_name
            and row["controller_name"] == "estimated_lambda13_dtheta_hover_full"
        )
        refined_row = next(
            row
            for row in rows
            if row["scenario_name"] == scenario_name
            and row["controller_name"] == "estimated_lambda13_dtheta_hover_full_refined"
        )
        prev_success.append(float(bool(prev_row["hover_success_flag"] == "True" or prev_row["hover_success_flag"] is True)))
        refined_success.append(
            float(bool(refined_row["hover_success_flag"] == "True" or refined_row["hover_success_flag"] is True))
        )
    axes[6].bar(x_positions - width / 2.0, prev_success, width=width, label="previous pitch-pair")
    axes[6].bar(x_positions + width / 2.0, refined_success, width=width, label="refined pitch-pair")
    axes[6].set_xticks(x_positions, scenario_order)
    axes[6].set_ylabel("hover success")
    axes[6].set_ylim(0.0, 1.05)
    axes[6].grid(True, axis="y")
    axes[6].legend(fontsize=8)

    axes[-1].set_xlabel("scenario")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_roll_pair_summary_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "scenario_name",
        "controller_name",
        "faulty_motor_set",
        "lambda_2_true",
        "lambda_4_true",
        "healthy_side_name",
        "healthy_side_drift_metric",
        "z_rmse",
        "psi_rmse",
        "phi_rmse",
        "theta_rmse",
        "x_final_abs",
        "y_final_abs",
        "z_final_abs_error",
        "psi_final_abs_error",
        "lambda_2_hat_rmse",
        "lambda_2_hat_bias",
        "lambda_4_hat_rmse",
        "lambda_4_hat_bias",
        "d_phi_hat_rmse",
        "d_phi_hat_bias",
        "max_f2_cmd",
        "max_f4_cmd",
        "saturation_hit",
        "hover_success_flag",
        "yaw_success_flag",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_roll_pair_run_plot(history: SimulationHistory, output_path: Path) -> None:
    fig, axes = plt.subplots(5, 2, figsize=(14, 16), sharex=True)

    axes[0, 0].plot(history.times, history.x, label="x")
    axes[0, 1].plot(history.times, history.y, label="y")
    axes[1, 0].plot(history.times, history.z, label="z")
    axes[1, 0].plot(history.times, history.z_ref, "k--", label="z_ref")
    axes[1, 1].plot(history.times, history.phi, label="phi")
    axes[2, 0].plot(history.times, history.psi, label="psi")
    axes[2, 0].plot(history.times, history.psi_ref, "k--", label="psi_ref")
    axes[2, 1].plot(history.times, history.lambda_values[:, 1], "k--", label="lambda_2 true")
    axes[2, 1].plot(history.times, history.lambda_2_hat, label="lambda_2_hat")
    axes[2, 1].plot(history.times, history.lambda_values[:, 3], "k:", label="lambda_4 true")
    axes[2, 1].plot(history.times, history.lambda_4_hat, label="lambda_4_hat")
    axes[3, 0].plot(history.times, history.d_phi_true, "k--", label="d_phi true")
    axes[3, 0].plot(history.times, history.d_phi_hat, label="d_phi_hat")
    axes[3, 1].plot(history.times, history.f_cmd[:, 1], label="f2_cmd")
    axes[3, 1].plot(history.times, history.f_actual[:, 1], "--", label="f2_actual")
    axes[4, 0].plot(history.times, history.f_cmd[:, 3], label="f4_cmd")
    axes[4, 0].plot(history.times, history.f_actual[:, 3], "--", label="f4_actual")
    axes[4, 1].plot(history.times, history.yaw_command, label=history.yaw_command_label)

    axes[0, 0].set_ylabel("x [m]")
    axes[0, 1].set_ylabel("y [m]")
    axes[1, 0].set_ylabel("z [m]")
    axes[1, 1].set_ylabel("phi [rad]")
    axes[2, 0].set_ylabel("psi [rad]")
    axes[2, 1].set_ylabel("lambda hat")
    axes[3, 0].set_ylabel("d_phi [N m]")
    axes[3, 1].set_ylabel("motor 2 [N]")
    axes[4, 0].set_ylabel("motor 4 [N]")
    axes[4, 1].set_ylabel("yaw cmd")
    axes[4, 0].set_xlabel("time [s]")
    axes[4, 1].set_xlabel("time [s]")

    for row in axes:
        for axis in row:
            axis.grid(True)
            axis.legend(fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_roll_pair_comparison_plot(rows: list[dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(7, 1, figsize=(12, 22), sharex=True)
    scenario_order = ["fault_m2", "fault_m4", "fault_m2_m4"]
    labels = {
        "estimated_lambda_dtheta_hover_full": "motor-1-specific",
        "estimated_lambda24_dphi_hover_full": "roll-pair",
    }
    metrics = [
        ("lambda_2_hat_rmse", "lambda_2 RMSE"),
        ("lambda_4_hat_rmse", "lambda_4 RMSE"),
        ("healthy_side_drift_metric", "healthy-side drift"),
        ("z_rmse", "z RMSE [m]"),
        ("phi_rmse", "phi RMSE [rad]"),
        ("y_final_abs", "final |y| [m]"),
    ]

    for axis, (metric_name, ylabel) in zip(axes[:6], metrics):
        for controller_name, label in labels.items():
            values = [
                float(
                    next(
                        row[metric_name]
                        for row in rows
                        if row["scenario_name"] == scenario_name and row["controller_name"] == controller_name
                    )
                )
                for scenario_name in scenario_order
            ]
            axis.plot(scenario_order, values, marker="o", label=label)
        axis.set_ylabel(ylabel)
        axis.grid(True)
        axis.legend(fontsize=8)

    x_positions = np.arange(len(scenario_order))
    width = 0.35
    old_success = []
    new_success = []
    for scenario_name in scenario_order:
        old_row = next(
            row
            for row in rows
            if row["scenario_name"] == scenario_name
            and row["controller_name"] == "estimated_lambda_dtheta_hover_full"
        )
        new_row = next(
            row
            for row in rows
            if row["scenario_name"] == scenario_name
            and row["controller_name"] == "estimated_lambda24_dphi_hover_full"
        )
        old_success.append(float(bool(old_row["hover_success_flag"] == "True" or old_row["hover_success_flag"] is True)))
        new_success.append(float(bool(new_row["hover_success_flag"] == "True" or new_row["hover_success_flag"] is True)))
    axes[6].bar(x_positions - width / 2.0, old_success, width=width, label="motor-1-specific")
    axes[6].bar(x_positions + width / 2.0, new_success, width=width, label="roll-pair")
    axes[6].set_xticks(x_positions, scenario_order)
    axes[6].set_ylabel("hover success")
    axes[6].set_ylim(0.0, 1.05)
    axes[6].grid(True, axis="y")
    axes[6].legend(fontsize=8)

    axes[-1].set_xlabel("scenario")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_pairblock_full_summary_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "scenario_name",
        "controller_name",
        "faulty_motor_set",
        "lambda_1_true",
        "lambda_2_true",
        "lambda_3_true",
        "lambda_4_true",
        "pitch_healthy_side_drift",
        "roll_healthy_side_drift",
        "z_rmse",
        "psi_rmse",
        "phi_rmse",
        "theta_rmse",
        "x_final_abs",
        "y_final_abs",
        "z_final_abs_error",
        "psi_final_abs_error",
        "lambda_hat_rmse",
        "lambda_hat_bias",
        "lambda_2_hat_rmse",
        "lambda_2_hat_bias",
        "lambda_3_hat_rmse",
        "lambda_3_hat_bias",
        "lambda_4_hat_rmse",
        "lambda_4_hat_bias",
        "d_phi_hat_rmse",
        "d_phi_hat_bias",
        "d_theta_hat_rmse",
        "d_theta_hat_bias",
        "max_f1_cmd",
        "max_f2_cmd",
        "max_f3_cmd",
        "max_f4_cmd",
        "saturation_hit",
        "hover_success_flag",
        "yaw_success_flag",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_pairblock_full_run_plot(history: SimulationHistory, output_path: Path) -> None:
    fig, axes = plt.subplots(6, 2, figsize=(15, 19), sharex=True)

    axes[0, 0].plot(history.times, history.x, label="x")
    axes[0, 1].plot(history.times, history.y, label="y")
    axes[1, 0].plot(history.times, history.z, label="z")
    axes[1, 0].plot(history.times, history.z_ref, "k--", label="z_ref")
    axes[1, 1].plot(history.times, history.phi, label="phi")
    axes[1, 1].plot(history.times, history.theta, label="theta")
    axes[2, 0].plot(history.times, history.psi, label="psi")
    axes[2, 0].plot(history.times, history.psi_ref, "k--", label="psi_ref")
    axes[2, 1].plot(history.times, history.lambda_values[:, 0], "k--", alpha=0.4, label="lambda_1 true")
    axes[2, 1].plot(history.times, history.lambda_1_hat, label="lambda_1_hat")
    axes[2, 1].plot(history.times, history.lambda_values[:, 1], "k:", alpha=0.4, label="lambda_2 true")
    axes[2, 1].plot(history.times, history.lambda_2_hat, label="lambda_2_hat")
    axes[3, 0].plot(history.times, history.lambda_values[:, 2], "k--", alpha=0.4, label="lambda_3 true")
    axes[3, 0].plot(history.times, history.lambda_3_hat, label="lambda_3_hat")
    axes[3, 0].plot(history.times, history.lambda_values[:, 3], "k:", alpha=0.4, label="lambda_4 true")
    axes[3, 0].plot(history.times, history.lambda_4_hat, label="lambda_4_hat")
    axes[3, 1].plot(history.times, history.d_phi_hat, label="d_phi_hat")
    axes[3, 1].plot(history.times, history.d_theta_hat, label="d_theta_hat")
    axes[4, 0].plot(history.times, history.f_cmd[:, 0], label="f1_cmd")
    axes[4, 0].plot(history.times, history.f_actual[:, 0], "--", label="f1_actual")
    axes[4, 0].plot(history.times, history.f_cmd[:, 1], label="f2_cmd")
    axes[4, 0].plot(history.times, history.f_actual[:, 1], "--", label="f2_actual")
    axes[4, 1].plot(history.times, history.f_cmd[:, 2], label="f3_cmd")
    axes[4, 1].plot(history.times, history.f_actual[:, 2], "--", label="f3_actual")
    axes[4, 1].plot(history.times, history.f_cmd[:, 3], label="f4_cmd")
    axes[4, 1].plot(history.times, history.f_actual[:, 3], "--", label="f4_actual")
    axes[5, 0].plot(history.times, history.phi_ref, label="phi_ref")
    axes[5, 0].plot(history.times, history.theta_ref, label="theta_ref")
    axes[5, 1].plot(history.times, history.yaw_command, label=history.yaw_command_label)

    axes[0, 0].set_ylabel("x [m]")
    axes[0, 1].set_ylabel("y [m]")
    axes[1, 0].set_ylabel("z [m]")
    axes[1, 1].set_ylabel("attitude [rad]")
    axes[2, 0].set_ylabel("psi [rad]")
    axes[2, 1].set_ylabel("lambda 1/2")
    axes[3, 0].set_ylabel("lambda 3/4")
    axes[3, 1].set_ylabel("bias [N m]")
    axes[4, 0].set_ylabel("motor 1/2 [N]")
    axes[4, 1].set_ylabel("motor 3/4 [N]")
    axes[5, 0].set_ylabel("refs [rad]")
    axes[5, 1].set_ylabel("yaw cmd")
    axes[5, 0].set_xlabel("time [s]")
    axes[5, 1].set_xlabel("time [s]")

    for row in axes:
        for axis in row:
            axis.grid(True)
            axis.legend(fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_pairblock_full_comparison_plot(rows: list[dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=True)
    scenario_order = [
        "fault_m1",
        "fault_m2",
        "fault_m3",
        "fault_m4",
        "fault_m1_m3",
        "fault_m2_m4",
        "fault_m1_m2",
    ]
    labels = {
        "estimated_lambda13_dtheta_hover_full_refined": "pitch-pair",
        "estimated_lambda24_dphi_hover_full": "roll-pair",
        "estimated_lambda1234_dphidtheta_hover_full": "pair-block",
    }
    metrics = [
        ("z_rmse", "z RMSE [m]"),
        ("x_final_abs", "final |x| [m]"),
        ("y_final_abs", "final |y| [m]"),
    ]

    for axis, (metric_name, ylabel) in zip(axes[:3], metrics):
        for controller_name, label in labels.items():
            values = [
                float(
                    next(
                        row[metric_name]
                        for row in rows
                        if row["scenario_name"] == scenario_name and row["controller_name"] == controller_name
                    )
                )
                for scenario_name in scenario_order
            ]
            axis.plot(scenario_order, values, marker="o", label=label)
        axis.set_ylabel(ylabel)
        axis.grid(True)
        axis.legend(fontsize=8)

    x_positions = np.arange(len(scenario_order))
    width = 0.25
    for offset_idx, controller_name in enumerate(labels):
        success_values = []
        for scenario_name in scenario_order:
            row = next(
                row
                for row in rows
                if row["scenario_name"] == scenario_name and row["controller_name"] == controller_name
            )
            success_values.append(float(bool(row["hover_success_flag"] == "True" or row["hover_success_flag"] is True)))
        axes[3].bar(
            x_positions + (offset_idx - 1) * width,
            success_values,
            width=width,
            label=labels[controller_name],
        )
    axes[3].set_xticks(x_positions, scenario_order)
    axes[3].set_ylabel("hover success")
    axes[3].set_ylim(0.0, 1.05)
    axes[3].grid(True, axis="y")
    axes[3].legend(fontsize=8)

    axes[-1].set_xlabel("scenario")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_pairblock_refined_comparison_plot(rows: list[dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(5, 1, figsize=(14, 18), sharex=True)
    scenario_order = [
        "fault_m1",
        "fault_m2",
        "fault_m3",
        "fault_m4",
        "fault_m1_m3",
        "fault_m2_m4",
        "fault_m1_m2",
    ]
    labels = {
        "estimated_lambda1234_dphidtheta_hover_full": "pair-block current",
        "estimated_lambda1234_dphidtheta_hover_full_refined": "pair-block refined",
    }
    metrics = [
        ("z_rmse", "z RMSE [m]"),
        ("x_final_abs", "final |x| [m]"),
        ("y_final_abs", "final |y| [m]"),
    ]

    for axis, (metric_name, ylabel) in zip(axes[:3], metrics):
        for controller_name, label in labels.items():
            values = [
                float(
                    next(
                        row[metric_name]
                        for row in rows
                        if row["scenario_name"] == scenario_name and row["controller_name"] == controller_name
                    )
                )
                for scenario_name in scenario_order
            ]
            axis.plot(scenario_order, values, marker="o", label=label)
        axis.set_ylabel(ylabel)
        axis.grid(True)
        axis.legend(fontsize=8)

    for controller_name, label in labels.items():
        values = []
        for scenario_name in scenario_order:
            row = next(
                row
                for row in rows
                if row["scenario_name"] == scenario_name and row["controller_name"] == controller_name
            )
            drift_value = max(
                0.0 if math.isnan(float(row["pitch_healthy_side_drift"])) else float(row["pitch_healthy_side_drift"]),
                0.0 if math.isnan(float(row["roll_healthy_side_drift"])) else float(row["roll_healthy_side_drift"]),
            )
            values.append(drift_value)
        axes[3].plot(scenario_order, values, marker="o", label=label)
    axes[3].set_ylabel("healthy opposite drift")
    axes[3].grid(True)
    axes[3].legend(fontsize=8)

    x_positions = np.arange(len(scenario_order))
    width = 0.35
    current_success = []
    refined_success = []
    for scenario_name in scenario_order:
        current_row = next(
            row
            for row in rows
            if row["scenario_name"] == scenario_name
            and row["controller_name"] == "estimated_lambda1234_dphidtheta_hover_full"
        )
        refined_row = next(
            row
            for row in rows
            if row["scenario_name"] == scenario_name
            and row["controller_name"] == "estimated_lambda1234_dphidtheta_hover_full_refined"
        )
        current_success.append(
            float(bool(current_row["hover_success_flag"] == "True" or current_row["hover_success_flag"] is True))
        )
        refined_success.append(
            float(bool(refined_row["hover_success_flag"] == "True" or refined_row["hover_success_flag"] is True))
        )
    axes[4].bar(x_positions - width / 2.0, current_success, width=width, label="current")
    axes[4].bar(x_positions + width / 2.0, refined_success, width=width, label="refined")
    axes[4].set_xticks(x_positions, scenario_order)
    axes[4].set_ylabel("hover success")
    axes[4].set_ylim(0.0, 1.05)
    axes[4].grid(True, axis="y")
    axes[4].legend(fontsize=8)

    axes[-1].set_xlabel("scenario")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_pairblock_symmetric_comparison_plot(rows: list[dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(6, 1, figsize=(14, 20), sharex=True)
    scenario_order = [
        "fault_m1",
        "fault_m2",
        "fault_m3",
        "fault_m4",
        "fault_m1_m3",
        "fault_m2_m4",
        "fault_m1_m2",
    ]
    labels = {
        "estimated_lambda1234_dphidtheta_hover_full": "pair-block current",
        "estimated_lambda1234_dphidtheta_hover_full_symmetric": "pair-block symmetric",
    }
    metrics = [
        ("z_rmse", "z RMSE [m]"),
        ("x_final_abs", "final |x| [m]"),
        ("y_final_abs", "final |y| [m]"),
    ]

    for axis, (metric_name, ylabel) in zip(axes[:3], metrics):
        for controller_name, label in labels.items():
            values = [
                float(
                    next(
                        row[metric_name]
                        for row in rows
                        if row["scenario_name"] == scenario_name and row["controller_name"] == controller_name
                    )
                )
                for scenario_name in scenario_order
            ]
            axis.plot(scenario_order, values, marker="o", label=label)
        axis.set_ylabel(ylabel)
        axis.grid(True)
        axis.legend(fontsize=8)

    for controller_name, label in labels.items():
        roll_values = []
        pitch_values = []
        for scenario_name in scenario_order:
            row = next(
                row
                for row in rows
                if row["scenario_name"] == scenario_name and row["controller_name"] == controller_name
            )
            roll_values.append(
                0.0 if math.isnan(float(row["roll_healthy_side_drift"])) else float(row["roll_healthy_side_drift"])
            )
            pitch_values.append(
                0.0 if math.isnan(float(row["pitch_healthy_side_drift"])) else float(row["pitch_healthy_side_drift"])
            )
        axes[3].plot(scenario_order, roll_values, marker="o", label=label)
        axes[4].plot(scenario_order, pitch_values, marker="o", label=label)
    axes[3].set_ylabel("healthy roll drift")
    axes[3].grid(True)
    axes[3].legend(fontsize=8)
    axes[4].set_ylabel("healthy pitch drift")
    axes[4].grid(True)
    axes[4].legend(fontsize=8)

    x_positions = np.arange(len(scenario_order))
    width = 0.35
    current_success = []
    symmetric_success = []
    for scenario_name in scenario_order:
        current_row = next(
            row
            for row in rows
            if row["scenario_name"] == scenario_name
            and row["controller_name"] == "estimated_lambda1234_dphidtheta_hover_full"
        )
        symmetric_row = next(
            row
            for row in rows
            if row["scenario_name"] == scenario_name
            and row["controller_name"] == "estimated_lambda1234_dphidtheta_hover_full_symmetric"
        )
        current_success.append(float(bool(current_row["hover_success_flag"] == "True" or current_row["hover_success_flag"] is True)))
        symmetric_success.append(
            float(bool(symmetric_row["hover_success_flag"] == "True" or symmetric_row["hover_success_flag"] is True))
        )
    axes[5].bar(x_positions - width / 2.0, current_success, width=width, label="pair-block current")
    axes[5].bar(x_positions + width / 2.0, symmetric_success, width=width, label="pair-block symmetric")
    axes[5].set_xticks(x_positions, scenario_order)
    axes[5].set_ylabel("hover success")
    axes[5].set_ylim(0.0, 1.05)
    axes[5].grid(True, axis="y")
    axes[5].legend(fontsize=8)

    axes[-1].set_xlabel("scenario")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_pitch_pair_comparison_plot(rows: list[dict[str, object]], output_path: Path) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(11, 14), sharex=True)
    scenario_order = ["fault_m1", "fault_m3", "fault_m1_m3"]
    labels = {
        "estimated_lambda_dtheta_hover_full": "motor-1-specific",
        "estimated_lambda13_dtheta_hover_full": "pitch-pair",
    }
    metrics = [
        ("z_rmse", "z RMSE [m]"),
        ("theta_rmse", "theta RMSE [rad]"),
        ("x_final_abs", "final |x| [m]"),
    ]

    for axis, (metric_name, ylabel) in zip(axes[:3], metrics):
        for controller_name, label in labels.items():
            values = [
                float(
                    next(
                        row[metric_name]
                        for row in rows
                        if row["scenario_name"] == scenario_name and row["controller_name"] == controller_name
                    )
                )
                for scenario_name in scenario_order
            ]
            axis.plot(scenario_order, values, marker="o", label=label)
        axis.set_ylabel(ylabel)
        axis.grid(True)
        axis.legend(fontsize=8)

    x_positions = np.arange(len(scenario_order))
    width = 0.35
    old_success = []
    new_success = []
    for scenario_name in scenario_order:
        old_row = next(
            row
            for row in rows
            if row["scenario_name"] == scenario_name
            and row["controller_name"] == "estimated_lambda_dtheta_hover_full"
        )
        new_row = next(
            row
            for row in rows
            if row["scenario_name"] == scenario_name
            and row["controller_name"] == "estimated_lambda13_dtheta_hover_full"
        )
        old_success.append(float(bool(old_row["hover_success_flag"] == "True" or old_row["hover_success_flag"] is True)))
        new_success.append(float(bool(new_row["hover_success_flag"] == "True" or new_row["hover_success_flag"] is True)))
    axes[3].bar(x_positions - width / 2.0, old_success, width=width, label="motor-1-specific")
    axes[3].bar(x_positions + width / 2.0, new_success, width=width, label="pitch-pair")
    axes[3].set_xticks(x_positions, scenario_order)
    axes[3].set_ylabel("hover success")
    axes[3].set_ylim(0.0, 1.05)
    axes[3].grid(True, axis="y")
    axes[3].legend(fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_simulation(duration_s: float = 6.0) -> Path:
    params = Quad3DParams()
    lambda_floor = 0.2
    diagnostic_tau_theta_disturbance = 0.01
    diagnostic_k_cg_pitch = 0.002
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
    controller = Quad3DController(params=params, gains=gains)

    baseline = simulate_case(
        case_name="baseline_fault_unaware",
        controller=controller,
        params=params,
        duration_s=duration_s,
        compensation_mode="baseline",
        lambda_floor=lambda_floor,
        fault_severity=0.6,
        use_measurement_noise=False,
        random_seed=0,
        verbose=True,
        fault_enabled=True,
    )
    oracle = simulate_case(
        case_name="oracle_fault_compensation",
        controller=controller,
        params=params,
        duration_s=duration_s,
        compensation_mode="oracle",
        lambda_floor=lambda_floor,
        fault_severity=0.6,
        use_measurement_noise=False,
        random_seed=0,
        verbose=True,
        fault_enabled=True,
    )
    estimated_z_only = simulate_case(
        case_name="estimated_z_only",
        controller=controller,
        params=params,
        duration_s=duration_s,
        compensation_mode="estimated_z_only",
        lambda_floor=lambda_floor,
        fault_severity=0.6,
        use_measurement_noise=False,
        random_seed=0,
        verbose=True,
        fault_enabled=True,
    )
    estimated_z_theta = simulate_case(
        case_name="estimated_z_theta",
        controller=controller,
        params=params,
        duration_s=duration_s,
        compensation_mode="estimated_z_theta",
        lambda_floor=lambda_floor,
        fault_severity=0.6,
        use_measurement_noise=False,
        random_seed=0,
        verbose=True,
        fault_enabled=True,
    )
    estimated_lambda_dtheta_basic = simulate_case(
        case_name="estimated_lambda_dtheta_basic",
        controller=controller,
        params=params,
        duration_s=duration_s,
        compensation_mode="estimated_lambda_dtheta_basic",
        lambda_floor=lambda_floor,
        fault_severity=0.6,
        use_measurement_noise=False,
        random_seed=0,
        verbose=True,
        fault_enabled=True,
    )
    estimated_lambda_dtheta_refined = simulate_case(
        case_name="estimated_lambda_dtheta_refined",
        controller=controller,
        params=params,
        duration_s=duration_s,
        compensation_mode="estimated_lambda_dtheta_refined",
        lambda_floor=lambda_floor,
        fault_severity=0.6,
        use_measurement_noise=False,
        random_seed=0,
        verbose=True,
        fault_enabled=True,
    )
    estimated_lambda_dtheta_outerloop_x = simulate_case(
        case_name="estimated_lambda_dtheta_outerloop_x",
        controller=controller,
        params=params,
        duration_s=duration_s,
        compensation_mode="estimated_lambda_dtheta_outerloop_x",
        lambda_floor=lambda_floor,
        fault_severity=0.6,
        use_measurement_noise=False,
        random_seed=0,
        verbose=True,
        fault_enabled=True,
    )
    estimated_lambda_dtheta_outerloop_xy = simulate_case(
        case_name="estimated_lambda_dtheta_outerloop_xy",
        controller=controller,
        params=params,
        duration_s=duration_s,
        compensation_mode="estimated_lambda_dtheta_outerloop_xy",
        lambda_floor=lambda_floor,
        fault_severity=0.6,
        use_measurement_noise=False,
        random_seed=0,
        verbose=True,
        fault_enabled=True,
    )
    estimated_lambda_dtheta_outerloop_xyzpsi = simulate_case(
        case_name="estimated_lambda_dtheta_outerloop_xyzpsi",
        controller=controller,
        params=params,
        duration_s=duration_s,
        compensation_mode="estimated_lambda_dtheta_outerloop_xyzpsi",
        lambda_floor=lambda_floor,
        fault_severity=0.6,
        use_measurement_noise=False,
        random_seed=0,
        verbose=True,
        fault_enabled=True,
        initial_psi=0.0,
    )

    output_path = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_estimated_comp_run.png"
    save_comparison_plot(
        baseline=baseline,
        oracle=oracle,
        estimated_z_only=estimated_z_only,
        estimated_z_theta=estimated_z_theta,
        estimated_lambda_dtheta_basic=estimated_lambda_dtheta_basic,
        estimated_lambda_dtheta_refined=estimated_lambda_dtheta_refined,
        estimated_lambda_dtheta_outerloop=estimated_lambda_dtheta_outerloop_x,
        output_path=output_path,
    )
    print(f"saved_plot={output_path}")

    severities = [0.9, 0.8, 0.7, 0.6, 0.5]
    summary_rows: list[dict[str, object]] = []
    for noise_mode, use_measurement_noise in [("no_noise", False), ("with_noise", True)]:
        for severity_index, fault_severity in enumerate(severities):
            for case_name, compensation_mode in [
                ("baseline_fault_unaware", "baseline"),
                ("oracle_fault_compensation", "oracle"),
                ("estimated_z_only", "estimated_z_only"),
                ("estimated_z_theta", "estimated_z_theta"),
                ("estimated_lambda_dtheta_basic", "estimated_lambda_dtheta_basic"),
                ("estimated_lambda_dtheta_refined", "estimated_lambda_dtheta_refined"),
                ("estimated_lambda_dtheta_outerloop", "estimated_lambda_dtheta_outerloop"),
                ("estimated_lambda_dtheta_outerloop_x", "estimated_lambda_dtheta_outerloop_x"),
                ("estimated_lambda_dtheta_outerloop_xy", "estimated_lambda_dtheta_outerloop_xy"),
                ("estimated_lambda_dtheta_outerloop_xyzpsi", "estimated_lambda_dtheta_outerloop_xyzpsi"),
            ]:
                history = simulate_case(
                    case_name=case_name,
                    controller=controller,
                    params=params,
                    duration_s=duration_s,
                    compensation_mode=compensation_mode,
                    lambda_floor=lambda_floor,
                    fault_severity=fault_severity,
                    fault_enabled=True,
                    use_measurement_noise=use_measurement_noise,
                    random_seed=1000 + severity_index,
                    verbose=False,
                )
                metric_row = compute_case_metrics(history=history, params=params)
                metric_row["noise_mode"] = noise_mode
                metric_row["lambda_1_fault"] = fault_severity
                summary_rows.append(metric_row)

    summary_csv_path = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_estimator_sweep_summary.csv"
    save_sweep_summary_csv(rows=summary_rows, output_path=summary_csv_path)
    print(f"saved_summary_csv={summary_csv_path}")

    no_noise_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_estimator_sweep_no_noise.png"
    noise_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_estimator_sweep_with_noise.png"
    save_sweep_plot(rows=summary_rows, noise_mode="no_noise", output_path=no_noise_plot)
    save_sweep_plot(rows=summary_rows, noise_mode="with_noise", output_path=noise_plot)
    print(f"saved_sweep_plot={no_noise_plot}")
    print(f"saved_sweep_plot={noise_plot}")

    bias_histories: dict[str, SimulationHistory] = {}
    bias_rows: list[dict[str, object]] = []
    for mode_name, fault_enabled, tau_theta_disturbance, k_cg_pitch, lambda_true_after_fault in [
        ("nominal", False, 0.0, 0.0, 1.0),
        ("bias_only_pitch_torque", False, diagnostic_tau_theta_disturbance, 0.0, 1.0),
        ("bias_only_cg_pitch", False, 0.0, diagnostic_k_cg_pitch, 1.0),
        ("fault_plus_pitch_torque_bias", True, diagnostic_tau_theta_disturbance, 0.0, 0.6),
        ("fault_plus_cg_pitch_bias", True, 0.0, diagnostic_k_cg_pitch, 0.6),
    ]:
        for estimator_name, compensation_mode in [
            ("estimated_z_theta", "estimated_z_theta"),
            ("estimated_lambda_dtheta_basic", "estimated_lambda_dtheta_basic"),
            ("estimated_lambda_dtheta_refined", "estimated_lambda_dtheta_refined"),
        ]:
            history = simulate_case(
                case_name=f"{mode_name}__{estimator_name}",
                controller=controller,
                params=params,
                duration_s=duration_s,
                compensation_mode=compensation_mode,
                lambda_floor=lambda_floor,
                fault_severity=0.6,
                fault_enabled=fault_enabled,
                tau_theta_disturbance=tau_theta_disturbance,
                k_cg_pitch=k_cg_pitch,
                use_measurement_noise=False,
                random_seed=2000,
                verbose=False,
            )
            bias_histories[f"{mode_name}__{estimator_name}"] = history
            bias_rows.append(
                compute_bias_diagnostic_metrics(
                    mode_name=mode_name,
                    estimator_name=estimator_name,
                    history=history,
                    fault_enabled=fault_enabled,
                    bias_torque_enabled=abs(tau_theta_disturbance) > 0.0,
                    cg_bias_enabled=abs(k_cg_pitch) > 0.0,
                    lambda_true_after_fault=lambda_true_after_fault,
                )
            )

    bias_csv_path = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_bias_diagnostic_summary.csv"
    bias_plot_path = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_bias_diagnostic_run.png"
    separated_plot_path = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_separated_estimator_comparison.png"
    save_bias_diagnostic_csv(rows=bias_rows, output_path=bias_csv_path)
    save_bias_diagnostic_plot(histories=bias_histories, output_path=bias_plot_path)
    save_separated_estimator_comparison_plot(histories=bias_histories, output_path=separated_plot_path)
    print(f"saved_bias_summary_csv={bias_csv_path}")
    print(f"saved_bias_plot={bias_plot_path}")
    print(f"saved_separated_plot={separated_plot_path}")

    refinement_rows: list[dict[str, object]] = []
    refinement_histories: dict[str, SimulationHistory] = {}
    for scenario_name, fault_enabled, tau_theta_disturbance, k_cg_pitch, bias_type in [
        ("fault_only", True, 0.0, 0.0, "none"),
        ("fault_plus_pitch_torque_bias", True, diagnostic_tau_theta_disturbance, 0.0, "pitch_torque"),
        ("fault_plus_cg_pitch_bias", True, 0.0, diagnostic_k_cg_pitch, "cg_pitch"),
        ("bias_only_pitch_torque", False, diagnostic_tau_theta_disturbance, 0.0, "pitch_torque"),
        ("bias_only_cg_pitch", False, 0.0, diagnostic_k_cg_pitch, "cg_pitch"),
    ]:
        for case_name, compensation_mode in [
            ("estimated_lambda_dtheta_basic", "estimated_lambda_dtheta_basic"),
            ("estimated_lambda_dtheta_refined", "estimated_lambda_dtheta_refined"),
        ]:
            history = simulate_case(
                case_name=f"{scenario_name}__{case_name}",
                controller=controller,
                params=params,
                duration_s=duration_s,
                compensation_mode=compensation_mode,
                lambda_floor=lambda_floor,
                fault_severity=0.6,
                fault_enabled=fault_enabled,
                tau_theta_disturbance=tau_theta_disturbance,
                k_cg_pitch=k_cg_pitch,
                use_measurement_noise=False,
                random_seed=3000,
                verbose=False,
            )
            refinement_histories[f"{scenario_name}__{case_name}"] = history
            metrics = compute_case_metrics(history=history, params=params)
            refinement_rows.append(
                {
                    "scenario_name": scenario_name,
                    "case_name": case_name,
                    "lambda_fault_value": 0.6 if fault_enabled else 1.0,
                    "bias_type": bias_type,
                    "z_rmse": metrics["z_rmse"],
                    "theta_rmse": metrics["theta_rmse"],
                    "x_final_abs": metrics["x_final_abs"],
                    "lambda_hat_rmse": metrics["lambda_hat_rmse"],
                    "dtheta_hat_rmse": metrics["d_theta_hat_rmse"],
                    "max_f1_cmd": metrics["max_f1_cmd"],
                    "saturation_hit": metrics["saturation_hit"],
                }
            )

    refinement_csv_path = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_compensator_refinement_summary.csv"
    refinement_run_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_compensator_refinement_run.png"
    refinement_summary_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_compensator_refinement_summary_plot.png"
    save_compensator_refinement_summary_csv(rows=refinement_rows, output_path=refinement_csv_path)
    save_compensator_refinement_run_plot(
        basic_history=refinement_histories["fault_plus_cg_pitch_bias__estimated_lambda_dtheta_basic"],
        refined_history=refinement_histories["fault_plus_cg_pitch_bias__estimated_lambda_dtheta_refined"],
        output_path=refinement_run_plot,
    )
    save_compensator_refinement_summary_plot(rows=refinement_rows, output_path=refinement_summary_plot)
    print(f"saved_refinement_summary_csv={refinement_csv_path}")
    print(f"saved_refinement_run_plot={refinement_run_plot}")
    print(f"saved_refinement_summary_plot={refinement_summary_plot}")

    outerloop_rows: list[dict[str, object]] = []
    outerloop_histories: dict[str, SimulationHistory] = {}
    for scenario_name, fault_enabled, tau_theta_disturbance, k_cg_pitch, bias_type in [
        ("fault_only", True, 0.0, 0.0, "none"),
        ("fault_plus_pitch_bias", True, diagnostic_tau_theta_disturbance, 0.0, "pitch_torque"),
        ("fault_plus_cg_bias", True, 0.0, diagnostic_k_cg_pitch, "cg_pitch"),
    ]:
        for case_name, compensation_mode in [
            ("estimated_lambda_dtheta_basic", "estimated_lambda_dtheta_basic"),
            ("estimated_lambda_dtheta_refined", "estimated_lambda_dtheta_refined"),
            ("estimated_lambda_dtheta_outerloop", "estimated_lambda_dtheta_outerloop"),
        ]:
            history = simulate_case(
                case_name=f"{scenario_name}__{case_name}",
                controller=controller,
                params=params,
                duration_s=duration_s,
                compensation_mode=compensation_mode,
                lambda_floor=lambda_floor,
                fault_severity=0.6,
                fault_enabled=fault_enabled,
                tau_theta_disturbance=tau_theta_disturbance,
                k_cg_pitch=k_cg_pitch,
                use_measurement_noise=False,
                random_seed=4000,
                verbose=False,
            )
            outerloop_histories[f"{scenario_name}__{case_name}"] = history
            metrics = compute_case_metrics(history=history, params=params)
            outerloop_rows.append(
                {
                    "scenario_name": scenario_name,
                    "case_name": case_name,
                    "lambda_fault_value": 0.6,
                    "bias_type": bias_type,
                    "z_rmse": metrics["z_rmse"],
                    "z_rmse_postfault": metrics["z_rmse_postfault"],
                    "theta_rmse": metrics["theta_rmse"],
                    "theta_rmse_postfault": metrics["theta_rmse_postfault"],
                    "x_rmse": metrics["x_rmse"],
                    "x_rmse_postfault": metrics["x_rmse_postfault"],
                    "x_final_abs": metrics["x_final_abs"],
                    "lambda_hat_rmse": metrics["lambda_hat_rmse"],
                    "dtheta_hat_rmse": metrics["d_theta_hat_rmse"],
                    "max_theta_ref_abs": metrics["max_theta_ref_abs"],
                    "max_f1_cmd": metrics["max_f1_cmd"],
                    "saturation_hit": metrics["saturation_hit"],
                }
            )

    outerloop_csv_path = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_outerloop_summary.csv"
    outerloop_run_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_outerloop_run.png"
    outerloop_summary_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_outerloop_summary_plot.png"
    save_outerloop_summary_csv(rows=outerloop_rows, output_path=outerloop_csv_path)
    save_outerloop_run_plot(
        basic_history=outerloop_histories["fault_plus_cg_bias__estimated_lambda_dtheta_basic"],
        refined_history=outerloop_histories["fault_plus_cg_bias__estimated_lambda_dtheta_refined"],
        outerloop_history=outerloop_histories["fault_plus_cg_bias__estimated_lambda_dtheta_outerloop"],
        output_path=outerloop_run_plot,
    )
    save_outerloop_summary_plot(rows=outerloop_rows, output_path=outerloop_summary_plot)
    print(f"saved_outerloop_summary_csv={outerloop_csv_path}")
    print(f"saved_outerloop_run_plot={outerloop_run_plot}")
    print(f"saved_outerloop_summary_plot={outerloop_summary_plot}")

    xy_outerloop_rows: list[dict[str, object]] = []
    xy_outerloop_histories: dict[str, SimulationHistory] = {}
    for scenario_name, fault_enabled, tau_theta_disturbance, k_cg_pitch, bias_type in [
        ("fault_only", True, 0.0, 0.0, "none"),
        ("fault_plus_pitch_bias", True, diagnostic_tau_theta_disturbance, 0.0, "pitch_torque"),
        ("fault_plus_cg_bias", True, 0.0, diagnostic_k_cg_pitch, "cg_pitch"),
        ("nominal", False, 0.0, 0.0, "none"),
    ]:
        for case_name, compensation_mode in [
            ("estimated_lambda_dtheta_outerloop_x", "estimated_lambda_dtheta_outerloop_x"),
            ("estimated_lambda_dtheta_outerloop_xy", "estimated_lambda_dtheta_outerloop_xy"),
        ]:
            history = simulate_case(
                case_name=f"{scenario_name}__{case_name}",
                controller=controller,
                params=params,
                duration_s=duration_s,
                compensation_mode=compensation_mode,
                lambda_floor=lambda_floor,
                fault_severity=0.6,
                fault_enabled=fault_enabled,
                tau_theta_disturbance=tau_theta_disturbance,
                k_cg_pitch=k_cg_pitch,
                use_measurement_noise=False,
                random_seed=5000,
                verbose=False,
            )
            xy_outerloop_histories[f"{scenario_name}__{case_name}"] = history
            metrics = compute_case_metrics(history=history, params=params)
            xy_outerloop_rows.append(
                {
                    "scenario_name": scenario_name,
                    "case_name": case_name,
                    "lambda_fault_value": 0.6 if fault_enabled else 1.0,
                    "bias_type": bias_type,
                    "x_rmse": metrics["x_rmse"],
                    "y_rmse": metrics["y_rmse"],
                    "z_rmse": metrics["z_rmse"],
                    "phi_rmse": metrics["phi_rmse"],
                    "theta_rmse": metrics["theta_rmse"],
                    "x_final_abs": metrics["x_final_abs"],
                    "y_final_abs": metrics["y_final_abs"],
                    "max_phi_ref_abs": metrics["max_phi_ref_abs"],
                    "max_theta_ref_abs": metrics["max_theta_ref_abs"],
                    "lambda_hat_rmse": metrics["lambda_hat_rmse"],
                    "dtheta_hat_rmse": metrics["d_theta_hat_rmse"],
                    "max_f1_cmd": metrics["max_f1_cmd"],
                    "saturation_hit": metrics["saturation_hit"],
                }
            )

    xy_outerloop_csv_path = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_xy_outerloop_summary.csv"
    xy_outerloop_run_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_xy_outerloop_run.png"
    xy_outerloop_summary_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_xy_outerloop_summary_plot.png"
    save_xy_outerloop_summary_csv(rows=xy_outerloop_rows, output_path=xy_outerloop_csv_path)
    save_xy_outerloop_run_plot(
        outerloop_x_history=xy_outerloop_histories["fault_plus_cg_bias__estimated_lambda_dtheta_outerloop_x"],
        outerloop_xy_history=xy_outerloop_histories["fault_plus_cg_bias__estimated_lambda_dtheta_outerloop_xy"],
        output_path=xy_outerloop_run_plot,
    )
    save_xy_outerloop_summary_plot(rows=xy_outerloop_rows, output_path=xy_outerloop_summary_plot)
    print(f"saved_xy_outerloop_summary_csv={xy_outerloop_csv_path}")
    print(f"saved_xy_outerloop_run_plot={xy_outerloop_run_plot}")
    print(f"saved_xy_outerloop_summary_plot={xy_outerloop_summary_plot}")

    full_hover_rows: list[dict[str, object]] = []
    full_hover_histories: dict[str, SimulationHistory] = {}
    for scenario_name, fault_enabled, tau_theta_disturbance, k_cg_pitch, bias_type in [
        ("fault_only", True, 0.0, 0.0, "none"),
        ("fault_plus_pitch_bias", True, diagnostic_tau_theta_disturbance, 0.0, "pitch_torque"),
        ("fault_plus_cg_bias", True, 0.0, diagnostic_k_cg_pitch, "cg_pitch"),
        ("nominal_yaw_offset", False, 0.0, 0.0, "none"),
    ]:
        for case_name, compensation_mode in [
            ("estimated_lambda_dtheta_outerloop_xy", "estimated_lambda_dtheta_outerloop_xy"),
            ("estimated_lambda_dtheta_outerloop_xyzpsi", "estimated_lambda_dtheta_outerloop_xyzpsi"),
        ]:
            history = simulate_case(
                case_name=f"{scenario_name}__{case_name}",
                controller=controller,
                params=params,
                duration_s=duration_s,
                compensation_mode=compensation_mode,
                lambda_floor=lambda_floor,
                fault_severity=0.6,
                fault_enabled=fault_enabled,
                tau_theta_disturbance=tau_theta_disturbance,
                k_cg_pitch=k_cg_pitch,
                use_measurement_noise=False,
                random_seed=6000,
                verbose=False,
                initial_psi=0.15 if scenario_name == "nominal_yaw_offset" else 0.0,
            )
            full_hover_histories[f"{scenario_name}__{case_name}"] = history
            metrics = compute_case_metrics(history=history, params=params)
            full_hover_rows.append(
                {
                    "scenario_name": scenario_name,
                    "case_name": case_name,
                    "lambda_fault_value": 0.6 if fault_enabled else 1.0,
                    "bias_type": bias_type,
                    "x_rmse": metrics["x_rmse"],
                    "y_rmse": metrics["y_rmse"],
                    "z_rmse": metrics["z_rmse"],
                    "phi_rmse": metrics["phi_rmse"],
                    "theta_rmse": metrics["theta_rmse"],
                    "psi_rmse": metrics["psi_rmse"],
                    "x_final_abs": metrics["x_final_abs"],
                    "y_final_abs": metrics["y_final_abs"],
                    "psi_final_abs_error": metrics["psi_final_abs_error"],
                    "max_phi_ref_abs": metrics["max_phi_ref_abs"],
                    "max_theta_ref_abs": metrics["max_theta_ref_abs"],
                    "max_tau_psi_des": metrics["max_tau_psi_des"],
                    "lambda_hat_rmse": metrics["lambda_hat_rmse"],
                    "dtheta_hat_rmse": metrics["d_theta_hat_rmse"],
                    "max_f1_cmd": metrics["max_f1_cmd"],
                    "saturation_hit": metrics["saturation_hit"],
                }
            )

    full_hover_csv_path = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_full_hover_summary.csv"
    full_hover_run_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_full_hover_run.png"
    full_hover_summary_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_full_hover_summary_plot.png"
    save_full_hover_summary_csv(rows=full_hover_rows, output_path=full_hover_csv_path)
    save_full_hover_run_plot(
        outerloop_xy_history=full_hover_histories["fault_plus_cg_bias__estimated_lambda_dtheta_outerloop_xy"],
        full_hover_history=full_hover_histories["fault_plus_cg_bias__estimated_lambda_dtheta_outerloop_xyzpsi"],
        output_path=full_hover_run_plot,
    )
    save_full_hover_summary_plot(rows=full_hover_rows, output_path=full_hover_summary_plot)
    print(f"saved_full_hover_summary_csv={full_hover_csv_path}")
    print(f"saved_full_hover_run_plot={full_hover_run_plot}")
    print(f"saved_full_hover_summary_plot={full_hover_summary_plot}")

    hover_mode_duration = 10.0
    hover_mode_rows: list[dict[str, object]] = []
    hover_mode_histories: dict[str, SimulationHistory] = {}
    for scenario_name, fault_enabled, tau_theta_disturbance, k_cg_pitch, bias_type in [
        ("fault_only", True, 0.0, 0.0, "none"),
        ("fault_plus_pitch_bias", True, diagnostic_tau_theta_disturbance, 0.0, "pitch_torque"),
        ("fault_plus_cg_bias", True, 0.0, diagnostic_k_cg_pitch, "cg_pitch"),
        ("nominal_yaw_offset", False, 0.0, 0.0, "none"),
    ]:
        initial_psi = 0.15 if scenario_name == "nominal_yaw_offset" else 0.0
        for case_name, compensation_mode, yaw_hold_profile in [
            ("estimated_lambda_dtheta_outerloop_xy", "estimated_lambda_dtheta_outerloop_xy", "passive"),
            ("estimated_lambda_dtheta_outerloop_xyzpsi", "estimated_lambda_dtheta_outerloop_xyzpsi", "aggressive_direct"),
            ("estimated_lambda_dtheta_hover_full", "estimated_lambda_dtheta_hover_full", "hover_priority"),
        ]:
            history = simulate_case(
                case_name=f"{scenario_name}__{case_name}",
                controller=controller,
                params=params,
                duration_s=hover_mode_duration,
                compensation_mode=compensation_mode,
                lambda_floor=lambda_floor,
                fault_severity=0.6,
                fault_enabled=fault_enabled,
                tau_theta_disturbance=tau_theta_disturbance,
                k_cg_pitch=k_cg_pitch,
                use_measurement_noise=False,
                random_seed=7000,
                verbose=False,
                initial_psi=initial_psi,
                hover_psi_target=0.0,
                yaw_hold_profile=yaw_hold_profile,
            )
            hover_mode_histories[f"{scenario_name}__{case_name}"] = history
            metrics = compute_case_metrics(history=history, params=params)
            hover_mode_rows.append(
                {
                    "scenario_name": scenario_name,
                    "case_name": case_name,
                    "lambda_fault_value": 0.6 if fault_enabled else 1.0,
                    "bias_type": bias_type,
                    "x_rmse": metrics["x_rmse"],
                    "y_rmse": metrics["y_rmse"],
                    "z_rmse": metrics["z_rmse"],
                    "phi_rmse": metrics["phi_rmse"],
                    "theta_rmse": metrics["theta_rmse"],
                    "psi_rmse": metrics["psi_rmse"],
                    "x_final_abs": metrics["x_final_abs"],
                    "y_final_abs": metrics["y_final_abs"],
                    "z_final_abs_error": metrics["z_final_abs_error"],
                    "psi_final_abs_error": metrics["psi_final_abs_error"],
                    "final_phi_ref": metrics["final_phi_ref"],
                    "final_theta_ref": metrics["final_theta_ref"],
                    "max_phi_ref_abs": metrics["max_phi_ref_abs"],
                    "max_theta_ref_abs": metrics["max_theta_ref_abs"],
                    "yaw_command_type": metrics["yaw_command_type"],
                    "max_yaw_command_abs": metrics["max_yaw_command_abs"],
                    "lambda_hat_rmse": metrics["lambda_hat_rmse"],
                    "d_theta_hat_rmse": metrics["d_theta_hat_rmse"],
                    "max_f1_cmd": metrics["max_f1_cmd"],
                    "saturation_hit": metrics["saturation_hit"],
                }
            )

    hover_mode_csv_path = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_hover_mode_summary.csv"
    hover_mode_run_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_hover_mode_run.png"
    hover_mode_summary_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_hover_mode_summary_plot.png"
    save_hover_mode_summary_csv(rows=hover_mode_rows, output_path=hover_mode_csv_path)
    save_hover_mode_run_plot(
        xy_history=hover_mode_histories["fault_plus_cg_bias__estimated_lambda_dtheta_outerloop_xy"],
        aggressive_history=hover_mode_histories["fault_plus_cg_bias__estimated_lambda_dtheta_outerloop_xyzpsi"],
        hover_history=hover_mode_histories["fault_plus_cg_bias__estimated_lambda_dtheta_hover_full"],
        output_path=hover_mode_run_plot,
    )
    save_hover_mode_summary_plot(rows=hover_mode_rows, output_path=hover_mode_summary_plot)
    print(f"saved_hover_mode_summary_csv={hover_mode_csv_path}")
    print(f"saved_hover_mode_run_plot={hover_mode_run_plot}")
    print(f"saved_hover_mode_summary_plot={hover_mode_summary_plot}")

    hover_robustness_duration = 10.0
    hover_robustness_rows: list[dict[str, object]] = []

    for seed_offset, fault_severity in enumerate([0.9, 0.8, 0.7, 0.6, 0.5, 0.4]):
        _, row = run_hover_robustness_case(
            controller=controller,
            params=params,
            lambda_floor=lambda_floor,
            duration_s=hover_robustness_duration,
            scenario_name="fault_only",
            study_group="fault_sweep",
            fault_enabled=True,
            fault_severity=fault_severity,
            bias_type="none",
            tau_theta_disturbance=0.0,
            k_cg_pitch=0.0,
            use_measurement_noise=False,
            init_group="mild",
            random_seed=8000 + seed_offset,
        )
        hover_robustness_rows.append(row)

    for seed_offset, bias_value in enumerate([0.00, 0.005, 0.01, 0.02]):
        _, row = run_hover_robustness_case(
            controller=controller,
            params=params,
            lambda_floor=lambda_floor,
            duration_s=hover_robustness_duration,
            scenario_name="fault_plus_pitch_bias",
            study_group="pitch_bias_sweep",
            fault_enabled=True,
            fault_severity=0.6,
            bias_type="pitch_torque",
            tau_theta_disturbance=bias_value,
            k_cg_pitch=0.0,
            use_measurement_noise=False,
            init_group="mild",
            random_seed=8100 + seed_offset,
        )
        hover_robustness_rows.append(row)

    for seed_offset, bias_value in enumerate([0.000, 0.001, 0.002, 0.004]):
        _, row = run_hover_robustness_case(
            controller=controller,
            params=params,
            lambda_floor=lambda_floor,
            duration_s=hover_robustness_duration,
            scenario_name="fault_plus_cg_bias",
            study_group="cg_bias_sweep",
            fault_enabled=True,
            fault_severity=0.6,
            bias_type="cg_pitch",
            tau_theta_disturbance=0.0,
            k_cg_pitch=bias_value,
            use_measurement_noise=False,
            init_group="mild",
            random_seed=8200 + seed_offset,
        )
        hover_robustness_rows.append(row)

    for scenario_idx, (scenario_name, bias_type, tau_theta_disturbance, k_cg_pitch) in enumerate([
        ("fault_only", "none", 0.0, 0.0),
        ("fault_plus_pitch_bias", "pitch_torque", diagnostic_tau_theta_disturbance, 0.0),
        ("fault_plus_cg_bias", "cg_pitch", 0.0, diagnostic_k_cg_pitch),
    ]):
        for noise_idx, use_measurement_noise in enumerate([False, True]):
            _, row = run_hover_robustness_case(
                controller=controller,
                params=params,
                lambda_floor=lambda_floor,
                duration_s=hover_robustness_duration,
                scenario_name=scenario_name,
                study_group="noise_compare",
                fault_enabled=True,
                fault_severity=0.6,
                bias_type=bias_type,
                tau_theta_disturbance=tau_theta_disturbance,
                k_cg_pitch=k_cg_pitch,
                use_measurement_noise=use_measurement_noise,
                init_group="mild",
                random_seed=8300 + 10 * scenario_idx + noise_idx,
            )
            hover_robustness_rows.append(row)

    for scenario_idx, (scenario_name, bias_type, tau_theta_disturbance, k_cg_pitch) in enumerate([
        ("fault_only", "none", 0.0, 0.0),
        ("fault_plus_pitch_bias", "pitch_torque", diagnostic_tau_theta_disturbance, 0.0),
        ("fault_plus_cg_bias", "cg_pitch", 0.0, diagnostic_k_cg_pitch),
    ]):
        for init_idx, init_group in enumerate(["mild", "perturbed"]):
            _, row = run_hover_robustness_case(
                controller=controller,
                params=params,
                lambda_floor=lambda_floor,
                duration_s=hover_robustness_duration,
                scenario_name=scenario_name,
                study_group="init_compare",
                fault_enabled=True,
                fault_severity=0.6,
                bias_type=bias_type,
                tau_theta_disturbance=tau_theta_disturbance,
                k_cg_pitch=k_cg_pitch,
                use_measurement_noise=False,
                init_group=init_group,
                random_seed=8400 + 10 * scenario_idx + init_idx,
            )
            hover_robustness_rows.append(row)

    hover_robustness_summary = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_hover_robustness_summary.csv"
    hover_robustness_fault_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_hover_robustness_fault_sweep.png"
    hover_robustness_bias_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_hover_robustness_bias_sweep.png"
    hover_robustness_noise_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_hover_robustness_noise.png"
    hover_robustness_init_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_hover_robustness_init.png"
    save_hover_robustness_summary_csv(rows=hover_robustness_rows, output_path=hover_robustness_summary)
    save_hover_robustness_fault_sweep_plot(rows=hover_robustness_rows, output_path=hover_robustness_fault_plot)
    save_hover_robustness_bias_sweep_plot(rows=hover_robustness_rows, output_path=hover_robustness_bias_plot)
    save_hover_robustness_noise_plot(rows=hover_robustness_rows, output_path=hover_robustness_noise_plot)
    save_hover_robustness_init_plot(rows=hover_robustness_rows, output_path=hover_robustness_init_plot)
    print(f"saved_hover_robustness_summary_csv={hover_robustness_summary}")
    print(f"saved_hover_robustness_fault_plot={hover_robustness_fault_plot}")
    print(f"saved_hover_robustness_bias_plot={hover_robustness_bias_plot}")
    print(f"saved_hover_robustness_noise_plot={hover_robustness_noise_plot}")
    print(f"saved_hover_robustness_init_plot={hover_robustness_init_plot}")

    pitch_pair_duration = 10.0
    pitch_pair_rows: list[dict[str, object]] = []
    pitch_pair_histories: dict[str, SimulationHistory] = {}
    for scenario_idx, (scenario_name, faulty_motors) in enumerate(
        [
            ("fault_m1", (1,)),
            ("fault_m3", (3,)),
            ("fault_m1_m3", (1, 3)),
        ]
    ):
        for controller_name, compensation_mode in [
            ("estimated_lambda_dtheta_hover_full", "estimated_lambda_dtheta_hover_full"),
            ("estimated_lambda13_dtheta_hover_full", "estimated_lambda13_dtheta_hover_full"),
        ]:
            history = simulate_case(
                case_name=f"{scenario_name}__{controller_name}",
                controller=controller,
                params=params,
                duration_s=pitch_pair_duration,
                compensation_mode=compensation_mode,
                lambda_floor=lambda_floor,
                fault_severity=0.6,
                faulty_motors=faulty_motors,
                fault_enabled=True,
                tau_theta_disturbance=0.0,
                k_cg_pitch=0.0,
                use_measurement_noise=False,
                random_seed=8800 + 10 * scenario_idx,
                verbose=False,
                initial_psi=0.0,
                hover_psi_target=0.0,
                yaw_hold_profile="hover_priority",
            )
            pitch_pair_histories[f"{scenario_name}__{controller_name}"] = history
            metrics = compute_case_metrics(history=history, params=params)
            flags = compute_hover_robustness_flags(metrics=metrics)
            pitch_pair_rows.append(
                {
                    "scenario_name": scenario_name,
                    "controller_name": controller_name,
                    "faulty_motor_set": format_faulty_motor_set(faulty_motors),
                    "lambda_1_true": 0.6 if 1 in faulty_motors else 1.0,
                    "lambda_3_true": 0.6 if 3 in faulty_motors else 1.0,
                    "z_rmse": metrics["z_rmse"],
                    "psi_rmse": metrics["psi_rmse"],
                    "phi_rmse": metrics["phi_rmse"],
                    "theta_rmse": metrics["theta_rmse"],
                    "x_final_abs": metrics["x_final_abs"],
                    "y_final_abs": metrics["y_final_abs"],
                    "z_final_abs_error": metrics["z_final_abs_error"],
                    "psi_final_abs_error": metrics["psi_final_abs_error"],
                    "lambda_hat_rmse": metrics["lambda_hat_rmse"],
                    "lambda_hat_bias": metrics["lambda_hat_bias"],
                    "lambda_3_hat_rmse": metrics["lambda_3_hat_rmse"],
                    "lambda_3_hat_bias": metrics["lambda_3_hat_bias"],
                    "d_theta_hat_rmse": metrics["d_theta_hat_rmse"],
                    "d_theta_hat_bias": metrics["d_theta_hat_bias"],
                    "max_f1_cmd": metrics["max_f1_cmd"],
                    "max_f3_cmd": metrics["max_f3_cmd"],
                    "saturation_hit": metrics["saturation_hit"],
                    "hover_success_flag": flags["hover_success_flag"],
                    "yaw_success_flag": flags["yaw_success_flag"],
                }
            )

    pitch_pair_summary = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_pitch_pair_summary.csv"
    pitch_pair_run_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_pitch_pair_run.png"
    pitch_pair_comparison_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_pitch_pair_comparison.png"
    save_pitch_pair_summary_csv(rows=pitch_pair_rows, output_path=pitch_pair_summary)
    save_pitch_pair_run_plot(
        history=pitch_pair_histories["fault_m1_m3__estimated_lambda13_dtheta_hover_full"],
        output_path=pitch_pair_run_plot,
    )
    save_pitch_pair_comparison_plot(rows=pitch_pair_rows, output_path=pitch_pair_comparison_plot)
    print(f"saved_pitch_pair_summary_csv={pitch_pair_summary}")
    print(f"saved_pitch_pair_run_plot={pitch_pair_run_plot}")
    print(f"saved_pitch_pair_comparison_plot={pitch_pair_comparison_plot}")

    pitch_pair_refined_rows: list[dict[str, object]] = []
    pitch_pair_refined_histories: dict[str, SimulationHistory] = {}
    for scenario_idx, (scenario_name, faulty_motors) in enumerate(
        [
            ("fault_m1", (1,)),
            ("fault_m3", (3,)),
            ("fault_m1_m3", (1, 3)),
        ]
    ):
        for controller_name, compensation_mode in [
            ("estimated_lambda13_dtheta_hover_full", "estimated_lambda13_dtheta_hover_full"),
            ("estimated_lambda13_dtheta_hover_full_refined", "estimated_lambda13_dtheta_hover_full_refined"),
        ]:
            history = simulate_case(
                case_name=f"{scenario_name}__{controller_name}",
                controller=controller,
                params=params,
                duration_s=pitch_pair_duration,
                compensation_mode=compensation_mode,
                lambda_floor=lambda_floor,
                fault_severity=0.6,
                faulty_motors=faulty_motors,
                fault_enabled=True,
                tau_theta_disturbance=0.0,
                k_cg_pitch=0.0,
                use_measurement_noise=False,
                random_seed=8900 + 10 * scenario_idx,
                verbose=False,
                initial_psi=0.0,
                hover_psi_target=0.0,
                yaw_hold_profile="hover_priority",
            )
            pitch_pair_refined_histories[f"{scenario_name}__{controller_name}"] = history
            metrics = compute_case_metrics(history=history, params=params)
            flags = compute_hover_robustness_flags(metrics=metrics)
            late_mask = history.times >= max(2.0, history.times[-1] - 1.0)
            if scenario_name == "fault_m1":
                healthy_side_name = "lambda_3"
                healthy_side_drift_metric = float(np.mean(np.abs(history.lambda_3_hat[late_mask] - 1.0)))
            elif scenario_name == "fault_m3":
                healthy_side_name = "lambda_1"
                healthy_side_drift_metric = float(np.mean(np.abs(history.lambda_1_hat[late_mask] - 1.0)))
            else:
                healthy_side_name = "n/a"
                healthy_side_drift_metric = float("nan")
            pitch_pair_refined_rows.append(
                {
                    "scenario_name": scenario_name,
                    "controller_name": controller_name,
                    "faulty_motor_set": format_faulty_motor_set(faulty_motors),
                    "lambda_1_true": 0.6 if 1 in faulty_motors else 1.0,
                    "lambda_3_true": 0.6 if 3 in faulty_motors else 1.0,
                    "healthy_side_name": healthy_side_name,
                    "healthy_side_drift_metric": healthy_side_drift_metric,
                    "z_rmse": metrics["z_rmse"],
                    "psi_rmse": metrics["psi_rmse"],
                    "phi_rmse": metrics["phi_rmse"],
                    "theta_rmse": metrics["theta_rmse"],
                    "x_final_abs": metrics["x_final_abs"],
                    "y_final_abs": metrics["y_final_abs"],
                    "z_final_abs_error": metrics["z_final_abs_error"],
                    "psi_final_abs_error": metrics["psi_final_abs_error"],
                    "lambda_hat_rmse": metrics["lambda_hat_rmse"],
                    "lambda_hat_bias": metrics["lambda_hat_bias"],
                    "lambda_3_hat_rmse": metrics["lambda_3_hat_rmse"],
                    "lambda_3_hat_bias": metrics["lambda_3_hat_bias"],
                    "d_theta_hat_rmse": metrics["d_theta_hat_rmse"],
                    "d_theta_hat_bias": metrics["d_theta_hat_bias"],
                    "max_f1_cmd": metrics["max_f1_cmd"],
                    "max_f3_cmd": metrics["max_f3_cmd"],
                    "saturation_hit": metrics["saturation_hit"],
                    "hover_success_flag": flags["hover_success_flag"],
                    "yaw_success_flag": flags["yaw_success_flag"],
                }
            )

    pitch_pair_refined_summary = (
        Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_pitch_pair_refined_summary.csv"
    )
    pitch_pair_refined_run_plot = (
        Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_pitch_pair_refined_run.png"
    )
    pitch_pair_refined_comparison_plot = (
        Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_pitch_pair_refined_comparison.png"
    )
    save_pitch_pair_summary_csv(rows=pitch_pair_refined_rows, output_path=pitch_pair_refined_summary)
    save_pitch_pair_run_plot(
        history=pitch_pair_refined_histories["fault_m3__estimated_lambda13_dtheta_hover_full_refined"],
        output_path=pitch_pair_refined_run_plot,
    )
    save_pitch_pair_refined_comparison_plot(
        rows=pitch_pair_refined_rows,
        output_path=pitch_pair_refined_comparison_plot,
    )
    print(f"saved_pitch_pair_refined_summary_csv={pitch_pair_refined_summary}")
    print(f"saved_pitch_pair_refined_run_plot={pitch_pair_refined_run_plot}")
    print(f"saved_pitch_pair_refined_comparison_plot={pitch_pair_refined_comparison_plot}")

    roll_pair_duration = 10.0
    roll_pair_rows: list[dict[str, object]] = []
    roll_pair_histories: dict[str, SimulationHistory] = {}
    for scenario_idx, (scenario_name, faulty_motors) in enumerate(
        [
            ("fault_m2", (2,)),
            ("fault_m4", (4,)),
            ("fault_m2_m4", (2, 4)),
        ]
    ):
        for controller_name, compensation_mode in [
            ("estimated_lambda_dtheta_hover_full", "estimated_lambda_dtheta_hover_full"),
            ("estimated_lambda24_dphi_hover_full", "estimated_lambda24_dphi_hover_full"),
        ]:
            history = simulate_case(
                case_name=f"{scenario_name}__{controller_name}",
                controller=controller,
                params=params,
                duration_s=roll_pair_duration,
                compensation_mode=compensation_mode,
                lambda_floor=lambda_floor,
                fault_severity=0.6,
                faulty_motors=faulty_motors,
                fault_enabled=True,
                tau_phi_disturbance=0.0,
                tau_theta_disturbance=0.0,
                k_cg_pitch=0.0,
                use_measurement_noise=False,
                random_seed=9100 + 10 * scenario_idx,
                verbose=False,
                initial_psi=0.0,
                hover_psi_target=0.0,
                yaw_hold_profile="hover_priority",
            )
            roll_pair_histories[f"{scenario_name}__{controller_name}"] = history
            metrics = compute_case_metrics(history=history, params=params)
            flags = compute_hover_robustness_flags(metrics=metrics)
            late_mask = history.times >= max(2.0, history.times[-1] - 1.0)
            if scenario_name == "fault_m2":
                healthy_side_name = "lambda_4"
                healthy_side_drift_metric = (
                    float(np.mean(np.abs(history.lambda_4_hat[late_mask] - 1.0)))
                    if controller_name == "estimated_lambda24_dphi_hover_full"
                    else float("nan")
                )
            elif scenario_name == "fault_m4":
                healthy_side_name = "lambda_2"
                healthy_side_drift_metric = (
                    float(np.mean(np.abs(history.lambda_2_hat[late_mask] - 1.0)))
                    if controller_name == "estimated_lambda24_dphi_hover_full"
                    else float("nan")
                )
            else:
                healthy_side_name = "n/a"
                healthy_side_drift_metric = float("nan")

            roll_pair_rows.append(
                {
                    "scenario_name": scenario_name,
                    "controller_name": controller_name,
                    "faulty_motor_set": format_faulty_motor_set(faulty_motors),
                    "lambda_2_true": 0.6 if 2 in faulty_motors else 1.0,
                    "lambda_4_true": 0.6 if 4 in faulty_motors else 1.0,
                    "healthy_side_name": healthy_side_name,
                    "healthy_side_drift_metric": healthy_side_drift_metric,
                    "z_rmse": metrics["z_rmse"],
                    "psi_rmse": metrics["psi_rmse"],
                    "phi_rmse": metrics["phi_rmse"],
                    "theta_rmse": metrics["theta_rmse"],
                    "x_final_abs": metrics["x_final_abs"],
                    "y_final_abs": metrics["y_final_abs"],
                    "z_final_abs_error": metrics["z_final_abs_error"],
                    "psi_final_abs_error": metrics["psi_final_abs_error"],
                    "lambda_2_hat_rmse": metrics["lambda_2_hat_rmse"],
                    "lambda_2_hat_bias": metrics["lambda_2_hat_bias"],
                    "lambda_4_hat_rmse": metrics["lambda_4_hat_rmse"],
                    "lambda_4_hat_bias": metrics["lambda_4_hat_bias"],
                    "d_phi_hat_rmse": metrics["d_phi_hat_rmse"],
                    "d_phi_hat_bias": metrics["d_phi_hat_bias"],
                    "max_f2_cmd": metrics["max_f2_cmd"],
                    "max_f4_cmd": metrics["max_f4_cmd"],
                    "saturation_hit": metrics["saturation_hit"],
                    "hover_success_flag": flags["hover_success_flag"],
                    "yaw_success_flag": flags["yaw_success_flag"],
                }
            )

    roll_pair_summary = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_roll_pair_summary.csv"
    roll_pair_run_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_roll_pair_run.png"
    roll_pair_comparison_plot = (
        Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_roll_pair_comparison.png"
    )
    save_roll_pair_summary_csv(rows=roll_pair_rows, output_path=roll_pair_summary)
    save_roll_pair_run_plot(
        history=roll_pair_histories["fault_m4__estimated_lambda24_dphi_hover_full"],
        output_path=roll_pair_run_plot,
    )
    save_roll_pair_comparison_plot(rows=roll_pair_rows, output_path=roll_pair_comparison_plot)
    print(f"saved_roll_pair_summary_csv={roll_pair_summary}")
    print(f"saved_roll_pair_run_plot={roll_pair_run_plot}")
    print(f"saved_roll_pair_comparison_plot={roll_pair_comparison_plot}")

    pairblock_duration = 10.0
    pairblock_rows: list[dict[str, object]] = []
    pairblock_histories: dict[str, SimulationHistory] = {}
    pairblock_scenarios = [
        ("fault_m1", (1,)),
        ("fault_m2", (2,)),
        ("fault_m3", (3,)),
        ("fault_m4", (4,)),
        ("fault_m1_m3", (1, 3)),
        ("fault_m2_m4", (2, 4)),
        ("fault_m1_m2", (1, 2)),
        ("fault_m1_m4", (1, 4)),
        ("fault_m2_m3", (2, 3)),
        ("fault_m3_m4", (3, 4)),
    ]
    pairblock_controller_modes = [
        ("estimated_lambda13_dtheta_hover_full_refined", "estimated_lambda13_dtheta_hover_full_refined"),
        ("estimated_lambda24_dphi_hover_full", "estimated_lambda24_dphi_hover_full"),
        ("estimated_lambda1234_dphidtheta_hover_full", "estimated_lambda1234_dphidtheta_hover_full"),
    ]
    for scenario_idx, (scenario_name, faulty_motors) in enumerate(pairblock_scenarios):
        for controller_name, compensation_mode in pairblock_controller_modes:
            history = simulate_case(
                case_name=f"{scenario_name}__{controller_name}",
                controller=controller,
                params=params,
                duration_s=pairblock_duration,
                compensation_mode=compensation_mode,
                lambda_floor=lambda_floor,
                fault_severity=0.6,
                faulty_motors=faulty_motors,
                fault_enabled=True,
                tau_phi_disturbance=0.0,
                tau_theta_disturbance=0.0,
                k_cg_pitch=0.0,
                use_measurement_noise=False,
                random_seed=9300 + 10 * scenario_idx,
                verbose=False,
                initial_psi=0.0,
                hover_psi_target=0.0,
                yaw_hold_profile="hover_priority",
            )
            pairblock_histories[f"{scenario_name}__{controller_name}"] = history
            metrics = compute_case_metrics(history=history, params=params)
            flags = compute_hover_robustness_flags(metrics=metrics)
            late_mask = history.times >= max(2.0, history.times[-1] - 1.0)
            pitch_healthy_side_drift = float("nan")
            roll_healthy_side_drift = float("nan")
            if controller_name == "estimated_lambda1234_dphidtheta_hover_full":
                if scenario_name == "fault_m1":
                    pitch_healthy_side_drift = float(np.mean(np.abs(history.lambda_3_hat[late_mask] - 1.0)))
                elif scenario_name == "fault_m3":
                    pitch_healthy_side_drift = float(np.mean(np.abs(history.lambda_1_hat[late_mask] - 1.0)))
                if scenario_name == "fault_m2":
                    roll_healthy_side_drift = float(np.mean(np.abs(history.lambda_4_hat[late_mask] - 1.0)))
                elif scenario_name == "fault_m4":
                    roll_healthy_side_drift = float(np.mean(np.abs(history.lambda_2_hat[late_mask] - 1.0)))

            pairblock_rows.append(
                {
                    "scenario_name": scenario_name,
                    "controller_name": controller_name,
                    "faulty_motor_set": format_faulty_motor_set(faulty_motors),
                    "lambda_1_true": 0.6 if 1 in faulty_motors else 1.0,
                    "lambda_2_true": 0.6 if 2 in faulty_motors else 1.0,
                    "lambda_3_true": 0.6 if 3 in faulty_motors else 1.0,
                    "lambda_4_true": 0.6 if 4 in faulty_motors else 1.0,
                    "pitch_healthy_side_drift": pitch_healthy_side_drift,
                    "roll_healthy_side_drift": roll_healthy_side_drift,
                    "z_rmse": metrics["z_rmse"],
                    "psi_rmse": metrics["psi_rmse"],
                    "phi_rmse": metrics["phi_rmse"],
                    "theta_rmse": metrics["theta_rmse"],
                    "x_final_abs": metrics["x_final_abs"],
                    "y_final_abs": metrics["y_final_abs"],
                    "z_final_abs_error": metrics["z_final_abs_error"],
                    "psi_final_abs_error": metrics["psi_final_abs_error"],
                    "lambda_hat_rmse": metrics["lambda_hat_rmse"],
                    "lambda_2_hat_rmse": metrics["lambda_2_hat_rmse"],
                    "lambda_3_hat_rmse": metrics["lambda_3_hat_rmse"],
                    "lambda_4_hat_rmse": metrics["lambda_4_hat_rmse"],
                    "d_phi_hat_rmse": metrics["d_phi_hat_rmse"],
                    "d_theta_hat_rmse": metrics["d_theta_hat_rmse"],
                    "max_f1_cmd": metrics["max_f1_cmd"],
                    "max_f2_cmd": metrics["max_f2_cmd"],
                    "max_f3_cmd": metrics["max_f3_cmd"],
                    "max_f4_cmd": metrics["max_f4_cmd"],
                    "saturation_hit": metrics["saturation_hit"],
                    "hover_success_flag": flags["hover_success_flag"],
                    "yaw_success_flag": flags["yaw_success_flag"],
                }
            )

    pairblock_summary = (
        Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_pairblock_full_summary.csv"
    )
    pairblock_run_plot = (
        Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_pairblock_full_run.png"
    )
    pairblock_comparison_plot = (
        Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_pairblock_full_comparison.png"
    )
    save_pairblock_full_summary_csv(rows=pairblock_rows, output_path=pairblock_summary)
    save_pairblock_full_run_plot(
        history=pairblock_histories["fault_m1_m2__estimated_lambda1234_dphidtheta_hover_full"],
        output_path=pairblock_run_plot,
    )
    save_pairblock_full_comparison_plot(rows=pairblock_rows, output_path=pairblock_comparison_plot)
    print(f"saved_pairblock_summary_csv={pairblock_summary}")
    print(f"saved_pairblock_run_plot={pairblock_run_plot}")
    print(f"saved_pairblock_comparison_plot={pairblock_comparison_plot}")

    pairblock_refined_duration = 10.0
    pairblock_refined_rows: list[dict[str, object]] = []
    pairblock_refined_histories: dict[str, SimulationHistory] = {}
    pairblock_refined_scenarios = [
        ("fault_m1", (1,)),
        ("fault_m2", (2,)),
        ("fault_m3", (3,)),
        ("fault_m4", (4,)),
        ("fault_m1_m3", (1, 3)),
        ("fault_m2_m4", (2, 4)),
        ("fault_m1_m2", (1, 2)),
    ]
    for scenario_idx, (scenario_name, faulty_motors) in enumerate(pairblock_refined_scenarios):
        for controller_name, compensation_mode in [
            ("estimated_lambda1234_dphidtheta_hover_full", "estimated_lambda1234_dphidtheta_hover_full"),
            (
                "estimated_lambda1234_dphidtheta_hover_full_refined",
                "estimated_lambda1234_dphidtheta_hover_full_refined",
            ),
        ]:
            history = simulate_case(
                case_name=f"{scenario_name}__{controller_name}",
                controller=controller,
                params=params,
                duration_s=pairblock_refined_duration,
                compensation_mode=compensation_mode,
                lambda_floor=lambda_floor,
                fault_severity=0.6,
                faulty_motors=faulty_motors,
                fault_enabled=True,
                tau_phi_disturbance=0.0,
                tau_theta_disturbance=0.0,
                k_cg_pitch=0.0,
                use_measurement_noise=False,
                random_seed=9500 + 10 * scenario_idx,
                verbose=False,
                initial_psi=0.0,
                hover_psi_target=0.0,
                yaw_hold_profile="hover_priority",
            )
            pairblock_refined_histories[f"{scenario_name}__{controller_name}"] = history
            metrics = compute_case_metrics(history=history, params=params)
            flags = compute_hover_robustness_flags(metrics=metrics)
            late_mask = history.times >= max(2.0, history.times[-1] - 1.0)
            pitch_healthy_side_drift = float("nan")
            roll_healthy_side_drift = float("nan")
            if scenario_name == "fault_m1":
                roll_healthy_side_drift = float(
                    0.5
                    * (
                        np.mean(np.abs(history.lambda_2_hat[late_mask] - 1.0))
                        + np.mean(np.abs(history.lambda_4_hat[late_mask] - 1.0))
                    )
                )
            elif scenario_name == "fault_m3":
                roll_healthy_side_drift = float(
                    0.5
                    * (
                        np.mean(np.abs(history.lambda_2_hat[late_mask] - 1.0))
                        + np.mean(np.abs(history.lambda_4_hat[late_mask] - 1.0))
                    )
                )
            elif scenario_name == "fault_m2":
                pitch_healthy_side_drift = float(
                    0.5
                    * (
                        np.mean(np.abs(history.lambda_1_hat[late_mask] - 1.0))
                        + np.mean(np.abs(history.lambda_3_hat[late_mask] - 1.0))
                    )
                )
            elif scenario_name == "fault_m4":
                pitch_healthy_side_drift = float(
                    0.5
                    * (
                        np.mean(np.abs(history.lambda_1_hat[late_mask] - 1.0))
                        + np.mean(np.abs(history.lambda_3_hat[late_mask] - 1.0))
                    )
                )

            pairblock_refined_rows.append(
                {
                    "scenario_name": scenario_name,
                    "controller_name": controller_name,
                    "faulty_motor_set": format_faulty_motor_set(faulty_motors),
                    "lambda_1_true": 0.6 if 1 in faulty_motors else 1.0,
                    "lambda_2_true": 0.6 if 2 in faulty_motors else 1.0,
                    "lambda_3_true": 0.6 if 3 in faulty_motors else 1.0,
                    "lambda_4_true": 0.6 if 4 in faulty_motors else 1.0,
                    "pitch_healthy_side_drift": pitch_healthy_side_drift,
                    "roll_healthy_side_drift": roll_healthy_side_drift,
                    "z_rmse": metrics["z_rmse"],
                    "psi_rmse": metrics["psi_rmse"],
                    "phi_rmse": metrics["phi_rmse"],
                    "theta_rmse": metrics["theta_rmse"],
                    "x_final_abs": metrics["x_final_abs"],
                    "y_final_abs": metrics["y_final_abs"],
                    "z_final_abs_error": metrics["z_final_abs_error"],
                    "psi_final_abs_error": metrics["psi_final_abs_error"],
                    "lambda_hat_rmse": metrics["lambda_hat_rmse"],
                    "lambda_hat_bias": metrics["lambda_hat_bias"],
                    "lambda_2_hat_rmse": metrics["lambda_2_hat_rmse"],
                    "lambda_2_hat_bias": metrics["lambda_2_hat_bias"],
                    "lambda_3_hat_rmse": metrics["lambda_3_hat_rmse"],
                    "lambda_3_hat_bias": metrics["lambda_3_hat_bias"],
                    "lambda_4_hat_rmse": metrics["lambda_4_hat_rmse"],
                    "lambda_4_hat_bias": metrics["lambda_4_hat_bias"],
                    "d_phi_hat_rmse": metrics["d_phi_hat_rmse"],
                    "d_theta_hat_rmse": metrics["d_theta_hat_rmse"],
                    "max_f1_cmd": metrics["max_f1_cmd"],
                    "max_f2_cmd": metrics["max_f2_cmd"],
                    "max_f3_cmd": metrics["max_f3_cmd"],
                    "max_f4_cmd": metrics["max_f4_cmd"],
                    "saturation_hit": metrics["saturation_hit"],
                    "hover_success_flag": flags["hover_success_flag"],
                    "yaw_success_flag": flags["yaw_success_flag"],
                }
            )

    pairblock_refined_summary = (
        Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_pairblock_refined_summary.csv"
    )
    pairblock_refined_run_plot = (
        Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_pairblock_refined_run.png"
    )
    pairblock_refined_comparison_plot = (
        Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_pairblock_refined_comparison.png"
    )
    save_pairblock_full_summary_csv(rows=pairblock_refined_rows, output_path=pairblock_refined_summary)
    save_pairblock_full_run_plot(
        history=pairblock_refined_histories["fault_m1_m2__estimated_lambda1234_dphidtheta_hover_full_refined"],
        output_path=pairblock_refined_run_plot,
    )
    save_pairblock_refined_comparison_plot(
        rows=pairblock_refined_rows,
        output_path=pairblock_refined_comparison_plot,
    )
    print(f"saved_pairblock_refined_summary_csv={pairblock_refined_summary}")
    print(f"saved_pairblock_refined_run_plot={pairblock_refined_run_plot}")
    print(f"saved_pairblock_refined_comparison_plot={pairblock_refined_comparison_plot}")

    pairblock_symmetric_duration = 10.0
    pairblock_symmetric_rows: list[dict[str, object]] = []
    pairblock_symmetric_histories: dict[str, SimulationHistory] = {}
    pairblock_symmetric_scenarios = [
        ("fault_m1", (1,)),
        ("fault_m2", (2,)),
        ("fault_m3", (3,)),
        ("fault_m4", (4,)),
        ("fault_m1_m3", (1, 3)),
        ("fault_m2_m4", (2, 4)),
        ("fault_m1_m2", (1, 2)),
    ]
    for scenario_idx, (scenario_name, faulty_motors) in enumerate(pairblock_symmetric_scenarios):
        for controller_name, compensation_mode in [
            ("estimated_lambda1234_dphidtheta_hover_full", "estimated_lambda1234_dphidtheta_hover_full"),
            (
                "estimated_lambda1234_dphidtheta_hover_full_symmetric",
                "estimated_lambda1234_dphidtheta_hover_full_symmetric",
            ),
        ]:
            history = simulate_case(
                case_name=f"{scenario_name}__{controller_name}",
                controller=controller,
                params=params,
                duration_s=pairblock_symmetric_duration,
                compensation_mode=compensation_mode,
                lambda_floor=lambda_floor,
                fault_severity=0.6,
                faulty_motors=faulty_motors,
                fault_enabled=True,
                tau_phi_disturbance=0.0,
                tau_theta_disturbance=0.0,
                k_cg_pitch=0.0,
                use_measurement_noise=False,
                random_seed=9800 + 10 * scenario_idx,
                verbose=False,
                initial_psi=0.0,
                hover_psi_target=0.0,
                yaw_hold_profile="hover_priority",
            )
            pairblock_symmetric_histories[f"{scenario_name}__{controller_name}"] = history
            metrics = compute_case_metrics(history=history, params=params)
            flags = compute_hover_robustness_flags(metrics=metrics)
            late_mask = history.times >= max(2.0, history.times[-1] - 1.0)
            pitch_healthy_side_drift = float("nan")
            roll_healthy_side_drift = float("nan")
            if scenario_name in {"fault_m1", "fault_m3"}:
                roll_healthy_side_drift = float(
                    0.5
                    * (
                        np.mean(np.abs(history.lambda_2_hat[late_mask] - 1.0))
                        + np.mean(np.abs(history.lambda_4_hat[late_mask] - 1.0))
                    )
                )
            elif scenario_name in {"fault_m2", "fault_m4"}:
                pitch_healthy_side_drift = float(
                    0.5
                    * (
                        np.mean(np.abs(history.lambda_1_hat[late_mask] - 1.0))
                        + np.mean(np.abs(history.lambda_3_hat[late_mask] - 1.0))
                    )
                )

            pairblock_symmetric_rows.append(
                {
                    "scenario_name": scenario_name,
                    "controller_name": controller_name,
                    "faulty_motor_set": format_faulty_motor_set(faulty_motors),
                    "lambda_1_true": 0.6 if 1 in faulty_motors else 1.0,
                    "lambda_2_true": 0.6 if 2 in faulty_motors else 1.0,
                    "lambda_3_true": 0.6 if 3 in faulty_motors else 1.0,
                    "lambda_4_true": 0.6 if 4 in faulty_motors else 1.0,
                    "pitch_healthy_side_drift": pitch_healthy_side_drift,
                    "roll_healthy_side_drift": roll_healthy_side_drift,
                    "z_rmse": metrics["z_rmse"],
                    "psi_rmse": metrics["psi_rmse"],
                    "phi_rmse": metrics["phi_rmse"],
                    "theta_rmse": metrics["theta_rmse"],
                    "x_final_abs": metrics["x_final_abs"],
                    "y_final_abs": metrics["y_final_abs"],
                    "z_final_abs_error": metrics["z_final_abs_error"],
                    "psi_final_abs_error": metrics["psi_final_abs_error"],
                    "lambda_hat_rmse": metrics["lambda_hat_rmse"],
                    "lambda_hat_bias": metrics["lambda_hat_bias"],
                    "lambda_2_hat_rmse": metrics["lambda_2_hat_rmse"],
                    "lambda_2_hat_bias": metrics["lambda_2_hat_bias"],
                    "lambda_3_hat_rmse": metrics["lambda_3_hat_rmse"],
                    "lambda_3_hat_bias": metrics["lambda_3_hat_bias"],
                    "lambda_4_hat_rmse": metrics["lambda_4_hat_rmse"],
                    "lambda_4_hat_bias": metrics["lambda_4_hat_bias"],
                    "d_phi_hat_rmse": metrics["d_phi_hat_rmse"],
                    "d_theta_hat_rmse": metrics["d_theta_hat_rmse"],
                    "max_f1_cmd": metrics["max_f1_cmd"],
                    "max_f2_cmd": metrics["max_f2_cmd"],
                    "max_f3_cmd": metrics["max_f3_cmd"],
                    "max_f4_cmd": metrics["max_f4_cmd"],
                    "saturation_hit": metrics["saturation_hit"],
                    "hover_success_flag": flags["hover_success_flag"],
                    "yaw_success_flag": flags["yaw_success_flag"],
                }
            )

    pairblock_symmetric_summary = (
        Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_pairblock_symmetric_summary.csv"
    )
    pairblock_symmetric_run_plot = (
        Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_pairblock_symmetric_run.png"
    )
    pairblock_symmetric_comparison_plot = (
        Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_pairblock_symmetric_comparison.png"
    )
    save_pairblock_full_summary_csv(rows=pairblock_symmetric_rows, output_path=pairblock_symmetric_summary)
    save_pairblock_full_run_plot(
        history=pairblock_symmetric_histories["fault_m1_m2__estimated_lambda1234_dphidtheta_hover_full_symmetric"],
        output_path=pairblock_symmetric_run_plot,
    )
    save_pairblock_symmetric_comparison_plot(
        rows=pairblock_symmetric_rows,
        output_path=pairblock_symmetric_comparison_plot,
    )
    print(f"saved_pairblock_symmetric_summary_csv={pairblock_symmetric_summary}")
    print(f"saved_pairblock_symmetric_run_plot={pairblock_symmetric_run_plot}")
    print(f"saved_pairblock_symmetric_comparison_plot={pairblock_symmetric_comparison_plot}")

    multi_motor_duration = 10.0
    lambda_fault_multi = 0.6
    multi_motor_rows: list[dict[str, object]] = []
    for combo_index, faulty_motors in enumerate(
        [combo for fault_count in range(1, 5) for combo in combinations((1, 2, 3, 4), fault_count)]
    ):
        _, row = run_multi_motor_experiment_case(
            controller=controller,
            params=params,
            lambda_floor=lambda_floor,
            duration_s=multi_motor_duration,
            faulty_motors=tuple(faulty_motors),
            lambda_fault=lambda_fault_multi,
            random_seed=9000 + combo_index,
        )
        multi_motor_rows.append(row)

    multi_motor_summary = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_multi_motor_experiment_summary.csv"
    multi_motor_single_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_multi_motor_single_faults.png"
    multi_motor_combo_plot = Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_multi_motor_combo_summary.png"
    save_multi_motor_experiment_summary_csv(rows=multi_motor_rows, output_path=multi_motor_summary)
    save_multi_motor_single_fault_plot(rows=multi_motor_rows, output_path=multi_motor_single_plot)
    save_multi_motor_combo_summary_plot(rows=multi_motor_rows, output_path=multi_motor_combo_plot)
    print(f"saved_multi_motor_summary_csv={multi_motor_summary}")
    print(f"saved_multi_motor_single_plot={multi_motor_single_plot}")
    print(f"saved_multi_motor_combo_plot={multi_motor_combo_plot}")

    structured_multi_motor_duration = 10.0
    structured_multi_motor_rows: list[dict[str, object]] = []
    for combo_index, faulty_motors in enumerate(
        [combo for fault_count in range(1, 5) for combo in combinations((1, 2, 3, 4), fault_count)]
    ):
        _, row = run_multi_motor_experiment_case(
            controller=controller,
            params=params,
            lambda_floor=lambda_floor,
            duration_s=structured_multi_motor_duration,
            faulty_motors=tuple(faulty_motors),
            lambda_fault=lambda_fault_multi,
            random_seed=12000 + combo_index,
            controller_name="estimated_lambda1234_dphidtheta_hover_full_symmetric",
            compensation_mode="estimated_lambda1234_dphidtheta_hover_full_symmetric",
            lambda_hat_scope="structured_pairblock",
        )
        structured_multi_motor_rows.append(row)

    structured_multi_motor_summary = (
        Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_multi_motor_structured_summary.csv"
    )
    structured_multi_motor_single_plot = (
        Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_multi_motor_structured_single_faults.png"
    )
    structured_multi_motor_combo_plot = (
        Path(__file__).resolve().parents[2] / "data" / "logs" / "quad3d_multi_motor_structured_combo_summary.png"
    )
    save_multi_motor_experiment_summary_csv(
        rows=structured_multi_motor_rows,
        output_path=structured_multi_motor_summary,
    )
    save_multi_motor_single_fault_plot(
        rows=structured_multi_motor_rows,
        output_path=structured_multi_motor_single_plot,
    )
    save_multi_motor_combo_summary_plot(
        rows=structured_multi_motor_rows,
        output_path=structured_multi_motor_combo_plot,
    )
    print(f"saved_structured_multi_motor_summary_csv={structured_multi_motor_summary}")
    print(f"saved_structured_multi_motor_single_plot={structured_multi_motor_single_plot}")
    print(f"saved_structured_multi_motor_combo_plot={structured_multi_motor_combo_plot}")

    return multi_motor_summary


if __name__ == "__main__":
    run_simulation()
