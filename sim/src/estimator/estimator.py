"""Minimal residual-based estimator scaffold."""

from __future__ import annotations

import numpy as np


def compute_residual(simulated_state: np.ndarray, measured_state: np.ndarray) -> np.ndarray:
    """Return the state residual between simulated and measured signals."""
    return measured_state - simulated_state


def compute_error_metric(residual: np.ndarray) -> float:
    """Use an L2 norm as a compact scalar error metric."""
    return float(np.linalg.norm(residual, ord=2))


def main() -> None:
    rng = np.random.default_rng(seed=7)
    simulated_state = np.array([1.5, 0.2], dtype=float)
    measurement_noise = rng.normal(loc=0.0, scale=[0.05, 0.02], size=2)
    measured_state = simulated_state + measurement_noise

    residual = compute_residual(simulated_state, measured_state)
    error_metric = compute_error_metric(residual)

    print("simulated_state:", simulated_state)
    print("measured_state:", measured_state)
    print("residual:", residual)
    print(f"error_metric: {error_metric:0.6f}")


if __name__ == "__main__":
    main()
