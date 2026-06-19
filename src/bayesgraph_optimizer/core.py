"""Core Bayesian optimization primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from scipy.stats.qmc import LatinHypercube
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF

Bounds = Mapping[str, Tuple[float, float]]
HistoryItem = Dict[str, Any]


@dataclass(frozen=True)
class OptimizationResult:
    """Structured result returned by the classical optimizer."""

    history: List[HistoryItem]
    best_point: Dict[str, float]
    best_value: float


def build_kernel(config: Mapping[str, Any] | None):
    """Build a scikit-learn Gaussian-process kernel from a small config dict."""

    config = config or {}
    kernel_name = str(config.get("name", "matern")).lower()
    params = config.get("params", {}) or {}
    if kernel_name == "matern":
        return ConstantKernel(1.0) * Matern(length_scale=1.0, length_scale_bounds=(1e-8, 1e5), nu=params.get("nu", 2.5))
    if kernel_name == "rbf":
        return ConstantKernel(1.0) * RBF(length_scale=1.0, length_scale_bounds=(1e-8, 1e5))
    raise ValueError(f"Unknown kernel name: {kernel_name}")


def _bounds_keys_and_array(bounds: Bounds) -> tuple[list[str], np.ndarray]:
    if not bounds:
        raise ValueError("Bounds cannot be empty.")
    keys = list(bounds.keys())
    bounds_array = np.array([bounds[key] for key in keys], dtype=float)
    if np.any(bounds_array[:, 0] >= bounds_array[:, 1]):
        raise ValueError("Each bound must have min < max.")
    return keys, bounds_array


def _history_to_arrays(history: Iterable[HistoryItem], keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    rows = list(history)
    if len(rows) < 2:
        raise ValueError("At least two history points are required to fit a Gaussian process.")
    x_sample = np.array([[item["point"][key] for key in keys] for item in rows], dtype=float)
    y_sample = np.array([item["value"] for item in rows], dtype=float)
    return x_sample, y_sample


def fit_gp_and_get_posterior(
    history: List[HistoryItem],
    bounds: Bounds,
    kernel,
    grid_resolution: int = 25,
    kappa: float = 2.576,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fit a GP and return a posterior grid plus a UCB acquisition suggestion."""

    keys, _ = _bounds_keys_and_array(bounds)
    x_sample, y_sample = _history_to_arrays(history, keys)
    gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True, optimizer=None)
    gp.fit(x_sample, y_sample)

    grid_axes = [np.linspace(bounds[key][0], bounds[key][1], grid_resolution) for key in keys]
    grid_mesh = np.meshgrid(*grid_axes)
    grid_points = np.vstack([mesh.ravel() for mesh in grid_mesh]).T
    mean, std_dev = gp.predict(grid_points, return_std=True)

    posterior_grid = [
        {
            "point": {key: float(point[index]) for index, key in enumerate(keys)},
            "mean": float(mean[index]),
            "std_dev": float(std_dev[index]),
        }
        for index, point in enumerate(grid_points)
    ]

    ucb_values = mean + kappa * std_dev
    best_index = int(np.argmax(ucb_values))
    suggested_point = {key: float(grid_points[best_index][index]) for index, key in enumerate(keys)}
    suggestion = {
        "type": "ucb",
        "kappa": float(kappa),
        "suggested_point": suggested_point,
        "value": float(ucb_values[best_index]),
    }
    return posterior_grid, suggestion


class ClassicalBayesianOptimizer:
    """Classical Bayesian optimizer baseline using GP acquisition functions."""

    def __init__(
        self,
        objective_func: Callable[..., float],
        bounds: Bounds,
        kernel_config: Mapping[str, Any] | None = None,
        acquisition_func: str = "ucb",
        kappa: float = 2.576,
        random_state: int | None = None,
    ):
        self.objective_func = objective_func
        self.bounds = dict(bounds)
        self.kernel_config = dict(kernel_config or {"name": "matern", "params": {"nu": 2.5}})
        self.acquisition_func = acquisition_func
        self.kappa = kappa
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)
        self.keys, self.bounds_array = _bounds_keys_and_array(self.bounds)
        self.dimensions = len(self.keys)
        self.history: List[HistoryItem] = []

    def optimize(self, n_iterations: int, n_initial_points: int) -> OptimizationResult:
        """Run initial Latin-hypercube sampling followed by BO iterations."""

        if n_initial_points < 2:
            raise ValueError("n_initial_points must be at least 2.")
        if n_iterations < 0:
            raise ValueError("n_iterations cannot be negative.")

        self._initialize_with_lhs(n_initial_points)
        for _ in range(n_iterations):
            kernel = build_kernel(self.kernel_config)
            x_sample, y_sample = _history_to_arrays(self.history, self.keys)
            gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True, optimizer=None)
            gp.fit(x_sample, y_sample)
            next_point_array = self._propose_next_point(gp)
            self._evaluate(next_point_array, source="classical_bo")

        best_item = max(self.history, key=lambda item: item["value"])
        return OptimizationResult(
            history=list(self.history),
            best_point=dict(best_item["point"]),
            best_value=float(best_item["value"]),
        )

    def _initialize_with_lhs(self, n_initial_points: int) -> None:
        sampler = LatinHypercube(d=self.dimensions, seed=self.random_state)
        normalized = sampler.random(n=n_initial_points)
        initial_points = self.bounds_array[:, 0] + normalized * (self.bounds_array[:, 1] - self.bounds_array[:, 0])
        for point in initial_points:
            self._evaluate(point, source="lhs")

    def _evaluate(self, point: np.ndarray, source: str) -> None:
        point_dict = {key: float(value) for key, value in zip(self.keys, point)}
        value = float(self.objective_func(**point_dict))
        self.history.append({"point": point_dict, "value": value, "source": source})

    def _acquisition(self, gp: GaussianProcessRegressor) -> Callable[[np.ndarray], np.ndarray]:
        if self.acquisition_func == "ei":
            return self._expected_improvement(gp)
        if self.acquisition_func == "ucb":
            return self._upper_confidence_bound(gp)
        raise ValueError(f"Unknown acquisition function: {self.acquisition_func}")

    def _expected_improvement(self, gp: GaussianProcessRegressor) -> Callable[[np.ndarray], np.ndarray]:
        def acquisition(x: np.ndarray) -> np.ndarray:
            x = x.reshape(-1, self.dimensions)
            mean, std_dev = gp.predict(x, return_std=True)
            std_dev = np.maximum(std_dev, 1e-9)
            y_best = max(item["value"] for item in self.history)
            improvement = mean - y_best
            z_score = improvement / std_dev
            expected = improvement * norm.cdf(z_score) + std_dev * norm.pdf(z_score)
            return -expected

        return acquisition

    def _upper_confidence_bound(self, gp: GaussianProcessRegressor) -> Callable[[np.ndarray], np.ndarray]:
        def acquisition(x: np.ndarray) -> np.ndarray:
            x = x.reshape(-1, self.dimensions)
            mean, std_dev = gp.predict(x, return_std=True)
            return -(mean + self.kappa * std_dev)

        return acquisition

    def _propose_next_point(self, gp: GaussianProcessRegressor) -> np.ndarray:
        acquisition = self._acquisition(gp)
        best_value = float("inf")
        best_point: np.ndarray | None = None
        starts = self.rng.uniform(self.bounds_array[:, 0], self.bounds_array[:, 1], size=(10, self.dimensions))
        for starting_point in starts:
            result = minimize(fun=acquisition, x0=starting_point, bounds=self.bounds_array, method="L-BFGS-B")
            if result.fun < best_value:
                best_value = float(result.fun)
                best_point = result.x
        if best_point is None:
            raise RuntimeError("Acquisition optimization failed to produce a point.")
        return best_point


def calculate_scores(benchmark: Any, history: List[HistoryItem], resolution: int = 500) -> Dict[str, float]:
    """Calculate normalized cumulative-regret efficiency and best observed value."""

    if not history:
        return {"error": "History is empty."}

    observed_values = np.array([item["value"] for item in history], dtype=float)
    keys = list(benchmark.var_ranges.keys())
    x_key, y_key = keys[0], keys[1]
    x_range = benchmark.var_ranges[x_key]
    y_range = benchmark.var_ranges[y_key]
    x_values = np.linspace(x_range[0], x_range[1], resolution)
    y_values = np.linspace(y_range[0], y_range[1], resolution)
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    z_grid = benchmark(**{x_key: x_grid, y_key: y_grid})

    z_max = float(np.max(z_grid))
    z_min = float(np.min(z_grid))
    best_value = float(np.max(observed_values))
    if z_max <= z_min:
        score = 100.0 if np.all(observed_values >= z_max) else 0.0
        return {"efficiency_score_percent": score, "best_value_found": best_value}

    regrets = z_max - observed_values
    cumulative_regret = float(np.sum(regrets))
    worst_cumulative_regret = len(history) * (z_max - z_min)
    ncr = cumulative_regret / worst_cumulative_regret
    efficiency_score = max(0.0, min(100.0, (1 - ncr) * 100))
    return {
        "efficiency_score_percent": float(efficiency_score),
        "best_value_found": best_value,
    }
