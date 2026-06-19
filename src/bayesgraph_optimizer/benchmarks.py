"""Benchmark surfaces used by BayesGraph-Optimizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Tuple, Union

import numpy as np

Numeric = Union[float, np.ndarray]
Bounds = Dict[str, Tuple[float, float]]


@dataclass(frozen=True)
class BenchmarkConfig:
    """Configuration needed to instantiate and describe a benchmark."""

    cls: Callable[[Mapping[str, Any], Bounds], Any]
    domain_name: str
    description: str
    params: Mapping[str, Any]
    bounds: Bounds


class PhotochemicalBenchmark:
    """A two-variable photochemical flow reaction yield surface."""

    def __init__(self, params: Mapping[str, float], bounds: Bounds):
        self.params = params
        self.var_ranges = bounds
        self.var_labels = {
            "x": "Light power density (W/m^2)",
            "y": "Residence time (min)",
            "z": "Yield (%)",
        }
        missing = {"k1_max", "Km", "k2_base", "A_in"} - set(params)
        if missing:
            raise ValueError(f"Missing photochemical parameters: {sorted(missing)}")

    def __call__(self, **kwargs: Numeric) -> Numeric:
        intensity = kwargs["I"]
        residence_time = kwargs["tau"]
        k1_max = self.params["k1_max"]
        km = self.params["Km"]
        k2_base = self.params["k2_base"]
        feed_concentration = self.params["A_in"]
        with np.errstate(divide="ignore", invalid="ignore"):
            k1 = k1_max * intensity / (km + intensity)
            k2 = k2_base * intensity
            denominator = (1 / residence_time + k2) * (1 + residence_time * k1)
            product_out = np.nan_to_num(np.true_divide(k1 * feed_concentration, denominator))
        return np.maximum((product_out / feed_concentration) * 100.0, 0)


class MultiPeakVolcanoBenchmark:
    """A non-convex ring-shaped surface with several local optima."""

    def __init__(self, params: Mapping[str, float], bounds: Bounds):
        self.params = params
        self.var_ranges = bounds
        self.var_labels = {"x": "Variable x", "y": "Variable y", "z": "Objective value"}
        missing = {"cx", "cy", "r0", "w", "H", "A1", "N1", "A2", "N2"} - set(params)
        if missing:
            raise ValueError(f"Missing volcano parameters: {sorted(missing)}")

    def __call__(self, **kwargs: Numeric) -> Numeric:
        x = kwargs["x"]
        y = kwargs["y"]
        p = self.params
        dx = x - p["cx"]
        dy = y - p["cy"]
        radius = np.sqrt(dx**2 + dy**2)
        theta = np.arctan2(dy, dx)
        ring = np.exp(-p["w"] * (radius - p["r0"]) ** 2)
        modulation = 1 + p["A1"] * np.cos(p["N1"] * theta) + p["A2"] * np.cos(p["N2"] * theta)
        return p["H"] * ring * modulation


class TerracedCliffBenchmark:
    """A discontinuous terraced surface with abrupt region changes."""

    def __init__(self, params: Mapping[str, Any], bounds: Bounds):
        self.params = params
        self.var_ranges = bounds
        self.var_labels = {"x": "Variable x", "y": "Variable y", "z": "Objective value"}

    def __call__(self, **kwargs: Numeric) -> Numeric:
        x = kwargs["x"]
        y = kwargs["y"]
        p = self.params
        bottom_land = p["amp1"] * np.exp(-p["w1"] * ((x - p["c1x"]) ** 2 + (y - p["c1y"]) ** 2))
        wave1 = (np.sin(p["k2a"] * x) + np.cos(p["k2a"] * y)) ** 2
        wave2 = np.sin(p["k2b"] * y) * np.cos(p["k2b"] * x)
        complex_land = p["amp2a"] * wave1 + p["amp2b"] * wave2
        conditions = [y < p["b1y"], (y >= p["b1y"]) & (y < p["b2y"]), y >= p["b2y"]]
        choices = [p["h_bottom"] + bottom_land, p["h_middle"] + complex_land, p["h_top"] + p["amp3"]]
        return np.select(conditions, choices, default=0.0)


class NeedleInHaystackBenchmark:
    """A sparse surface with narrow high-value needles in a flat field."""

    def __init__(self, params: Mapping[str, Any], bounds: Bounds):
        self.haystack_height = params["haystack_height"]
        self.needles = params["needles"]
        self.var_ranges = bounds
        self.var_labels = {"x": "Variable x", "y": "Variable y", "z": "Objective value"}

    def __call__(self, **kwargs: Numeric) -> Numeric:
        x = kwargs["x"]
        y = kwargs["y"]
        value = np.full_like(x, self.haystack_height, dtype=float)
        for needle in self.needles:
            dx = x - needle["cx"]
            dy = y - needle["cy"]
            value += needle["H"] * np.exp(-needle["w"] * (dx**2 + dy**2))
        return value


BENCHMARKS: Dict[str, BenchmarkConfig] = {
    "photochemical": BenchmarkConfig(
        cls=PhotochemicalBenchmark,
        domain_name="photochemical flow chemistry",
        description=(
            "A photochemical flow reaction where yield depends on light power density and "
            "residence time. Product formation saturates with light intensity, while excessive "
            "intensity or residence time increases photodegradation."
        ),
        params={"k1_max": 5.0, "Km": 80.0, "k2_base": 0.001, "A_in": 1.0},
        bounds={"I": (0.1, 50.0), "tau": (1.0, 600.0)},
    ),
    "volcano": BenchmarkConfig(
        cls=MultiPeakVolcanoBenchmark,
        domain_name="multi-peak surface optimization",
        description=(
            "A complex asymmetric ring surface with a low central basin, multiple local peaks, "
            "and a globally best sector along the ring."
        ),
        params={"cx": 0.0, "cy": 0.0, "r0": 3.0, "w": 2.0, "H": 1.0, "A1": 0.3, "N1": 5.0, "A2": 0.2, "N2": 3.0},
        bounds={"x": (-5.0, 5.0), "y": (-5.0, 5.0)},
    ),
    "cliff": BenchmarkConfig(
        cls=TerracedCliffBenchmark,
        domain_name="discontinuous terraced optimization",
        description=(
            "A three-region discontinuous surface that tests whether an optimizer can cross "
            "abrupt boundaries and search separate plateaus."
        ),
        params={
            "h_bottom": 0.5,
            "h_middle": 1.0,
            "h_top": 0.2,
            "b1y": -3.0,
            "b2y": 3.0,
            "amp1": 0.5,
            "w1": 0.3,
            "c1x": 2.0,
            "c1y": -6.5,
            "amp2a": 0.4,
            "k2a": 4,
            "amp2b": 0.2,
            "k2b": 8,
            "amp3": 0.0,
        },
        bounds={"x": (-10.0, 10.0), "y": (-10.0, 10.0)},
    ),
    "haystack": BenchmarkConfig(
        cls=NeedleInHaystackBenchmark,
        domain_name="sparse signal optimization",
        description=(
            "A needle-in-a-haystack function with a mostly flat low-value field and several "
            "extremely narrow high-value peaks."
        ),
        params={
            "haystack_height": 0.05,
            "needles": [
                {"cx": 7.5, "cy": 2.5, "H": 0.8, "w": 1200},
                {"cx": -5.0, "cy": -5.0, "H": 0.6, "w": 1000},
                {"cx": 2.5, "cy": 7.5, "H": 1.0, "w": 1500},
                {"cx": -8.0, "cy": 8.0, "H": 0.7, "w": 1100},
            ],
        },
        bounds={"x": (-10.0, 10.0), "y": (-10.0, 10.0)},
    ),
}


def list_benchmarks() -> list[str]:
    """Return benchmark names in stable alphabetical order."""

    return sorted(BENCHMARKS)


def get_benchmark_config(name: str) -> BenchmarkConfig:
    """Return a benchmark configuration by name."""

    try:
        return BENCHMARKS[name]
    except KeyError as exc:
        available = ", ".join(list_benchmarks())
        raise ValueError(f"Unknown benchmark '{name}'. Available benchmarks: {available}") from exc


def create_benchmark(name: str) -> Any:
    """Instantiate a benchmark by name."""

    config = get_benchmark_config(name)
    return config.cls(params=config.params, bounds=config.bounds)
