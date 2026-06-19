"""Visualization helpers for benchmark landscapes and optimization traces."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping

_mpl_config_dir = Path(tempfile.gettempdir()) / "bayesgraph_optimizer_matplotlib"
_mpl_config_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_config_dir))

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

plt.rcParams["axes.unicode_minus"] = False


def _surface_grid(benchmark: Any, resolution: int):
    keys = list(benchmark.var_ranges.keys())
    x_key, y_key = keys[0], keys[1]
    x_range = benchmark.var_ranges[x_key]
    y_range = benchmark.var_ranges[y_key]
    x_values = np.linspace(x_range[0], x_range[1], resolution)
    y_values = np.linspace(y_range[0], y_range[1], resolution)
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    z_grid = benchmark(**{x_key: x_grid, y_key: y_grid})
    return keys, x_values, y_values, x_grid, y_grid, z_grid


def plot_benchmark_landscape(
    benchmark: Any,
    benchmark_name: str,
    output_path: str | Path,
    resolution: int = 250,
    dpi: int = 150,
) -> Path:
    """Render a benchmark landscape to a PNG file."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    keys, x_values, y_values, x_grid, y_grid, z_grid = _surface_grid(benchmark, resolution)
    x_key, y_key = keys[0], keys[1]

    fig, ax = plt.subplots(figsize=(10, 7))
    contour = ax.contourf(x_grid, y_grid, z_grid, levels=80, cmap="viridis")
    cbar = fig.colorbar(contour, ax=ax, pad=0.02)
    cbar.set_label(benchmark.var_labels["z"], fontsize=11, rotation=270, labelpad=16)

    max_index = np.unravel_index(np.argmax(z_grid), z_grid.shape)
    true_max_y = y_values[max_index[0]]
    true_max_x = x_values[max_index[1]]
    true_max_value = float(np.max(z_grid))
    ax.scatter(
        true_max_x,
        true_max_y,
        marker="*",
        color="gold",
        s=260,
        edgecolors="black",
        zorder=10,
        label=f"Grid optimum ({true_max_value:.2f})",
    )

    if benchmark_name == "cliff":
        ax.axhline(y=benchmark.params["b1y"], color="white", linestyle="--", alpha=0.75, label="Terrace boundary")
        ax.axhline(y=benchmark.params["b2y"], color="white", linestyle="--", alpha=0.75)

    if benchmark_name == "haystack":
        max_height = max(needle["H"] for needle in benchmark.needles)
        for index, needle in enumerate(benchmark.needles):
            color = "gold" if needle["H"] == max_height else "white"
            ax.scatter(
                needle["cx"],
                needle["cy"],
                s=160,
                facecolors="none",
                edgecolors=color,
                linewidth=1.8,
                zorder=9,
                label="Needle centers" if index == 0 else "",
            )

    ax.set_title(f"{benchmark_name.capitalize()} benchmark landscape", fontsize=14)
    ax.set_xlabel(benchmark.var_labels.get("x", x_key))
    ax.set_ylabel(benchmark.var_labels.get("y", y_key))
    ax.legend(fontsize=9)
    if benchmark_name in {"volcano", "cliff", "haystack"}:
        ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_optimization_trace(
    benchmark: Any,
    history: Iterable[Mapping[str, Any]],
    title: str,
    output_path: str | Path,
    resolution: int = 220,
    dpi: int = 150,
) -> Path:
    """Render the sampled optimization trace over the benchmark landscape."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    history = list(history)
    keys, x_values, y_values, x_grid, y_grid, z_grid = _surface_grid(benchmark, resolution)
    x_key, y_key = keys[0], keys[1]
    x_range = benchmark.var_ranges[x_key]
    y_range = benchmark.var_ranges[y_key]

    fig, ax = plt.subplots(figsize=(10, 7))
    contour = ax.contourf(x_grid, y_grid, z_grid, levels=80, cmap="viridis")
    cbar = fig.colorbar(contour, ax=ax, pad=0.02)
    cbar.set_label(benchmark.var_labels["z"], fontsize=11, rotation=270, labelpad=16)

    max_index = np.unravel_index(np.argmax(z_grid), z_grid.shape)
    ax.scatter(
        x_values[max_index[1]],
        y_values[max_index[0]],
        marker="*",
        color="gold",
        s=260,
        edgecolors="black",
        zorder=10,
        label="Grid optimum",
    )

    if history:
        color_map = plt.get_cmap("coolwarm_r", len(history))
        for index, item in enumerate(history):
            point = item["point"]
            x_value = point[x_key]
            y_value = point[y_key]
            is_latest = index == len(history) - 1
            ax.scatter(
                x_value,
                y_value,
                s=170 if is_latest else 120,
                c=[color_map(index)],
                edgecolors="cyan" if is_latest else "black",
                linewidth=1.4,
                zorder=5,
            )
            ax.text(
                x_value + 0.015 * (x_range[1] - x_range[0]),
                y_value,
                str(index + 1),
                fontsize=9,
                color="white",
                weight="bold",
                zorder=6,
                path_effects=[patheffects.withStroke(linewidth=2, foreground="black")],
            )
        norm = mcolors.Normalize(vmin=1, vmax=len(history))
        mapper = plt.cm.ScalarMappable(cmap=color_map, norm=norm)
        mapper.set_array([])
        cbar_points = fig.colorbar(mapper, ax=ax, pad=0.08, aspect=30)
        cbar_points.set_label("Sample order", fontsize=10, rotation=270, labelpad=14)
        cbar_points.locator = MaxNLocator(integer=True)
        cbar_points.update_ticks()

    ax.set_title(title, fontsize=13)
    ax.set_xlabel(benchmark.var_labels.get("x", x_key))
    ax.set_ylabel(benchmark.var_labels.get("y", y_key))
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path
