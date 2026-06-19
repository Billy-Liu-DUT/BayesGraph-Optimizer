"""Render all benchmark landscapes into the demo folder."""

from bayesgraph_optimizer.benchmarks import create_benchmark, list_benchmarks
from bayesgraph_optimizer.visualization import plot_benchmark_landscape


def main() -> None:
    for name in list_benchmarks():
        plot_benchmark_landscape(create_benchmark(name), name, f"demo/benchmark_visuals/benchmark_{name}.png")


if __name__ == "__main__":
    main()
