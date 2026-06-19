"""Run a small classical Bayesian optimization demo."""

from bayesgraph_optimizer.benchmarks import create_benchmark, get_benchmark_config
from bayesgraph_optimizer.core import ClassicalBayesianOptimizer
from bayesgraph_optimizer.visualization import plot_optimization_trace


def main() -> None:
    config = get_benchmark_config("volcano")
    benchmark = create_benchmark("volcano")
    optimizer = ClassicalBayesianOptimizer(
        objective_func=benchmark,
        bounds=config.bounds,
        kernel_config={"name": "matern", "params": {"nu": 2.5}},
        random_state=7,
    )
    result = optimizer.optimize(n_iterations=5, n_initial_points=5)
    plot_optimization_trace(benchmark, result.history, "Classical BO on volcano", "demo/optimization_results/example_volcano_trace.png")
    print(result.best_point, result.best_value)


if __name__ == "__main__":
    main()
