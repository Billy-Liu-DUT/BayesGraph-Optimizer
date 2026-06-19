from bayesgraph_optimizer.benchmarks import create_benchmark, get_benchmark_config
from bayesgraph_optimizer.core import (
    ClassicalBayesianOptimizer,
    build_kernel,
    calculate_scores,
    fit_gp_and_get_posterior,
)


def test_build_kernel_accepts_matern_and_rbf():
    assert "Matern" in str(build_kernel({"name": "matern", "params": {"nu": 2.5}}))
    assert "RBF" in str(build_kernel({"name": "rbf", "params": {}}))


def test_posterior_returns_grid_and_acquisition_suggestion():
    bounds = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}
    history = [
        {"point": {"x": -1.0, "y": -1.0}, "value": 0.0},
        {"point": {"x": 0.0, "y": 0.0}, "value": 1.0},
        {"point": {"x": 1.0, "y": 1.0}, "value": 0.2},
    ]
    grid, suggestion = fit_gp_and_get_posterior(history, bounds, build_kernel({"name": "rbf"}), grid_resolution=5)
    assert len(grid) == 25
    assert suggestion["type"] == "ucb"
    assert set(suggestion["suggested_point"]) == {"x", "y"}


def test_classical_optimizer_runs_small_loop():
    config = get_benchmark_config("volcano")
    benchmark = create_benchmark("volcano")
    optimizer = ClassicalBayesianOptimizer(
        objective_func=benchmark,
        bounds=config.bounds,
        kernel_config={"name": "matern", "params": {"nu": 2.5}},
        random_state=7,
    )
    result = optimizer.optimize(n_iterations=1, n_initial_points=3)
    assert len(result.history) == 4
    assert result.best_value == max(item["value"] for item in result.history)


def test_calculate_scores_reports_best_value():
    benchmark = create_benchmark("volcano")
    history = [
        {"point": {"x": 0.0, "y": 3.0}, "value": float(benchmark(x=0.0, y=3.0))},
        {"point": {"x": 2.0, "y": 2.0}, "value": float(benchmark(x=2.0, y=2.0))},
    ]
    scores = calculate_scores(benchmark, history, resolution=40)
    assert scores["best_value_found"] == max(item["value"] for item in history)
    assert 0.0 <= scores["efficiency_score_percent"] <= 100.0
