import numpy as np

from bayesgraph_optimizer.benchmarks import BENCHMARKS, create_benchmark, list_benchmarks


def test_expected_benchmarks_are_available():
    assert list_benchmarks() == ["cliff", "haystack", "photochemical", "volcano"]


def test_create_benchmark_evaluates_scalar_and_grid():
    benchmark = create_benchmark("volcano")
    scalar = benchmark(x=0.0, y=3.0)
    assert isinstance(float(scalar), float)

    xs = np.array([[0.0, 1.0]])
    ys = np.array([[3.0, 4.0]])
    grid = benchmark(x=xs, y=ys)
    assert grid.shape == xs.shape


def test_benchmark_configs_have_bounds_and_description():
    for config in BENCHMARKS.values():
        assert config.bounds
        assert config.description
        assert config.domain_name
