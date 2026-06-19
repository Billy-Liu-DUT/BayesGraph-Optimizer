<p align="center">
  <img src="docs/assets/logo.svg" alt="BayesGraph-Optimizer logo" width="760">
</p>

# BayesGraph-Optimizer

BayesGraph-Optimizer is a pip-installable research toolkit for LLM-guided Bayesian optimization. It turns each optimization run into an inspectable BayesGraph: a JSON state containing the search space, observations, Gaussian-process posterior grid, acquisition suggestion, LLM reasoning, and final scores.

The project includes four benchmark surfaces, a classical Bayesian optimization baseline, a Gemini-backed LLM runner, command-line tools, demo figures, and a technical report.

## Installation

From a local checkout:

```bash
pip install -e .
```

With development tools:

```bash
pip install -e ".[dev]"
```

With Gemini support:

```bash
pip install -e ".[llm]"
```

After the repository is published on GitHub, it can also be installed directly from the repository URL by running `pip install git+` followed immediately by the HTTPS clone URL.

## Quick Start

List available benchmark surfaces:

```bash
bayesgraph list-benchmarks
```

Render a benchmark landscape:

```bash
bayesgraph visualize --benchmark volcano --output demo/benchmark_visuals
```

Run the classical Bayesian optimization baseline:

```bash
bayesgraph run-classical --benchmark volcano --iterations 10 --initial 5 --output demo/optimization_results
```

Run the LLM-guided workflow with Gemini:

```bash
set GEMINI_API_KEY=your_key_here
bayesgraph run-llm --benchmark photochemical --model gemini-2.5-pro --iterations 5 --initial 5
```

On macOS or Linux, use `export GEMINI_API_KEY=your_key_here`.

## Python API

```python
from bayesgraph_optimizer.benchmarks import create_benchmark, get_benchmark_config
from bayesgraph_optimizer.core import ClassicalBayesianOptimizer

config = get_benchmark_config("volcano")
benchmark = create_benchmark("volcano")

optimizer = ClassicalBayesianOptimizer(
    objective_func=benchmark,
    bounds=config.bounds,
    kernel_config={"name": "matern", "params": {"nu": 2.5}},
    random_state=7,
)
result = optimizer.optimize(n_iterations=5, n_initial_points=5)

print(result.best_point, result.best_value)
```

## Demo Gallery

Benchmark landscapes:

| Photochemical | Volcano |
| --- | --- |
| ![Photochemical benchmark](demo/benchmark_visuals/benchmark_photochemical.png) | ![Volcano benchmark](demo/benchmark_visuals/benchmark_volcano.png) |

| Cliff | Haystack |
| --- | --- |
| ![Cliff benchmark](demo/benchmark_visuals/benchmark_cliff.png) | ![Haystack benchmark](demo/benchmark_visuals/benchmark_haystack.png) |

Representative optimization traces:

| Photochemical | Volcano |
| --- | --- |
| ![Photochemical optimization](demo/optimization_results/plan_A_photochemical_default.png) | ![Volcano optimization](demo/optimization_results/plan_B_volcano_aggressive_search.png) |

| Cliff | Haystack |
| --- | --- |
| ![Cliff optimization](demo/optimization_results/plan_C_cliff_rbf_kernel_test.png) | ![Haystack optimization](demo/optimization_results/plan_D_haystack_long_run.png) |

## Benchmarks

- `photochemical`: a flow-chemistry yield model with saturation and photodegradation trade-offs.
- `volcano`: a ring-shaped multimodal surface with local optima.
- `cliff`: a discontinuous terraced surface with abrupt region changes.
- `haystack`: a sparse needle-in-a-haystack objective with narrow peaks.

## Security

Do not hard-code API keys in source files. The Gemini runner reads credentials from `GEMINI_API_KEY` by default.

## License

This project is licensed under Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (`CC BY-NC-SA 4.0`). Commercial use is not permitted. Derivative works must use the same license and provide attribution.
