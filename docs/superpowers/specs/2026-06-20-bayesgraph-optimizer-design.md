# BayesGraph-Optimizer Design

## Goal

Turn the existing LLM-guided Bayesian optimization prototype into a high-quality, pip-installable open-source Python project named `BayesGraph-Optimizer`.

The finished project should be useful to researchers and engineers who want to study or run Bayesian optimization workflows where a language model reasons over a structured optimization state called a BayesGraph.

## Distribution Target

- Package name: `bayesgraph-optimizer`
- Import package: `bayesgraph_optimizer`
- Console command: `bayesgraph`
- Local install target: `pip install -e .`
- GitHub install target: install from the final published `BayesGraph-Optimizer` repository URL with `pip install git+https://...`.

PyPI metadata should be included so the project can later be published to PyPI without another structural rewrite.

## License

Use Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (`CC BY-NC-SA 4.0`) for code, documentation, demo images, and logo assets.

The README must state that commercial use is not permitted and that derivatives must use the same license.

## Architecture

The repository will become a `src`-layout Python package:

```text
BayesGraph-Optimizer/
  src/bayesgraph_optimizer/
    __init__.py
    benchmarks.py
    core.py
    llm.py
    prompts.py
    runner.py
    visualization.py
    cli.py
  examples/
    run_classical_bo.py
    run_llm_guided_bo.py
    visualize_benchmarks.py
  tests/
    test_benchmarks.py
    test_core.py
    test_runner.py
  demo/
    benchmark_visuals/
    optimization_results/
  docs/
    technical_report.md
    assets/
      logo.svg
  README.md
  LICENSE
  pyproject.toml
  .gitignore
```

## Components

### Benchmarks

`benchmarks.py` will expose four benchmark surfaces:

- `PhotochemicalBenchmark`
- `MultiPeakVolcanoBenchmark`
- `TerracedCliffBenchmark`
- `NeedleInHaystackBenchmark`

It will also expose `BENCHMARKS`, `get_benchmark_config(name)`, and `create_benchmark(name)` helpers.

### Core Optimizer

`core.py` will contain the deterministic Bayesian optimization machinery:

- Kernel construction for Matern and RBF kernels.
- Gaussian-process fitting and posterior grid generation.
- UCB and expected-improvement proposal logic.
- Normalized cumulative-regret style scoring.
- A `ClassicalBayesianOptimizer` class for non-LLM baselines.

The old duplicated logic in `bayesian_optimizer.py` and `optimizer_core.py` will be consolidated here.

### LLM Integration

`llm.py` will contain the Gemini integration behind a small client interface. API keys must come from `GEMINI_API_KEY` or explicit user input, never from source code.

The package should still import without Gemini installed only if practical. If this is too awkward, Gemini will be an optional dependency group and LLM commands will fail with a clear message when the dependency or key is missing.

### Runner

`runner.py` will orchestrate BayesGraph runs:

- Initialize strategic points from the LLM.
- Evaluate benchmark points.
- Build/update the BayesGraph JSON state.
- Resume incomplete runs.
- Save iteration visualizations.
- Return structured run summaries for CLI and tests.

### Visualization

`visualization.py` will create benchmark landscape figures and optimization trace figures. It should use a non-interactive backend for CLI runs so commands work in headless environments.

### CLI

`cli.py` will provide:

```bash
bayesgraph list-benchmarks
bayesgraph visualize --benchmark photochemical --output demo/benchmark_visuals
bayesgraph run-classical --benchmark volcano --iterations 20 --initial 8
bayesgraph run-llm --benchmark photochemical --iterations 15 --initial 5 --model gemini-2.5-pro
```

The CLI must not require editing Python files.

## Documentation

README must include:

- Logo and project tagline.
- What problem the project solves.
- Installation instructions.
- Quick-start CLI examples.
- Python API example.
- Demo image gallery using selected existing figures.
- License and non-commercial notice.

`docs/technical_report.md` must explain:

- Motivation for LLM-guided Bayesian optimization.
- BayesGraph state representation.
- Algorithm workflow.
- Gaussian-process and acquisition-function details.
- Benchmark functions.
- Experimental observations from the included demo figures.
- Limitations and future work.

## Assets And Cleanup

Keep a curated set of already generated images:

- Benchmark landscape images in `demo/benchmark_visuals/`.
- Representative optimization result images in `demo/optimization_results/`.

Remove generated caches and local-only files:

- `__pycache__/`
- `.idea/`
- transient `run_visuals_*` folders except any chosen images copied into `demo/`
- root-level generated graph JSON files if present

Do not delete original source content until its reusable functionality has been moved into the package.

## Logo

Create an original project logo as `docs/assets/logo.svg`. It should visually combine a graph/network motif, a Bayesian contour or posterior motif, and an optimization target marker. The logo must be usable under the project license.

## Quality Gates

Before completion:

- `python -m pip install -e .` succeeds.
- `python -m pytest` succeeds.
- `bayesgraph list-benchmarks` succeeds.
- `bayesgraph visualize --benchmark volcano --output tmp_visual_check` produces an image.
- README and technical report have no placeholder sections.
- No source file contains the old hard-coded API key.
- Git repository is initialized and has a clean, meaningful first commit.

Publishing to GitHub requires a configured GitHub CLI or authenticated git remote. If credentials are unavailable, prepare the repository locally and report the exact publish command.
