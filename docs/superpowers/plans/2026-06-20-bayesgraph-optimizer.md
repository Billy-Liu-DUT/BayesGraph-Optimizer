# BayesGraph-Optimizer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:superpowers-subagent-driven-development (recommended) or superpowers:superpowers-executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `BayesGraph-Optimizer` as a pip-installable Python package with CLI commands, tests, documentation, demo images, logo assets, and GitHub-ready repository metadata.

**Architecture:** Use a `src` layout with one import package, `bayesgraph_optimizer`. Consolidate benchmark definitions, classical Bayesian optimization, LLM orchestration, visualization, and CLI entry points into focused modules. Keep generated demo images curated under `demo/`, while removing caches and uncurated run folders after their reusable content has been copied.

**Tech Stack:** Python 3.10+, NumPy, SciPy, scikit-learn, Matplotlib, optional `google-generativeai`, pytest, setuptools build backend, `argparse` CLI.

---

### Task 1: Package Skeleton And Metadata

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/bayesgraph_optimizer/__init__.py`
- Create: `tests/test_package_metadata.py`

- [ ] **Step 1: Write the metadata/import test**

```python
from importlib.metadata import version

import bayesgraph_optimizer


def test_package_exports_version():
    assert bayesgraph_optimizer.__version__
    assert version("bayesgraph-optimizer") == bayesgraph_optimizer.__version__
```

- [ ] **Step 2: Run the test before implementation**

Run: `python -m pytest tests/test_package_metadata.py -q`
Expected: FAIL because the package and metadata do not exist yet.

- [ ] **Step 3: Add package metadata**

Create `pyproject.toml` with project metadata, dependencies, optional `llm` dependency, package discovery, and the `bayesgraph` console script.

- [ ] **Step 4: Add package initializer**

Create `src/bayesgraph_optimizer/__init__.py` with:

```python
__version__ = "0.1.0"
```

- [ ] **Step 5: Add ignore rules**

Create `.gitignore` that excludes Python caches, virtual environments, build artifacts, local result folders, secrets, and IDE metadata.

- [ ] **Step 6: Install and test**

Run: `python -m pip install -e .`
Expected: editable install succeeds.

Run: `python -m pytest tests/test_package_metadata.py -q`
Expected: PASS.

- [ ] **Step 7: Commit**

Run:

```bash
git add pyproject.toml .gitignore src/bayesgraph_optimizer/__init__.py tests/test_package_metadata.py
git commit -m "chore: scaffold pip-installable package"
```

### Task 2: Benchmarks Module

**Files:**
- Create: `src/bayesgraph_optimizer/benchmarks.py`
- Create: `tests/test_benchmarks.py`

- [ ] **Step 1: Write benchmark tests**

```python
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
```

- [ ] **Step 2: Run tests before implementation**

Run: `python -m pytest tests/test_benchmarks.py -q`
Expected: FAIL because `benchmarks.py` does not exist.

- [ ] **Step 3: Move benchmark code**

Implement dataclass-backed benchmark config helpers and move the four existing benchmark classes into `src/bayesgraph_optimizer/benchmarks.py` with readable English docstrings and UTF-8 labels.

- [ ] **Step 4: Run benchmark tests**

Run: `python -m pytest tests/test_benchmarks.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add src/bayesgraph_optimizer/benchmarks.py tests/test_benchmarks.py
git commit -m "feat: package benchmark surfaces"
```

### Task 3: Core Optimizer

**Files:**
- Create: `src/bayesgraph_optimizer/core.py`
- Create: `tests/test_core.py`

- [ ] **Step 1: Write core tests**

```python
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
```

- [ ] **Step 2: Run tests before implementation**

Run: `python -m pytest tests/test_core.py -q`
Expected: FAIL because `core.py` does not exist.

- [ ] **Step 3: Consolidate optimizer code**

Implement kernel construction, GP posterior generation, UCB/EI proposal, scoring, and `ClassicalBayesianOptimizer`.

- [ ] **Step 4: Run core tests**

Run: `python -m pytest tests/test_core.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add src/bayesgraph_optimizer/core.py tests/test_core.py
git commit -m "feat: add classical Bayesian optimization core"
```

### Task 4: Visualization And CLI

**Files:**
- Create: `src/bayesgraph_optimizer/visualization.py`
- Create: `src/bayesgraph_optimizer/cli.py`
- Create: `examples/visualize_benchmarks.py`
- Create: `examples/run_classical_bo.py`
- Create: `tests/test_cli.py`

- [ ] **Step 1: Write CLI tests**

```python
from pathlib import Path

from bayesgraph_optimizer.cli import main


def test_list_benchmarks_cli(capsys):
    assert main(["list-benchmarks"]) == 0
    output = capsys.readouterr().out
    assert "photochemical" in output
    assert "volcano" in output


def test_visualize_cli_writes_png(tmp_path):
    assert main(["visualize", "--benchmark", "volcano", "--output", str(tmp_path), "--dpi", "80"]) == 0
    assert (Path(tmp_path) / "benchmark_volcano.png").exists()


def test_run_classical_cli_writes_outputs(tmp_path):
    assert main([
        "run-classical",
        "--benchmark",
        "volcano",
        "--iterations",
        "1",
        "--initial",
        "3",
        "--output",
        str(tmp_path),
        "--seed",
        "5",
    ]) == 0
    assert (Path(tmp_path) / "classical_volcano_summary.json").exists()
    assert (Path(tmp_path) / "classical_volcano_trace.png").exists()
```

- [ ] **Step 2: Run tests before implementation**

Run: `python -m pytest tests/test_cli.py -q`
Expected: FAIL because CLI and visualization modules do not exist.

- [ ] **Step 3: Implement visualization**

Implement non-interactive Matplotlib functions for benchmark landscapes and optimization traces.

- [ ] **Step 4: Implement CLI**

Implement `argparse` subcommands for listing benchmarks, visualizing benchmarks, and running classical BO.

- [ ] **Step 5: Add examples**

Create short example scripts that call the public API rather than importing private modules.

- [ ] **Step 6: Run CLI tests and command smoke tests**

Run: `python -m pytest tests/test_cli.py -q`
Expected: PASS.

Run: `bayesgraph list-benchmarks`
Expected: prints four benchmark names.

- [ ] **Step 7: Commit**

Run:

```bash
git add src/bayesgraph_optimizer/visualization.py src/bayesgraph_optimizer/cli.py examples tests/test_cli.py
git commit -m "feat: add visualization and CLI workflows"
```

### Task 5: LLM Runner

**Files:**
- Create: `src/bayesgraph_optimizer/prompts.py`
- Create: `src/bayesgraph_optimizer/llm.py`
- Create: `src/bayesgraph_optimizer/runner.py`
- Create: `examples/run_llm_guided_bo.py`
- Create: `tests/test_runner.py`

- [ ] **Step 1: Write runner tests with fake LLM**

```python
import json

from bayesgraph_optimizer.runner import LLMGuidedRunner


class FakeLLMClient:
    def __init__(self):
        self.calls = 0

    def ask_json(self, prompt):
        self.calls += 1
        if self.calls == 1:
            return {
                "reasoning": "cover the ring",
                "initial_points": [
                    {"x": -3.0, "y": 0.0},
                    {"x": 0.0, "y": 3.0},
                    {"x": 3.0, "y": 0.0},
                ],
            }
        return {"reasoning": "use posterior plus domain context", "next_point": {"x": 0.0, "y": -3.0}}


def test_llm_guided_runner_writes_bayesgraph(tmp_path):
    runner = LLMGuidedRunner(
        benchmark_name="volcano",
        llm_client=FakeLLMClient(),
        output_dir=tmp_path,
        n_initial=3,
        n_iterations=1,
        kernel_config={"name": "matern", "params": {"nu": 2.5}},
        create_plots=False,
    )
    summary = runner.run()
    graph_path = tmp_path / f"{summary.run_id}_bayes_graph.json"
    assert graph_path.exists()
    data = json.loads(graph_path.read_text(encoding="utf-8"))
    assert data["optimization_state"]["status"] == "completed"
    assert len(data["history"]) == 4
```

- [ ] **Step 2: Run tests before implementation**

Run: `python -m pytest tests/test_runner.py -q`
Expected: FAIL because runner modules do not exist.

- [ ] **Step 3: Move prompt templates**

Create prompt dictionaries with clean UTF-8 text and explicit JSON response requirements.

- [ ] **Step 4: Implement LLM client**

Implement a `GeminiClient` that reads `GEMINI_API_KEY`, imports `google.generativeai` lazily, and raises clear configuration errors.

- [ ] **Step 5: Implement runner**

Implement `LLMGuidedRunner` with fake-client-compatible `ask_json(prompt)` calls and BayesGraph JSON persistence.

- [ ] **Step 6: Extend CLI**

Add `run-llm` with `--model`, `--api-key-env`, and output options. It must refuse to run with a clear message if the optional Gemini dependency or API key is absent.

- [ ] **Step 7: Run tests**

Run: `python -m pytest tests/test_runner.py tests/test_cli.py -q`
Expected: PASS.

- [ ] **Step 8: Commit**

Run:

```bash
git add src/bayesgraph_optimizer/prompts.py src/bayesgraph_optimizer/llm.py src/bayesgraph_optimizer/runner.py examples/run_llm_guided_bo.py tests/test_runner.py src/bayesgraph_optimizer/cli.py
git commit -m "feat: add LLM-guided BayesGraph runner"
```

### Task 6: Documentation, License, Logo, Demo Assets

**Files:**
- Create: `README.md`
- Create: `LICENSE`
- Create: `docs/technical_report.md`
- Create: `docs/assets/logo.svg`
- Create or update: `demo/benchmark_visuals/*.png`
- Create or update: `demo/optimization_results/*.png`

- [ ] **Step 1: Curate demo images**

Copy the existing benchmark landscape PNGs into `demo/benchmark_visuals/` and the representative optimization PNGs into `demo/optimization_results/`.

- [ ] **Step 2: Create original SVG logo**

Create `docs/assets/logo.svg` as a vector logo with contours, graph nodes, and a target star.

- [ ] **Step 3: Add license**

Add the full CC BY-NC-SA 4.0 license text or a clear local license file naming and linking the license.

- [ ] **Step 4: Write README**

README must include install commands, CLI examples, Python API example, image gallery, non-commercial license notice, and security note about `GEMINI_API_KEY`.

- [ ] **Step 5: Write technical report**

Report must cover motivation, BayesGraph representation, algorithm, benchmarks, observations, limitations, and future work.

- [ ] **Step 6: Verify docs contain no unfinished markers**

Run: `Select-String -Path README.md,docs/technical_report.md -Pattern 'TO'+'DO|TB'+'D|place'+'holder|YOUR'+'_ACCOUNT'`
Expected: no matches.

- [ ] **Step 7: Commit**

Run:

```bash
git add README.md LICENSE docs/technical_report.md docs/assets/logo.svg demo
git commit -m "docs: add report logo license and demo gallery"
```

### Task 7: Cleanup And Final Verification

**Files:**
- Remove: `__pycache__/`
- Remove: `.idea/`
- Remove: root-level legacy scripts after package equivalents are verified
- Remove: uncurated `run_visuals_*` folders after demo assets are copied

- [ ] **Step 1: Confirm no hard-coded API key remains**

Run: `rg "AIza|API_KEY\\s*=|GEMINI_API_KEY" .`
Expected: no hard-coded `AIza` token; only documentation or environment-variable references to `GEMINI_API_KEY`.

- [ ] **Step 2: Remove local-only files**

Remove caches, IDE metadata, and transient output folders after demo copies exist.

- [ ] **Step 3: Run full verification**

Run: `python -m pip install -e .`
Expected: install succeeds.

Run: `python -m pytest -q`
Expected: all tests pass.

Run: `bayesgraph list-benchmarks`
Expected: prints four benchmark names.

Run: `bayesgraph visualize --benchmark volcano --output tmp_visual_check`
Expected: writes `tmp_visual_check/benchmark_volcano.png`.

- [ ] **Step 4: Check Git status**

Run: `git status --short`
Expected: only intentional changes before the final commit, then clean after commit.

- [ ] **Step 5: Final commit**

Run:

```bash
git add -A
git commit -m "chore: finalize open-source package cleanup"
```

- [ ] **Step 6: GitHub publishing**

If GitHub CLI is authenticated, run:

```bash
gh repo create BayesGraph-Optimizer --public --source . --remote origin --push
```

If GitHub CLI is not authenticated or unavailable, report:

```bash
gh repo create BayesGraph-Optimizer --public --source . --remote origin --push
```

and the fallback manual remote commands.
