# Technical Report: BayesGraph-Optimizer

## Abstract

BayesGraph-Optimizer explores a hybrid optimization workflow in which Bayesian optimization supplies statistical structure and a language model supplies domain-aware decisions. The central artifact is a BayesGraph: a serialized state object that records the search space, experimental history, Gaussian-process posterior grid, acquisition-function recommendation, language-model reasoning, and final performance scores.

## Motivation

Classical Bayesian optimization is effective for expensive black-box functions, but its behavior is driven by a fixed acquisition function. In scientific settings, researchers often bring domain knowledge that is hard to encode directly in a kernel or acquisition rule. BayesGraph-Optimizer makes that optimization state explicit and passes it to an LLM so that the model can reason about observed trends, posterior uncertainty, and domain context before selecting the next point.

The project keeps a classical Bayesian optimizer as a baseline. This makes it possible to compare pure acquisition-driven behavior against LLM-guided behavior on the same benchmark surfaces.

## BayesGraph State

Each LLM-guided run writes a JSON file with these major sections:

- `metadata`: benchmark name, run id, and domain context.
- `search_space`: named parameter bounds.
- `history`: evaluated points, objective values, source labels, and optional LLM reasoning.
- `gp_posterior_grid`: a grid of GP posterior means and standard deviations.
- `acquisition_function_suggestion`: the UCB recommendation computed from the posterior.
- `final_result`: best observed point and value.
- `final_scores`: normalized cumulative-regret efficiency and best value found.

The JSON state is meant to be inspected by humans, consumed by LLM prompts, and reused for later analysis.

## Algorithm Workflow

The LLM-guided workflow proceeds as follows:

1. Load a benchmark configuration and named search space.
2. Ask the LLM for strategic initial points using a domain prompt.
3. Evaluate the benchmark at those points.
4. Fit a Gaussian-process surrogate to the observed history.
5. Generate a posterior grid and UCB acquisition suggestion.
6. Serialize the full BayesGraph state.
7. Ask the LLM to choose the next point using the BayesGraph.
8. Evaluate the selected point and append it to history.
9. Repeat steps 4-8 for the requested number of iterations.
10. Save final scores and optional trace visualizations.

The classical baseline uses Latin-hypercube initial sampling followed by either UCB or expected improvement.

## Gaussian Process And Acquisition Details

The core optimizer uses scikit-learn's `GaussianProcessRegressor` with normalized targets. Two kernels are supported:

- Matern with configurable `nu`, suitable for less smooth objectives.
- RBF, suitable for smoother objectives.

The posterior grid is generated over the benchmark bounds. The default acquisition suggestion is upper confidence bound:

```text
UCB(x) = mean(x) + kappa * std(x)
```

The classical optimizer also supports expected improvement. Candidate points are found by multi-start L-BFGS-B optimization inside the bounded search space.

## Benchmark Functions

BayesGraph-Optimizer includes four two-dimensional benchmarks:

- Photochemical flow chemistry: models yield as a trade-off between productive photochemistry and photodegradation.
- Multi-peak volcano: places optima around an asymmetric ring.
- Terraced cliff: introduces discontinuities and separated plateaus.
- Needle in haystack: hides narrow high-value peaks in a mostly flat landscape.

These functions are intentionally small enough for fast local tests but diverse enough to reveal different optimizer behaviors.

## Demo Observations

The included demo figures show that the benchmark surfaces stress different capabilities:

- Photochemical optimization rewards balancing intensity and residence time rather than maximizing either parameter alone.
- Volcano optimization rewards finding and staying near the high-value ring while avoiding the central basin.
- Cliff optimization exposes whether the optimizer can handle discontinuities and region boundaries.
- Haystack optimization is difficult for smooth GP models because most samples return nearly identical low values.

The demo images are historical outputs from the original prototype and are kept as visual examples, not as a claim of exhaustive benchmarking.

## Engineering Improvements

The open-source package restructures the prototype into focused modules:

- `benchmarks.py` contains benchmark definitions and constructors.
- `core.py` contains deterministic Bayesian optimization primitives.
- `runner.py` contains the LLM-guided BayesGraph workflow.
- `llm.py` contains the optional Gemini client.
- `visualization.py` contains headless plotting helpers.
- `cli.py` exposes installable commands.

The refactor removes hard-coded API keys, eliminates duplicated kernel and scoring logic, adds tests, supports editable pip installs, and keeps heavy visualization imports lazy for lightweight commands.

## Limitations

The current implementation focuses on two-dimensional benchmark surfaces. The BayesGraph representation can describe higher-dimensional spaces, but the visualization and posterior-grid routines would need redesign for high-dimensional problems.

The LLM-guided runner depends on the quality and consistency of JSON responses from the selected model. The client validates basic structure and bounds, but it does not yet implement automatic retry or schema repair.

The score uses a dense grid approximation of the true surface range. This is appropriate for the included synthetic benchmarks but not for real experimental systems where the true surface is unknown.

## Future Work

Potential improvements include typed JSON-schema validation for LLM outputs, resume support through existing BayesGraph files, high-dimensional acquisition summaries, additional model backends, richer benchmark suites, and formal experiments comparing LLM-guided policies against classical baselines.
