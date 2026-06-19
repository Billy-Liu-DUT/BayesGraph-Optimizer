"""LLM-guided BayesGraph optimization runner."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .benchmarks import create_benchmark, get_benchmark_config
from .core import build_kernel, calculate_scores, fit_gp_and_get_posterior
from .prompts import prompts_for_benchmark


@dataclass(frozen=True)
class LLMRunSummary:
    """Summary returned after an LLM-guided run."""

    run_id: str
    graph_path: Path
    best_point: dict[str, float]
    best_value: float


class NumpyJSONEncoder(json.JSONEncoder):
    """JSON encoder that tolerates NumPy scalar-like values."""

    def default(self, obj):
        try:
            import numpy as np

            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.generic):
                return obj.item()
        except ImportError:
            pass
        return super().default(obj)


class LLMGuidedRunner:
    """Run a benchmark optimization loop where an LLM decides sampled points."""

    def __init__(
        self,
        benchmark_name: str,
        llm_client: Any,
        output_dir: str | Path,
        n_initial: int = 5,
        n_iterations: int = 10,
        kernel_config: Mapping[str, Any] | None = None,
        create_plots: bool = True,
        run_id: str | None = None,
    ):
        self.benchmark_name = benchmark_name
        self.config = get_benchmark_config(benchmark_name)
        self.benchmark = create_benchmark(benchmark_name)
        self.llm_client = llm_client
        self.output_dir = Path(output_dir)
        self.n_initial = n_initial
        self.n_iterations = n_iterations
        self.kernel_config = dict(kernel_config or {"name": "matern", "params": {"nu": 2.5}})
        self.create_plots = create_plots
        self.run_id = run_id or f"run_{benchmark_name}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.prompts = prompts_for_benchmark(benchmark_name)

    def run(self) -> LLMRunSummary:
        """Execute the LLM-guided optimization loop and persist a BayesGraph JSON file."""

        self.output_dir.mkdir(parents=True, exist_ok=True)
        graph_path = self.output_dir / f"{self.run_id}_bayes_graph.json"
        history = self._initialize_history()
        bayes_graph = {
            "metadata": {
                "benchmark_name": self.benchmark_name,
                "run_id": self.run_id,
                "domain_context": self.config.description,
            },
            "optimization_state": {"status": "running", "current_iteration": 0, "max_iterations": self.n_iterations},
            "search_space": self.config.bounds,
            "history": history,
        }
        self._write_graph(graph_path, bayes_graph)

        for index in range(self.n_iterations):
            current_iteration = index + 1
            posterior_grid, acquisition_suggestion = fit_gp_and_get_posterior(
                history=bayes_graph["history"],
                bounds=self.config.bounds,
                kernel=build_kernel(self.kernel_config),
            )
            bayes_graph["gp_posterior_grid"] = {"grid_shape": [25, 25], "points": posterior_grid}
            bayes_graph["acquisition_function_suggestion"] = acquisition_suggestion
            bayes_graph["optimization_state"] = {
                "status": "running",
                "current_iteration": current_iteration,
                "max_iterations": self.n_iterations,
            }
            decision = self.llm_client.ask_json(self._iteration_prompt(bayes_graph))
            point = self._validate_point(decision["next_point"])
            value = float(self.benchmark(**point))
            bayes_graph["history"].append(
                {
                    "point": point,
                    "value": value,
                    "source": f"iteration_{current_iteration}_llm",
                    "reasoning": decision.get("reasoning", ""),
                }
            )
            self._write_graph(graph_path, bayes_graph)

        best_item = max(bayes_graph["history"], key=lambda item: item["value"])
        bayes_graph["final_result"] = {"best_point": best_item["point"], "best_value": best_item["value"]}
        bayes_graph["final_scores"] = calculate_scores(self.benchmark, bayes_graph["history"], resolution=180)
        bayes_graph["optimization_state"]["status"] = "completed"
        self._write_graph(graph_path, bayes_graph)

        if self.create_plots:
            from .visualization import plot_optimization_trace

            plot_optimization_trace(
                self.benchmark,
                bayes_graph["history"],
                title=f"LLM-guided BO on {self.benchmark_name}",
                output_path=self.output_dir / f"{self.run_id}_trace.png",
            )

        return LLMRunSummary(
            run_id=self.run_id,
            graph_path=graph_path,
            best_point=dict(best_item["point"]),
            best_value=float(best_item["value"]),
        )

    def _initialize_history(self) -> list[dict[str, Any]]:
        response = self.llm_client.ask_json(self._initialization_prompt())
        points = response.get("initial_points", [])
        if len(points) < 2:
            raise ValueError("LLM initialization must return at least two initial points.")
        history = []
        for index, raw_point in enumerate(points[: self.n_initial], start=1):
            point = self._validate_point(raw_point)
            history.append(
                {
                    "point": point,
                    "value": float(self.benchmark(**point)),
                    "source": f"initial_llm_{index}",
                }
            )
        return history

    def _initialization_prompt(self) -> str:
        return self.prompts["initialization_prompt"].format(
            domain_context_name=self.config.domain_name,
            domain_context=self.config.description,
            search_space=json.dumps(self.config.bounds, indent=2),
            n_initial_points=self.n_initial,
        )

    def _iteration_prompt(self, bayes_graph: dict[str, Any]) -> str:
        return self.prompts["iteration_prompt"].format(
            domain_context_name=self.config.domain_name,
            domain_context=self.config.description,
            bayes_graph_json=json.dumps(bayes_graph, indent=2, cls=NumpyJSONEncoder),
        )

    def _validate_point(self, point: Mapping[str, Any]) -> dict[str, float]:
        clean = {key: float(point[key]) for key in self.config.bounds}
        for key, value in clean.items():
            lower, upper = self.config.bounds[key]
            if not lower <= value <= upper:
                raise ValueError(f"Point value {key}={value} is outside bounds [{lower}, {upper}].")
        return clean

    @staticmethod
    def _write_graph(path: Path, bayes_graph: dict[str, Any]) -> None:
        path.write_text(json.dumps(bayes_graph, indent=2, cls=NumpyJSONEncoder), encoding="utf-8")
