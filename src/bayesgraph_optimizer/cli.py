"""Command-line interface for BayesGraph-Optimizer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .benchmarks import create_benchmark, get_benchmark_config, list_benchmarks
from .core import ClassicalBayesianOptimizer, calculate_scores


def _add_benchmark_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--benchmark", required=True, choices=list_benchmarks(), help="Benchmark surface to use.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bayesgraph", description="BayesGraph-Optimizer command-line tools.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list-benchmarks", help="List available benchmark names.")

    visualize = subparsers.add_parser("visualize", help="Render a benchmark landscape PNG.")
    _add_benchmark_arg(visualize)
    visualize.add_argument("--output", default="demo/benchmark_visuals", help="Output directory.")
    visualize.add_argument("--resolution", type=int, default=250, help="Landscape grid resolution.")
    visualize.add_argument("--dpi", type=int, default=150, help="Output image DPI.")

    classical = subparsers.add_parser("run-classical", help="Run classical Bayesian optimization.")
    _add_benchmark_arg(classical)
    classical.add_argument("--iterations", type=int, default=10, help="Number of BO iterations.")
    classical.add_argument("--initial", type=int, default=5, help="Number of initial LHS samples.")
    classical.add_argument("--kernel", choices=["matern", "rbf"], default="matern", help="GP kernel.")
    classical.add_argument("--acquisition", choices=["ucb", "ei"], default="ucb", help="Acquisition function.")
    classical.add_argument("--kappa", type=float, default=2.576, help="UCB exploration parameter.")
    classical.add_argument("--seed", type=int, default=7, help="Random seed.")
    classical.add_argument("--output", default="demo/optimization_results", help="Output directory.")
    classical.add_argument("--dpi", type=int, default=150, help="Trace image DPI.")

    llm = subparsers.add_parser("run-llm", help="Run LLM-guided BayesGraph optimization.")
    _add_benchmark_arg(llm)
    llm.add_argument("--iterations", type=int, default=10, help="Number of LLM-guided iterations.")
    llm.add_argument("--initial", type=int, default=5, help="Number of LLM-proposed initial samples.")
    llm.add_argument("--kernel", choices=["matern", "rbf"], default="matern", help="GP kernel.")
    llm.add_argument("--model", default="gemini-2.5-pro", help="Gemini model name.")
    llm.add_argument("--api-key-env", default="GEMINI_API_KEY", help="Environment variable containing the API key.")
    llm.add_argument("--output", default="demo/llm_runs", help="Output directory.")
    llm.add_argument("--no-plots", action="store_true", help="Skip trace image generation.")

    return parser


def _cmd_list_benchmarks() -> int:
    for name in list_benchmarks():
        config = get_benchmark_config(name)
        print(f"{name}\t{config.domain_name}")
    return 0


def _cmd_visualize(args: argparse.Namespace) -> int:
    from .visualization import plot_benchmark_landscape

    benchmark = create_benchmark(args.benchmark)
    output_dir = Path(args.output)
    output_path = output_dir / f"benchmark_{args.benchmark}.png"
    plot_benchmark_landscape(
        benchmark,
        benchmark_name=args.benchmark,
        output_path=output_path,
        resolution=args.resolution,
        dpi=args.dpi,
    )
    print(output_path)
    return 0


def _cmd_run_classical(args: argparse.Namespace) -> int:
    from .visualization import plot_optimization_trace

    config = get_benchmark_config(args.benchmark)
    benchmark = create_benchmark(args.benchmark)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    optimizer = ClassicalBayesianOptimizer(
        objective_func=benchmark,
        bounds=config.bounds,
        kernel_config={"name": args.kernel, "params": {"nu": 2.5} if args.kernel == "matern" else {}},
        acquisition_func=args.acquisition,
        kappa=args.kappa,
        random_state=args.seed,
    )
    result = optimizer.optimize(n_iterations=args.iterations, n_initial_points=args.initial)
    scores = calculate_scores(benchmark, result.history, resolution=120)

    summary = {
        "benchmark": args.benchmark,
        "best_point": result.best_point,
        "best_value": result.best_value,
        "scores": scores,
        "history": result.history,
    }
    summary_path = output_dir / f"classical_{args.benchmark}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    trace_path = output_dir / f"classical_{args.benchmark}_trace.png"
    plot_optimization_trace(
        benchmark,
        result.history,
        title=f"Classical BO on {args.benchmark}",
        output_path=trace_path,
        dpi=args.dpi,
    )
    print(summary_path)
    print(trace_path)
    return 0


def _cmd_run_llm(args: argparse.Namespace) -> int:
    from .llm import GeminiClient, LLMConfigurationError
    from .runner import LLMGuidedRunner

    try:
        client = GeminiClient(model_name=args.model, api_key_env=args.api_key_env)
        runner = LLMGuidedRunner(
            benchmark_name=args.benchmark,
            llm_client=client,
            output_dir=args.output,
            n_initial=args.initial,
            n_iterations=args.iterations,
            kernel_config={"name": args.kernel, "params": {"nu": 2.5} if args.kernel == "matern" else {}},
            create_plots=not args.no_plots,
        )
        summary = runner.run()
    except LLMConfigurationError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(summary.graph_path)
    print(f"best_value={summary.best_value:.6f}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "list-benchmarks":
        return _cmd_list_benchmarks()
    if args.command == "visualize":
        return _cmd_visualize(args)
    if args.command == "run-classical":
        return _cmd_run_classical(args)
    if args.command == "run-llm":
        return _cmd_run_llm(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
