"""Run an LLM-guided BayesGraph optimization demo with Gemini."""

from bayesgraph_optimizer.llm import GeminiClient
from bayesgraph_optimizer.runner import LLMGuidedRunner


def main() -> None:
    client = GeminiClient(model_name="gemini-2.5-pro")
    runner = LLMGuidedRunner(
        benchmark_name="photochemical",
        llm_client=client,
        output_dir="demo/llm_runs",
        n_initial=5,
        n_iterations=5,
    )
    summary = runner.run()
    print(f"Best value: {summary.best_value:.3f} at {summary.best_point}")


if __name__ == "__main__":
    main()
