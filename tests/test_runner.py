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
