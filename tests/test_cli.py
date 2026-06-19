from pathlib import Path
import subprocess
import sys

from bayesgraph_optimizer.cli import main


def test_cli_import_does_not_load_matplotlib_for_lightweight_commands():
    assert "matplotlib" not in sys.modules


def test_list_benchmarks_cli(capsys):
    assert main(["list-benchmarks"]) == 0
    output = capsys.readouterr().out
    assert "photochemical" in output
    assert "volcano" in output


def test_visualize_cli_writes_png(tmp_path):
    assert main(["visualize", "--benchmark", "volcano", "--output", str(tmp_path), "--dpi", "80"]) == 0
    assert (Path(tmp_path) / "benchmark_volcano.png").exists()


def test_run_classical_cli_writes_outputs(tmp_path):
    assert main(
        [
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
        ]
    ) == 0
    assert (Path(tmp_path) / "classical_volcano_summary.json").exists()
    assert (Path(tmp_path) / "classical_volcano_trace.png").exists()


def test_run_llm_cli_reports_missing_configuration(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    result = main(
        [
            "run-llm",
            "--benchmark",
            "volcano",
            "--iterations",
            "1",
            "--initial",
            "3",
            "--output",
            str(tmp_path),
        ]
    )
    assert result == 1
    assert "Missing Gemini API key" in capsys.readouterr().err


def test_visualize_cli_subprocess_has_clean_stderr(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "bayesgraph_optimizer.cli",
            "visualize",
            "--benchmark",
            "volcano",
            "--output",
            str(tmp_path),
            "--dpi",
            "80",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "Could not save font_manager cache" not in result.stderr
