"""Tests for the multi-scenario benchmark suite and CLI interface."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from voice_turn_kit.benchmark import ALL_SCENARIOS, format_markdown_report, run_benchmark
from voice_turn_kit.cli import main


def test_full_benchmark_suite_quality_and_determinism() -> None:
    report = run_benchmark(sample_rate=16_000, frame_ms=20, seed=42)
    assert len(report.scenarios) == len(ALL_SCENARIOS)
    assert report.aggregate_vad_f1 >= 0.88
    assert report.false_endpoint_rate == 0.0
    assert report.true_barge_in_recall == 1.0
    assert report.false_barge_in_rate == 0.0
    assert report.eou_latency.count >= 8
    assert report.eou_latency.p50_ms is not None and report.eou_latency.p50_ms <= 450.0
    assert report.barge_in_abort_latency.count == 2
    assert report.barge_in_abort_latency.p50_ms == 160.0

    # Deterministic scenario metrics across repeated runs
    report2 = run_benchmark(sample_rate=16_000, frame_ms=20, seed=42)
    assert [s.to_dict() for s in report.scenarios] == [s.to_dict() for s in report2.scenarios]

    md = format_markdown_report(report)
    assert "## Per-Scenario Breakdown" in md
    assert "## Aggregate Summary" in md
    assert "`noisy_snr_5db`" in md


@pytest.mark.parametrize("frame_ms", [10, 20, 30])
def test_benchmark_supports_all_webrtc_frame_sizes(frame_ms: int) -> None:
    report = run_benchmark(
        scenarios=("clean_turn", "mid_thought_pause", "true_barge_in"),
        frame_ms=frame_ms,
        seed=42,
    )
    assert report.aggregate_vad_f1 >= 0.85
    assert report.false_endpoint_rate == 0.0
    assert report.true_barge_in_recall == 1.0


def test_unknown_scenario_raises() -> None:
    with pytest.raises(ValueError, match="Unknown scenario"):
        run_benchmark(scenarios=("nonexistent_scenario",))


def test_cli_json_and_markdown_output(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    rc = main(["--json", "--scenarios", "clean_turn,true_barge_in"])
    assert rc == 0
    captured = capsys.readouterr().out
    payload = json.loads(captured)
    assert payload["config"]["frame_ms"] == 20
    assert len(payload["scenarios"]) == 2
    assert payload["summary"]["true_barge_in_recall"] == 1.0

    out_file = tmp_path / "bench_report.md"
    rc_md = main(["--scenarios", "clean_turn,mid_thought_pause", "--output", str(out_file)])
    assert rc_md == 0
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "# Voice VAD & Turn Detection Benchmark Report" in content
    assert "`mid_thought_pause`" in content


def test_cli_module_execution() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "voice_turn_kit.cli", "--json", "--scenarios", "clean_turn"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["scenarios"][0]["name"] == "clean_turn"
    assert payload["scenarios"][0]["committed_turns"] == 1
