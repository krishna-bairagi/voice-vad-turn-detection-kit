"""Command-line interface for running the Voice VAD & Turn Detection benchmark suite."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from voice_turn_kit.audio import VALID_FRAME_MS, VALID_SAMPLE_RATES
from voice_turn_kit.benchmark import ALL_SCENARIOS, format_markdown_report, run_benchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-turn-bench",
        description=(
            "Run deterministic streaming VAD, semantic EOU endpointing, and full-duplex "
            "barge-in benchmarks."
        ),
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        default=None,
        help=(f"Comma-separated subset of scenarios to run. Available: {', '.join(ALL_SCENARIOS)}"),
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16_000,
        choices=VALID_SAMPLE_RATES,
        help="Audio sample rate in Hz (default: 16000).",
    )
    parser.add_argument(
        "--frame-ms",
        type=int,
        default=20,
        choices=VALID_FRAME_MS,
        help="Streaming audio frame duration in milliseconds (default: 20).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed for synthetic speech and babble tracks (default: 42).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON instead of Markdown tables.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write the rendered report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    selected: list[str] | None = None
    if args.scenarios:
        selected = [s.strip() for s in args.scenarios.split(",") if s.strip()]

    report = run_benchmark(
        scenarios=selected,
        sample_rate=args.sample_rate,
        frame_ms=args.frame_ms,
        seed=args.seed,
    )

    output_text = (
        json.dumps(report.to_dict(), indent=2) if args.as_json else format_markdown_report(report)
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output_text + "\n", encoding="utf-8")

    print(output_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
