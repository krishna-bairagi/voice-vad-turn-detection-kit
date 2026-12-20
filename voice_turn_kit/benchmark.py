"""Reproducible multi-scenario benchmark suite for streaming VAD, EOU, and barge-in."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from voice_turn_kit.audio import SegmentSpec, build_labeled_track, iter_frames
from voice_turn_kit.barge_in import (
    DuplexConfig,
    DuplexEventType,
    DuplexState,
    DuplexTurnController,
)
from voice_turn_kit.eou import EOUConfig, PartialTranscript
from voice_turn_kit.vad import VADConfig

ALL_SCENARIOS: tuple[str, ...] = (
    "clean_turn",
    "noisy_snr_10db",
    "noisy_snr_5db",
    "mid_thought_pause",
    "backchannel_during_agent",
    "true_barge_in",
    "rapid_turn_taking",
)


@dataclass(frozen=True)
class ScenarioMetrics:
    """Evaluation metrics for a single deterministic benchmark scenario."""

    name: str
    snr_db: float | None
    audio_duration_ms: float
    total_frames: int
    vad_tp: int
    vad_fp: int
    vad_fn: int
    vad_tn: int
    vad_precision: float
    vad_recall: float
    vad_f1: float
    expected_turns: int
    committed_turns: int
    false_endpoints: int
    expected_true_barge_ins: int
    detected_true_barge_ins: int
    non_barge_in_challenges: int
    false_barge_ins: int
    backchannels_ignored: int
    echo_suppressed_events: int
    eou_latencies_ms: list[float] = field(default_factory=list)
    barge_in_abort_latencies_ms: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "snr_db": self.snr_db,
            "audio_duration_ms": round(self.audio_duration_ms, 2),
            "total_frames": self.total_frames,
            "vad_precision": round(self.vad_precision, 4),
            "vad_recall": round(self.vad_recall, 4),
            "vad_f1": round(self.vad_f1, 4),
            "expected_turns": self.expected_turns,
            "committed_turns": self.committed_turns,
            "false_endpoints": self.false_endpoints,
            "expected_true_barge_ins": self.expected_true_barge_ins,
            "detected_true_barge_ins": self.detected_true_barge_ins,
            "non_barge_in_challenges": self.non_barge_in_challenges,
            "false_barge_ins": self.false_barge_ins,
            "backchannels_ignored": self.backchannels_ignored,
            "echo_suppressed_events": self.echo_suppressed_events,
            "eou_latencies_ms": [round(x, 2) for x in self.eou_latencies_ms],
            "barge_in_abort_latencies_ms": [round(x, 2) for x in self.barge_in_abort_latencies_ms],
        }


@dataclass(frozen=True)
class LatencyPercentiles:
    """P50 / P90 / P99 latency summary in milliseconds."""

    count: int
    p50_ms: float | None
    p90_ms: float | None
    p99_ms: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "p50_ms": round(self.p50_ms, 2) if self.p50_ms is not None else None,
            "p90_ms": round(self.p90_ms, 2) if self.p90_ms is not None else None,
            "p99_ms": round(self.p99_ms, 2) if self.p99_ms is not None else None,
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Aggregate benchmark results across all executed scenarios."""

    sample_rate: int
    frame_ms: int
    seed: int
    scenarios: list[ScenarioMetrics]
    aggregate_vad_precision: float
    aggregate_vad_recall: float
    aggregate_vad_f1: float
    false_endpoint_rate: float
    true_barge_in_recall: float
    false_barge_in_rate: float
    eou_latency: LatencyPercentiles
    barge_in_abort_latency: LatencyPercentiles
    total_audio_seconds: float
    wall_time_seconds: float
    real_time_factor: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": {
                "sample_rate": self.sample_rate,
                "frame_ms": self.frame_ms,
                "seed": self.seed,
            },
            "summary": {
                "vad_precision": round(self.aggregate_vad_precision, 4),
                "vad_recall": round(self.aggregate_vad_recall, 4),
                "vad_f1": round(self.aggregate_vad_f1, 4),
                "false_endpoint_rate": round(self.false_endpoint_rate, 4),
                "true_barge_in_recall": round(self.true_barge_in_recall, 4),
                "false_barge_in_rate": round(self.false_barge_in_rate, 4),
                "eou_latency": self.eou_latency.to_dict(),
                "barge_in_abort_latency": self.barge_in_abort_latency.to_dict(),
                "total_audio_seconds": round(self.total_audio_seconds, 3),
                "wall_time_seconds": round(self.wall_time_seconds, 4),
                "real_time_factor": round(self.real_time_factor, 5),
                "speedup_x": round(self.total_audio_seconds / max(self.wall_time_seconds, 1e-9), 1),
            },
            "scenarios": [s.to_dict() for s in self.scenarios],
        }


def _compute_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _compute_percentiles(values: Sequence[float]) -> LatencyPercentiles:
    if not values:
        return LatencyPercentiles(count=0, p50_ms=None, p90_ms=None, p99_ms=None)
    arr = np.asarray(values, dtype=np.float64)
    return LatencyPercentiles(
        count=int(arr.size),
        p50_ms=float(np.percentile(arr, 50)),
        p90_ms=float(np.percentile(arr, 90)),
        p99_ms=float(np.percentile(arr, 99)),
    )


def _score_vad_frames(
    preds: Sequence[bool],
    labels: np.ndarray,
) -> tuple[int, int, int, int]:
    n = min(len(preds), int(labels.shape[0]))
    p_arr = np.asarray(preds[:n], dtype=np.bool_)
    y_arr = labels[:n].astype(np.bool_)
    tp = int(np.sum(p_arr & y_arr))
    fp = int(np.sum(p_arr & ~y_arr))
    fn = int(np.sum(~p_arr & y_arr))
    tn = int(np.sum(~p_arr & ~y_arr))
    return tp, fp, fn, tn


def _make_controller(sample_rate: int, frame_ms: int) -> DuplexTurnController:
    onset_frames = max(2, int(round(60.0 / frame_ms)))
    hangover_frames = max(3, int(round(100.0 / frame_ms)))
    return DuplexTurnController(
        vad_config=VADConfig(
            sample_rate=sample_rate,
            frame_ms=frame_ms,
            onset_frames=onset_frames,
            hangover_frames=hangover_frames,
        ),
        eou_config=EOUConfig(frame_ms=frame_ms),
        duplex_config=DuplexConfig(),
    )


def _run_standard_turn_scenario(
    name: str,
    segments: Sequence[SegmentSpec],
    transcript_schedule: Sequence[tuple[float, str, bool]],
    expected_turns: int,
    snr_db: float | None,
    sample_rate: int,
    frame_ms: int,
    seed: int,
    mid_thought_window_ms: tuple[float, float] | None = None,
) -> ScenarioMetrics:
    waveform, labels = build_labeled_track(
        segments,
        sample_rate=sample_rate,
        frame_ms=frame_ms,
        background_snr_db=snr_db,
        seed=seed,
    )
    controller = _make_controller(sample_rate, frame_ms)
    preds: list[bool] = []
    eou_latencies: list[float] = []
    false_endpoints = 0
    committed_turns = 0
    sched_idx = 0

    for frame in iter_frames(waveform, sample_rate=sample_rate, frame_ms=frame_ms, pad_last=True):
        ts = frame.timestamp_ms
        transcript: PartialTranscript | None = None
        while sched_idx < len(transcript_schedule) and ts >= transcript_schedule[sched_idx][0]:
            t_ms, text, is_final = transcript_schedule[sched_idx]
            transcript = PartialTranscript(text=text, timestamp_ms=t_ms, is_final=is_final)
            sched_idx += 1

        events = controller.process_audio_frame(frame, transcript=transcript)
        assert controller.last_vad_decision is not None
        preds.append(controller.last_vad_decision.is_speech)

        for ev in events:
            if ev.event_type == DuplexEventType.EOU_COMMITTED:
                committed_turns += 1
                lat = ev.details.get("eou_latency_ms")
                if lat is not None:
                    eou_latencies.append(float(lat))
                if (
                    mid_thought_window_ms is not None
                    and mid_thought_window_ms[0] <= ts <= mid_thought_window_ms[1]
                ):
                    false_endpoints += 1
                # Complete agent turn immediately so subsequent user turns (if any) proceed
                controller.notify_agent_speech_start(ts + 150.0)
                controller.notify_agent_speech_complete(ts + 350.0)

    if committed_turns > expected_turns:
        false_endpoints = max(false_endpoints, committed_turns - expected_turns)

    tp, fp, fn, tn = _score_vad_frames(preds, labels)
    prec, rec, f1 = _compute_prf(tp, fp, fn)
    return ScenarioMetrics(
        name=name,
        snr_db=snr_db,
        audio_duration_ms=(waveform.shape[0] / float(sample_rate)) * 1000.0,
        total_frames=len(preds),
        vad_tp=tp,
        vad_fp=fp,
        vad_fn=fn,
        vad_tn=tn,
        vad_precision=prec,
        vad_recall=rec,
        vad_f1=f1,
        expected_turns=expected_turns,
        committed_turns=committed_turns,
        false_endpoints=false_endpoints,
        expected_true_barge_ins=0,
        detected_true_barge_ins=0,
        non_barge_in_challenges=0,
        false_barge_ins=0,
        backchannels_ignored=0,
        echo_suppressed_events=0,
        eou_latencies_ms=eou_latencies,
        barge_in_abort_latencies_ms=[],
    )


def _run_backchannel_during_agent(
    sample_rate: int,
    frame_ms: int,
    seed: int,
) -> ScenarioMetrics:
    # Timeline:
    #   0..240ms: quiet calibration silence (agent enters AGENT_SPEAKING at 240ms)
    # 240..300ms: 60ms echo burst inside 120ms echo_guard_ms (challenge 1)
    # 300..560ms: silence
    # 560..595ms: 35ms click/cough transient (challenge 2)
    # 595..900ms: silence
    # 900..1220ms: 320ms backchannel "uh-huh" (challenge 3)
    # 1220..1620ms: silence
    # 1620..1920ms: 300ms backchannel "yeah, got it" (challenge 4)
    # 1920..2260ms: silence (agent completes at 2240ms)
    segments = [
        SegmentSpec("silence", 240.0),
        SegmentSpec("speech", 60.0, amplitude=0.18),  # Echo transient inside guard window
        SegmentSpec("silence", 260.0),
        SegmentSpec("click", 35.0, amplitude=0.35),
        SegmentSpec("silence", 305.0),
        SegmentSpec("backchannel", 320.0, f0_start_hz=145.0, f0_end_hz=130.0, amplitude=0.20),
        SegmentSpec("silence", 400.0),
        SegmentSpec("backchannel", 300.0, f0_start_hz=150.0, f0_end_hz=128.0, amplitude=0.20),
        SegmentSpec("silence", 340.0),
    ]
    waveform, labels = build_labeled_track(
        segments,
        sample_rate=sample_rate,
        frame_ms=frame_ms,
        background_snr_db=None,
        seed=seed,
    )
    controller = _make_controller(sample_rate, frame_ms)
    preds: list[bool] = []
    false_barge_ins = 0
    backchannels_ignored = 0
    echo_suppressed = 0
    agent_started = False
    agent_finished = False

    transcript_schedule = [
        (960.0, "uh-huh", False),
        (1680.0, "yeah, got it", False),
    ]
    sched_idx = 0

    for frame in iter_frames(waveform, sample_rate=sample_rate, frame_ms=frame_ms, pad_last=True):
        ts = frame.timestamp_ms
        if not agent_started and ts >= 240.0:
            controller.notify_agent_speech_start(ts)
            agent_started = True
        if agent_started and not agent_finished and ts >= 2240.0:
            controller.notify_agent_speech_complete(ts)
            agent_finished = True

        transcript: PartialTranscript | None = None
        while sched_idx < len(transcript_schedule) and ts >= transcript_schedule[sched_idx][0]:
            t_ms, text, is_final = transcript_schedule[sched_idx]
            transcript = PartialTranscript(text=text, timestamp_ms=t_ms, is_final=is_final)
            sched_idx += 1

        events = controller.process_audio_frame(frame, transcript=transcript)
        assert controller.last_vad_decision is not None
        preds.append(controller.last_vad_decision.is_speech)

        for ev in events:
            if ev.event_type == DuplexEventType.BARGE_IN_DETECTED:
                false_barge_ins += 1
            elif ev.event_type == DuplexEventType.BACKCHANNEL_IGNORED:
                backchannels_ignored += 1
            elif ev.event_type == DuplexEventType.ECHO_SUPPRESSED:
                echo_suppressed += 1

    tp, fp, fn, tn = _score_vad_frames(preds, labels)
    prec, rec, f1 = _compute_prf(tp, fp, fn)
    return ScenarioMetrics(
        name="backchannel_during_agent",
        snr_db=None,
        audio_duration_ms=(waveform.shape[0] / float(sample_rate)) * 1000.0,
        total_frames=len(preds),
        vad_tp=tp,
        vad_fp=fp,
        vad_fn=fn,
        vad_tn=tn,
        vad_precision=prec,
        vad_recall=rec,
        vad_f1=f1,
        expected_turns=0,
        committed_turns=0,
        false_endpoints=0,
        expected_true_barge_ins=0,
        detected_true_barge_ins=0,
        non_barge_in_challenges=4,
        false_barge_ins=false_barge_ins,
        backchannels_ignored=backchannels_ignored,
        echo_suppressed_events=echo_suppressed,
        eou_latencies_ms=[],
        barge_in_abort_latencies_ms=[],
    )


def _run_true_barge_in(
    sample_rate: int,
    frame_ms: int,
    seed: int,
) -> ScenarioMetrics:
    # Two true barge-in interruptions during AGENT_SPEAKING, each followed by full EOU commit
    segments = [
        # Calibration + Agent speaking #1
        SegmentSpec("silence", 600.0),
        # Interruption #1: 900ms user speech
        SegmentSpec("speech", 900.0, f0_start_hz=155.0, f0_end_hz=122.0, amplitude=0.24),
        # Silence for EOU commit + Agent speaking #2 starts at ~2100ms
        SegmentSpec("silence", 1200.0),
        # Interruption #2: 860ms user speech
        SegmentSpec("speech", 860.0, f0_start_hz=148.0, f0_end_hz=172.0, amplitude=0.23),
        # Silence for EOU commit
        SegmentSpec("silence", 800.0),
    ]
    waveform, labels = build_labeled_track(
        segments,
        sample_rate=sample_rate,
        frame_ms=frame_ms,
        background_snr_db=None,
        seed=seed,
    )
    controller = _make_controller(sample_rate, frame_ms)
    preds: list[bool] = []
    detected_barge_ins = 0
    barge_in_latencies: list[float] = []
    eou_latencies: list[float] = []
    committed_turns = 0

    transcript_schedule = [
        (720.0, "Actually hold on", False),
        (1100.0, "Actually hold on, cancel that order.", True),
        (2820.0, "Wait can we", False),
        (3200.0, "Wait can we switch to Friday instead?", True),
    ]
    sched_idx = 0
    first_agent_started = False
    second_agent_started = False

    for frame in iter_frames(waveform, sample_rate=sample_rate, frame_ms=frame_ms, pad_last=True):
        ts = frame.timestamp_ms
        if not first_agent_started and ts >= 240.0:
            controller.notify_agent_speech_start(ts)
            first_agent_started = True
        if (
            not second_agent_started
            and controller.state == DuplexState.AGENT_THINKING
            and ts >= 2100.0
        ):
            controller.notify_agent_speech_start(ts)
            second_agent_started = True

        transcript: PartialTranscript | None = None
        while sched_idx < len(transcript_schedule) and ts >= transcript_schedule[sched_idx][0]:
            t_ms, text, is_final = transcript_schedule[sched_idx]
            transcript = PartialTranscript(text=text, timestamp_ms=t_ms, is_final=is_final)
            sched_idx += 1

        events = controller.process_audio_frame(frame, transcript=transcript)
        assert controller.last_vad_decision is not None
        preds.append(controller.last_vad_decision.is_speech)

        for ev in events:
            if ev.event_type == DuplexEventType.BARGE_IN_DETECTED:
                detected_barge_ins += 1
                abort_ms = ev.details.get("barge_in_abort_ms")
                if abort_ms is not None:
                    barge_in_latencies.append(float(abort_ms))
            elif ev.event_type == DuplexEventType.EOU_COMMITTED:
                committed_turns += 1
                lat = ev.details.get("eou_latency_ms")
                if lat is not None:
                    eou_latencies.append(float(lat))

    tp, fp, fn, tn = _score_vad_frames(preds, labels)
    prec, rec, f1 = _compute_prf(tp, fp, fn)
    return ScenarioMetrics(
        name="true_barge_in",
        snr_db=None,
        audio_duration_ms=(waveform.shape[0] / float(sample_rate)) * 1000.0,
        total_frames=len(preds),
        vad_tp=tp,
        vad_fp=fp,
        vad_fn=fn,
        vad_tn=tn,
        vad_precision=prec,
        vad_recall=rec,
        vad_f1=f1,
        expected_turns=2,
        committed_turns=committed_turns,
        false_endpoints=max(0, committed_turns - 2),
        expected_true_barge_ins=2,
        detected_true_barge_ins=detected_barge_ins,
        non_barge_in_challenges=0,
        false_barge_ins=0,
        backchannels_ignored=0,
        echo_suppressed_events=0,
        eou_latencies_ms=eou_latencies,
        barge_in_abort_latencies_ms=barge_in_latencies,
    )


def _run_rapid_turn_taking(
    sample_rate: int,
    frame_ms: int,
    seed: int,
) -> ScenarioMetrics:
    # 4 crisp back-and-forth turns testing state transitions & EOU latency stability
    turn_texts = [
        ("What time does the clinic open?", 142.0, 174.0, True),
        ("Great book me for ten thirty", 152.0, 120.0, False),
        ("Is Dr. Patel available then?", 146.0, 178.0, True),
        ("Perfect, please send a calendar invite.", 150.0, 118.0, True),
    ]
    segments: list[SegmentSpec] = [SegmentSpec("silence", 260.0)]
    transcript_schedule: list[tuple[float, str, bool]] = []
    cursor_ms = 260.0

    for text, f0_s, f0_e, is_final in turn_texts:
        speech_ms = 760.0
        pause_ms = 700.0
        segments.append(
            SegmentSpec("speech", speech_ms, f0_start_hz=f0_s, f0_end_hz=f0_e, amplitude=0.22)
        )
        transcript_schedule.append((cursor_ms + 220.0, " ".join(text.split()[:3]), False))
        transcript_schedule.append((cursor_ms + speech_ms - 80.0, text, is_final))
        cursor_ms += speech_ms
        segments.append(SegmentSpec("silence", pause_ms))
        cursor_ms += pause_ms

    return _run_standard_turn_scenario(
        name="rapid_turn_taking",
        segments=segments,
        transcript_schedule=transcript_schedule,
        expected_turns=len(turn_texts),
        snr_db=None,
        sample_rate=sample_rate,
        frame_ms=frame_ms,
        seed=seed,
    )


def run_benchmark(
    scenarios: Sequence[str] | None = None,
    sample_rate: int = 16_000,
    frame_ms: int = 20,
    seed: int = 42,
) -> BenchmarkReport:
    """Execute the reproducible multi-scenario Voice AI turn-detection benchmark suite."""
    selected = tuple(scenarios) if scenarios is not None else ALL_SCENARIOS
    unknown = [s for s in selected if s not in ALL_SCENARIOS]
    if unknown:
        raise ValueError(f"Unknown scenario(s): {unknown}. Valid scenarios: {ALL_SCENARIOS}")

    t0 = time.perf_counter()
    results: list[ScenarioMetrics] = []

    for idx, name in enumerate(selected):
        scen_seed = seed + idx * 101
        if name == "clean_turn":
            results.append(
                _run_standard_turn_scenario(
                    name="clean_turn",
                    segments=[
                        SegmentSpec("silence", 300.0),
                        SegmentSpec("speech", 1100.0, f0_start_hz=140.0, f0_end_hz=175.0),
                        SegmentSpec("silence", 800.0),
                    ],
                    transcript_schedule=[
                        (560.0, "Can you check", False),
                        (1120.0, "Can you check the status of my order?", True),
                    ],
                    expected_turns=1,
                    snr_db=None,
                    sample_rate=sample_rate,
                    frame_ms=frame_ms,
                    seed=scen_seed,
                )
            )
        elif name == "noisy_snr_10db":
            results.append(
                _run_standard_turn_scenario(
                    name="noisy_snr_10db",
                    segments=[
                        SegmentSpec("silence", 400.0),
                        SegmentSpec("speech", 1200.0, f0_start_hz=152.0, f0_end_hz=120.0),
                        SegmentSpec("silence", 900.0),
                    ],
                    transcript_schedule=[
                        (780.0, "Please schedule a meeting", False),
                        (1420.0, "Please schedule a meeting with design tomorrow.", True),
                    ],
                    expected_turns=1,
                    snr_db=10.0,
                    sample_rate=sample_rate,
                    frame_ms=frame_ms,
                    seed=scen_seed,
                )
            )
        elif name == "noisy_snr_5db":
            results.append(
                _run_standard_turn_scenario(
                    name="noisy_snr_5db",
                    segments=[
                        SegmentSpec("silence", 500.0),
                        SegmentSpec("speech", 1300.0, f0_start_hz=148.0, f0_end_hz=118.0),
                        SegmentSpec("silence", 900.0),
                    ],
                    transcript_schedule=[
                        (920.0, "I need to update", False),
                        (1640.0, "I need to update my billing address.", True),
                    ],
                    expected_turns=1,
                    snr_db=5.0,
                    sample_rate=sample_rate,
                    frame_ms=frame_ms,
                    seed=scen_seed,
                )
            )
        elif name == "mid_thought_pause":
            results.append(
                _run_standard_turn_scenario(
                    name="mid_thought_pause",
                    segments=[
                        SegmentSpec("silence", 300.0),
                        SegmentSpec(
                            "speech",
                            900.0,
                            f0_start_hz=148.0,
                            f0_end_hz=146.0,
                            trailing_decay=False,
                        ),
                        SegmentSpec("silence", 580.0),
                        SegmentSpec(
                            "speech",
                            1000.0,
                            f0_start_hz=144.0,
                            f0_end_hz=116.0,
                            trailing_decay=True,
                        ),
                        SegmentSpec("silence", 800.0),
                    ],
                    transcript_schedule=[
                        (700.0, "I wanted to check my reservation because", False),
                        (2100.0, "I wanted to check my reservation because the flight", False),
                        (
                            2640.0,
                            "I wanted to check my reservation because the flight time changed.",
                            True,
                        ),
                    ],
                    expected_turns=1,
                    snr_db=None,
                    sample_rate=sample_rate,
                    frame_ms=frame_ms,
                    seed=scen_seed,
                    mid_thought_window_ms=(1200.0, 1780.0),
                )
            )
        elif name == "backchannel_during_agent":
            results.append(_run_backchannel_during_agent(sample_rate, frame_ms, scen_seed))
        elif name == "true_barge_in":
            results.append(_run_true_barge_in(sample_rate, frame_ms, scen_seed))
        elif name == "rapid_turn_taking":
            results.append(_run_rapid_turn_taking(sample_rate, frame_ms, scen_seed))

    wall_time = time.perf_counter() - t0

    tot_tp = sum(s.vad_tp for s in results)
    tot_fp = sum(s.vad_fp for s in results)
    tot_fn = sum(s.vad_fn for s in results)
    agg_prec, agg_rec, agg_f1 = _compute_prf(tot_tp, tot_fp, tot_fn)

    tot_expected_turns = sum(s.expected_turns for s in results)
    tot_false_endpoints = sum(s.false_endpoints for s in results)
    false_endpoint_rate = (
        tot_false_endpoints / tot_expected_turns if tot_expected_turns > 0 else 0.0
    )

    tot_exp_barge = sum(s.expected_true_barge_ins for s in results)
    tot_det_barge = sum(s.detected_true_barge_ins for s in results)
    true_barge_in_recall = tot_det_barge / tot_exp_barge if tot_exp_barge > 0 else 1.0

    tot_challenges = sum(s.non_barge_in_challenges for s in results)
    tot_false_barge = sum(s.false_barge_ins for s in results)
    false_barge_in_rate = tot_false_barge / tot_challenges if tot_challenges > 0 else 0.0

    all_eou = [lat for s in results for lat in s.eou_latencies_ms]
    all_barge = [lat for s in results for lat in s.barge_in_abort_latencies_ms]
    tot_audio_s = sum(s.audio_duration_ms for s in results) / 1000.0
    rtf = wall_time / max(tot_audio_s, 1e-9)

    return BenchmarkReport(
        sample_rate=sample_rate,
        frame_ms=frame_ms,
        seed=seed,
        scenarios=results,
        aggregate_vad_precision=agg_prec,
        aggregate_vad_recall=agg_rec,
        aggregate_vad_f1=agg_f1,
        false_endpoint_rate=false_endpoint_rate,
        true_barge_in_recall=true_barge_in_recall,
        false_barge_in_rate=false_barge_in_rate,
        eou_latency=_compute_percentiles(all_eou),
        barge_in_abort_latency=_compute_percentiles(all_barge),
        total_audio_seconds=tot_audio_s,
        wall_time_seconds=wall_time,
        real_time_factor=rtf,
    )


def _fmt_lat(val: float | None) -> str:
    return f"{val:.1f} ms" if val is not None else "n/a"


def format_markdown_report(report: BenchmarkReport) -> str:
    """Render a BenchmarkReport as clean GitHub-flavored Markdown tables."""
    speedup = report.total_audio_seconds / max(report.wall_time_seconds, 1e-9)
    lines = [
        "# Voice VAD & Turn Detection Benchmark Report",
        "",
        f"- **Sample rate:** `{report.sample_rate} Hz` | **Frame size:** `{report.frame_ms} ms` "
        f"| **Seed:** `{report.seed}`",
        f"- **Audio processed:** `{report.total_audio_seconds:.2f} s` in "
        f"`{report.wall_time_seconds * 1000.0:.1f} ms` "
        f"(**RTF:** `{report.real_time_factor:.5f}`, **{speedup:.0f}x real-time**)",
        "",
        "## Per-Scenario Breakdown",
        "",
        "| Scenario | SNR | VAD Prec | VAD Rec | VAD F1 | Turns | False EOU | Barge-In | "
        "False BI | EOU Lat (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for s in report.scenarios:
        snr_str = f"{s.snr_db:.0f} dB" if s.snr_db is not None else "Clean"
        turns_str = f"{s.committed_turns}/{s.expected_turns}"
        bi_str = (
            f"{s.detected_true_barge_ins}/{s.expected_true_barge_ins}"
            if s.expected_true_barge_ins > 0
            else "-"
        )
        eou_mean = f"{float(np.mean(s.eou_latencies_ms)):.1f}" if s.eou_latencies_ms else "-"
        lines.append(
            f"| `{s.name}` | {snr_str} | {s.vad_precision:.3f} | {s.vad_recall:.3f} | "
            f"{s.vad_f1:.3f} | {turns_str} | {s.false_endpoints} | {bi_str} | "
            f"{s.false_barge_ins} | {eou_mean} |"
        )

    lines.extend(
        [
            "",
            "## Aggregate Summary",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Frame VAD Precision | `{report.aggregate_vad_precision:.4f}` |",
            f"| Frame VAD Recall | `{report.aggregate_vad_recall:.4f}` |",
            f"| Frame VAD F1 | `{report.aggregate_vad_f1:.4f}` |",
            f"| False Endpoint Rate | `{report.false_endpoint_rate:.4f}` |",
            f"| True Barge-In Recall | `{report.true_barge_in_recall:.4f}` |",
            f"| False Barge-In Rate | `{report.false_barge_in_rate:.4f}` |",
            f"| EOU Latency (P50 / P90 / P99) | "
            f"`{_fmt_lat(report.eou_latency.p50_ms)} / "
            f"{_fmt_lat(report.eou_latency.p90_ms)} / "
            f"{_fmt_lat(report.eou_latency.p99_ms)}` |",
            f"| Barge-In Abort Latency (P50 / P90 / P99) | "
            f"`{_fmt_lat(report.barge_in_abort_latency.p50_ms)} / "
            f"{_fmt_lat(report.barge_in_abort_latency.p90_ms)} / "
            f"{_fmt_lat(report.barge_in_abort_latency.p99_ms)}` |",
        ]
    )
    return "\n".join(lines)
