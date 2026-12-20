"""Tests for End-of-Utterance (EOU) semantic completeness, prosody, and backchannel filtering."""

from __future__ import annotations

import pytest

from voice_turn_kit.audio import SegmentSpec, build_labeled_track, iter_frames
from voice_turn_kit.eou import (
    EOUConfig,
    PartialTranscript,
    TurnDetector,
    analyze_transcript,
    is_backchannel_text,
)
from voice_turn_kit.vad import HybridStreamingVAD


def test_eou_config_validation() -> None:
    with pytest.raises(ValueError, match="Silence thresholds"):
        EOUConfig(min_endpoint_silence_ms=600.0, base_endpoint_silence_ms=400.0)
    with pytest.raises(ValueError, match="prosody_weight"):
        EOUConfig(prosody_weight=0.8)


def test_backchannel_classification() -> None:
    for phrase in ("uh-huh", "mm-hmm", "Yeah", "yeah, got it.", "okay", "right", "makes sense"):
        assert is_backchannel_text(phrase, utterance_duration_ms=320.0)

    # Substantive turns and long utterances must NOT be flagged as backchannels
    assert not is_backchannel_text("yeah please reschedule my flight", utterance_duration_ms=400.0)
    assert not is_backchannel_text("uh-huh", utterance_duration_ms=1400.0)
    assert not is_backchannel_text("")


def test_semantic_completeness_heuristics() -> None:
    complete_stmt = analyze_transcript("Please cancel my appointment tomorrow.", is_final=True)
    assert complete_stmt.completeness >= 0.88
    assert complete_stmt.has_terminal_punctuation
    assert not complete_stmt.is_incomplete_clause

    complete_q = analyze_transcript("Is Dr. Patel available then?", is_final=True)
    assert complete_q.completeness >= 0.90
    assert complete_q.is_question
    assert not complete_q.is_incomplete_clause

    unpunct_q = analyze_transcript("Can you check my flight status", is_final=False)
    assert unpunct_q.is_question
    assert unpunct_q.completeness >= 0.80

    incomplete_clause = analyze_transcript(
        "I wanted to check my reservation because", is_final=False
    )
    assert incomplete_clause.is_incomplete_clause
    assert incomplete_clause.completeness <= 0.25

    trailing_filler = analyze_transcript("I think we should reschedule um", is_final=False)
    assert trailing_filler.has_trailing_filler
    assert trailing_filler.completeness <= 0.20

    ellipsis = analyze_transcript("Hold on let me check...", is_final=False)
    assert ellipsis.has_trailing_filler
    assert ellipsis.completeness <= 0.20


def test_adaptive_timeout_faster_for_complete_turns_than_mid_thought_pauses() -> None:
    vad_complete = HybridStreamingVAD()
    eou_complete = TurnDetector()
    eou_complete.update_transcript(
        PartialTranscript("Can you reschedule my flight?", timestamp_ms=400.0, is_final=True)
    )

    vad_incomplete = HybridStreamingVAD()
    eou_incomplete = TurnDetector()
    eou_incomplete.update_transcript(
        PartialTranscript(
            "I wanted to check my reservation because", timestamp_ms=400.0, is_final=False
        )
    )

    wave, _ = build_labeled_track(
        [
            SegmentSpec("silence", 200.0),
            SegmentSpec("speech", 800.0),
            SegmentSpec("silence", 1300.0),
        ],
        seed=71,
    )
    frames = list(iter_frames(wave, sample_rate=16_000, frame_ms=20))

    complete_eou_ms: float | None = None
    incomplete_eou_ms: float | None = None
    for f in frames:
        d1 = eou_complete.process_vad_frame(vad_complete.process_frame(f))
        if d1.eou_triggered and complete_eou_ms is None:
            complete_eou_ms = d1.silence_duration_ms
        d2 = eou_incomplete.process_vad_frame(vad_incomplete.process_frame(f))
        if d2.eou_triggered and incomplete_eou_ms is None:
            incomplete_eou_ms = d2.silence_duration_ms

    assert complete_eou_ms is not None
    assert incomplete_eou_ms is not None
    assert complete_eou_ms < 420.0
    assert incomplete_eou_ms >= 840.0
    assert incomplete_eou_ms - complete_eou_ms >= 420.0


def test_mid_thought_pause_does_not_false_endpoint() -> None:
    vad = HybridStreamingVAD()
    detector = TurnDetector()
    wave, _ = build_labeled_track(
        [
            SegmentSpec("silence", 240.0),
            SegmentSpec("speech", 800.0, f0_start_hz=150.0, f0_end_hz=150.0, trailing_decay=False),
            SegmentSpec("silence", 560.0),
            SegmentSpec("speech", 800.0, f0_start_hz=145.0, f0_end_hz=118.0, trailing_decay=True),
            SegmentSpec("silence", 700.0),
        ],
        seed=88,
    )

    triggers: list[float] = []
    for frame in iter_frames(wave, sample_rate=16_000, frame_ms=20):
        if frame.timestamp_ms == 600.0:
            detector.update_transcript(
                PartialTranscript("I called today because", timestamp_ms=600.0, is_final=False)
            )
        elif frame.timestamp_ms == 2200.0:
            detector.update_transcript(
                PartialTranscript(
                    "I called today because my package arrived damaged.",
                    timestamp_ms=2200.0,
                    is_final=True,
                )
            )
        t_dec = detector.process_vad_frame(vad.process_frame(frame))
        if t_dec.eou_triggered:
            triggers.append(frame.timestamp_ms)

    assert len(triggers) == 1
    assert triggers[0] > 2400.0

    detector.reset()
    assert not detector.utterance_active
    assert detector.silence_duration_ms == 0.0
    assert detector.latest_transcript == ""
