"""Tests for DuplexTurnController full-duplex state machine, barge-in, and latency telemetry."""

from __future__ import annotations

from voice_turn_kit.audio import SegmentSpec, build_labeled_track, iter_frames
from voice_turn_kit.barge_in import (
    DuplexConfig,
    DuplexEventType,
    DuplexState,
    DuplexTurnController,
)
from voice_turn_kit.eou import PartialTranscript


def test_full_duplex_turn_lifecycle_and_latency_waterfall() -> None:
    committed: list[tuple[int, str]] = []
    controller = DuplexTurnController(
        on_commit_turn=lambda turn_id, text, _wf: committed.append((turn_id, text))
    )

    wave, _ = build_labeled_track(
        [
            SegmentSpec("silence", 260.0),
            SegmentSpec("speech", 900.0, f0_start_hz=145.0, f0_end_hz=175.0),
            SegmentSpec("silence", 700.0),
        ],
        seed=101,
    )

    seen_states: list[DuplexState] = [controller.state]
    eou_ts: float | None = None

    for frame in iter_frames(wave, sample_rate=16_000, frame_ms=20):
        tr = None
        if frame.timestamp_ms == 900.0:
            tr = PartialTranscript("Can you confirm my reservation?", 900.0, is_final=True)
        events = controller.process_audio_frame(frame, transcript=tr)
        if controller.state != seen_states[-1]:
            seen_states.append(controller.state)
        for ev in events:
            if ev.event_type == DuplexEventType.EOU_COMMITTED:
                eou_ts = ev.timestamp_ms

    assert eou_ts is not None
    assert controller.state == DuplexState.AGENT_THINKING
    assert committed == [(1, "Can you confirm my reservation?")]

    controller.notify_agent_speech_start(eou_ts + 180.0)
    seen_states.append(controller.state)
    controller.notify_agent_speech_complete(eou_ts + 900.0)
    seen_states.append(controller.state)

    assert seen_states == [
        DuplexState.IDLE,
        DuplexState.USER_SPEAKING,
        DuplexState.ENDPOINTING,
        DuplexState.AGENT_THINKING,
        DuplexState.AGENT_SPEAKING,
        DuplexState.IDLE,
    ]

    assert len(controller.completed_turns) == 1
    wf = controller.completed_turns[0]
    assert wf.vad_onset_ms is not None and wf.vad_onset_ms >= 20.0
    assert wf.eou_latency_ms is not None and 240.0 <= wf.eou_latency_ms <= 450.0
    assert wf.ttfb_ms == 180.0
    assert not wf.was_interrupted
    assert wf.to_dict()["turn_id"] == 1


def test_echo_guard_click_rejection_and_backchannel_filtering_during_agent_speech() -> None:
    tts_cancels: list[tuple[int, float]] = []
    llm_cancels: list[tuple[int, float]] = []
    controller = DuplexTurnController(
        duplex_config=DuplexConfig(echo_guard_ms=120.0, barge_in_min_speech_ms=160.0),
        on_cancel_tts=lambda tid, ts: tts_cancels.append((tid, ts)),
        on_cancel_llm=lambda tid, ts: llm_cancels.append((tid, ts)),
    )

    wave, _ = build_labeled_track(
        [
            SegmentSpec("silence", 240.0),
            SegmentSpec("speech", 60.0, amplitude=0.20),  # Echo within 120ms guard
            SegmentSpec("silence", 240.0),
            SegmentSpec("click", 35.0, amplitude=0.38),  # Short click/cough
            SegmentSpec("silence", 265.0),
            SegmentSpec("backchannel", 300.0, amplitude=0.20),  # "uh-huh"
            SegmentSpec("silence", 300.0),
        ],
        seed=202,
    )

    all_events = []
    started = False
    for frame in iter_frames(wave, sample_rate=16_000, frame_ms=20):
        if not started and frame.timestamp_ms >= 240.0:
            all_events.extend(controller.notify_agent_speech_start(frame.timestamp_ms))
            started = True
        tr = (
            PartialTranscript("uh-huh", frame.timestamp_ms, is_final=False)
            if frame.timestamp_ms == 900.0
            else None
        )
        all_events.extend(controller.process_audio_frame(frame, transcript=tr))

    event_types = [e.event_type for e in all_events]
    assert DuplexEventType.ECHO_SUPPRESSED in event_types
    assert DuplexEventType.BACKCHANNEL_IGNORED in event_types
    assert DuplexEventType.BARGE_IN_DETECTED not in event_types
    assert tts_cancels == []
    assert llm_cancels == []
    assert controller.state == DuplexState.AGENT_SPEAKING


def test_true_barge_in_cancels_tts_and_llm_and_commits_interrupting_turn() -> None:
    tts_cancels: list[tuple[int, float]] = []
    llm_cancels: list[tuple[int, float]] = []
    committed: list[str] = []

    controller = DuplexTurnController(
        on_cancel_tts=lambda tid, ts: tts_cancels.append((tid, ts)),
        on_cancel_llm=lambda tid, ts: llm_cancels.append((tid, ts)),
        on_commit_turn=lambda _tid, text, _wf: committed.append(text),
    )

    wave, _ = build_labeled_track(
        [
            SegmentSpec("silence", 560.0),
            SegmentSpec("speech", 880.0, amplitude=0.24),
            SegmentSpec("silence", 700.0),
        ],
        seed=303,
    )

    saw_barge_in_state = False
    started = False
    for frame in iter_frames(wave, sample_rate=16_000, frame_ms=20):
        if not started and frame.timestamp_ms >= 240.0:
            controller.notify_agent_speech_start(frame.timestamp_ms)
            started = True
        tr = None
        if frame.timestamp_ms == 680.0:
            tr = PartialTranscript("Wait hold on", 680.0, is_final=False)
        elif frame.timestamp_ms == 1240.0:
            tr = PartialTranscript("Wait hold on, cancel that order.", 1240.0, is_final=True)
        controller.process_audio_frame(frame, transcript=tr)
        if controller.state == DuplexState.BARGE_IN_INTERRUPTED:
            saw_barge_in_state = True

    assert saw_barge_in_state
    assert len(tts_cancels) == 1
    assert len(llm_cancels) == 1
    assert committed == ["Wait hold on, cancel that order."]

    interrupted_wf = controller.completed_turns[0]
    assert interrupted_wf.was_interrupted
    assert interrupted_wf.barge_in_abort_ms == 160.0


def test_barge_in_during_agent_thinking_cancels_only_llm() -> None:
    tts_cancels: list[int] = []
    llm_cancels: list[int] = []
    controller = DuplexTurnController(
        on_cancel_tts=lambda tid, _ts: tts_cancels.append(tid),
        on_cancel_llm=lambda tid, _ts: llm_cancels.append(tid),
    )

    wave, _ = build_labeled_track(
        [
            SegmentSpec("silence", 240.0),
            SegmentSpec("speech", 700.0),
            SegmentSpec("silence", 600.0),
            SegmentSpec("speech", 500.0),
            SegmentSpec("silence", 200.0),
        ],
        seed=404,
    )

    for frame in iter_frames(wave, sample_rate=16_000, frame_ms=20):
        tr = None
        if frame.timestamp_ms == 760.0:
            tr = PartialTranscript("Check my balance.", 760.0, is_final=True)
        elif frame.timestamp_ms == 1660.0:
            tr = PartialTranscript("Actually check savings instead.", 1660.0, is_final=False)
        controller.process_audio_frame(frame, transcript=tr)

    assert tts_cancels == []
    assert len(llm_cancels) == 1


def test_standalone_backchannel_ignored_and_reset() -> None:
    committed: list[str] = []
    controller = DuplexTurnController(on_commit_turn=lambda _t, text, _wf: committed.append(text))
    wave, _ = build_labeled_track(
        [
            SegmentSpec("silence", 240.0),
            SegmentSpec("backchannel", 280.0),
            SegmentSpec("silence", 600.0),
        ],
        seed=505,
    )
    events = []
    for frame in iter_frames(wave, sample_rate=16_000, frame_ms=20):
        tr = (
            PartialTranscript("mm-hmm", 420.0, is_final=True)
            if frame.timestamp_ms == 420.0
            else None
        )
        events.extend(controller.process_audio_frame(frame, transcript=tr))

    assert committed == []
    assert any(e.event_type == DuplexEventType.BACKCHANNEL_IGNORED for e in events)
    assert controller.state == DuplexState.IDLE

    controller.reset()
    assert controller.turn_id == 1
    assert controller.completed_turns == []
    assert controller.event_log == []
