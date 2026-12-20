"""Full-duplex conversational turn state machine, barge-in detection, and latency telemetry.

Coordinates HybridStreamingVAD and TurnDetector across:
IDLE -> USER_SPEAKING -> ENDPOINTING -> AGENT_THINKING -> AGENT_SPEAKING -> BARGE_IN_INTERRUPTED
with echo-suppression guard windows, sustained-speech barge-in confirmation, backchannel
filtering, exact TTS/LLM cancellation callbacks, and per-turn latency waterfall telemetry.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from voice_turn_kit.audio import AudioFrame
from voice_turn_kit.eou import EOUConfig, PartialTranscript, TurnDetector, is_backchannel_text
from voice_turn_kit.vad import HybridStreamingVAD, VADConfig, VADDecision, VADState


class DuplexState(StrEnum):
    """Full-duplex conversational state machine states."""

    IDLE = "IDLE"
    USER_SPEAKING = "USER_SPEAKING"
    ENDPOINTING = "ENDPOINTING"
    AGENT_THINKING = "AGENT_THINKING"
    AGENT_SPEAKING = "AGENT_SPEAKING"
    BARGE_IN_INTERRUPTED = "BARGE_IN_INTERRUPTED"


class DuplexEventType(StrEnum):
    """Structured events emitted by DuplexTurnController."""

    USER_SPEECH_START = "USER_SPEECH_START"
    USER_SPEECH_END = "USER_SPEECH_END"
    EOU_COMMITTED = "EOU_COMMITTED"
    BACKCHANNEL_IGNORED = "BACKCHANNEL_IGNORED"
    AGENT_THINKING_START = "AGENT_THINKING_START"
    AGENT_SPEECH_START = "AGENT_SPEECH_START"
    AGENT_SPEECH_COMPLETE = "AGENT_SPEECH_COMPLETE"
    BARGE_IN_DETECTED = "BARGE_IN_DETECTED"
    TTS_CANCEL_REQUESTED = "TTS_CANCEL_REQUESTED"
    LLM_CANCEL_REQUESTED = "LLM_CANCEL_REQUESTED"
    ECHO_SUPPRESSED = "ECHO_SUPPRESSED"


@dataclass(frozen=True)
class DuplexEvent:
    """An immutable state-machine event for streaming pipeline hooks and telemetry."""

    event_type: DuplexEventType
    timestamp_ms: float
    turn_id: int
    state: DuplexState
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnLatencyWaterfall:
    """End-to-end voice turn latency waterfall (ms) for a single conversational turn."""

    turn_id: int
    frame_ms: float = 20.0
    first_onset_candidate_ms: float | None = None
    user_speech_start_ms: float | None = None
    user_speech_end_ms: float | None = None
    eou_committed_ms: float | None = None
    agent_thinking_start_ms: float | None = None
    agent_first_audio_ms: float | None = None
    barge_in_speech_start_ms: float | None = None
    barge_in_abort_ts_ms: float | None = None
    transcript: str = ""
    was_interrupted: bool = False

    @property
    def vad_onset_ms(self) -> float | None:
        if self.first_onset_candidate_ms is None or self.user_speech_start_ms is None:
            return None
        return max(
            0.0,
            self.user_speech_start_ms - self.first_onset_candidate_ms + self.frame_ms,
        )

    @property
    def eou_latency_ms(self) -> float | None:
        if self.user_speech_end_ms is None or self.eou_committed_ms is None:
            return None
        return max(0.0, self.eou_committed_ms - self.user_speech_end_ms)

    @property
    def ttfb_ms(self) -> float | None:
        if self.eou_committed_ms is None or self.agent_first_audio_ms is None:
            return None
        return max(0.0, self.agent_first_audio_ms - self.eou_committed_ms)

    @property
    def barge_in_abort_ms(self) -> float | None:
        if self.barge_in_speech_start_ms is None or self.barge_in_abort_ts_ms is None:
            return None
        return max(
            0.0,
            self.barge_in_abort_ts_ms - self.barge_in_speech_start_ms + self.frame_ms,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "transcript": self.transcript,
            "was_interrupted": self.was_interrupted,
            "vad_onset_ms": self.vad_onset_ms,
            "eou_latency_ms": self.eou_latency_ms,
            "ttfb_ms": self.ttfb_ms,
            "barge_in_abort_ms": self.barge_in_abort_ms,
            "timestamps_ms": {
                "first_onset_candidate_ms": self.first_onset_candidate_ms,
                "user_speech_start_ms": self.user_speech_start_ms,
                "user_speech_end_ms": self.user_speech_end_ms,
                "eou_committed_ms": self.eou_committed_ms,
                "agent_thinking_start_ms": self.agent_thinking_start_ms,
                "agent_first_audio_ms": self.agent_first_audio_ms,
                "barge_in_speech_start_ms": self.barge_in_speech_start_ms,
                "barge_in_abort_ts_ms": self.barge_in_abort_ts_ms,
            },
        }


@dataclass(frozen=True)
class DuplexConfig:
    """Configuration for full-duplex barge-in and echo guard policies."""

    echo_guard_ms: float = 120.0
    barge_in_min_speech_ms: float = 160.0
    barge_in_min_prob: float = 0.60
    barge_in_max_gap_ms: float = 60.0
    ignore_backchannels_during_agent_speech: bool = True
    ignore_standalone_backchannels: bool = True
    allow_barge_in_during_thinking: bool = True

    def __post_init__(self) -> None:
        if self.echo_guard_ms < 0.0:
            raise ValueError("echo_guard_ms must be >= 0")
        if self.barge_in_min_speech_ms <= 0.0:
            raise ValueError("barge_in_min_speech_ms must be > 0")
        if not (0.0 <= self.barge_in_min_prob <= 1.0):
            raise ValueError("barge_in_min_prob must be in [0.0, 1.0]")


EventCallback = Callable[[DuplexEvent], None]
CancelCallback = Callable[[int, float], None]
CommitTurnCallback = Callable[[int, str, TurnLatencyWaterfall], None]


class DuplexTurnController:
    """Full-duplex turn-taking and barge-in controller for real-time Voice AI pipelines.

    Integrates streaming VAD, semantic EOU detection, echo suppression guard windows,
    minimum sustained-speech barge-in verification, and latency waterfall recording.
    """

    def __init__(
        self,
        vad_config: VADConfig | None = None,
        eou_config: EOUConfig | None = None,
        duplex_config: DuplexConfig | None = None,
        on_event: EventCallback | None = None,
        on_cancel_tts: CancelCallback | None = None,
        on_cancel_llm: CancelCallback | None = None,
        on_commit_turn: CommitTurnCallback | None = None,
    ) -> None:
        self.vad_config = vad_config or VADConfig()
        self.eou_config = eou_config or EOUConfig(frame_ms=self.vad_config.frame_ms)
        self.duplex_config = duplex_config or DuplexConfig()

        self.vad = HybridStreamingVAD(self.vad_config)
        self.turn_detector = TurnDetector(self.eou_config)

        self._on_event = on_event
        self._on_cancel_tts = on_cancel_tts
        self._on_cancel_llm = on_cancel_llm
        self._on_commit_turn = on_commit_turn

        self._state: DuplexState = DuplexState.IDLE
        self._turn_id: int = 1
        self._current_turn: TurnLatencyWaterfall = TurnLatencyWaterfall(
            turn_id=self._turn_id, frame_ms=float(self.vad_config.frame_ms)
        )
        self._completed_turns: list[TurnLatencyWaterfall] = []
        self._event_log: list[DuplexEvent] = []

        # Full-duplex barge-in & echo-suppression tracking
        self._agent_speech_start_ms: float | None = None
        self._echo_suppressed_this_turn: bool = False
        self._barge_in_start_ms: float | None = None
        self._barge_in_speech_ms: float = 0.0
        self._barge_in_gap_ms: float = 0.0
        self._barge_in_transcript: PartialTranscript | None = None
        self._backchannel_logged_this_burst: bool = False
        self._last_vad_decision: VADDecision | None = None

    @property
    def state(self) -> DuplexState:
        return self._state

    @property
    def turn_id(self) -> int:
        return self._turn_id

    @property
    def current_turn(self) -> TurnLatencyWaterfall:
        return self._current_turn

    @property
    def completed_turns(self) -> list[TurnLatencyWaterfall]:
        return list(self._completed_turns)

    @property
    def event_log(self) -> list[DuplexEvent]:
        return list(self._event_log)

    @property
    def last_vad_decision(self) -> VADDecision | None:
        return self._last_vad_decision

    def reset(self) -> None:
        """Reset controller, VAD, EOU detector, and telemetry buffers cleanly."""
        self.vad.reset()
        self.turn_detector.reset()
        self._state = DuplexState.IDLE
        self._turn_id = 1
        self._current_turn = TurnLatencyWaterfall(
            turn_id=self._turn_id, frame_ms=float(self.vad_config.frame_ms)
        )
        self._completed_turns.clear()
        self._event_log.clear()
        self._agent_speech_start_ms = None
        self._echo_suppressed_this_turn = False
        self._reset_barge_in_tracker()
        self._last_vad_decision = None

    def _reset_barge_in_tracker(self) -> None:
        self._barge_in_start_ms = None
        self._barge_in_speech_ms = 0.0
        self._barge_in_gap_ms = 0.0
        self._barge_in_transcript = None
        self._backchannel_logged_this_burst = False

    def _emit(
        self,
        event_type: DuplexEventType,
        timestamp_ms: float,
        events: list[DuplexEvent],
        **details: Any,
    ) -> DuplexEvent:
        ev = DuplexEvent(
            event_type=event_type,
            timestamp_ms=timestamp_ms,
            turn_id=self._turn_id,
            state=self._state,
            details=details,
        )
        self._event_log.append(ev)
        events.append(ev)
        if self._on_event is not None:
            self._on_event(ev)
        return ev

    def _start_new_turn(self) -> None:
        self._turn_id += 1
        self._current_turn = TurnLatencyWaterfall(
            turn_id=self._turn_id,
            frame_ms=float(self.vad_config.frame_ms),
        )
        self.turn_detector.reset()

    def notify_agent_speech_start(self, timestamp_ms: float) -> list[DuplexEvent]:
        """Signal that TTS audio playback has started (enters AGENT_SPEAKING & echo guard)."""
        events: list[DuplexEvent] = []
        self._state = DuplexState.AGENT_SPEAKING
        self._agent_speech_start_ms = timestamp_ms
        self._echo_suppressed_this_turn = False
        self._reset_barge_in_tracker()

        if self._current_turn.agent_first_audio_ms is None:
            self._current_turn.agent_first_audio_ms = timestamp_ms

        self._emit(
            DuplexEventType.AGENT_SPEECH_START,
            timestamp_ms,
            events,
            ttfb_ms=self._current_turn.ttfb_ms,
        )
        return events

    def notify_agent_speech_complete(self, timestamp_ms: float) -> list[DuplexEvent]:
        """Signal that TTS playback finished cleanly without interruption."""
        events: list[DuplexEvent] = []
        if self._state == DuplexState.AGENT_SPEAKING:
            self._completed_turns.append(self._current_turn)
            self._state = DuplexState.IDLE
            self._emit(DuplexEventType.AGENT_SPEECH_COMPLETE, timestamp_ms, events)
            self._agent_speech_start_ms = None
            self._reset_barge_in_tracker()
            self._start_new_turn()
        return events

    def _handle_barge_in_candidate(
        self,
        vad_decision: VADDecision,
        transcript: PartialTranscript | None,
        events: list[DuplexEvent],
        cancel_tts: bool,
    ) -> None:
        """Evaluate sustained speech during AGENT_SPEAKING or AGENT_THINKING for true barge-in."""
        ts = vad_decision.timestamp_ms
        frame_ms = float(self.vad_config.frame_ms)

        if transcript is not None:
            self._barge_in_transcript = transcript

        # Echo suppression guard immediately after TTS playback begins
        if (
            self._state == DuplexState.AGENT_SPEAKING
            and self._agent_speech_start_ms is not None
            and (ts - self._agent_speech_start_ms) < self.duplex_config.echo_guard_ms
        ):
            if (
                vad_decision.is_speech
                or vad_decision.speech_prob >= self.duplex_config.barge_in_min_prob
            ) and not self._echo_suppressed_this_turn:
                self._echo_suppressed_this_turn = True
                self._emit(
                    DuplexEventType.ECHO_SUPPRESSED,
                    ts,
                    events,
                    elapsed_since_tts_ms=ts - self._agent_speech_start_ms,
                )
            return

        strong_speech = (
            vad_decision.speech_prob >= self.duplex_config.barge_in_min_prob
            or vad_decision.state == VADState.SPEECH
        )

        if strong_speech:
            if self._barge_in_start_ms is None:
                self._barge_in_start_ms = ts
                self._barge_in_speech_ms = 0.0
                self._barge_in_gap_ms = 0.0
                self._backchannel_logged_this_burst = False
            self._barge_in_speech_ms += frame_ms
            self._barge_in_gap_ms = 0.0
        elif self._barge_in_start_ms is not None:
            self._barge_in_gap_ms += frame_ms
            if self._barge_in_gap_ms > self.duplex_config.barge_in_max_gap_ms:
                # Transient cough/click or finished backchannel ended before confirmation
                self._reset_barge_in_tracker()
            return
        else:
            return

        if self._barge_in_speech_ms < self.duplex_config.barge_in_min_speech_ms:
            return

        # Check explicit backchannel suppression before interrupting agent audio
        bc_text = self._barge_in_transcript.text if self._barge_in_transcript is not None else ""
        if (
            self.duplex_config.ignore_backchannels_during_agent_speech
            and bc_text
            and is_backchannel_text(
                bc_text,
                utterance_duration_ms=self._barge_in_speech_ms,
                max_duration_ms=self.eou_config.backchannel_max_duration_ms,
                max_words=self.eou_config.backchannel_max_words,
            )
        ):
            if not self._backchannel_logged_this_burst:
                self._backchannel_logged_this_burst = True
                self._emit(
                    DuplexEventType.BACKCHANNEL_IGNORED,
                    ts,
                    events,
                    transcript=bc_text,
                    duration_ms=self._barge_in_speech_ms,
                )
            return

        # True barge-in confirmed!
        interrupted_turn_id = self._turn_id
        self._current_turn.was_interrupted = True
        self._current_turn.barge_in_speech_start_ms = self._barge_in_start_ms
        self._current_turn.barge_in_abort_ts_ms = ts
        abort_latency = self._current_turn.barge_in_abort_ms
        self._completed_turns.append(self._current_turn)

        self._state = DuplexState.BARGE_IN_INTERRUPTED
        self._emit(
            DuplexEventType.BARGE_IN_DETECTED,
            ts,
            events,
            barge_in_abort_ms=abort_latency,
            sustained_speech_ms=self._barge_in_speech_ms,
            transcript=bc_text,
        )

        if cancel_tts:
            self._emit(DuplexEventType.TTS_CANCEL_REQUESTED, ts, events)
            if self._on_cancel_tts is not None:
                self._on_cancel_tts(interrupted_turn_id, ts)

        self._emit(DuplexEventType.LLM_CANCEL_REQUESTED, ts, events)
        if self._on_cancel_llm is not None:
            self._on_cancel_llm(interrupted_turn_id, ts)

        # Prepare next user turn immediately while preserving BARGE_IN_INTERRUPTED visibility
        saved_start_ms = self._barge_in_start_ms
        saved_transcript = self._barge_in_transcript
        self._agent_speech_start_ms = None
        self._reset_barge_in_tracker()
        self._start_new_turn()
        self._current_turn.first_onset_candidate_ms = saved_start_ms
        self._current_turn.user_speech_start_ms = saved_start_ms
        if saved_transcript is not None:
            self.turn_detector.update_transcript(saved_transcript)
        # Seed turn detector with the confirming speech frame so utterance duration is accurate
        self.turn_detector.process_vad_frame(vad_decision)

    def process_audio_frame(
        self,
        frame: AudioFrame | NDArray[np.floating],
        transcript: PartialTranscript | None = None,
    ) -> list[DuplexEvent]:
        """Process one streaming audio frame and optional ASR partial through the state machine."""
        events: list[DuplexEvent] = []
        vad_decision = self.vad.process_frame(frame)
        self._last_vad_decision = vad_decision
        ts = vad_decision.timestamp_ms

        # Agent-active full-duplex states: run barge-in / echo guard instead of EOU
        if self._state == DuplexState.AGENT_SPEAKING:
            self._handle_barge_in_candidate(
                vad_decision=vad_decision,
                transcript=transcript,
                events=events,
                cancel_tts=True,
            )
            return events

        if self._state == DuplexState.AGENT_THINKING:
            if self.duplex_config.allow_barge_in_during_thinking:
                self._handle_barge_in_candidate(
                    vad_decision=vad_decision,
                    transcript=transcript,
                    events=events,
                    cancel_tts=False,
                )
            return events

        # Transition from BARGE_IN_INTERRUPTED seamlessly into the interrupting user's turn
        if self._state == DuplexState.BARGE_IN_INTERRUPTED:
            self._state = (
                DuplexState.USER_SPEAKING if vad_decision.is_speech else DuplexState.ENDPOINTING
            )

        if transcript is not None:
            self.turn_detector.update_transcript(transcript)

        # Track first VAD onset candidate for onset latency waterfall
        if self._state == DuplexState.IDLE and vad_decision.state in (
            VADState.ONSET,
            VADState.SPEECH,
        ):
            if self._current_turn.first_onset_candidate_ms is None:
                self._current_turn.first_onset_candidate_ms = ts
        elif self._state == DuplexState.IDLE and vad_decision.state == VADState.SILENCE:
            self._current_turn.first_onset_candidate_ms = None

        turn_decision = self.turn_detector.process_vad_frame(vad_decision)

        if self._state == DuplexState.IDLE:
            if vad_decision.is_speech:
                self._state = DuplexState.USER_SPEAKING
                self._current_turn.user_speech_start_ms = ts
                if self._current_turn.first_onset_candidate_ms is None:
                    self._current_turn.first_onset_candidate_ms = ts
                self._emit(
                    DuplexEventType.USER_SPEECH_START,
                    ts,
                    events,
                    vad_onset_ms=self._current_turn.vad_onset_ms,
                )
            return events

        if self._state == DuplexState.USER_SPEAKING:
            if vad_decision.state == VADState.SPEECH:
                self._current_turn.user_speech_end_ms = ts
            elif not vad_decision.is_speech:
                if self._current_turn.user_speech_end_ms is None:
                    self._current_turn.user_speech_end_ms = ts
                self._state = DuplexState.ENDPOINTING
                self._emit(DuplexEventType.USER_SPEECH_END, ts, events)
                # Fall through to check whether EOU already triggered on this frame
            else:
                return events

        if self._state == DuplexState.ENDPOINTING:
            if vad_decision.state == VADState.SPEECH:
                # User resumed speaking before adaptive timeout (mid-thought pause bridged)
                self._state = DuplexState.USER_SPEAKING
                self._current_turn.user_speech_end_ms = ts
                return events

            if turn_decision.eou_triggered:
                if (
                    turn_decision.is_backchannel
                    and self.duplex_config.ignore_standalone_backchannels
                ):
                    self._state = DuplexState.IDLE
                    self._emit(
                        DuplexEventType.BACKCHANNEL_IGNORED,
                        ts,
                        events,
                        transcript=turn_decision.transcript,
                        utterance_duration_ms=turn_decision.utterance_duration_ms,
                    )
                    self.turn_detector.reset()
                    self._current_turn = TurnLatencyWaterfall(
                        turn_id=self._turn_id,
                        frame_ms=float(self.vad_config.frame_ms),
                    )
                    return events

                self._current_turn.eou_committed_ms = ts
                self._current_turn.agent_thinking_start_ms = ts
                self._current_turn.transcript = turn_decision.transcript
                self._state = DuplexState.AGENT_THINKING

                self._emit(
                    DuplexEventType.EOU_COMMITTED,
                    ts,
                    events,
                    transcript=turn_decision.transcript,
                    eou_latency_ms=self._current_turn.eou_latency_ms,
                    adaptive_timeout_ms=turn_decision.adaptive_timeout_ms,
                    semantic_reason=turn_decision.semantic_score.reason,
                )
                self._emit(DuplexEventType.AGENT_THINKING_START, ts, events)
                if self._on_commit_turn is not None:
                    self._on_commit_turn(
                        self._turn_id,
                        turn_decision.transcript,
                        self._current_turn,
                    )

        return events
