"""End-of-Utterance (EOU) and Semantic Turn-Taking Endpointing.

Combines acoustic silence duration, trailing pitch/energy prosody contours, and streaming
partial-transcript syntactic completeness heuristics to compute an adaptive silence timeout
while filtering conversational backchannels.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass

import numpy as np

from voice_turn_kit.audio import FrameFeatures
from voice_turn_kit.vad import VADDecision, VADState

_WHITESPACE_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^a-z0-9'\-\s]")

BACKCHANNEL_PHRASES: frozenset[str] = frozenset(
    {
        "uh-huh",
        "uh huh",
        "uhhuh",
        "mm-hmm",
        "mm hmm",
        "mmhmm",
        "mhm",
        "yeah",
        "yep",
        "yup",
        "yes",
        "right",
        "okay",
        "ok",
        "sure",
        "got it",
        "i see",
        "aha",
        "ah",
        "hmm",
        "hm",
        "makes sense",
        "alright",
        "all right",
        "cool",
        "totally",
        "uh-uh",
        "nice",
    }
)

FILLER_TOKENS: frozenset[str] = frozenset(
    {
        "um",
        "uh",
        "er",
        "erm",
        "hmm",
        "hm",
        "like",
        "well",
        "uhh",
        "umm",
    }
)

INCOMPLETE_TRAILING_WORDS: frozenset[str] = frozenset(
    {
        "and",
        "but",
        "or",
        "so",
        "because",
        "since",
        "if",
        "when",
        "while",
        "although",
        "though",
        "unless",
        "until",
        "that",
        "which",
        "who",
        "whose",
        "where",
        "to",
        "for",
        "with",
        "from",
        "about",
        "into",
        "onto",
        "on",
        "in",
        "at",
        "of",
        "by",
        "as",
        "the",
        "a",
        "an",
        "my",
        "your",
        "our",
        "their",
        "his",
        "her",
        "this",
        "these",
        "those",
        "is",
        "are",
        "was",
        "were",
        "will",
        "would",
        "can",
        "could",
        "should",
        "shall",
        "may",
        "might",
        "must",
        "have",
        "has",
        "had",
        "just",
        "actually",
        "basically",
    }
)

QUESTION_LEADS: frozenset[str] = frozenset(
    {
        "what",
        "where",
        "when",
        "why",
        "how",
        "who",
        "which",
        "whose",
        "can",
        "could",
        "would",
        "will",
        "do",
        "does",
        "did",
        "is",
        "are",
        "was",
        "were",
        "have",
        "has",
        "should",
    }
)


@dataclass(frozen=True)
class EOUConfig:
    """Configuration for adaptive semantic + acoustic End-of-Utterance detection."""

    frame_ms: int = 20
    min_endpoint_silence_ms: float = 260.0
    base_endpoint_silence_ms: float = 540.0
    max_endpoint_silence_ms: float = 1100.0
    backchannel_max_duration_ms: float = 750.0
    backchannel_max_words: int = 3
    prosody_window_frames: int = 20
    prosody_weight: float = 0.18

    def __post_init__(self) -> None:
        if self.frame_ms <= 0:
            raise ValueError(f"frame_ms must be > 0, got {self.frame_ms}")
        if not (
            0.0
            < self.min_endpoint_silence_ms
            <= self.base_endpoint_silence_ms
            <= self.max_endpoint_silence_ms
        ):
            raise ValueError(
                "Silence thresholds must satisfy 0 < min <= base <= max endpoint silence ms"
            )
        if not (0.0 <= self.prosody_weight <= 0.5):
            raise ValueError("prosody_weight must be in [0.0, 0.5]")


@dataclass(frozen=True)
class PartialTranscript:
    """Streaming ASR transcript hypothesis update."""

    text: str
    timestamp_ms: float
    is_final: bool = False
    stability: float = 1.0


@dataclass(frozen=True)
class SemanticScore:
    """Syntactic & pragmatic completeness assessment for a partial transcript."""

    completeness: float
    is_backchannel: bool
    has_trailing_filler: bool
    is_incomplete_clause: bool
    is_question: bool
    has_terminal_punctuation: bool
    reason: str


@dataclass(frozen=True)
class TurnDecision:
    """Per-frame End-of-Utterance decision returned by TurnDetector."""

    timestamp_ms: float
    eou_triggered: bool
    is_backchannel: bool
    adaptive_timeout_ms: float
    silence_duration_ms: float
    utterance_duration_ms: float
    semantic_score: SemanticScore
    prosody_closure: float
    eou_probability: float
    transcript: str


def _normalize_text(text: str) -> str:
    lowered = text.strip().lower()
    cleaned = _NON_WORD_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def is_backchannel_text(
    text: str,
    utterance_duration_ms: float | None = None,
    max_duration_ms: float = 750.0,
    max_words: int = 3,
) -> bool:
    """Return True if a short utterance matches a conversational backchannel acknowledgement."""
    norm = _normalize_text(text)
    if not norm:
        return False

    words = norm.split()
    if len(words) > max_words:
        return False
    if utterance_duration_ms is not None and utterance_duration_ms > max_duration_ms:
        return False

    if norm in BACKCHANNEL_PHRASES:
        return True

    # Handle repeated brief acknowledgements such as "yeah, okay" or "uh-huh, got it"
    parts = [p.strip() for p in re.split(r"[,.;!]+", text.strip().lower()) if p.strip()]
    return bool(parts and all(_normalize_text(p) in BACKCHANNEL_PHRASES for p in parts))


def analyze_transcript(
    text: str,
    is_final: bool = False,
    utterance_duration_ms: float | None = None,
    backchannel_max_duration_ms: float = 750.0,
    backchannel_max_words: int = 3,
) -> SemanticScore:
    """Score syntactic completeness, hesitation pauses, questions, and backchannels."""
    raw = text.strip()
    if not raw:
        return SemanticScore(
            completeness=0.52,
            is_backchannel=False,
            has_trailing_filler=False,
            is_incomplete_clause=False,
            is_question=False,
            has_terminal_punctuation=False,
            reason="no_transcript_acoustic_fallback",
        )

    is_bc = is_backchannel_text(
        raw,
        utterance_duration_ms=utterance_duration_ms,
        max_duration_ms=backchannel_max_duration_ms,
        max_words=backchannel_max_words,
    )

    has_ellipsis_or_dash = raw.endswith("...") or raw.endswith("-") or raw.endswith("—")
    has_trailing_comma = raw.endswith(",")
    has_question_mark = raw.endswith("?")
    has_terminal_punct = (not has_ellipsis_or_dash) and raw[-1] in ".?!"

    norm = _normalize_text(raw)
    tokens = norm.split()
    if not tokens:
        return SemanticScore(
            completeness=0.50,
            is_backchannel=False,
            has_trailing_filler=has_ellipsis_or_dash,
            is_incomplete_clause=False,
            is_question=has_question_mark,
            has_terminal_punctuation=has_terminal_punct,
            reason="punctuation_only",
        )

    first_tok = tokens[0]
    last_tok = tokens[-1]
    is_question = has_question_mark or (first_tok in QUESTION_LEADS and len(tokens) >= 3)
    has_trailing_filler = (last_tok in FILLER_TOKENS) or has_ellipsis_or_dash
    is_incomplete_clause = (
        (not has_terminal_punct) and (last_tok in INCOMPLETE_TRAILING_WORDS)
    ) or has_trailing_comma

    if is_bc:
        return SemanticScore(
            completeness=0.88,
            is_backchannel=True,
            has_trailing_filler=False,
            is_incomplete_clause=False,
            is_question=False,
            has_terminal_punctuation=has_terminal_punct,
            reason="backchannel_phrase",
        )

    if has_trailing_filler:
        score = 0.14
        reason = "trailing_filler_hesitation"
    elif is_incomplete_clause:
        score = 0.20
        reason = "incomplete_syntactic_clause"
    elif has_terminal_punct:
        score = 0.94 if is_question else 0.91
        reason = "terminal_punctuation_complete"
    elif is_question:
        score = 0.85
        reason = "complete_question_form"
    elif len(tokens) >= 4:
        score = 0.78 if is_final else 0.72
        reason = "multi_word_clause"
    elif len(tokens) == 3:
        score = 0.68 if is_final else 0.62
        reason = "short_clause"
    else:
        score = 0.45 if is_final else 0.38
        reason = "short_fragment"

    return SemanticScore(
        completeness=float(np.clip(score, 0.0, 1.0)),
        is_backchannel=False,
        has_trailing_filler=has_trailing_filler,
        is_incomplete_clause=is_incomplete_clause,
        is_question=is_question,
        has_terminal_punctuation=has_terminal_punct,
        reason=reason,
    )


class TurnDetector:
    """Streaming End-of-Utterance (EOU) turn-taking detector.

    Fuses streaming VAD state, trailing prosody contours (energy decay & F0 trend), and
    streaming ASR partial transcripts to compute an adaptive silence timeout per frame.
    """

    def __init__(self, config: EOUConfig | None = None) -> None:
        self.config = config or EOUConfig()
        self._utterance_active: bool = False
        self._eou_committed: bool = False
        self._utterance_start_ms: float | None = None
        self._last_active_speech_ms: float | None = None
        self._silence_duration_ms: float = 0.0
        self._latest_transcript: PartialTranscript | None = None
        self._voiced_energies: deque[float] = deque(maxlen=self.config.prosody_window_frames)
        self._voiced_f0s: deque[float] = deque(maxlen=self.config.prosody_window_frames)

    @property
    def utterance_active(self) -> bool:
        return self._utterance_active

    @property
    def silence_duration_ms(self) -> float:
        return self._silence_duration_ms

    @property
    def latest_transcript(self) -> str:
        return self._latest_transcript.text if self._latest_transcript is not None else ""

    def reset(self) -> None:
        """Reset all per-turn state for the next conversational turn."""
        self._utterance_active = False
        self._eou_committed = False
        self._utterance_start_ms = None
        self._last_active_speech_ms = None
        self._silence_duration_ms = 0.0
        self._latest_transcript = None
        self._voiced_energies.clear()
        self._voiced_f0s.clear()

    def update_transcript(self, transcript: PartialTranscript) -> None:
        """Ingest a new partial or final streaming ASR hypothesis."""
        self._latest_transcript = transcript

    def _compute_prosody_closure(self, is_question: bool) -> float:
        """Estimate turn-finality from trailing voiced energy decay and F0 pitch slope."""
        if len(self._voiced_energies) < 4:
            return 0.50

        energies = np.asarray(self._voiced_energies, dtype=np.float64)
        half = max(2, len(energies) // 2)
        early_e = float(np.mean(energies[:half]))
        late_e = float(np.mean(energies[-half:]))
        energy_drop_db = early_e - late_e  # Positive => natural trailing decay

        # Map energy drop in [-3 dB, +5 dB] -> [0.15, 0.90]
        energy_closure = float(np.clip(0.50 + energy_drop_db * 0.09, 0.15, 0.92))

        valid_f0 = np.asarray([f for f in self._voiced_f0s if f > 0.0], dtype=np.float64)
        if valid_f0.size < 4:
            return energy_closure

        f_half = max(2, valid_f0.size // 2)
        f0_delta = float(np.mean(valid_f0[-f_half:]) - np.mean(valid_f0[:f_half]))
        if is_question:
            # Questions typically end with rising or sustained terminal F0
            pitch_closure = float(np.clip(0.55 + (f0_delta / 40.0) * 0.35, 0.25, 0.95))
        else:
            # Statements typically end with falling terminal F0 (negative f0_delta)
            pitch_closure = float(np.clip(0.55 + (-f0_delta / 40.0) * 0.35, 0.25, 0.95))

        return float(np.clip(0.60 * energy_closure + 0.40 * pitch_closure, 0.0, 1.0))

    def _compute_adaptive_timeout_ms(
        self,
        semantic: SemanticScore,
        prosody_closure: float,
    ) -> float:
        """Interpolate adaptive silence deadline between min and max timeouts."""
        w_p = self.config.prosody_weight
        effective_completeness = float(
            np.clip((1.0 - w_p) * semantic.completeness + w_p * prosody_closure, 0.0, 1.0)
        )
        min_ms = self.config.min_endpoint_silence_ms
        max_ms = self.config.max_endpoint_silence_ms

        timeout = max_ms - effective_completeness * (max_ms - min_ms)

        # Explicitly guard mid-thought pauses even if prosody dipped momentarily
        if semantic.has_trailing_filler:
            timeout = max(timeout, 0.85 * max_ms)
        elif semantic.is_incomplete_clause:
            timeout = max(timeout, 0.78 * max_ms)

        return float(np.clip(timeout, min_ms, max_ms))

    def process_vad_frame(
        self,
        decision: VADDecision,
        features: FrameFeatures | None = None,
    ) -> TurnDecision:
        """Advance turn endpointing state by one VAD frame."""
        feat = features if features is not None else decision.features
        ts = decision.timestamp_ms

        if decision.state == VADState.SPEECH:
            if not self._utterance_active:
                self._utterance_active = True
                self._eou_committed = False
                self._utterance_start_ms = ts
                self._voiced_energies.clear()
                self._voiced_f0s.clear()
            self._last_active_speech_ms = ts
            self._silence_duration_ms = 0.0
            self._voiced_energies.append(feat.log_energy_db)
            if feat.dominant_f0_hz > 0.0:
                self._voiced_f0s.append(feat.dominant_f0_hz)
        elif self._utterance_active and not self._eou_committed:
            # Accumulate silence through HANGOVER and post-SPEECH_END SILENCE
            self._silence_duration_ms += float(self.config.frame_ms)

        utterance_duration_ms = 0.0
        if self._utterance_start_ms is not None and self._last_active_speech_ms is not None:
            frame_dur = float(self.config.frame_ms)
            utterance_duration_ms = max(
                frame_dur,
                self._last_active_speech_ms - self._utterance_start_ms + frame_dur,
            )

        transcript_text = self._latest_transcript.text if self._latest_transcript else ""
        transcript_final = self._latest_transcript.is_final if self._latest_transcript else False

        semantic = analyze_transcript(
            transcript_text,
            is_final=transcript_final,
            utterance_duration_ms=utterance_duration_ms if self._utterance_active else None,
            backchannel_max_duration_ms=self.config.backchannel_max_duration_ms,
            backchannel_max_words=self.config.backchannel_max_words,
        )
        prosody_closure = self._compute_prosody_closure(is_question=semantic.is_question)
        adaptive_timeout_ms = self._compute_adaptive_timeout_ms(semantic, prosody_closure)

        eou_triggered = False
        if (
            self._utterance_active
            and not self._eou_committed
            and not decision.is_speech
            and self._silence_duration_ms >= adaptive_timeout_ms
        ):
            eou_triggered = True
            self._eou_committed = True

        # Calibrated EOU probability for observability / streaming UI meters
        if not self._utterance_active or decision.state == VADState.SPEECH:
            eou_prob = 0.0
        elif eou_triggered or self._eou_committed:
            eou_prob = 1.0
        else:
            margin = (self._silence_duration_ms - adaptive_timeout_ms) / 90.0
            eou_prob = float(1.0 / (1.0 + np.exp(-np.clip(margin, -40.0, 40.0))))

        return TurnDecision(
            timestamp_ms=ts,
            eou_triggered=eou_triggered,
            is_backchannel=semantic.is_backchannel,
            adaptive_timeout_ms=adaptive_timeout_ms,
            silence_duration_ms=self._silence_duration_ms,
            utterance_duration_ms=utterance_duration_ms,
            semantic_score=semantic,
            prosody_closure=prosody_closure,
            eou_probability=eou_prob,
            transcript=transcript_text,
        )
