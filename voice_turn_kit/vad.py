"""Streaming hybrid Voice Activity Detector (VAD) with adaptive noise-floor tracking.

Combines minimum-statistics / asymmetric exponential noise-floor estimation, short-time
SNR, speech-band (300-3400 Hz) energy ratio, Wiener spectral flatness, zero-crossing
rate, and a dual-threshold Schmitt trigger with onset confirmation and hangover hysteresis.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from voice_turn_kit.audio import (
    VALID_FRAME_MS,
    VALID_SAMPLE_RATES,
    AudioFrame,
    FrameFeatures,
    extract_frame_features,
    hann_window,
    iter_frames,
    pcm16_to_float32,
)


class VADState(StrEnum):
    """Internal hysteresis state of the streaming VAD."""

    SILENCE = "silence"
    ONSET = "onset"
    SPEECH = "speech"
    HANGOVER = "hangover"


@dataclass(frozen=True)
class VADConfig:
    """Hyperparameters for HybridStreamingVAD."""

    sample_rate: int = 16_000
    frame_ms: int = 20
    pre_emphasis: float = 0.97
    n_fft: int = 512
    onset_frames: int = 3
    hangover_frames: int = 5
    high_threshold: float = 0.56
    low_threshold: float = 0.36
    snr_enter_db: float = 4.0
    noise_init_frames: int = 5
    noise_alpha_down: float = 0.18
    noise_alpha_up: float = 0.02
    min_stat_window_frames: int = 50
    speech_band_low_hz: float = 300.0
    speech_band_high_hz: float = 3400.0
    min_speech_rms: float = 0.004

    def __post_init__(self) -> None:
        if self.sample_rate not in VALID_SAMPLE_RATES:
            raise ValueError(
                f"sample_rate must be one of {VALID_SAMPLE_RATES}, got {self.sample_rate}"
            )
        if self.frame_ms not in VALID_FRAME_MS:
            raise ValueError(f"frame_ms must be one of {VALID_FRAME_MS}, got {self.frame_ms}")
        if self.onset_frames < 1:
            raise ValueError(f"onset_frames must be >= 1, got {self.onset_frames}")
        if self.hangover_frames < 0:
            raise ValueError(f"hangover_frames must be >= 0, got {self.hangover_frames}")
        if not (0.0 <= self.low_threshold <= self.high_threshold <= 1.0):
            raise ValueError(
                "Thresholds must satisfy 0.0 <= low_threshold <= high_threshold <= 1.0"
            )
        if self.min_stat_window_frames < 5:
            raise ValueError("min_stat_window_frames must be >= 5")

    @property
    def frame_samples(self) -> int:
        return (self.sample_rate * self.frame_ms) // 1000


@dataclass(frozen=True)
class VADDecision:
    """Per-frame output emitted by HybridStreamingVAD."""

    frame_index: int
    timestamp_ms: float
    is_speech: bool
    speech_prob: float
    state: VADState
    noise_floor_db: float
    snr_db: float
    speech_band_ratio: float
    spectral_flatness: float
    zcr: float
    features: FrameFeatures
    transition: str | None = None


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = float(np.exp(-min(x, 60.0)))
        return 1.0 / (1.0 + z)
    z = float(np.exp(max(x, -60.0)))
    return z / (1.0 + z)


def _zcr_plausibility(zcr: float) -> float:
    """Score how consistent zero-crossing rate is with voiced/mixed human speech."""
    if zcr < 0.002:
        return 0.0
    if zcr < 0.015:
        return (zcr - 0.002) / (0.015 - 0.002)
    if zcr <= 0.24:
        return 1.0
    if zcr >= 0.48:
        return 0.0
    return (0.48 - zcr) / (0.48 - 0.24)


class HybridStreamingVAD:
    """Causal, frame-by-frame streaming Voice Activity Detector.

    Maintains bounded O(1) per-frame state with deterministic reset semantics.
    """

    def __init__(self, config: VADConfig | None = None) -> None:
        self.config = config or VADConfig()
        self._window = hann_window(self.config.frame_samples)
        self._energy_window: deque[float] = deque(maxlen=self.config.min_stat_window_frames)
        self._init_energies: list[float] = []
        self._noise_floor_db: float = -65.0
        self._state: VADState = VADState.SILENCE
        self._onset_count: int = 0
        self._hangover_count: int = 0
        self._frame_count: int = 0
        self._pcm_remainder: NDArray[np.float32] = np.zeros(0, dtype=np.float32)

    @property
    def state(self) -> VADState:
        return self._state

    @property
    def noise_floor_db(self) -> float:
        return self._noise_floor_db

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def reset(self) -> None:
        """Reset all streaming state so subsequent audio runs identically to a fresh instance."""
        self._energy_window.clear()
        self._init_energies.clear()
        self._noise_floor_db = -65.0
        self._state = VADState.SILENCE
        self._onset_count = 0
        self._hangover_count = 0
        self._frame_count = 0
        self._pcm_remainder = np.zeros(0, dtype=np.float32)

    def _update_noise_floor(self, energy_db: float) -> float:
        """Track background noise floor using minimum statistics + asymmetric smoothing."""
        self._energy_window.append(energy_db)

        if len(self._init_energies) < self.config.noise_init_frames:
            self._init_energies.append(energy_db)
            self._noise_floor_db = float(np.percentile(self._init_energies, 25))
            return self._noise_floor_db

        # Rolling minimum over recent window anchors downward floor tracking
        rolling_min = min(self._energy_window)
        if energy_db < self._noise_floor_db:
            alpha = self.config.noise_alpha_down
            self._noise_floor_db = (1.0 - alpha) * self._noise_floor_db + alpha * energy_db
        elif self._state == VADState.SILENCE:
            # Slowly follow rising stationary noise when clearly not in speech
            delta = energy_db - self._noise_floor_db
            if delta < 4.5:
                alpha = self.config.noise_alpha_up
                self._noise_floor_db = (1.0 - alpha) * self._noise_floor_db + alpha * energy_db

        # Minimum-statistics safety anchor: prevent floor drift above true minimum
        if rolling_min < self._noise_floor_db - 1.5:
            self._noise_floor_db = 0.85 * self._noise_floor_db + 0.15 * rolling_min
        elif (
            len(self._energy_window) == self.config.min_stat_window_frames
            and rolling_min > self._noise_floor_db + 2.0
            and self._state == VADState.SILENCE
        ):
            self._noise_floor_db = 0.92 * self._noise_floor_db + 0.08 * rolling_min

        return self._noise_floor_db

    def _score_frame(self, features: FrameFeatures, snr_db: float) -> float:
        """Fuse acoustic SNR and spectral speech cues into a calibrated probability in [0, 1]."""
        if features.rms < self.config.min_speech_rms:
            return 0.0

        snr_score = _sigmoid((snr_db - self.config.snr_enter_db) / 2.2)
        band_score = float(np.clip((features.speech_band_ratio - 0.45) / 0.40, 0.0, 1.0))
        tonal_score = float(np.clip((0.48 - features.spectral_flatness) / 0.36, 0.0, 1.0))
        zcr_score = _zcr_plausibility(features.zcr)

        raw = 0.46 * snr_score + 0.22 * band_score + 0.22 * tonal_score + 0.10 * zcr_score

        # Suppress stationary noise-floor frames even if slightly colored
        if snr_db < 1.5:
            gate = float(np.clip((snr_db + 1.0) / 2.5, 0.0, 1.0))
            raw *= gate

        return float(np.clip(raw, 0.0, 1.0))

    def process_frame(self, frame: AudioFrame | NDArray[np.floating]) -> VADDecision:
        """Process one causal audio frame and return its VAD decision."""
        if isinstance(frame, AudioFrame):
            samples = frame.samples
            frame_index = frame.frame_index
            timestamp_ms = frame.timestamp_ms
            sample_rate = frame.sample_rate
        else:
            samples = np.asarray(frame, dtype=np.float32).reshape(-1)
            frame_index = self._frame_count
            timestamp_ms = frame_index * float(self.config.frame_ms)
            sample_rate = self.config.sample_rate

        features = extract_frame_features(
            samples=samples,
            sample_rate=sample_rate,
            pre_emphasis=self.config.pre_emphasis,
            n_fft=self.config.n_fft,
            speech_band_hz=(self.config.speech_band_low_hz, self.config.speech_band_high_hz),
            window=self._window if samples.shape[0] == self._window.shape[0] else None,
        )

        # Estimate SNR against current floor before adapting floor on silence frames
        if len(self._init_energies) < self.config.noise_init_frames:
            noise_floor = self._update_noise_floor(features.log_energy_db)
            snr_db = features.log_energy_db - noise_floor
        else:
            snr_db = features.log_energy_db - self._noise_floor_db
            noise_floor = self._noise_floor_db

        speech_prob = self._score_frame(features, snr_db)

        transition: str | None = None
        if self._state == VADState.SILENCE:
            if speech_prob >= self.config.high_threshold:
                self._onset_count += 1
                if self._onset_count >= self.config.onset_frames:
                    self._state = VADState.SPEECH
                    self._hangover_count = 0
                    transition = "SPEECH_START"
                else:
                    self._state = VADState.ONSET
            else:
                self._onset_count = 0
        elif self._state == VADState.ONSET:
            if speech_prob >= self.config.high_threshold:
                self._onset_count += 1
                if self._onset_count >= self.config.onset_frames:
                    self._state = VADState.SPEECH
                    self._hangover_count = 0
                    transition = "SPEECH_START"
            elif speech_prob < self.config.low_threshold:
                self._onset_count = 0
                self._state = VADState.SILENCE
        elif self._state == VADState.SPEECH:
            if speech_prob >= self.config.low_threshold:
                self._hangover_count = 0
            else:
                self._hangover_count = 1
                if self.config.hangover_frames == 0:
                    self._state = VADState.SILENCE
                    self._onset_count = 0
                    transition = "SPEECH_END"
                else:
                    self._state = VADState.HANGOVER
        elif self._state == VADState.HANGOVER:
            if speech_prob >= self.config.low_threshold:
                self._state = VADState.SPEECH
                self._hangover_count = 0
            else:
                self._hangover_count += 1
                if self._hangover_count >= self.config.hangover_frames:
                    self._state = VADState.SILENCE
                    self._onset_count = 0
                    self._hangover_count = 0
                    transition = "SPEECH_END"

        # Update adaptive noise floor after state decision (post-calibration)
        if len(self._init_energies) >= self.config.noise_init_frames:
            noise_floor = self._update_noise_floor(features.log_energy_db)

        is_speech = self._state in (VADState.SPEECH, VADState.HANGOVER)
        self._frame_count += 1

        return VADDecision(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            is_speech=is_speech,
            speech_prob=speech_prob,
            state=self._state,
            noise_floor_db=noise_floor,
            snr_db=snr_db,
            speech_band_ratio=features.speech_band_ratio,
            spectral_flatness=features.spectral_flatness,
            zcr=features.zcr,
            features=features,
            transition=transition,
        )

    def process_pcm16(self, pcm_bytes: bytes, flush: bool = False) -> list[VADDecision]:
        """Stream arbitrary-length PCM16 bytes through the VAD, buffering partial frames."""
        samples = pcm16_to_float32(pcm_bytes)
        if self._pcm_remainder.size > 0:
            samples = np.concatenate([self._pcm_remainder, samples])

        frame_len = self.config.frame_samples
        n_full = samples.shape[0] // frame_len
        decisions: list[VADDecision] = []

        if n_full > 0:
            full_samples = samples[: n_full * frame_len]
            for frame in iter_frames(
                full_samples,
                sample_rate=self.config.sample_rate,
                frame_ms=self.config.frame_ms,
                pad_last=False,
                start_index=self._frame_count,
            ):
                decisions.append(self.process_frame(frame))

        remainder = samples[n_full * frame_len :]
        if flush and remainder.size > 0:
            padded = np.zeros(frame_len, dtype=np.float32)
            padded[: remainder.size] = remainder
            frame = AudioFrame(
                samples=padded,
                frame_index=self._frame_count,
                timestamp_ms=self._frame_count * float(self.config.frame_ms),
                sample_rate=self.config.sample_rate,
            )
            decisions.append(self.process_frame(frame))
            self._pcm_remainder = np.zeros(0, dtype=np.float32)
        else:
            self._pcm_remainder = remainder.astype(np.float32, copy=True)

        return decisions
