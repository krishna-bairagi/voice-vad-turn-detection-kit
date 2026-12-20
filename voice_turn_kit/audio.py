"""Audio framing, DSP feature extraction, and deterministic synthetic speech generation.

All routines operate on mono 16-bit PCM or normalized float32 waveforms in [-1.0, 1.0]
using pure NumPy with zero external model dependencies.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

EPS: float = 1e-12
VALID_FRAME_MS: tuple[int, ...] = (10, 20, 30)
VALID_SAMPLE_RATES: tuple[int, ...] = (8_000, 16_000, 24_000, 48_000)


@dataclass(frozen=True)
class AudioConfig:
    """Configuration for streaming audio framing and spectral extraction."""

    sample_rate: int = 16_000
    frame_ms: int = 20
    pre_emphasis: float = 0.97
    n_fft: int = 512

    def __post_init__(self) -> None:
        if self.sample_rate not in VALID_SAMPLE_RATES:
            raise ValueError(
                f"sample_rate must be one of {VALID_SAMPLE_RATES}, got {self.sample_rate}"
            )
        if self.frame_ms not in VALID_FRAME_MS:
            raise ValueError(f"frame_ms must be one of {VALID_FRAME_MS}, got {self.frame_ms}")
        if not (0.0 <= self.pre_emphasis < 1.0):
            raise ValueError(f"pre_emphasis must be in [0.0, 1.0), got {self.pre_emphasis}")
        if self.n_fft < 64 or (self.n_fft & (self.n_fft - 1)) != 0:
            raise ValueError(f"n_fft must be a power of 2 >= 64, got {self.n_fft}")

    @property
    def frame_samples(self) -> int:
        return (self.sample_rate * self.frame_ms) // 1000

    @property
    def effective_n_fft(self) -> int:
        n_fft = self.n_fft
        while n_fft < self.frame_samples:
            n_fft *= 2
        return n_fft


@dataclass(frozen=True)
class AudioFrame:
    """A single fixed-duration mono audio frame."""

    samples: NDArray[np.float32]
    frame_index: int
    timestamp_ms: float
    sample_rate: int

    @property
    def duration_ms(self) -> float:
        return (len(self.samples) / self.sample_rate) * 1000.0


@dataclass(frozen=True)
class FrameFeatures:
    """Short-time acoustic and spectral descriptors for one audio frame."""

    rms: float
    log_energy_db: float
    zcr: float
    speech_band_ratio: float
    spectral_flatness: float
    spectral_centroid_hz: float
    dominant_f0_hz: float
    log_spectrum: NDArray[np.float32]


def pcm16_to_float32(
    pcm: bytes | bytearray | memoryview | NDArray[np.int16],
) -> NDArray[np.float32]:
    """Convert little-endian signed 16-bit PCM bytes or int16 array to float32 in [-1.0, 1.0]."""
    if isinstance(pcm, np.ndarray):
        int16_arr = pcm.astype(np.int16, copy=False)
    else:
        if len(pcm) % 2 != 0:
            raise ValueError(f"PCM16 byte buffer length must be even, got {len(pcm)}")
        int16_arr = np.frombuffer(pcm, dtype="<i2")
    return (int16_arr.astype(np.float32) / 32768.0).astype(np.float32, copy=False)


def float32_to_pcm16(samples: NDArray[np.floating]) -> bytes:
    """Quantize float32 audio samples in [-1.0, 1.0] to little-endian signed 16-bit PCM bytes."""
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    scaled = np.round(clipped * 32767.0).astype("<i2")
    return scaled.tobytes()


def hann_window(length: int) -> NDArray[np.float32]:
    """Return a periodic Hann window suitable for short-time FFT spectral analysis."""
    if length <= 0:
        raise ValueError(f"Window length must be positive, got {length}")
    n = np.arange(length, dtype=np.float64)
    win = 0.5 - 0.5 * np.cos((2.0 * np.pi * n) / float(length))
    return win.astype(np.float32)


def apply_pre_emphasis(
    samples: NDArray[np.floating],
    coeff: float = 0.97,
    prev_sample: float = 0.0,
) -> NDArray[np.float32]:
    """Apply first-order pre-emphasis filter y[n] = x[n] - coeff * x[n - 1]."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()
    if coeff == 0.0:
        return arr.copy()
    out = np.empty_like(arr, dtype=np.float32)
    out[0] = arr[0] - coeff * np.float32(prev_sample)
    if arr.size > 1:
        out[1:] = arr[1:] - coeff * arr[:-1]
    return out


def iter_frames(
    samples: NDArray[np.floating],
    sample_rate: int = 16_000,
    frame_ms: int = 20,
    pad_last: bool = True,
    start_index: int = 0,
) -> Iterator[AudioFrame]:
    """Yield fixed-size AudioFrame slices from a 1D waveform."""
    if frame_ms not in VALID_FRAME_MS:
        raise ValueError(f"frame_ms must be one of {VALID_FRAME_MS}, got {frame_ms}")
    if sample_rate not in VALID_SAMPLE_RATES:
        raise ValueError(f"sample_rate must be one of {VALID_SAMPLE_RATES}, got {sample_rate}")

    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    frame_len = (sample_rate * frame_ms) // 1000
    n_samples = arr.shape[0]
    offset = 0
    idx = start_index

    while offset < n_samples:
        chunk = arr[offset : offset + frame_len]
        if chunk.shape[0] < frame_len:
            if not pad_last:
                break
            padded = np.zeros(frame_len, dtype=np.float32)
            padded[: chunk.shape[0]] = chunk
            chunk = padded
        timestamp_ms = idx * float(frame_ms)
        yield AudioFrame(
            samples=chunk,
            frame_index=idx,
            timestamp_ms=timestamp_ms,
            sample_rate=sample_rate,
        )
        offset += frame_len
        idx += 1


def slice_frames(
    samples: NDArray[np.floating],
    sample_rate: int = 16_000,
    frame_ms: int = 20,
    pad_last: bool = True,
) -> list[AudioFrame]:
    """Slice a 1D waveform into a list of fixed-size AudioFrame objects."""
    return list(iter_frames(samples, sample_rate=sample_rate, frame_ms=frame_ms, pad_last=pad_last))


def _estimate_f0_autocorr(
    samples: NDArray[np.float32],
    sample_rate: int,
    f0_min_hz: float = 85.0,
    f0_max_hz: float = 360.0,
) -> float:
    """Estimate fundamental pitch frequency via normalized autocorrelation."""
    n = samples.shape[0]
    if n < 32:
        return 0.0
    centered = samples.astype(np.float64) - float(np.mean(samples))
    energy = float(np.dot(centered, centered))
    if energy < 1e-8:
        return 0.0

    min_lag = max(1, int(sample_rate / f0_max_hz))
    max_lag = min(n - 2, int(sample_rate / f0_min_hz))
    if min_lag >= max_lag:
        return 0.0

    # FFT-based autocorrelation for O(N log N) speed
    n_fft = 1
    while n_fft < 2 * n:
        n_fft *= 2
    spec = np.fft.rfft(centered, n=n_fft)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 1]
    acf_norm = acf / (acf[0] + EPS)

    search = acf_norm[min_lag : max_lag + 1]
    peak_idx = int(np.argmax(search))
    peak_val = float(search[peak_idx])
    if peak_val < 0.35:
        return 0.0
    lag = min_lag + peak_idx
    return float(sample_rate / lag)


def extract_frame_features(
    samples: NDArray[np.floating],
    sample_rate: int = 16_000,
    pre_emphasis: float = 0.97,
    n_fft: int = 512,
    speech_band_hz: tuple[float, float] = (300.0, 3400.0),
    window: NDArray[np.float32] | None = None,
) -> FrameFeatures:
    """Compute time-domain and FFT spectral features for a single audio frame."""
    raw = np.asarray(samples, dtype=np.float32).reshape(-1)
    n = raw.shape[0]
    if n == 0:
        raise ValueError("Cannot extract features from an empty frame")

    # Time-domain RMS & log energy in dBFS
    rms = float(np.sqrt(np.mean(raw.astype(np.float64) ** 2) + EPS))
    log_energy_db = float(20.0 * np.log10(max(rms, 1e-7)))

    # Zero-crossing rate (normalized to [0, 1])
    if n > 1:
        signs = np.signbit(raw)
        zcr = float(np.mean(signs[:-1] != signs[1:]))
    else:
        zcr = 0.0

    win = window if (window is not None and window.shape[0] == n) else hann_window(n)
    eff_fft = n_fft
    while eff_fft < n:
        eff_fft *= 2

    # Un-emphasized spectrum for physically faithful speech-band ratio & Wiener flatness
    centered = raw - float(np.mean(raw))
    raw_spec = np.fft.rfft(centered * win, n=eff_fft)
    raw_power = (np.abs(raw_spec) ** 2).astype(np.float64)
    freqs = np.fft.rfftfreq(eff_fft, d=1.0 / float(sample_rate))

    # Exclude DC bin (index 0) for band energy and flatness
    ac_power = raw_power[1:]
    ac_freqs = freqs[1:]
    total_power = float(np.sum(ac_power)) + EPS

    low_hz, high_hz = speech_band_hz
    speech_mask = (ac_freqs >= low_hz) & (ac_freqs <= high_hz)
    speech_power = float(np.sum(ac_power[speech_mask]))
    speech_band_ratio = float(np.clip(speech_power / total_power, 0.0, 1.0))

    # Spectral flatness (Wiener entropy) over [100 Hz, Nyquist]
    flat_mask = ac_freqs >= 100.0
    flat_power = ac_power[flat_mask]
    arith_mean = float(np.mean(flat_power)) + EPS
    geom_mean = float(np.exp(np.mean(np.log(flat_power + EPS))))
    spectral_flatness = float(np.clip(geom_mean / arith_mean, 0.0, 1.0))

    # Spectral centroid (Hz)
    spectral_centroid_hz = float(np.sum(ac_freqs * ac_power) / total_power)

    # Pre-emphasized FFT log-power spectrum (dB)
    emph = apply_pre_emphasis(raw, coeff=pre_emphasis)
    emph_spec = np.fft.rfft(emph * win, n=eff_fft)
    emph_power = (np.abs(emph_spec) ** 2) + EPS
    log_spectrum = (10.0 * np.log10(emph_power)).astype(np.float32)

    dominant_f0_hz = _estimate_f0_autocorr(raw, sample_rate) if rms > 0.003 else 0.0

    return FrameFeatures(
        rms=rms,
        log_energy_db=log_energy_db,
        zcr=zcr,
        speech_band_ratio=speech_band_ratio,
        spectral_flatness=spectral_flatness,
        spectral_centroid_hz=spectral_centroid_hz,
        dominant_f0_hz=dominant_f0_hz,
        log_spectrum=log_spectrum,
    )


# ---------------------------------------------------------------------------
# Deterministic Synthetic Speech / Noise / Scenario Waveform Generators
# ---------------------------------------------------------------------------


def generate_silence(
    duration_ms: float,
    sample_rate: int = 16_000,
    noise_floor_rms: float = 0.0004,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float32]:
    """Generate quiet room-tone silence."""
    n = max(1, int(round(duration_ms * sample_rate / 1000.0)))
    if noise_floor_rms <= 0.0:
        return np.zeros(n, dtype=np.float32)
    gen = rng if rng is not None else np.random.default_rng(0)
    noise = gen.normal(0.0, noise_floor_rms, size=n).astype(np.float32)
    return noise


def generate_voiced_speech(
    duration_ms: float,
    sample_rate: int = 16_000,
    f0_start_hz: float = 150.0,
    f0_end_hz: float = 118.0,
    amplitude: float = 0.22,
    syllable_rate_hz: float = 4.2,
    trailing_decay: bool = True,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float32]:
    """Synthesize deterministic harmonic formant speech with pitch contour & syllable modulation.

    Uses a fundamental F0 contour plus Gaussian formant-weighted harmonics centered near
    typical vocal tract formants (F1=540 Hz, F2=1520 Hz, F3=2550 Hz).
    """
    n = max(1, int(round(duration_ms * sample_rate / 1000.0)))
    gen = rng if rng is not None else np.random.default_rng(7)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    frac = np.linspace(0.0, 1.0, n, dtype=np.float64)

    # Smooth F0 contour with gentle vibrato/intonation movement
    f0_t = f0_start_hz + (f0_end_hz - f0_start_hz) * frac + 6.0 * np.sin(2.0 * np.pi * 2.1 * t)
    phase = 2.0 * np.pi * np.cumsum(f0_t) / float(sample_rate)

    # Formant spectral envelope across harmonics 1..18 (all inside speech band)
    formants = [(540.0, 160.0, 1.0), (1520.0, 260.0, 0.72), (2550.0, 340.0, 0.42)]
    mean_f0 = 0.5 * (f0_start_hz + f0_end_hz)
    signal = np.zeros(n, dtype=np.float64)
    max_harmonic = min(20, int((sample_rate * 0.45) / max(mean_f0, 80.0)))

    for k in range(1, max_harmonic + 1):
        fk = k * mean_f0
        gain = 0.0
        for fc, bw, w in formants:
            gain += w * np.exp(-0.5 * ((fk - fc) / bw) ** 2)
        if gain < 0.02:
            continue
        # Slight phase offset per harmonic avoids artificial impulse peaking
        phi_k = float(gen.uniform(0.0, 2.0 * np.pi))
        signal += (gain / (k**0.35)) * np.sin(k * phase + phi_k)

    # Syllable-rate amplitude modulation (keeps speech natural without dropping to zero)
    syllable_env = 0.72 + 0.28 * np.sin(2.0 * np.pi * syllable_rate_hz * t - 0.4)

    # Smooth attack (20ms) and release (35ms or gradual prosodic decay)
    attack_n = min(n // 4, max(1, int(0.020 * sample_rate)))
    release_n = min(n // 3, max(1, int(0.045 * sample_rate)))
    env = np.ones(n, dtype=np.float64)
    env[:attack_n] = np.linspace(0.05, 1.0, attack_n)
    env[-release_n:] = np.linspace(1.0, 0.12, release_n)

    if trailing_decay and n > int(0.20 * sample_rate):
        # Gradual natural end-of-utterance energy tapering across final 25% of utterance
        tail_start = int(0.75 * n)
        tail_len = n - tail_start
        env[tail_start:] *= np.linspace(1.0, 0.58, tail_len)

    shaped = signal * syllable_env * env
    # Subtle consonant/aspiration texture
    aspiration = gen.normal(0.0, 0.015, size=n) * env
    shaped = shaped + aspiration

    cur_rms = float(np.sqrt(np.mean(shaped**2) + EPS))
    normalized = shaped * (amplitude / cur_rms)
    return np.clip(normalized, -0.98, 0.98).astype(np.float32)


def generate_babble_noise(
    duration_ms: float,
    sample_rate: int = 16_000,
    rms: float = 0.04,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float32]:
    """Generate realistic pink-tilted multi-talker babble noise with broadband floor."""
    n = max(1, int(round(duration_ms * sample_rate / 1000.0)))
    gen = rng if rng is not None else np.random.default_rng(13)
    white = gen.normal(0.0, 1.0, size=n)

    # Spectral shaping: gentle 1/f^0.45 tilt (broadband + warm café rumble)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    tilt = 1.0 / np.maximum(freqs / 400.0, 0.5) ** 0.45
    tilt[0] = 0.0
    colored = np.fft.irfft(spec * tilt, n=n)

    # Slow envelope fluctuation mimicking background crowd murmur
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    mod = 0.85 + 0.15 * np.sin(2.0 * np.pi * 0.9 * t + 0.7) * np.cos(2.0 * np.pi * 0.4 * t)
    babble = colored * mod

    cur_rms = float(np.sqrt(np.mean(babble**2) + EPS))
    scaled = babble * (rms / cur_rms)
    return np.clip(scaled, -0.95, 0.95).astype(np.float32)


def generate_impulse_click(
    duration_ms: float = 35.0,
    sample_rate: int = 16_000,
    amplitude: float = 0.30,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float32]:
    """Generate a short broadband impulse/click/cough transient."""
    n = max(1, int(round(duration_ms * sample_rate / 1000.0)))
    gen = rng if rng is not None else np.random.default_rng(29)
    burst = gen.normal(0.0, 1.0, size=n)
    decay = np.exp(-np.linspace(0.0, 4.5, n))
    click = burst * decay
    peak = float(np.max(np.abs(click)) + EPS)
    return (click * (amplitude / peak)).astype(np.float32)


def mix_at_snr(
    signal: NDArray[np.floating],
    noise: NDArray[np.floating],
    snr_db: float,
    active_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float32]:
    """Mix signal and noise at an exact target SNR (dB) measured over active speech samples."""
    sig = np.asarray(signal, dtype=np.float64).reshape(-1)
    noi = np.asarray(noise, dtype=np.float64).reshape(-1)
    if sig.shape[0] != noi.shape[0]:
        raise ValueError(f"Signal length {sig.shape[0]} != noise length {noi.shape[0]}")

    if active_mask is not None and np.any(active_mask):
        sig_power = float(np.mean(sig[active_mask] ** 2))
    else:
        sig_power = float(np.mean(sig**2))

    noi_power = float(np.mean(noi**2))
    if sig_power <= EPS or noi_power <= EPS:
        return np.clip(sig, -1.0, 1.0).astype(np.float32)

    target_noi_power = sig_power / (10.0 ** (snr_db / 10.0))
    scale = np.sqrt(target_noi_power / noi_power)
    mixed = sig + noi * scale
    return np.clip(mixed, -0.99, 0.99).astype(np.float32)


@dataclass(frozen=True)
class SegmentSpec:
    """Declarative audio segment specification for deterministic labeled tracks."""

    kind: Literal["silence", "speech", "backchannel", "click"]
    duration_ms: float
    f0_start_hz: float = 150.0
    f0_end_hz: float = 118.0
    amplitude: float = 0.22
    trailing_decay: bool = True


def build_labeled_track(
    segments: Sequence[SegmentSpec],
    sample_rate: int = 16_000,
    frame_ms: int = 20,
    background_snr_db: float | None = None,
    seed: int = 42,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Build a contiguous waveform and exact frame-level speech ground-truth labels.

    Both ``speech`` and ``backchannel`` segments are labeled True in the frame VAD ground truth,
    while ``silence`` and ``click`` transients are labeled False.
    """
    rng = np.random.default_rng(seed)
    chunks: list[NDArray[np.float32]] = []
    sample_speech_masks: list[NDArray[np.bool_]] = []

    for seg in segments:
        if seg.kind == "silence":
            chunk = generate_silence(seg.duration_ms, sample_rate=sample_rate, rng=rng)
            mask = np.zeros(chunk.shape[0], dtype=np.bool_)
        elif seg.kind in ("speech", "backchannel"):
            chunk = generate_voiced_speech(
                seg.duration_ms,
                sample_rate=sample_rate,
                f0_start_hz=seg.f0_start_hz,
                f0_end_hz=seg.f0_end_hz,
                amplitude=seg.amplitude,
                trailing_decay=seg.trailing_decay,
                rng=rng,
            )
            mask = np.ones(chunk.shape[0], dtype=np.bool_)
        elif seg.kind == "click":
            chunk = generate_impulse_click(
                seg.duration_ms,
                sample_rate=sample_rate,
                amplitude=seg.amplitude,
                rng=rng,
            )
            mask = np.zeros(chunk.shape[0], dtype=np.bool_)
        else:
            raise ValueError(f"Unsupported segment kind: {seg.kind}")

        chunks.append(chunk)
        sample_speech_masks.append(mask)

    if not chunks:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.bool_)

    waveform = np.concatenate(chunks).astype(np.float32)
    sample_mask = np.concatenate(sample_speech_masks)

    if background_snr_db is not None:
        total_ms = (waveform.shape[0] / float(sample_rate)) * 1000.0
        babble = generate_babble_noise(total_ms, sample_rate=sample_rate, rms=0.05, rng=rng)
        babble = babble[: waveform.shape[0]]
        if babble.shape[0] < waveform.shape[0]:
            babble = np.pad(babble, (0, waveform.shape[0] - babble.shape[0]))
        waveform = mix_at_snr(waveform, babble, snr_db=background_snr_db, active_mask=sample_mask)

    # Convert sample-level speech mask to frame-level ground truth (>= 50% voiced samples)
    frame_len = (sample_rate * frame_ms) // 1000
    n_frames = int(np.ceil(waveform.shape[0] / float(frame_len)))
    frame_labels = np.zeros(n_frames, dtype=np.bool_)
    for i in range(n_frames):
        s0 = i * frame_len
        s1 = min(waveform.shape[0], s0 + frame_len)
        if s1 > s0:
            frame_labels[i] = float(np.mean(sample_mask[s0:s1])) >= 0.5

    return waveform, frame_labels
