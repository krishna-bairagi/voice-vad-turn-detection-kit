"""Tests for audio framing, DSP feature extraction, and synthetic waveform generation."""

from __future__ import annotations

import numpy as np
import pytest

from voice_turn_kit.audio import (
    AudioConfig,
    SegmentSpec,
    apply_pre_emphasis,
    build_labeled_track,
    extract_frame_features,
    float32_to_pcm16,
    generate_babble_noise,
    generate_silence,
    generate_voiced_speech,
    hann_window,
    iter_frames,
    mix_at_snr,
    pcm16_to_float32,
    slice_frames,
)


def test_audio_config_validation_and_properties() -> None:
    cfg = AudioConfig(sample_rate=16_000, frame_ms=20, pre_emphasis=0.97, n_fft=512)
    assert cfg.frame_samples == 320
    assert cfg.effective_n_fft == 512

    cfg_48k = AudioConfig(sample_rate=48_000, frame_ms=30, n_fft=512)
    assert cfg_48k.frame_samples == 1440
    assert cfg_48k.effective_n_fft == 2048

    with pytest.raises(ValueError, match="sample_rate"):
        AudioConfig(sample_rate=11_025)
    with pytest.raises(ValueError, match="frame_ms"):
        AudioConfig(frame_ms=25)
    with pytest.raises(ValueError, match="pre_emphasis"):
        AudioConfig(pre_emphasis=1.0)
    with pytest.raises(ValueError, match="n_fft"):
        AudioConfig(n_fft=300)


def test_pcm16_float32_roundtrip_and_errors() -> None:
    rng = np.random.default_rng(1)
    src = rng.uniform(-0.9, 0.9, size=640).astype(np.float32)
    pcm = float32_to_pcm16(src)
    assert len(pcm) == 640 * 2
    recovered = pcm16_to_float32(pcm)
    assert recovered.dtype == np.float32
    assert np.max(np.abs(src - recovered)) < 1e-4

    # Clipping safety
    clipped = pcm16_to_float32(float32_to_pcm16(np.array([-2.5, 2.5], dtype=np.float32)))
    assert np.all(np.abs(clipped) <= 1.0)

    with pytest.raises(ValueError, match="even"):
        pcm16_to_float32(b"\x00\x01\x02")


def test_hann_window_and_pre_emphasis_continuity() -> None:
    win = hann_window(320)
    assert win.shape == (320,)
    assert win.dtype == np.float32
    assert float(win[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(win[160]) == pytest.approx(1.0, abs=1e-5)

    with pytest.raises(ValueError, match="positive"):
        hann_window(0)

    sig = generate_voiced_speech(40.0, sample_rate=16_000)
    full = apply_pre_emphasis(sig, coeff=0.97)
    first_half = apply_pre_emphasis(sig[:320], coeff=0.97, prev_sample=0.0)
    second_half = apply_pre_emphasis(sig[320:], coeff=0.97, prev_sample=float(sig[319]))
    assert np.allclose(full, np.concatenate([first_half, second_half]), atol=1e-6)
    assert np.allclose(apply_pre_emphasis(sig, coeff=0.0), sig)


@pytest.mark.parametrize("frame_ms", [10, 20, 30])
def test_frame_slicing_exact_sizes_and_padding(frame_ms: int) -> None:
    sr = 16_000
    expected_len = (sr * frame_ms) // 1000
    waveform = np.ones(expected_len * 3 + 17, dtype=np.float32)

    padded = slice_frames(waveform, sample_rate=sr, frame_ms=frame_ms, pad_last=True)
    assert len(padded) == 4
    assert all(f.samples.shape == (expected_len,) for f in padded)
    assert [f.frame_index for f in padded] == [0, 1, 2, 3]
    assert padded[2].timestamp_ms == pytest.approx(2 * frame_ms)
    assert padded[3].duration_ms == pytest.approx(float(frame_ms))
    assert float(np.sum(padded[-1].samples[17:])) == 0.0

    unpadded = list(iter_frames(waveform, sample_rate=sr, frame_ms=frame_ms, pad_last=False))
    assert len(unpadded) == 3


def test_feature_extraction_distinguishes_speech_silence_and_noise() -> None:
    sr = 16_000
    speech = generate_voiced_speech(200.0, sample_rate=sr, f0_start_hz=150.0, f0_end_hz=150.0)
    silence = generate_silence(200.0, sample_rate=sr)
    babble = generate_babble_noise(200.0, sample_rate=sr, rms=0.08)

    mid_slice = slice(1600, 1920)  # 20ms frame in steady center
    f_speech = extract_frame_features(speech[mid_slice], sample_rate=sr)
    f_silence = extract_frame_features(silence[mid_slice], sample_rate=sr)
    f_babble = extract_frame_features(babble[mid_slice], sample_rate=sr)

    assert f_speech.log_energy_db > f_silence.log_energy_db + 30.0
    assert f_speech.speech_band_ratio > 0.80
    assert f_speech.spectral_flatness < f_babble.spectral_flatness
    assert 125.0 <= f_speech.dominant_f0_hz <= 175.0
    assert f_speech.log_spectrum.shape == (257,)


def test_mix_at_snr_and_deterministic_labeled_track() -> None:
    sr = 16_000
    rng = np.random.default_rng(99)
    speech = generate_voiced_speech(1000.0, sample_rate=sr, amplitude=0.22, rng=rng)
    noise = generate_babble_noise(1000.0, sample_rate=sr, rms=0.05, rng=rng)
    mixed = mix_at_snr(speech, noise, snr_db=5.0)

    # Measure empirical SNR from residual noise = mixed - speech
    residual = mixed.astype(np.float64) - speech.astype(np.float64)
    emp_snr = 10.0 * np.log10(np.mean(speech.astype(np.float64) ** 2) / np.mean(residual**2))
    assert emp_snr == pytest.approx(5.0, abs=0.2)

    segs = [
        SegmentSpec("silence", 200.0),
        SegmentSpec("speech", 400.0),
        SegmentSpec("click", 40.0),
        SegmentSpec("backchannel", 200.0),
        SegmentSpec("silence", 200.0),
    ]
    w1, l1 = build_labeled_track(segs, sample_rate=sr, frame_ms=20, background_snr_db=10.0, seed=7)
    w2, l2 = build_labeled_track(segs, sample_rate=sr, frame_ms=20, background_snr_db=10.0, seed=7)
    assert np.array_equal(w1, w2)
    assert np.array_equal(l1, l2)
    # 10 frames silence (False), 20 frames speech (True), 2 frames click (False), 10 bc (True)
    assert not np.any(l1[:10])
    assert np.all(l1[10:30])
    assert not np.any(l1[30:32])
    assert np.all(l1[32:42])
