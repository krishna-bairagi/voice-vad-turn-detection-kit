"""Tests for HybridStreamingVAD adaptive noise tracking, hysteresis, and streaming reset."""

from __future__ import annotations

import numpy as np
import pytest

from voice_turn_kit.audio import (
    SegmentSpec,
    build_labeled_track,
    float32_to_pcm16,
    generate_silence,
    iter_frames,
)
from voice_turn_kit.vad import HybridStreamingVAD, VADConfig, VADState


def test_vad_config_validation() -> None:
    with pytest.raises(ValueError, match="onset_frames"):
        VADConfig(onset_frames=0)
    with pytest.raises(ValueError, match="hangover_frames"):
        VADConfig(hangover_frames=-1)
    with pytest.raises(ValueError, match="Thresholds"):
        VADConfig(low_threshold=0.7, high_threshold=0.5)
    with pytest.raises(ValueError, match="min_stat_window_frames"):
        VADConfig(min_stat_window_frames=2)


def test_vad_rejects_silence_and_impulse_clicks() -> None:
    vad = HybridStreamingVAD(VADConfig(onset_frames=3, hangover_frames=5))
    silence = generate_silence(600.0, sample_rate=16_000)
    for frame in iter_frames(silence, sample_rate=16_000, frame_ms=20):
        dec = vad.process_frame(frame)
        assert not dec.is_speech
        assert dec.state == VADState.SILENCE

    # Click transient (35ms < 60ms onset confirmation) must not trigger SPEECH_START
    vad.reset()
    wave, _ = build_labeled_track(
        [
            SegmentSpec("silence", 300.0),
            SegmentSpec("click", 35.0, amplitude=0.40),
            SegmentSpec("silence", 300.0),
        ],
        seed=11,
    )
    decisions = [vad.process_frame(f) for f in iter_frames(wave, sample_rate=16_000, frame_ms=20)]
    assert not any(d.is_speech for d in decisions)
    assert not any(d.transition == "SPEECH_START" for d in decisions)


def test_vad_onset_hangover_transitions_and_exact_reset() -> None:
    cfg = VADConfig(onset_frames=3, hangover_frames=5)
    vad = HybridStreamingVAD(cfg)
    wave, _ = build_labeled_track(
        [
            SegmentSpec("silence", 300.0),
            SegmentSpec("speech", 600.0),
            SegmentSpec("silence", 400.0),
        ],
        seed=21,
    )
    frames = list(iter_frames(wave, sample_rate=16_000, frame_ms=20))
    run1 = [vad.process_frame(f) for f in frames]

    starts = [d for d in run1 if d.transition == "SPEECH_START"]
    ends = [d for d in run1 if d.transition == "SPEECH_END"]
    assert len(starts) == 1
    assert len(ends) == 1
    assert any(d.state == VADState.ONSET for d in run1)
    assert any(d.state == VADState.HANGOVER for d in run1)

    # Reset must guarantee bit-identical output on re-run
    vad.reset()
    assert vad.frame_count == 0
    assert vad.state == VADState.SILENCE
    run2 = [vad.process_frame(f) for f in frames]
    assert len(run1) == len(run2)
    for d1, d2 in zip(run1, run2, strict=True):
        assert d1.is_speech == d2.is_speech
        assert d1.state == d2.state
        assert d1.speech_prob == pytest.approx(d2.speech_prob, abs=1e-12)
        assert d1.noise_floor_db == pytest.approx(d2.noise_floor_db, abs=1e-12)
        assert d1.transition == d2.transition


@pytest.mark.parametrize("snr_db", [10.0, 5.0])
def test_vad_high_f1_under_babble_noise(snr_db: float) -> None:
    vad = HybridStreamingVAD(VADConfig(onset_frames=3, hangover_frames=5))
    wave, labels = build_labeled_track(
        [
            SegmentSpec("silence", 500.0),
            SegmentSpec("speech", 1200.0),
            SegmentSpec("silence", 700.0),
        ],
        sample_rate=16_000,
        frame_ms=20,
        background_snr_db=snr_db,
        seed=33,
    )
    preds = np.asarray(
        [vad.process_frame(f).is_speech for f in iter_frames(wave, sample_rate=16_000, frame_ms=20)]
    )
    tp = int(np.sum(preds & labels))
    fp = int(np.sum(preds & ~labels))
    fn = int(np.sum(~preds & labels))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    assert f1 >= 0.88


def test_vad_pcm16_arbitrary_chunk_streaming_equivalence() -> None:
    wave, _ = build_labeled_track(
        [
            SegmentSpec("silence", 240.0),
            SegmentSpec("speech", 480.0),
            SegmentSpec("silence", 240.0),
        ],
        seed=55,
    )
    pcm = float32_to_pcm16(wave)

    # Reference: process full quantized waveform frame by frame
    vad_ref = HybridStreamingVAD()
    ref_decisions = vad_ref.process_pcm16(pcm, flush=True)

    # Stream in awkward non-frame-aligned 214-byte packets (107 samples each)
    vad_stream = HybridStreamingVAD()
    stream_decisions = []
    chunk_bytes = 214
    for offset in range(0, len(pcm), chunk_bytes):
        stream_decisions.extend(vad_stream.process_pcm16(pcm[offset : offset + chunk_bytes]))
    stream_decisions.extend(vad_stream.process_pcm16(b"", flush=True))

    assert len(stream_decisions) == len(ref_decisions)
    for d_ref, d_str in zip(ref_decisions, stream_decisions, strict=True):
        assert d_ref.is_speech == d_str.is_speech
        assert d_ref.state == d_str.state
        assert d_ref.speech_prob == pytest.approx(d_str.speech_prob, abs=1e-7)
