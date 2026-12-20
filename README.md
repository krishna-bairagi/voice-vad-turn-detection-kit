# voice-vad-turn-detection-kit

Lightweight, pure-NumPy streaming **Voice Activity Detection (VAD)**, **semantic End-of-Utterance (EOU) turn detection**, and **full-duplex barge-in control** engineered for low-latency real-time Voice AI pipelines (LiveKit, WebRTC, ElevenLabs, and streaming ASR -> LLM -> TTS stacks).

Runs deterministically on CPU with **zero external model downloads** at **>100x real-time** (`RTF < 0.01`), making it ideal for real-time audio workers, edge voice gateways, and CI regression benchmarks.

---

## Architecture & Full-Duplex State Machine

```mermaid
flowchart LR
    A["PCM16 / Float32<br/>10/20/30ms WebRTC Frames"] --> B["DSP Frontend<br/>(Pre-emphasis, Hann, FFT,<br/>300-3400Hz Ratio, Flatness, F0)"]
    B --> C["HybridStreamingVAD<br/>(Min-Stats Noise Floor +<br/>Schmitt Trigger & Hangover)"]
    C --> D["TurnDetector (EOU)<br/>(Silence + Prosody Contour +<br/>Partial-ASR Completeness)"]
    E["Streaming ASR Partials<br/>(Deepgram / AssemblyAI / Whisper)"] --> D
    C --> F["DuplexTurnController<br/>(Echo Guard + Barge-In Gate +<br/>Latency Waterfall Telemetry)"]
    D --> F
    F --> G["Commit Turn -> LLM / TTS"]
    F --> H["Cancel Hooks -> Abort TTS & LLM"]
```

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> USER_SPEAKING : VAD SPEECH_START
    USER_SPEAKING --> ENDPOINTING : VAD SPEECH_END
    ENDPOINTING --> USER_SPEAKING : Speech resumes before adaptive timeout
    ENDPOINTING --> IDLE : Backchannel ignored ("uh-huh", "mm-hmm")
    ENDPOINTING --> AGENT_THINKING : EOU_COMMITTED
    AGENT_THINKING --> AGENT_SPEAKING : notify_agent_speech_start (TTFB logged)
    AGENT_THINKING --> BARGE_IN_INTERRUPTED : Sustained user speech (cancel LLM)
    AGENT_SPEAKING --> IDLE : notify_agent_speech_complete
    AGENT_SPEAKING --> BARGE_IN_INTERRUPTED : Sustained non-backchannel speech after echo guard (cancel TTS & LLM)
    BARGE_IN_INTERRUPTED --> USER_SPEAKING : Seamlessly capture interrupting turn
```

---

## Core Modules

| Module | Responsibility |
| --- | --- |
| `voice_turn_kit/audio.py` | PCM16/float32 conversion, exact 10/20/30 ms WebRTC frame slicing, Hann windowing, first-order pre-emphasis, FFT log-spectral features, speech-band (300–3400 Hz) energy ratio, Wiener spectral flatness, autocorrelation F0 estimation, and deterministic synthetic speech/babble/click/SNR track generation. |
| `voice_turn_kit/vad.py` | `HybridStreamingVAD`: causal streaming VAD fusing minimum-statistics + asymmetric exponential noise-floor tracking, local SNR, speech-band ratio, spectral tonalness, and ZCR plausibility inside a dual-threshold Schmitt trigger with `onset_frames` confirmation and `hangover_frames` bridging. |
| `voice_turn_kit/eou.py` | `TurnDetector`: semantic + acoustic End-of-Utterance endpointing combining silence duration, trailing pitch/energy prosody closure, streaming partial-transcript completeness heuristics (terminal punctuation, question forms, unfinished clauses, trailing fillers like `"um"/"uh"`), adaptive silence timeouts, and explicit backchannel filtering (`"uh-huh"`, `"mm-hmm"`, `"yeah"`, `"got it"`). |
| `voice_turn_kit/barge_in.py` | `DuplexTurnController`: full-duplex conversational state machine (`IDLE` -> `USER_SPEAKING` -> `ENDPOINTING` -> `AGENT_THINKING` -> `AGENT_SPEAKING` -> `BARGE_IN_INTERRUPTED`) with post-TTS echo-suppression guard window, minimum sustained-speech barge-in confirmation, backchannel/cough/click rejection, exact TTS & LLM cancellation callbacks, and per-turn latency waterfalls (`vad_onset_ms`, `eou_latency_ms`, `ttfb_ms`, `barge_in_abort_ms`). |
| `voice_turn_kit/benchmark.py` & `cli.py` | Deterministic 7-scenario benchmark suite (`clean_turn`, `noisy_snr_10db`, `noisy_snr_5db`, `mid_thought_pause`, `backchannel_during_agent`, `true_barge_in`, `rapid_turn_taking`) reporting frame VAD Precision/Recall/F1, false-endpoint rate, true-barge-in recall, false-barge-in rate, and P50/P90/P99 latency in Markdown or JSON. |

---

## Quickstart

### Installation

```bash
pip install -e ".[dev]"
```

Runtime dependency is strictly `numpy>=1.26.0`.

### Streaming Full-Duplex Integration Example

```python
from voice_turn_kit import (
    DuplexConfig,
    DuplexTurnController,
    EOUConfig,
    PartialTranscript,
    SegmentSpec,
    VADConfig,
    build_labeled_track,
    iter_frames,
)

def on_cancel_tts(turn_id: int, ts_ms: float) -> None:
    print(f"[{ts_ms:.0f}ms] Abort ElevenLabs/LiveKit TTS stream for turn {turn_id}")

def on_cancel_llm(turn_id: int, ts_ms: float) -> None:
    print(f"[{ts_ms:.0f}ms] Cancel in-flight LLM generation for turn {turn_id}")

def on_commit_turn(turn_id: int, transcript: str, waterfall) -> None:
    print(
        f"Turn {turn_id} committed: {transcript!r} | "
        f"onset={waterfall.vad_onset_ms:.0f}ms, eou={waterfall.eou_latency_ms:.0f}ms"
    )

controller = DuplexTurnController(
    vad_config=VADConfig(sample_rate=16_000, frame_ms=20, onset_frames=3, hangover_frames=5),
    eou_config=EOUConfig(frame_ms=20, min_endpoint_silence_ms=260.0, max_endpoint_silence_ms=1100.0),
    duplex_config=DuplexConfig(echo_guard_ms=120.0, barge_in_min_speech_ms=160.0),
    on_cancel_tts=on_cancel_tts,
    on_cancel_llm=on_cancel_llm,
    on_commit_turn=on_commit_turn,
)

waveform, _ = build_labeled_track(
    [
        SegmentSpec("silence", 300.0),
        SegmentSpec("speech", 1000.0, f0_start_hz=145.0, f0_end_hz=175.0),
        SegmentSpec("silence", 700.0),
    ],
    sample_rate=16_000,
    frame_ms=20,
    seed=42,
)

for frame in iter_frames(waveform, sample_rate=16_000, frame_ms=20):
    partial = (
        PartialTranscript("Can you reschedule my appointment?", frame.timestamp_ms, is_final=True)
        if frame.timestamp_ms == 1100.0
        else None
    )
    controller.process_audio_frame(frame, transcript=partial)
```

---

## Verified Benchmark Results

Run the full deterministic benchmark suite locally:

```bash
python3 -m voice_turn_kit.cli
# Or structured JSON output:
python3 -m voice_turn_kit.cli --json
# Or test 10ms / 30ms WebRTC framing:
python3 -m voice_turn_kit.cli --frame-ms 10
```

Verified output (`python3 -m voice_turn_kit.cli` on Python 3.12, `16000 Hz`, `20 ms` frames, `seed=42`):

- **Audio processed:** `23.70 s` in `214.1 ms` (**RTF:** `0.00903`, **111x real-time**)

### Per-Scenario Breakdown

| Scenario | SNR | VAD Prec | VAD Rec | VAD F1 | Turns | False EOU | Barge-In | False BI | EOU Lat (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `clean_turn` | Clean | 0.930 | 0.964 | 0.946 | 1/1 | 0 | - | 0 | 340.0 |
| `noisy_snr_10db` | 10 dB | 0.935 | 0.967 | 0.951 | 1/1 | 0 | - | 0 | 380.0 |
| `noisy_snr_5db` | 5 dB | 0.940 | 0.969 | 0.955 | 1/1 | 0 | - | 0 | 380.0 |
| `mid_thought_pause` | Clean | 0.919 | 0.958 | 0.938 | 1/1 | 0 | - | 0 | 360.0 |
| `backchannel_during_agent` | Clean | 0.700 | 0.824 | 0.757 | 0/0 | 0 | - | 0 | - |
| `true_barge_in` | Clean | 0.913 | 0.955 | 0.933 | 2/2 | 0 | 2/2 | 0 | 370.0 |
| `rapid_turn_taking` | Clean | 0.900 | 0.947 | 0.923 | 4/4 | 0 | - | 0 | 390.0 |

### Aggregate Summary

| Metric | Value |
| --- | ---: |
| Frame VAD Precision | `0.9029` |
| Frame VAD Recall | `0.9490` |
| Frame VAD F1 | `0.9254` |
| False Endpoint Rate | `0.0000` |
| True Barge-In Recall | `1.0000` |
| False Barge-In Rate | `0.0000` |
| EOU Latency (P50 / P90 / P99) | `370.0 ms / 392.0 ms / 489.2 ms` |
| Barge-In Abort Latency (P50 / P90 / P99) | `160.0 ms / 160.0 ms / 160.0 ms` |

---

## Development & Verification

```bash
# Run full test suite with warnings treated as errors
PYTHONPATH=. pytest -W error -v

# Lint and format check
ruff check .
ruff format --check .
```

## License

MIT License. See [LICENSE](LICENSE) for details.
