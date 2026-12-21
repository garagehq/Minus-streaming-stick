# ASR (the audio signal)

Minus listens to the HDMI audio as well as watching the picture. Speech recognition gives the decision engine a second opinion: real ads sound like marketing ("available now", "call 1-800", "save 50%", a spoken URL), while a product placement inside a show sounds like actors talking.

ASR never starts a block on its own. It does three things:

1. **Confirms** a block that OCR or d1 started. The label gains `+ASR`.
2. **Vetoes an unsure d1-alone block.** If ASR hears show dialog with no ad language, a d1-alone block doesn't start unless d1 is both unanimous and confident.
3. **Feeds the sound gate.** Silence is evidence that nothing is playing (menus, paused screens).

OCR-started blocks never consult ASR.

## Engine

**SenseVoice-small on RK3588 NPU core 1** (`src/sensevoice_npu.py`). The model is `happyme531/SenseVoiceSmall-RKNN2`, installed by `install.sh` into `/home/radxa/asr_models/sensevoice-rknn`.

- ~0.38 s per window whatever its length, ~25% of one CPU core, +3–5 °C over ASR off.
- 3-second windows, one every second.
- Runs in its own worker process (`src/asr_worker.py`) with soft and hard timeouts, like the OCR and d1 workers. A dead worker is restarted, backing off from 5 s to 5 min.

If the model or its Python packages (`kaldi_native_fbank`, `sentencepiece`, `soundfile`) are missing, Minus falls back to **Moonshine tiny-en** on three CPU cores (2-second windows every 1.5 s, ~1.6 s each). faster-whisper is also selectable but too slow on a hot box: its encoder always processes 30 s of padded audio.

## Where the audio comes from

```
alsasrc (HDMI-RX) ──► tee ──► playback branch: syncqueue ► volume (mute) ► alsasink (HDMI-TX)
                       └────► ASR tap: leaky queue ► resample to 16 kHz mono ► appsink
                                        └► ring buffer ► worker ► transcript ► marker count ► verdict
```

The playback branch is identical with or without the tap, and the tap's queue is leaky, so a slow recognizer drops audio instead of delaying the TV. `tests/test_asr.py::TestAudioPipelineShape` asserts this.

## Verdict

`ASRManager.verdict()` looks at a rolling window of transcripts:

| Verdict | When |
|---|---|
| `confirm` | at least one marketing marker heard |
| `veto` | speech transcribed, no markers |
| `unknown` | silence, music, cold start, ASR off, or the worker is down |

`unknown` always falls back to plain OCR/d1 behaviour. The start veto judges only the last 2.5 s (`MINUS_ASR_VETO_WINDOW_S`), so dialog from before an ad began can't veto the ad.

`ASRManager.confirms_strongly()` is a stricter `confirm`, used only to vouch for a weak on-screen ad word (a lone "ad", an ad word in running text, an unspaced "AD10"). It needs one marker that is rare in songs and talk, or two markers in one transcript. Loose markers ("don't wait", "brand new", "check out", ...: `asr_keywords.LOOSE_ASR_MARKERS`) and brand names count only in pairs, and the same phrase heard in back-to-back windows (a chorus) is still one. `asr_keywords.strong_marker_hits()` does the counting.

## How the decision engine uses it

| Situation | ASR | Result |
|---|---|---|
| OCR sees an ad | confirm | block, label `OCR+ASR` (or `OCR+d1+ASR`) |
| OCR sees an ad | veto / unknown | block; ASR ignored |
| OCR sees only a weak ad word (`BARE_AD_KEYWORD_NAMES`), d1 doesn't agree | `confirms_strongly()` | block only if true |
| d1 alone | confirm | block, label `d1+ASR` |
| d1 alone, agreement ≥95% and mean confidence ≥0.85 | veto | block; d1 overrules |
| d1 alone, less sure than that | veto | **no block** |
| d1-alone block running, d1 agreement fallen below 50% | veto for ≥4 s | block stops |

- `+ASR` is a label only (`blocking_asr_confirmed`). `blocking_source` stays `ocr` / `d1` / `both` for the stop logic. A block usually gains the label a few seconds in, when ASR catches up.
- A d1-alone start also needs d1's agreement to be at least 60% at the moment it starts.
- Thresholds: `MINUS_ASR_VETO_MAX_D1` (0.95), `MINUS_ASR_VETO_MIN_D1_CONF` (0.85).

**Why the veto is limited.** An earlier unconditional veto suppressed real ads whose spoken copy had no marketing words (a Hotels.com ad, an insurance ad). d1 was at 80% and 100% agreement on those; the 100% case now blocks regardless.

## The sound gate

Two settings under Settings → Blocking Optimizations use the input level (measured before the mute, so a block doesn't read as silence):

- **Only Block When There's Sound (picture-only detections)** (`block_requires_audio`, default on). A d1-alone block doesn't start after 3 s below −55 dBFS and ends after 10 s of it, unless the ad's own countdown says it is still running.
- **No Blocking Without Sound (all ads)** (`block_only_with_sound`, default on). The same rule for every source. While it is on, silent ad cards are not blocked, except while OCR reads the ad player's own controls ("Skip in", "Send to phone", "Visit advertiser"): no web page draws those, so a muted or paused video ad is still blocked.

Unknown audio (no pipeline, no samples) never holds a block back. `MINUS_AUDIO_GATE_START_S`, `MINUS_AUDIO_GATE_STOP_S`, `MINUS_AUDIBLE_DBFS`.

## Marketing markers (`src/asr_keywords.py`)

Recognizers mis-hear the way OCR mis-reads, so the marker set is forgiving and the exclusions are strict:

- **Phrases, not words.** `available now` is a marker; `now` is not. Common mis-hearings are listed as variants (`vailable now`).
- **Shapes.** Regexes for phone numbers, spoken and written URLs (`dot com`, `brand.com`), and prices in context (`only $9.99`, `save $20`). A bare `$15` is not a marker; characters in shows mention money.
- **Exclusions win.** Show phrasings that use marker words (`subscribe to my channel`, `previously on`, `available on netflix this friday`) score zero.
- **Minimum content.** Fewer than three words scores zero, which filters the "you" / "thank you" a recognizer invents on silence.

The module doesn't depend on the engine.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `MINUS_ASR_ENGINE` | `sensevoice` | `sensevoice`, `moonshine` or `faster-whisper` |
| `MINUS_ASR_NPU_CORE` | `1` | NPU core for SenseVoice |
| `MINUS_ASR_WINDOW` / `MINUS_ASR_INTERVAL` | 3 s / 1 s (SenseVoice), 2 s / 1.5 s (others) | window length and cadence |
| `MINUS_ASR_SOFT_TIMEOUT` / `MINUS_ASR_HARD_TIMEOUT` | 4 s / 6 s | worker timeouts |
| `MINUS_ASR_CPU_AFFINITY` | unset | pin the CPU engines to cores |
| `MINUS_ASR_RESTART_AFTER_INFERENCES` | 500 | worker recycle (Moonshine leaks; see [ENGINEERING_NOTES.md](ENGINEERING_NOTES.md)) |

ASR can be switched off in Settings → Detection Settings (`asr_enabled`).

## Testing

- `tests/test_asr.py` (107 tests): markers and exclusions, the verdict state machine, the ring buffer, pipeline shape, recovery after an audio restart, and the decision-engine rules above.
- `tests/asr_corpus/`: ten synthesized clips (ad copy and show dialog) with expected marker counts; `python3 tests/asr_corpus/bench.py` runs an engine against them.
- `POST /api/asr/test`, or *Test (ad)* / *Test (show)* in the Home → ASR Live panel, pipes a corpus clip through the live worker. Useful with the TV off, when the source sends digital silence.

## Limits

- **Jingle-only ads** have no speech: verdict `unknown`, d1 and OCR decide alone.
- **Overlapping dialogue** lowers transcript quality; the markers are designed to fall to `unknown` and not to confirm falsely.
- **With HDMI-TX disconnected** the source mutes its audio, so live ASR hears silence.

## History

whisper.cpp (subprocess) → faster-whisper → Moonshine tiny-en on the CPU (May 2026, for latency on a throttled box) → SenseVoice on the NPU (2026-10-18). Moonshine medium was accurate but cost +35 °C at 86% CPU, which is why ASR was once left off. The veto was removed in May 2026 and brought back in its limited form with SenseVoice.
