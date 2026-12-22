# Testing

Unit tests run anywhere; the end-to-end run needs a Minus box.

## Test suites

The project includes a comprehensive test suite for all extracted modules.

**Running Tests:**
```bash
python3 tests/test_modules.py                  # 300+ unit tests
python3 tests/test_autonomous_mode.py          # Autonomous mode tests
python3 tests/test_recent_features.py          # Recent feature tests
python3 tests/test_block_decision_engine.py    # Blocking state-machine regressions
python3 tests/test_review_ui.py                # Playwright UI tests (requires chromium)
python3 tests/test_ir_transmitter.py           # IR transmitter unit tests (mocked sysfs)
python3 tests/test_ir_ui.py                    # Playwright UI tests for IR remote panel
python3 tests/test_status_led_controller.py    # Status LED state-machine tests (mocked hardware)
python3 tests/test_status_leds_ui.py           # Playwright UI tests for status-LED panel
```

**End-to-end run on a box (`tests/run_box_e2e.sh`):**

The regression run before merging anything that touches detection, recovery
or the web UI. Run it ON a Minus box as radxa, from any checkout; it never
runs the Wi-Fi/AP tests (they took a box off the network on 2026-10-15).

```bash
python3 -m pip install --user pytest            # once
sudo apt-get install -y adb                     # once, for --source-cycle
tests/run_box_e2e.sh                            # full suite on the box's NPU/GStreamer (~1 min)
tests/run_box_e2e.sh --all                      # + live Playwright UI tests + source sleep/wake (~8 min)
```

- `--live-ui` runs the three live UI files with `MINUS_LIVE_UI_TESTS=1`. They
  act for real (the IR test presses Power on the IR blaster); IR/LED settings
  are restored and the HDMI signal is reported before/after.
- `--source-cycle` sleeps the Fire TV with adb (root's ADB key, so no prompt
  on the TV), checks NO SIGNAL holds for 45 s, wakes it and checks OCR/d1
  resume with no Traceback. Autonomous mode is disabled for the cycle and put
  back. `FIRE_TV_IP` overrides the IP read from the journal.
- Baseline 2026-10-19 (PR #54): 1499 passed / 4 skipped; live UI 9 + 25 + 14
  passed; source cycle NO SIGNAL in 10 s, signal back 5 s after wake.
- `tests/conftest.py` fails collection if a test module replaces
  `time.time`/`monotonic`/`sleep` at import (that once failed 23 unrelated
  tests, only on a box).

**Block-latency test harness (`tests/block_latency_harness.py`):**

Headless rig for tuning the blocking decision engine. Plays Big Buck Bunny
in a Python loop, lets the test orchestrator inject "AD"-style overlay
text on/off at controlled timestamps, and measures detect / recover
latency end-to-end through the production OCR + d1 workers + a faithful
mirror of `minus.py`'s blocking decision logic. No HDMI, no ustreamer,
no DRM, no audio.

```bash
# Place a video file at /home/radxa/test_assets/bbb.mp4 first.
python3 tests/block_latency_harness.py round1   # 9 detect/recover combos
python3 tests/block_latency_harness.py round4   # realistic ad-break shapes
python3 tests/block_latency_harness.py round5   # d1 state machine (injected verdicts)
python3 tests/block_latency_harness.py round6   # user-bug pause-on-ad regression
python3 tests/block_latency_harness.py round7   # production-shaped, OCR + d1 corroborated
```

`use_real_d1=False` mode uses injected d1 verdicts so the engine's
sliding-window state machine can be driven deterministically without the
~30s real-d1 model load. Override `PARAMS` from a small wrapper script
to A/B-test tuning candidates; the in-rig defaults mirror the locked-in
production values.

**Test Coverage:**

| Module | Test Class | Tests |
|--------|------------|-------|
| `src/vocabulary.py` | TestVocabulary | Format validation, content checks, common words |
| `src/config.py` | TestConfig | Dataclass defaults, custom values |
| `src/skip_detection.py` | TestSkipDetection | Pattern matching, countdown parsing, edge cases |
| `src/screenshots.py` | TestScreenshots | Deduplication, file saving, truncation |
| `src/console.py` | TestConsole | Console blanking/restore commands |
| `src/capture.py` | TestCapture | Snapshot capture, cleanup |
| `src/drm.py` | TestDRM | DRM probing, fallback values |
| `src/v4l2.py` | TestV4L2 | V4L2 format detection, error handling |
| `src/overlay.py` | TestOverlay | NotificationOverlay, positions, show/hide |
| `src/health.py` | TestHealth | HealthMonitor, HealthStatus, HDMI detection |
| `src/fire_tv.py` | TestFireTV | Controller, key codes, device detection |
| `src/ocr.py` | TestOCR | Keywords, exclusions, terminal detection |
| `src/webui.py` | TestWebUI, TestWebUIExtended | Flask routes, all API endpoints |
| `src/ad_blocker.py` | TestAdBlocker, TestAdBlockerExtended | Blocking modes, color controls, animations |
| `src/audio.py` | TestAudio, TestAudioExtended | A/V sync, pipeline controls, mute/unmute |
| `src/fire_tv.py` | TestFireTV, TestFireTVExtended | Connection, commands, device discovery |
| `src/d1_decider.py` | tests/test_d1_decider.py, tests/test_d1_absent.py | Patch layout, detect_ad / query_image contract, core 2, manifest, missing files |
| `src/ocr.py` | TestOCR, TestOCRExtended | Keywords, exclusions, terminal detection |
| `src/skip_detection.py` | TestSkipDetection, TestSkipDetectionExtended | Pattern matching, countdown parsing |
| `src/screenshots.py` | TestScreenshots, TestScreenshotsExtended | Deduplication, categories, truncation |
| `src/config.py` | TestConfig, TestConfigValidation | Defaults, custom values |
| `src/health.py` | TestHealth, TestHealthExtended | Monitoring, callbacks, status |
| `src/overlay.py` | TestOverlay, TestOverlayExtended | Positions, show/hide, text formatting |
| `src/drm.py` | TestDRM, TestDRMExtended | DRM probing, fallback values |
| `src/v4l2.py` | TestV4L2, TestV4L2Extended | Format detection, error handling |
| `src/console.py` | TestConsole, TestConsoleExtended | Console blanking/restore |
| `src/capture.py` | TestCapture, TestCaptureExtended | Snapshot capture, cleanup |
| Integration | TestIntegration | Cross-module tests |
| Memory | TestMemoryLeaks | Resource cleanup, executor reuse |
| Blocking | TestBlockingModeIntegration | State transitions, API format |
| Error Handling | TestErrorHandling | Missing subsystems, graceful failures |
| Concurrency | TestConcurrency | Thread safety, locks |
| Vocabulary | TestVocabulary, TestVocabularyContent | Format, content, duplicates |
| API Responses | TestAPIResponseFormats | Consistent response structure |
| `src/ocr.py` | TestOCRResilience | NPU failure handling, graceful degradation |
| `src/screenshots.py` | TestScreenshotDedup | dHash, blank rejection, rate limiting, per-category |
| Memory | TestMemoryManagement | Hash buffer caps, resource cleanup |
| HDCP | TestHDCPHandling | Encrypted frame handling, blank frame rejection |
| `src/autonomous_mode.py` | TestAutonomousMode | Schedule, d1 actions, state, persistence (separate file) |
| Review UI | TestReviewModal* | Playwright: desktop/mobile swipe, modal, API (separate file) |

**Test Design:**
- Tests are self-contained with temporary directories
- Mock subprocess calls to avoid system dependencies
- Fallback to manual test runner if pytest not installed
- All 300+ tests should pass on a clean system
- Playwright tests require chromium: `python3 -m playwright install chromium`

**Replaying OCR keyword rules against real logs.** Before changing a keyword rule in `PaddleOCR.check_ad_keywords`, run `tools/keyword_replay.py <journal>` on a saved journal (`sudo journalctl -u minus --since -2d -o short-iso`). It runs every logged "All texts" frame through `main`'s rules and the working tree's, and lists the frames whose matches changed, marked inside a long block (≥15 s, nearly always a real ad) or outside one. `--summary` gives counts only; `--base <ref>` compares with another ref. It needs no NPU.

**Measuring frame rate and detail on a source.** `tools/encoding_probe.py` runs beside Minus and logs the frame cadence and sharpness of whatever is playing; `tools/encoding_analyze.py <probe.jsonl> <minus.log>` labels those samples ad or content from the log. Run Minus with `--no-blocking` meanwhile, because the probe reads `/stream`, overlay included.

## Debugging method

**Finding the Root Cause is ESSENTIAL:**
- Do NOT implement band-aid fixes that mask symptoms without understanding the cause
- Investigate WHY something is failing, not just WHAT is failing
- Example: If audio restarts constantly, don't just limit restart attempts - find out WHY it's restarting
- Use logs, `/proc` filesystem, API responses, and system state to trace the actual problem
- A fix that doesn't address root cause will likely cause other issues or recur

**Test Fixes BEFORE Pushing:**
- After implementing a fix, TEST it immediately by observing actual behavior
- Focus testing specifically on the ORIGINAL PROBLEM - verify the symptom is gone
- Do NOT push fixes without verification - iterate until the fix demonstrably works
- Run prolonged tests (30-60 seconds minimum) to catch intermittent issues
- Watch for the specific symptom that was reported (e.g., "frame jumps every 2-3 seconds")

**Testing Methodology:**
1. Understand the symptom clearly (what exactly is failing and how often)
2. Identify potential causes through log analysis and code review
3. Implement a fix targeting the root cause
4. Restart the service and observe behavior
5. Check logs for the specific error patterns that were occurring
6. Run a prolonged test (60 seconds) watching for the original symptom
7. Only commit/push after confirming the symptom is resolved

**Verification Techniques:**
- Check logs: `sudo journalctl -u minus --since "60 seconds ago" | grep -E "error|restart|fail"`
- Check FPS: `curl -s http://localhost/api/status | jq .fps`
- Check ALSA status: `cat /proc/asound/card*/pcm*/sub*/status`
- Check pipeline state: API responses, GStreamer state queries
- Record video samples for visual issues: `ffmpeg -i http://localhost:9090/stream -t 10 test.mp4`

**Common Pitfalls to Avoid:**
- Limiting retry attempts instead of fixing why retries are needed
- Assuming a fix works without observing the system under the original conditions
- Pushing multiple untested changes at once (makes debugging harder)
- Not checking if the "fix" introduced new problems
