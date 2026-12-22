# Engineering Notes

The bugs and tuning decisions that shaped Minus, condensed: what was seen, why it happened, what changed, and the test that guards it. Read the relevant section before changing a threshold or a recovery path; most of the odd-looking code is here for a reason. Full write-ups are in the pull requests and in the git history of `CLAUDE.md` (before December 2026).

"VLM" in entries before 2026-11-28 means the retired Axera model that d1 replaced. Code names are the current ones (`d1_*`).

## Contents

- [Rules that came out of all this](#rules-that-came-out-of-all-this)
- [Detection and blocking](#detection-and-blocking)
- [Skipping ads](#skipping-ads)
- [OCR, d1 and ASR workers](#ocr-d1-and-asr-workers)
- [Autonomous mode](#autonomous-mode)
- [Audio](#audio)
- [Video, display and HDMI](#video-display-and-hdmi)
- [Memory and process lifecycle](#memory-and-process-lifecycle)
- [Thermal](#thermal)
- [Network and streaming devices](#network-and-streaming-devices)
- [Overlay and web UI](#overlay-and-web-ui)
- [System, install and updates](#system-install-and-updates)

## Rules that came out of all this

- **Blocking overlays are drawn by ustreamer, never by GStreamer.** A `textoverlay` in the video path stalled the pipeline every ~12 s. This is a one-way migration.
- **OCR reads `/snapshot/raw`**, the frame before the blocking composite. Read `/snapshot` instead and the overlay's own text ("Ad 0:30 left") triggers detection forever. The *notification* overlay is composited before the snapshot, so its wording must stay in `AD_EXCLUSIONS`.
- **One keyword matcher.** `PaddleOCR.check_ad_keywords` is the single source; `OCRProcess` delegates to it. Two copies drifted twice.
- **An action that interrupts playback needs an authoritative signal, not a d1 verdict alone.** Order of trust: audio flowing, player-overlay markers, frame change. See [Autonomous mode](#autonomous-mode).
- **Never hold the GIL for long in the main process.** The audio buffer probe needs it ~100 times a second; tracemalloc snapshots and `gc.get_objects()` garbled TV audio.
- **Every GStreamer bus must be drained.** After `add_signal_watch()` call `gst_bus.drop_unconsumed_messages(bus)`; Minus runs no GLib main loop. Remove the signal watch before dropping a failed pipeline.
- **Kill ustreamer with `ustreamer_proc.kill_ustreamer(port)`.** Its process name is `main`, so `pkill ustreamer` matches nothing.
- **Don't re-enable the periodic A/V sync flush** (`_sync_reset_enabled`). It drops the pipeline out of PLAYING. Use the in-place drain.
- **Wait on the monotonic clock.** Boxes without an RTC battery have their clock stepped by NTP during startup.
- **No live Wi-Fi/AP tests on a box.** They cut remote access (2026-10-15).
- **Status LEDs stay at `BRIGHTNESS = 0.10`.** The header's 5 V is shared with the SoC.

## Detection and blocking

**Do ads look different in their encoding? (Dec 2026).** Asked because ads are often made at another resolution or frame rate. Resolution is useless here: the Fire TV scales everything to 4K59.94, and sharpness overlaps too much between ads and shows. Frame rate survives as repeated captures. On demand (Pluto, Netflix, Hulu, YouTube) ads ran at the show's 24 fps, apart from the odd 30 fps one. On a live Prime Video basketball game the game ran at 30 fps and the ads at 24: all 71 moving ad samples in three breaks showed it, while d1 scored two of the breaks no-ad and Minus blocked 18 of the 71. Hence `src/cadence.py`. Things learned building it:
- `/stream` carries the blocking overlay during a block, so cadence has to be measured inside ustreamer, before the composite.
- Most frames take the encoder's zero-copy path, from uncached memory: sample sparsely (~37k reads, 2-5 ms a frame at 4K).
- The source dithers with an ordered pattern. Sampling every 4th pixel always hit the same phase, and repeats looked different by a full grey level; odd steps average it out (repeats read 0.00-0.09, slow live video 0.2-0.8, threshold 0.15).
- Frame rate alone would block news. A live newscast ran 35 s of ~20 fps footage in a court story, which reads just like a break. Its lower third and logo stayed up, while in all three game breaks the score bug was gone at once; hence the `ChannelGraphics` gate. ASR didn't separate them (it heard "show dialog" in real ads).
- A direct channel change from the live game to a film on Pluto was blocked: first the channel's own ad break (correct, 12 s after the switch), then, 15 s after that block ended, the film itself. To frame rate and graphics it is the same event as a break. Unsolved, so the setting is off by default; knowing that the user pressed a key on the remote would separate the two.
- The same station's ads read as an uneven ~27 fps, so breaks there are recognised late or not at all.
- A 60 fps capture separated this 30 fps game no better than 30 fps and ran the SoC about 5 C hotter.

Tests: `tests/test_cadence.py` (replays the recorded game in `tests/cadence_corpus/`). Tools: `tools/encoding_probe.py`, `tools/encoding_analyze.py`.

**OCR timestamp misreads (Apr 2026).** Blocking flickered because OCR reads "Ad 0:42" as `Ad0:42`, `Ado:55`, `Adl:l0`, `Ad0;30`. The pattern accepts `0↔o/O`, `1↔l/I/i`, `:↔;/.`, with or without the space. Netflix's bare countdown ("Ad 10") is matched by `^ad\s*\d+$`.

**`ad in` matched inside words (Apr 2026).** Normalised to `adin`, it matched "loading" and "reading". Removed; the countdown and timestamp patterns cover real cases. Bare `Ad`/`Ads` match only at word boundaries.

**OCR worker keyword-pattern drift (May, Aug 2026).** Production ran `OCRProcess`'s stale copy of the keyword rules: `Ad1:09` was a silent no-ad (blocks flapped every 5–15 s) and a Netflix "Sponsored | Skip" card matched nothing. The copy is gone; the lists were merged as the union of both. Added a fuzzy `sponsored` matcher (catches "Sponoed", rejects "responded").

**Minus's own overlay text triggered detection (Apr 2026).** "Ad skipping enabled." on the notification overlay was read as an ad. Added to `AD_EXCLUSIONS`.

**Phantom re-block after pausing on an ad (Apr 2026).** Three settings combined: `OCR_STOP_THRESHOLD` 4 (slow to clear), `scene_change_threshold` 0.01 (26% of low-motion frames read as static), `dynamic_cooldown` 0.5 s (overlay still on screen when state cleared). Now 0.001 and 1.5 s. Tests: `tests/test_block_decision_engine.py`, `tests/block_latency_harness.py round6`.

**Mid-ad flapping: `OCR_STOP_THRESHOLD` 2 → 3 (Sep 2026).** 58.8% of blocks re-blocked within 5 s. OCR misses the keyword on 12.4% of frames during a real ad, and runs of exactly two misses dominate (118 of 143). Threshold 3 removes 92% of flaps for +0.6 s recovery (1.6 s mean). Measure misses from the raw keyword stream; inside a block the threshold censors longer runs. `tests/harness_ocr_stop_ab.py`.

**Static suppression hid real ads (May 2026).** A low-motion ad with "Skip in 15" was suppressed for 102 s as a "paused screen". Strong keywords (`STRONG_AD_KEYWORD_NAMES`: skip, ad countdown, visit advertiser, ...) seen in the last 5 s now override and lift suppression. Weak ones (learn more, shop now, buy now) do not.

**Weak-keyword-only frames (2026).** A frame whose only matches are weak keywords neither starts nor sustains a block. Generalised from bare `sponsored` after a 150 s hold on a "Learn more · Sponsored" promo. `sign up` joined the weak set in Dec 2026: on its own it started 12 blocks in 14 days (a "Sign up today" banner inside NPR videos), every one 7-10 s and never confirmed by d1. `tests/test_weak_keywords.py`.

**`sponsored` promoted to strong (May 2026).** Product decision: it blocks decisively. The cost is that a static sponsored promo can hold a block, bounded by the frozen-text stop (30 s) and `MAX_BLOCKING_DURATION` (150 s). It keeps the 2-frame dwell.

**Definitive keywords fire on one frame (May 2026).** The 2-frame dwell cost ~1 s on every ad break. Keywords that only appear inside an ad UI (`DEFINITIVE_AD_KEYWORD_NAMES` = strong minus `sponsored`) now block on the first frame. `'send to phone'` joined them in Oct 2026 (19,707 of 19,707 frames were ads).

**Triangulation veto.** An OCR-started block is stopped early when d1 says ≥80% no-ad, ASR hears show dialog, OCR has not been sustained for 3 frames, and the block is ≥4 s old. Catches a "SKIP" billboard inside a show.

**d1 sliding window 45 s → 8 s.** Old no-ad votes kept a d1-only ad from ever reaching the start ratio (38 s to detect, 81% missed). 8 s gives ~6–7 s and no phantom blocks.

**Transition hold capped at 3 s.** Black frames between ads hold a block, but a dark lofi video read as "transition" forever and a block held 10 s past the ad. `TRANSITION_HOLD_MAX_SECONDS`.

**Frozen stream (2026).** A stream stuck on an ad frame was capped at 150 s, then re-blocked at once. After a cap the block can't restart until the OCR *text* changes (pixels jitter on a frozen stream, so scene change was the wrong signal). A block with unchanged text for 30 s stops early.

**Frozen-early stop killed real static ads (Aug 2026).** The 30 s timer ran while not blocking, so a block on an already-static ad card died after 1 s. It now needs 30 s of frozen text *and* 30 s of block, and is skipped when the ad has sound.

**Detection latency (Oct 2026).** Blocks came 2.3 s (p50) after the last show frame; sampling was the cost. OCR and d1 share a snapshot limiter, now 0.2 s (was 0.5), and snapshots are decoded at reduced scale in the DCT domain (17 ms vs 63 ms). OCR reads every ~0.5 s. `tests/test_detect_latency.py`.

**No Blocking Without Sound (Oct 2026).** OCR read ads on web pages in the stick's browser and blocked the screen. `block_only_with_sound` (default on): no block starts after 3 s of input silence, and a block ends after 10 s of silence unless the ad's countdown is still running. Silent ad cards are not blocked while it is on.

**ASR never suppresses a block at start (May 2026).** The old veto killed real ads d1 was sure about. ASR confirms (label `+asr`); the mid-block rescue only fires once d1 itself has weakened. See [ASR.md](ASR.md) for the calibrated veto added in Oct 2026.

**Pause during a d1-only block.** Treated as "this isn't an ad": the frame d1 flagged is saved to `screenshots/non_ads/` and d1 is paused for 5 minutes. OCR and "both" blocks are unaffected.

**Real ads dropped as "terminal content" (Dec 2026).** OCR read a YouTube ad's header and the block still started 2-5 s late, with nothing in the log. `is_terminal_content` treats 4+ distinct ad keywords on one screen as Minus's own code; the header alone ("Sponsored", "Visit advertiser", "Skip in", "Send to phone") reached 4 once `send to phone` became a keyword, and `ad` was counted inside "already". The count now uses whole words and ignores the player's own labels (`AD_PLAYER_LABEL_KEYWORDS`), and a dropped hit is logged as `OCR suppressed - looks like terminal/code content`. `tests/test_ocr_terminal_real_ads.py`.

**Log tag never said +ASR (Oct 2026).** The per-frame tag is now built by `Minus._ocr_log_blocking_tag()`. `tests/test_blocking_labels.py`.

**Replacement style (Aug, Dec 2026).** A disabled style kept showing because the per-break lock wasn't checked against the enabled modes. Later, one style served every ad all night: the 30 s lock was renewed by every idle `hide()` call. It now starts only when a block ends. `tests/test_replacement_style_lock.py`.

**Streaming-service ads taken for a home screen (Dec 2026).** Home-screen detection needs two home-screen words in a frame. Ads for streaming services name the service and its site ("Hulu on Disney+", "disneyplus.com", "Year in Search ... youtube.com"), so 234 ad frames in 14 days were dropped as "home screen detected" with "Skip in" and "Send to phone" on screen. A frame with the ad player's own controls (`AD_PLAYER_UI_KEYWORD_NAMES`) is now never a home screen and clears the flag. `tests/test_home_screen_vs_ad_player.py`.

**The word "ad" in running text (Dec 2026).** Nine short false blocks in two nights came from "ad" inside other text: subtitles ("a newspaper advertisement", "Los anuncios de esta mañana"), a web page ("No More Waiting, Counters or Ads"), and OCR noise on stage lights (" ad  1", "aD"). The ad-label words (`ad`, `ads`, `advertisement`, `anuncio`, `publicidad`) are the label only in an element of 4 words or fewer, cased `Ad` or `AD`; anything else is reported as `ad word in text`. The countdown rule now needs `Ad`/`AD` and 1-2 digits, and the unspaced form ("AD10", "AD7") is `ad countdown (unspaced)`: Hulu uses it, but so did a music video's graphics. Both are in `BARE_AD_KEYWORD_NAMES`, so they block only when d1, strong ASR or a strong keyword agrees. "One ASR marker" was not enough agreement: the false blocks had a sung "don't wait" or "brand new" in the window. `ASRManager.confirms_strongly()` needs a marker that is rare in songs and talk, or two in one transcript. A replay of 1,205 logged frames moved only the false-block frames. `tests/test_ocr_ad_word_label.py`, `tests/test_ocr_countdown_casing.py`, `tests/test_asr.py::TestConfirmsStrongly`.

**Hulu's timer in its own element (Dec 2026).** Hulu draws "Ad" and the remaining time ("0:27") as two OCR elements, so only a bare `ad` matched, and the strong-keyword rules (the static-screen override, the static resume below) never applied. On a screen of 10 elements or fewer, an element that is exactly "Ad"/"AD" plus one that is a timer is `ad with timestamp (cross-element)`, a strong keyword. 242 frames inside real Hulu blocks gained it in the replay.

**Static resume cleared a live ad (Dec 2026).** When a still stretch ended, the static path treated any block on as stale and cleared it, even when the screen had resumed into the next ad of the pod: the ad showed for about 1 s before it re-blocked (4 times in one Hulu evening, 12-21 03:23-03:40). It now keeps the block when a strong keyword was read in the last 5 s (`Minus._static_resume_into_live_ad`). `tests/test_asr.py::TestStaticResumeIntoLiveAd`.

**Silent ads with the player's controls on screen (Dec 2026).** "No Blocking Without Sound" let a muted ad play unblocked for 11 s with "Skip in" and "Send to phone" on screen (12-20 12:58, 12-21 13:57). No web page draws the ad player's controls (`AD_PLAYER_UI_KEYWORD_NAMES`), so a read of them in the last 5 s exempts an OCR block from the sound gate, at start and mid-block. `tests/test_asr.py::TestSilentAdPlayerUI`.

**A paused ad read at full rate (Dec 2026).** Unchanged frames are skipped, except frames that had an ad, so an unblocked paused ad (silent, so the sound gate keeps it unblocked) was re-read twice a second by OCR and d1 for 27 minutes (12-21 00:55-01:22, SoC at 77 °C). After 6 unchanged silent frames of an ad with no block on, those frames are skipped like any other; a change or any sound resumes reading. `Minus._unchanged_silent_ad`, `tests/test_asr.py::TestPausedAdFrameSkip`.

## Skipping ads

**Unblock after a skip (Apr–May 2026).** Blocking is removed ~1.5 s after a successful skip instead of waiting for OCR. A 3 s grace (`SKIP_UNBLOCK_GRACE_SECONDS`) stops the skipped ad's end card from re-arming the block; it was 8 s, which delayed the next ad in a pod, and a d1-confirmed detection bypasses it.

**Skip presses are verified (Oct 2026).** A press can miss. The block is released on the first OCR read ≥1 s after the press that shows no "Skip in"/"Sponsored"; if every read for 6 s still does, the block stays and one retry is allowed. The release goes through the decision tick ("stopped by SKIP"). `tests/test_skip_release.py`.

**Ready Skip button read as "Skip I" (Dec 2026).** YouTube's ready button is "Skip" plus a skip-next icon, and OCR reads the icon as a capital I: 4360 "Skip I" reads in 3 days against 250 plain "Skip". Only the plain form counted as ready, so 61 of 225 blocks sat through a ready button without pressing it. `check_skip_opportunity` now takes "Skip I" / "Skip I(" (capital I only; a lowercase "Skipi" can be a clipped "Skip in"). `tests/test_skip_icon_read.py`.

**Grace only after a verified skip (Dec 2026).** The 3 s grace started at the press, so a press that missed and paused the ad had its frozen frames counted as no-ad; the block ended over the paused ad ~3 s later, before the 6 s check could keep it (minus 06:31, 09:08: up to 22 s on screen). `last_skip_success_time` is now set by `_unblock_after_skip` once a read shows the ad gone, dated from the press, so a real skip's grace is unchanged. `tests/test_skip_release.py`.

**A skip press paused the next ad (Dec 2026).** The press (select) landed as one ad handed over to the next; the new ad had only "Skip in N", so select paused it. It went silent, "No Blocking Without Sound" ended the block, and the frozen ad stayed on screen (3x in one night). When the ad is still on screen 6 s after a press and the sound stopped after the press, Minus sends one play/pause (`Minus._resume_if_skip_paused`). Only while the block is still on and OCR read the ad in the last 2 s: a press that worked can look like a miss in the silent dark gap before the next ad, when the last OCR texts are still the old ad's. `tests/test_skip_paused_next_ad.py`.

**"Skip I" counted as a countdown (Dec 2026).** `ad_countdown` read "Skip I" as "Skip in" with the digit missing, while `skip_detection` reads it as the ready button. The countdown helpers now leave the ready button out. `tests/test_ad_countdown.py`.

## OCR, d1 and ASR workers

**ThreadPoolExecutor per iteration (Jan 2026).** The OCR loop created an executor every cycle: ~12 GB and "Too many open files" after 12 h. One executor is reused.

**OCR worker killed ~440 times a day (Aug 2026).** The 1.0 s hard timeout sat on the latency tail (p99.9 990 ms on text-dense screens), and `--ocr-timeout` was never read. Now 1.5 s and wired to the flag. `tests/test_log_ocr_audio_fixes.py`.

**Worker memory (Oct 2026).** rknnlite leaves its buffers in reference cycles. Workers `gc.collect(0)` after each reply; the ASR worker also trims its heap every 100 calls, and the OCR worker is replaced past 1 GB. `tests/test_asr_worker_memory.py`, `tests/test_ocr_worker_heap.py`.

**Decider cross-thread race (Apr 2026).** `detect_ad` (detection loop) and `query_image` (autonomous mode) shared one queue; responses crossed ("too many values to unpack") and timeouts cascaded into restarts. `DeciderProcess._call_lock` serialises them.

**Decider queue off by one (Apr 2026).** After a soft timeout a second request was queued while the first was in flight, so every answer belonged to the previous frame (20 s of phantom blocking after a pause). Stale responses are drained and a new request is refused (`PENDING`) while one is in flight.

**ASR deadlock (May 2026).** `transcribe()` held a non-reentrant lock and called `restart()`, which took it again. Now an RLock.

**Moonshine transcript leak (May 2026).** `moonshine_voice` 0.0.59 leaks ~3 MB per call with no free function (11 GB after 20 h). The ASR worker is restarted every 500 inferences (`MINUS_ASR_RESTART_AFTER_INFERENCES`). Only matters on the Moonshine fallback; SenseVoice on the NPU is the default.

**Duplicate d1 log lines (Sep 2026).** Each inference was logged twice (61% of the journal). The worker's line is DEBUG unless `MINUS_D1_VERBOSE=1`.

**d1 replaced the Axera VLM (Nov 2026).** d1-omni-600M runs on NPU core 2 at ~0.8 s per decision, within 0.5 points of the old model (98.6% vs 99.1%), with no add-on card. Renamed throughout in Dec 2026; old names still work where boxes depend on them (`vlm_ready` in `/api/status`, saved `vlm_*` settings, `MINUS_*VLM*` env vars, `screenshots/vlm_spastic/`). `tests/test_d1_rename_compat.py`.

## Autonomous mode

**d1 misclassification traps (May 2026).** d1 calls any screen with the YouTube player overlay MENU. Acting on that alone caused three bugs: `down + select` landed on "Sign in"; `back` exited paused videos; and playing videos were interrupted. The rule that came out:

| Signal | Action |
|---|---|
| audio flowing | none |
| no audio, player overlay visible | `play_pause` |
| no audio, no overlay, d1 says PAUSED | `play_pause` |
| no audio, no overlay, d1 says MENU | `down + select` |

`play_pause` is the safe escalation: it never navigates.

**Every interrupting action is guarded (Jul 2026).** From a 48-hour soak: SCREENSAVER → relaunch needs no audio and a Roku ECP re-check; the keyboard-stuck escape and DIALOG → back need no audio; a MENU that can't be confirmed as home escapes after 5 skips; the YouTube TV sign-in screen is recognised.

**Stuck on Roku home (Jul 2026).** Roku OS 15.2 reports home as `native-ui`, which a digits-only regex dropped, and the home screen's promo audio vetoed the fallback for 50 minutes. The regex accepts any id, and the fallback overrides the audio veto after 6 matches.

**"Mid-block" guards never fired (Oct 2026).** `set_ad_blocker()` is given the Minus instance, which has no `is_visible`. Use `AutonomousMode._blocking_active()`. `tests/test_autonomous_blocking_guard.py`.

**Keyboard escape after a block (Oct 2026).** The audio guard didn't know about audio heard during a block, and the escape walked into the Appstore. It asks `audio.seconds_since_audible()` first.

**Navigation during ads (Apr 2026).** `sponsored` and `views` were home-screen keywords; ads matched and got `down + select`. Removed; ad-only keywords and an active block now veto home detection.

**False pause with no display (Apr 2026).** With HDMI-TX off the audio pipeline has no buffers, so static album art looked "paused". Audio that has never flowed is "unknown", not "silent".

**Shorts (Jul–Oct 2026).** The TV Shorts player has no Subscribe button and no black bars, so both detectors were dead. Detection is now two distinct `@handles` with no duration, or a full-height 9:16 panel found by its edges on two frames. It also requires almost no detail left of the panel (a real Short has a blurred backdrop): 34 false hits in 600 regular frames → 0.

**YouTube TV upsell (Jul 2026).** Promo phrases, or "youtube tv" plus a promo marker, press Back; never during a block.

**Music mode (Aug–Sep 2026).** Fire TV had no seed deep-link (added: ADB `VIEW` intent). The drift check lived in a branch that never ran, because d1 never says PLAYING on this device; it now runs on the audio-veto paths. An `H:MM:SS` runtime is positive evidence of a podcast or mix and steers after 3 cycles.

**Ad-drought clock carried across sessions (Dec 2026).** The music-mode drought check ("no ads for N min - steering to music seed") kept its reference from the previous session, so the first check of a new one read the 11 h overnight gap as a drought and replaced the opening seed 35 s in. `_activate` now restarts the clock. `tests/test_music_drift_longform.py::TestAdDrought::test_a_new_session_restarts_the_drought_clock`.

**Session stats never counted ads (Dec 2026).** `/api/autonomous` showed `ads_detected: 0` after three blocks: `record_ad_detected` / `record_ad_skipped` were never called. The detection loop now calls them through `Minus._note_autonomous` while a session is active. `tests/test_autonomous_ad_counters.py`.

**Playback ran on after the session (Dec 2026).** YouTube autoplay kept the session's music going for 78 minutes after the 14:00 end until the Fire TV slept, and the detectors with it. When a session ends on schedule, Minus presses Home, unless the session ended because the TV came on (then the remote is the viewer's) or the source is already asleep. `tests/test_autonomous_session_end.py`.

**Short video ages (Dec 2026).** YouTube now writes a tile's age as "7mo ago" or "4h ago" (215 reads in 14 days, against 11 of "3 years ago"), so a page of tiles wasn't seen as a browse screen. Two or more short ages on screen count as one; a single one can be a playing video's info line. `tests/test_autonomous_session_end.py`.

## Audio

**Watchdog restart loop (Apr 2026).** HDMI restore built a new pipeline while the old one held the ALSA device; restarts every 3 s. The watchdog now checks whether the device is actually running and cleans up first. A limit on restarts was tried and only hid the problem.

**Zombie pipeline after sleep (Apr 2026).** The audio thread died while health reported OK. Health checks that ALSA's `owner_pid` is alive. It is a thread id, so look under `/proc/<pid>/task/<tid>` too (the first version restarted audio every 15 s).

**A/V sync flush disabled (Apr 2026).** The 45-minute flush left `alsasink` closed and forced a restart, ~32 a day. Four fixes failed; it is off.

**Drift resync (Sep 2026).** Source and HDMI-TX audio clocks differ, so the sync queue creeps from 300 ms toward 500 ms. When drift ≥100 ms persists, the queue is drained in place (leaky, oldest first): no restart, no dropout. `MINUS_AUDIO_DRIFT_*`.

**Silent HDMI-TX after boot (Aug 2026).** Every signal was green but the TV was silent: the HDMI-TX driver programs audio at PCM prepare, and the PCM opened during link training. Audio is restarted once, 4 s after each display bring-up. *Check Audio* / *Restart Audio* are on the Home tab.

**Muted after a block (Aug 2026).** `hide()` unmuted only when the end animation finished, and three paths skipped it. It unmutes in the same locked section that clears `is_visible`.

**Blocked ad audible after reconnect (Oct 2026).** A rebuilt pipeline came up unmuted while `is_muted` stayed true. The volume element is built with the current mute state. `tests/test_audio_mute_survives_rebuild.py`.

**Wrong output after TV wake (Apr 2026).** The retry loop updates the audio playback device when the TV is on a different HDMI port.

**Measured A/V latency (Oct 2026).** The display path's latency is measured per frame instead of assumed (colour correction adds ~20 ms at 4K), and `AUDIO_PATH_MS` is −20.

## Video, display and HDMI

**60 fps (Jul 2026).** The pipeline capped at ~30. In the ustreamer fork: capture buffers were released late (pinning 4 of 5), and the CPU copied every frame out of uncached memory (~90 ms). Now buffers are released after encode, NV12 is imported zero-copy, and NV24/BGR24 are converted by RGA. Blocking and overlays fall back to the CPU path. On the display side the BSP's `SetPlane` already waits for vblank, so kmssink needs `skip-vsync=true`. 29 → 60 fps, latency 110 → 17 ms.

**Colour settings (Aug 2026).** Sliders did nothing: `videobalance` was built neutral and never re-applied. Saved values are baked into the pipeline, and `videobalance` is left out when neutral (it caps 4K at ~56 fps).

**MPP decoder stuck after a signal drop (Apr 2026).** After 3 failed pipeline restarts ustreamer is killed so MPP state is released.

**Recovery left the display dead (Apr 2026).** `_on_hdmi_restored` ignored a failed `start()` and never armed the retry loop. It does now.

**TV restart, no picture (Apr 2026).** The link reports connected but nothing is sent. A DPMS off/on cycle on every TV reconnect reinitialises the HDMI PHY.

**Display parked while the TV is off (Oct 2026).** Decoding 4K for nobody held the SoC at ~80 °C. After 60 s off the pipeline is torn down, and the retry loop rebuilds it when a TV appears. `tests/test_display_park.py`.

**TV on, Fire TV asleep (Dec 2026).** Turning the TV on doesn't wake a sleeping Fire TV, so the viewer got NO SIGNAL until they found its remote (2 min 16 s, twice). 6 s after the TV comes on, if there is still no input signal and the Fire TV / Google TV doesn't report itself awake, Minus sends Home, as autonomous mode does. `Minus._wake_source_after_tv_on`, `tests/test_tv_on_wake.py`.

**"Audio link DESYNC" when the TV was off (Dec 2026).** With no TV the HDMI jack reads off and the ELD is empty, which the sink-side audio check logged as a desync needing a TV power cycle (4 times). The check is skipped while no HDMI output is connected. `tests/test_hdmi_audio_link_tv_off.py`.

**Source wake in ~2 s (Dec 2026).** NO SIGNAL lingered ~20 s and the console showed between screens. The receiver is polled directly every 0.5 s, kmssinks pass `driver-name=rockchip` (saves 2.3 s each), fbcon is unbound so gaps are black, and restore does one rebuild. Video at 6.6 s. `tests/test_source_wake_fast.py`.

**Bus signal-watch FD leak (Apr 2026).** Failed NO SIGNAL pipelines leaked a descriptor each; the limit was hit in ~3 h.

**Retry-loop log spam (Aug 2026).** With no TV the loop ran `modetest` every 7 s (12,300 lines a day). A free sysfs read gates it.

**Overlay in the corner after the 2K switch (Dec 2026).** The overlay was laid out from ustreamer's 640×480 placeholder frame. Frame size comes from JPEG headers and is corrected on the fly. `tests/test_block_frame_size.py`.

## Memory and process lifecycle

**Unread bus messages, ~800 MB per source sleep (Oct 2026).** `alsasrc` warnings queued forever with no main loop. A Python sync handler leaks too (PyGObject 3.42), so a background thread drains each bus with `pop_filtered`. `tests/test_gst_bus_no_backlog.py`.

**Heap trim (Oct 2026).** The main process grew ~80 MB/h of freed-but-unreturned memory. `malloc_trim` runs every 5 minutes.

**Memory diagnostics (Sep 2026).** `/api/debug/memory` exists, but tracemalloc and object censuses starve audio on a live box. Use the external `/proc` sampler.

**Clean stop (Oct 2026).** The signal handler only sets a flag; `run()` stops on the main thread; the unit uses `KillMode=mixed`, `TimeoutStopSec=30`. Stop takes ~3.5 s. The updater writes the drop-in on existing boxes.

**`pkill ustreamer` (Oct 2026).** Matched nothing; an old instance could keep port 9090. `tests/test_ustreamer_kill.py`.

## Thermal

**Degraded mode (Aug 2026).** 4K passthrough rides the 85 °C trip and the display wobbled at 38–43 fps. When the kernel throttles (and the SoC is ≥78 °C) or the SoC reaches 83 °C for 15 s, the display is capped at a steady 30 fps (token bucket), blocking thresholds get stickier, and ustreamer encodes at 2K. Exit needs no throttling and ≤75 °C for 60 s. `tests/test_thermal.py`.

## Network and streaming devices

**Hotspot was a dead end (Aug 2026).** A 33 s Wi-Fi blip started the setup hotspot and nothing retried the saved network for 30 hours. A monitor-started hotspot now rescans every 2 minutes (backing off to 15) and reconnects, unless someone is using the portal. `tests/test_wifi_ap_recovery.py`.

**Wi-Fi profiles (Nov 2026).** The radio is matched by exact type, saved profiles retry forever, and get backup DNS. `tests/test_wifi_profile_defaults.py`.

**Roku stayed disconnected (Jul 2026).** After the Roku's nightly reboot the health check passed again but `connect()` was never called. The loop reconnects when the flag is down, rediscovers by serial number after a DHCP change, and saves the new IP. `tests/test_roku_reconnect.py`.

**Fire TV auth dialogs (2026).** The retry interval is 35 s, longer than the 30 s auth timeout, so dialogs don't stack on the TV.

## Overlay and web UI

**Debug switch (Apr, Dec 2026).** One setting, default off. On: detector names in the header, stats, the OCR trigger snippet, every technical panel. Off: `[ BLOCKING ADS ]`, three plain startup lines, and `.debug-only` elements hidden. `tests/test_simple_mode.py`.

**Photos stretched (May 2026).** Replacement photos are letterboxed before upload.

**Pause limit.** Up to 600 minutes.

## System, install and updates

**Power cut, black screen (Nov 2026).** The initramfs fsck stopped in a recovery shell. `fsck.repair=yes` is on the kernel command line.

**ustreamer log (Nov 2026).** Output goes to `/tmp/ustreamer.log`, trimmed past 2 MB; a failed start logs its last lines. The journal is capped at 200 MB.

**Security upgrades (Sep 2026).** `unattended-upgrades` applies Debian security updates only, never reboots, and blacklists everything the video path depends on (kernel, MPP, RGA, GStreamer, Mesa).

**Boot splash.** Plymouth stays up until Minus draws; `plymouth.ignore-serial-consoles` is needed or it draws nothing on HDMI.
