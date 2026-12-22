# Ad Detection

How Minus decides that an ad is playing: the OCR, d1 and ASR signals, the rules that start and stop a block, and the training data it collects. The history behind each threshold is in [ENGINEERING_NOTES.md](ENGINEERING_NOTES.md); the audio signal has its own page, [ASR.md](ASR.md).

## Decision rules

**OCR (Primary - Authoritative, with triangulation safety net):**
- Triggers blocking after a brief dwell — `OCR_TRANSIENCE_MIN_FRAMES=2` consecutive OCR-matched frames (~500-1000ms penalty at OCR's ~500ms cadence). **Fast-fires on 1 frame (no dwell)** when ANY of: (a) the matched keyword is a *definitive ad-UI keyword* (`DEFINITIVE_AD_KEYWORD_NAMES` = `STRONG_AD_KEYWORD_NAMES` minus `sponsored`: `skip ad`/`skip ads`/`skip in`/`skip ad (fuzzy*)`/`video will play after ad`/`visit advertiser`/`ad X of Y`/`ad countdown`/`ad with timestamp(+cross-element)`); (b) d1 is asserting ad; (c) ASR confirms. Rationale: a single-frame OCR misread (movie billboard with "SKIP", actor holding a sign reading "Sponsored", caption containing 'BUY') shouldn't trigger blocking — but those artifact strings match **none** of the definitive keywords (which only ever appear inside an active ad overlay), so fast-firing them reintroduces no FP risk while cutting ~one OCR cycle (~0.8-1.5s) off the most common ad-break activation. `sponsored` is excluded from the definitive set (it legitimately appears on home/promo tiles and as show-content text) and keeps the 2-frame dwell, as do weak keywords. Real ad UIs keep the keyword visible continuously, so 2 consecutive frames is trivially cleared. env-overridable: `MINUS_OCR_TRANSIENCE_MIN_FRAMES`. See *Definitive-keyword single-frame fast-fire* in [ENGINEERING_NOTES.md](ENGINEERING_NOTES.md).
- Stops blocking after **2 consecutive no-ads** (`OCR_STOP_THRESHOLD=2`, was 4 — tuned via `tests/block_latency_harness.py`)
- **Authoritative for stopping** when OCR triggered the block — UNLESS the triangulation veto fires (see below).
- Tracks `last_ocr_ad_time` for d1 context
- Handles common OCR misreads in ad timestamps (see below)

**Triangulation veto (OCR ↔ d1 ↔ ASR cross-check):** an OCR-source (or "both"-source) block is force-stopped when ALL of these hold for ≥`OCR_TRIANGULATION_MIN_BLOCK_S` (4s) into the block:
- d1 sliding-window agreement says **≥80% no-ad** over ≥`d1_min_decisions` decisions (`OCR_TRIANGULATION_D1_NOAD_RATIO`)
- ASR `verdict() == 'veto'` — clear show dialog with no marketing markers in the rolling window
- OCR is **NOT** sustained — `ocr_ad_detection_count < OCR_TRUSTED_DWELL_FRAMES` (3). Sustained OCR overpowers the veto: a continuously-visible "Skip in 15" or "Ad 2 of 3" UI is ground truth, transient d1/ASR noise cannot override it.

Motivating case: OCR matches an ad keyword that's actually a TV-show artifact — a billboard with "SKIP" in a movie, a news ticker passing through "BUY", a movie title containing the word "Sponsored", a paused-on-pause-screen tile. The transience guard catches the 1-frame version; this veto catches the 2-4-frame version when d1 (seeing a regular show frame) and ASR (hearing actor dialogue) both clearly disagree. env-overridable: `MINUS_OCR_TRIANGULATION_MIN_BLOCK_S`, `MINUS_OCR_TRIANGULATION_D1_NOAD_RATIO`, `MINUS_OCR_TRUSTED_DWELL_FRAMES`.

**d1 (Secondary - Anti-Waffle Protected):**
- Uses sliding window of last **8 seconds** of d1 decisions (`d1_history_window`). **Why 8s, not 45s:** a long window keeps stale *content* (no-ad) votes that mathematically prevent a d1-alone ad from ever reaching the start-agreement ratio until they age out — measured d1-only detect was ~38s with 81% of d1-only ads missed. 8s collapses that to ~6-7s with ~0 misses and 0 phantom blocks (found by simulation sweeps for the earlier model, kept for d1). Stop responsiveness is governed by the consecutive counter, not the window, so shrinking it has no recovery downside.
- Only triggers blocking alone if **90%+ effective agreement** (`d1_start_agreement` 80% + `d1_hysteresis_boost` 10%) — hardened from 80% after real mid-Netflix-show false d1-only triggers
- Hysteresis: capped at 95% via `d1_start_threshold_cap` so a few stragglers can't block forever
- Minimum **5 decisions** in window before d1 can act (`d1_min_decisions`; hardened from 3 — ~5s of sustained ad-agreement, not a ~3s transient burst)
- 8-second cooldown after state changes prevents rapid flip-flopping (`d1_min_state_duration`)
- **Sliding window only for starting** - stopping uses simple consecutive count (`D1_STOP_THRESHOLD=2`)

**Sliding Window Parameters:**
| Parameter | Value | Purpose |
|-----------|-------|---------|
| `d1_history_window` | 8s | How far back to look at d1 decisions (was 45s: stale content votes kept d1-alone ads from ever reaching the start ratio) |
| `d1_min_decisions` | 3 | Min decisions before d1-only acts |
| `d1_start_agreement` | 70% | d1-only start agreement (+10% hysteresis = **80% effective**) |
| `d1_hysteresis_boost` | 10% | Extra agreement needed to change state |
| `d1_start_threshold_cap` | 95% | Maximum effective start threshold (so hysteresis can't make it unreachable) |
| `d1_min_state_duration` | 8s | Cooldown after d1 state change |
| `D1_STOP_THRESHOLD` | 2 | Consecutive no-ad votes for fast-stop path |

**Frame cadence (experimental, off by default; live content only, `src/cadence.py`):** live TV is made at 30 or 60 fps, and most ads dropped into it are film-rate (24 fps). The streaming device sends one fixed output mode, so the difference shows up only as repeated pictures. ustreamer compares every capture with the one before it, ahead of any overlay (`GET /cadence`), and Minus classifies the last 2 s once a second.
- A break is film-rate (or ~18 fps) windows spanning 4 s (`FILM_CONFIRM_S`) after at least 90 s of live-rate video (`LIVE_BASELINE_S`). Film rate alone is a movie and means nothing.
- It ends after 3 s of live-rate video, 10 s of still screen (a menu or a pause, which also clears the baseline), or 360 s (then it is a film-rate programme).
- A break alone doesn't start a block: news airs film-rate footage too. The channel's steady on-screen words (score bug, logo, lower third: in at least half of OCR's reads over the 30 s before) must have left the screen as well (`ChannelGraphics`). With no steady words known, the cadence can't start one.
- It then starts a block nothing else saw (source `cadence`), behind the same sound, home-screen, static and grace gates as a d1-alone start.
- It holds a block that OCR or d1 would end while the break is still on, until the channel's graphics are back. `MAX_BLOCKING_DURATION` still applies.
- No signal from on-demand video, whose ads run at the show's own rate, nor from 30 fps ads. At the default 30 fps capture, 60 and 30 fps look the same.
- Needs an ustreamer with `/cadence`; without it the signal stays off. NV12 and NV24 sources only. With no TV attached nothing reads the stream, so there are too few captures to measure.
- **Known false block:** changing channel straight from live TV to a film looks exactly like a break (film rate starts, the score bug goes), and the film is blocked. Going through a menu for 10 s, or another app, is safe.
- Setting `cadence_detection` (default off, read at start). Live state: `cadence` in `/api/status`.

**Transition Frame Detection:**
When blocking is active, black/solid-color frames are detected as transitions between ads and held in blocking state to prevent premature unblocking and re-blocking flicker. The `_is_transition_frame()` method analyzes:
- Mean brightness < 30 with low std deviation → black screen
- Low std deviation across frame → solid color
- >95% pixels within 20 values of median → uniform/static

**Transition-hold time cap (`_transition_hold_active`, `TRANSITION_HOLD_MAX_SECONDS`=3s, env `MINUS_TRANSITION_HOLD_MAX`):** the hold is only meant to bridge a *brief* (≤~2s) black/solid gap *between* ads. A dark/low-detail lofi music video (very common in autonomous YouTube, e.g. "WYS | Comforting You") reads as "uniform" *indefinitely*, so an uncapped hold froze `ocr_no_ad_count` / `d1_no_ad_count` and a block never recovered — observed: a 46.9s d1-source block held ~10s of benign content after the ad ended while d1 was firmly NO-AD. The hold is now capped: after `TRANSITION_HOLD_MAX_SECONDS` of *continuous* transition frames the no-ad counters resume so the block stops. Shared by the OCR and d1 loops; the timer resets on any non-transition or ad frame (so each real inter-ad gap gets a fresh full window). A true >3s black gap (rare) at worst causes a brief flicker — far better than multi-second false holds on uniform content.

**Starting Blocking:**
1. OCR detects ad → blocking starts immediately (unless home screen detected)
2. d1 detects ad (no OCR) → needs 80%+ agreement in sliding window (4+ decisions)
3. d1 with recent OCR → trusted, triggers blocking
4. Home screen detection suppresses both OCR and d1 blocking on streaming interfaces

**Stopping Blocking:**
1. **If OCR triggered alone** (source=ocr): OCR says stop (`OCR_STOP_THRESHOLD=2` no-ads) → ends (~1s). d1 dissent must NOT stop early here (OCR is authoritative). **Triangulation veto override:** if d1 agrees no-ad (≥80%) AND ASR=veto AND OCR dwell < `OCR_TRUSTED_DWELL_FRAMES` AND block ≥4s old, force-stop early — catches OCR FPs on TV-show artifacts.
2. **If BOTH triggered** (source=both): stop on whichever clears first — `ocr_says_stop OR d1_says_stop` (2 consecutive no-ad). Both detected the ad, so either clearing is a correct "ad ended" signal; this decouples recovery from slow OCR snapshot capture (~2.5s/frame headless) so recovery is ~1s instead of ~3s. The triangulation veto also applies here for the rare case where OCR+d1 briefly agreed on an artifact then both flipped.
3. **If d1 triggered alone** (source=d1): d1 says stop (`D1_STOP_THRESHOLD=2` no-ads) → ends (~1-2s); 90s d1-only safeguard.
4. **Universal cap:** any source, `MAX_BLOCKING_DURATION` (150s, env `MINUS_MAX_BLOCKING_DURATION`) force-stops and clears all detection state — bounds the worst-case static-weak-keyword false positive. **Frozen-stream guard:** when the cap fires it sets `_safeguard_freeze_active` + snapshots the frozen OCR text (`_safeguard_freeze_text`), which suppresses *re-blocking* until the OCR text **meaningfully changes** (difflib ratio <0.7 vs the snapshot). This handles the upstream stream freezing on an ad frame (observed: stuck on "Sponsored…31 Skip in", countdown frozen, OCR byte-identical for 150s → it's a genuine ad frame so OCR+d1 correctly keep flagging it and `skip in` correctly disables static-suppression, but capping then immediately re-blocking the *same frozen frame* produced a 150s→150s churn). **Note:** the first implementation cleared on pixel `is_scene_changed()` and failed — a frozen stream still pixel-jitters (buffering spinner / compression noise) so scene-change tripped ~1s after the cap and the churn continued; the reliable "stream resumed" signal is the OCR *text* changing. A real long ad pod is unaffected (its text changes, clearing within a cycle); a stuck source keeps ~identical text → stays suppressed so autonomous mode can recover it. **Early frozen-stream detection (`FROZEN_EARLY_SECONDS`=30s, env `MINUS_FROZEN_EARLY_SECONDS`):** the 150s cap bounds a freeze but a single ~150s hold still violates the zero-multi-minute-holds goal and recurred ~daily. The OCR loop tracks text stability (`_ocr_text_frozen_for`: seconds the normalised OCR text has been unchanged, difflib >0.93, non-empty only); when a block has been active with frozen OCR text for ≥30s, the SAME proven force-stop+freeze path fires early (only the trigger time is new — reuses `_norm_alnum`/difflib/`_safeguard_freeze_*`). A real skippable ad's "Skip in N" countdown decrements every ≤3s so its text never stays identical 30s; bumpers end well before 30s — so real ads don't trip it. Worst-case rare ≥30s fully-static-text no-countdown ad unblocks at 30s (vs 150s), an acceptable trade for eliminating the multi-minute hold.
5. d1 history cleared on stop → prevents immediate re-trigger
6. d1 stop uses simple consecutive count, NOT sliding window (for responsiveness)

**Why This Design:**
- d1 sliding window prevents erratic false-positive blocking when acting alone
- OCR is authoritative for stopping OCR-triggered blocks (fast unblock)
- d1-triggered blocks require d1 to confirm ad ended (since OCR never saw it)
- Clearing d1 history on stop prevents "waffle memory" from causing re-triggers
- d1 stopping uses simple consecutive count (not sliding window) for responsiveness

**Anti-flicker:**
- Minimum blocking duration starts at 3.0s (`MIN_BLOCKING_DURATION_BASE`) and falls off by `MIN_BLOCKING_DURATION_STEP` (0.5s) on each consecutive ad: 3.0 → 2.5 → 2.0 → 1.5 → 1.0s. Floor is 1.0s for OCR-only, 1.5s for OCR+d1 both agreeing, and **0.5s for d1-only** (`MIN_BLOCKING_DURATION_FLOOR_D1`, applied regardless of the falloff toggle) so the rare residual false d1-only block clears the instant d1 flips to no-ad (~1-2s) instead of being held the 3.0s base. Counter resets after `MIN_DURATION_RESET_GAP` (30s) without a block. Toggleable via Settings → Blocking Optimizations → *Block-duration Falloff*.
- d1 history cleared on stop prevents false re-triggers
- Transition frame detection holds blocking through black screens between ads
- After TV reconnect, ad blocking is suppressed for `HDMI_RECONNECT_GRACE_SECONDS` (90s) so the user can navigate without overlays jumping in. The health monitor calls `Minus.notify_hdmi_reconnect()` when it sees the HDMI-TX link return. Toggleable via Settings → Blocking Optimizations → *HDMI Reconnect Grace*.

**Static Screen Suppression:**
- Prevents blocking on paused video screens (Netflix/YouTube show ads when paused)
- After 2.5s of static screen (`STATIC_TIME_THRESHOLD`), blocking is suppressed
- When video resumes, 0.5s cooldown (`DYNAMIC_COOLDOWN`) before re-enabling blocking
- Detection state (OCR/d1) cleared on cooldown complete to prevent false positives
- Static ad screenshots saved to `screenshots/static/` for analysis
- **Strong-ad-signal override (`STRONG_AD_KEYWORD_NAMES`):** suppression refuses to activate, and force-clears mid-suppression, when OCR has matched a strong keyword within the last `STRONG_AD_HOLD_SECONDS` (5s). Strong keywords: `skip ad` / `skip ads` / `skip in` / `skip ad (fuzzy*)` / `video will play after ad` / `visit advertiser` / `visitadvertiser` / `ad X of Y` / `ad countdown` / `ad with timestamp` / `ad with timestamp (cross-element)` / **`sponsored`** (promoted to STRONG 2026-05 per product decision — see *Sponsored promoted to strong* in [ENGINEERING_NOTES.md](ENGINEERING_NOTES.md); bounded against static-promo holds by FROZEN_EARLY/MAX caps + home-screen detection). `Learn more` / `Shop now` / `Buy now` stay weak — those legitimately appear on home screens / paused-on-ad tiles.
- **Weak-keyword-only OCR suppression (detection layer, not just static):** if *every* matched keyword is in `WEAK_AD_KEYWORD_NAMES` (`learn more`, `shop now` (+fuzzy), `buy now`, `sign up` — `sponsored` was removed when promoted to STRONG) and no `STRONG_AD_KEYWORD` was seen within `STRONG_AD_HOLD_SECONDS`, the frame is suppressed AND routed into no-ad accounting so it neither starts nor sustains a block, and an active block decays. Replaced the old `_hdmi_audio_present()` discriminator (home/promo screens carry audio → it failed, holding a 591s block on a static "Sponsored · Peel to collect" promo). Originally a bare-`'sponsored'`-only check; **generalised to the full weak set** after a 150s d1+OCR hold on a static "Learn more · Sponsored" promo — the keyword *pair* evaded the sponsored-only test (each weak keyword alone is suppressed but two together wasn't). Real video ads always also surface a strong keyword within the hold window, and d1 independently catches genuine ad video, so OCR can stay strict.

**OCR Timestamp Pattern Handling:**
OCR frequently misreads characters in ad timestamps. The detection handles these common confusions:

| Intended | OCR Misreads | Example |
|----------|--------------|---------|
| `0` (zero) | `o`, `O` | "Ad0:30" → "Ado:30", "AdO:30" |
| `1` (one) | `l`, `L`, `I`, `i` | "Ad1:30" → "Adl:30", "AdI:30" |
| `:` (colon) | `;`, `.` | "Ad0:30" → "Ad0;30", "Ad0.30" |

Combined misreads are also handled (e.g., "Adl;lo" for "Ad1:10"). The timestamp pattern matches:
- Standard: `Ad 0:30`, `Ad0:30`, `Ad1:45`
- Zero misreads: `Ado:30`, `Ad0:3o`, `Ado:oo`, `Ado:o5` (zeros misread on both sides of the colon)
- One misreads: `Adl:30`, `Ad1:l5`, `Adl:lo`
- Separator misreads: `Ad0;30`, `Ad0.30`, `Ado;3o`

The pattern lives in one place: `PaddleOCR.check_ad_keywords` in `src/ocr.py`. `OCRProcess` (what production calls) delegates to it. There used to be a second copy in `src/ocr_worker.py` that drifted stale twice; see *OCR worker keyword-pattern drift* in [ENGINEERING_NOTES.md](ENGINEERING_NOTES.md).

**Ad-keyword policy:**
- Bare `Ad` / `Ads` at a word boundary is a match. Past false positives from words like `Loading`, `reading`, `Adobe` are handled via the word-boundary regex (`\bad\b` / `\bads\b`) and the `AD_EXCLUSIONS` list — bare `Ad` inside a longer word will not match.
- The ad-label words (`ad`, `ads`, `advertisement`, `anuncio`, `publicidad`) count as the label only in an element of 4 words or fewer, cased `Ad` or `AD`. Anywhere else (a subtitle, a lyric, a page, OCR noise) the match is `ad word in text`.
- The countdown is `Ad`/`AD` + 1-2 digits. Spaced ("Ad 28") it is `ad countdown`, a strong keyword; unspaced ("AD10") it is `ad countdown (unspaced)`.
- `ad`, `ads`, `ad word in text` and `ad countdown (unspaced)` are `BARE_AD_KEYWORD_NAMES`: a frame with only these blocks when d1 agrees, ASR `confirms_strongly()` (see [ASR.md](ASR.md)), or a strong keyword was read in the last 5 s.
- Hulu draws "Ad" and its timer ("0:27") as separate elements. On a screen of 10 elements or fewer, an element that is exactly `Ad`/`AD` plus a timer element is `ad with timestamp (cross-element)`, a strong keyword.
- `Visit advertiser` (YouTube pre-roll CTA) is treated as an exact ad keyword.

**Fuzzy "Skip Intro" exclusion:**
Streaming UIs render a `Skip Intro` button that OCR sometimes reads as `Sk1p Intro`, `Skip 1ntro`, `Sk1p 1ntro`, `Sk1p1ntro`, etc. (`i` ↔ `1` ↔ `l` ↔ `I` swaps). A compiled regex `s[kK][i1lI]p\s*[i1lI]ntro` (in `src/ocr.py` as `SKIP_INTRO_FUZZY_RE` and mirrored in `src/ocr_worker.py`) covers all permutations. It's applied as part of the exclusion gate at the top of the per-text and cross-element matching paths, before either exact-keyword or word-boundary detection runs — important because `skip in` (inside `AD_KEYWORDS_EXACT`) is a substring of `skip intro` and would otherwise match first.

`Skip Ad` is **not** excluded — it still triggers ad detection (via the `skip ad` exact keyword) and is independently recognized as a skip button by `src/skip_detection.py`, so Minus will press it to dismiss the ad.

## d1 Decision Model

**d1** = the model **Minus v0.3** (`minus-v0.3`, Hugging Face `garagehq/Minus-v0.3`, subfolder
`rknn/`): Liquid's **d1-omni-600M** fine-tuned for Minus, run as three fp16
RKNN graphs on **RK3588 NPU core 2** (`src/d1_decider.py`). Chosen by `models/d1_model.json`
(name, local dir, input size, the three files pinned by sha256); `config.D1_MODEL_NAME` is
the directory's name, `minus-v0.3` (logs, loading overlay). "d1" stays the engine's name in logs,
the web UI and blocking labels (as "VLM" was for v0.1/v0.2). Replaced minus-v0.2 (LFM2.5-VL-450M on an
Axera AX-M1 card) on 2026-11-28; nothing in Minus loads the Axera runtime any more.

- **What d1 is.** A decision model, not a chat model: an LFM2.5-encoder trunk (bidirectional)
  reads the SigLIP2 vision prefix and a fixed question, and a small decision head scores the
  answer options. No tokens are generated, so latency is near-constant.
- **Two questions, baked into the graphs** (the question text, mask and RoPE are constants):
  `decide_ad_fp16.rknn` → logits `(no, yes)`; `decide_screen_fp16.rknn` → logits over
  `PLAYING / PAUSED / DIALOG / MENU / SCREENSAVER`. `vision_fp16.rknn` runs once per call and
  feeds either. Each decision graph carries its own copy of the trunk (1.1 / 1.4 GB).
- `detect_ad(path)` → `(is_ad, "Yes (p=…)", elapsed, confidence)`: `p_yes = softmax(logits)[1]`,
  `is_ad = p_yes > MINUS_D1_AD_THRESHOLD` (0.5); confidence is `p_yes` or `1 - p_yes`, feeding
  the confidence-weighted sliding window directly.
- `query_image(path, prompt)` → `(class, elapsed)`: argmax over the five screen classes. The
  prompt is ignored (d1's screen question is fixed in the graph); `SCREEN_QUERY_PROMPT` is
  only logged.
- **Preprocessing** (`d1_decider.patches`, matches d1's own for a square frame): squash the
  frame to 320×320 (bilinear, no aspect correction: the fine-tune was on squashed frames),
  scale to [-1, 1], cut into 16×16 patches in (row, column, channel) order → `(1, 400, 768)`.
- **Accuracy** (PyTorch; NPU gives the same yes/no on 40/40 frames, max p difference 0.04):
  800-image holdout **98.6%** (v0.2 99.1%), screen check **93.8%** on 193 frames (v0.2 95.9%),
  Nov 2026 test set (3,185 frames where box label and v0.2 agree) **99.65%**. Other builds:
  256×256 98.4% at 0.55s, 384×384 98.75% at 1.5s, 512×512 98.9% at 2.7s.
- **Latency** on core 2: vision ~320ms + decision ~450ms = **~0.8s**, unchanged with OCR (core 0)
  and ASR (core 1) busy. Splitting one call over 3 cores gave nothing; plain int8 broke the
  decision graph.
- **Memory:** the NPU has no RAM of its own, so the weights (2.7 GB) are host RAM, mapped for
  the NPU (shows as RssShmem). rknnlite also keeps each `.rknn` file in `RKNNLite.rknn_data`
  after `init_runtime`; `load_model` drops it (2.7 GB of duplicate RAM; outputs bit-identical).
  The worker sits at ~2.9 GB RSS, Minus at ~4.6 GB overall: an 8 GB board is the minimum.
- **Missing files:** Minus starts d1 only if `d1_decider.model_present()`; otherwise d1 is
  reported off (boot screen "d1  no model files", webui "d1: Off") and Minus runs OCR-only.
- **Published** as `garagehq/Minus-v0.3` (public; `rknn/` = the three graphs the box
  downloads, plus the full transformers checkpoint, model card and `conversion/` scripts).
  `install.sh` / `tools/minus_update.py --install-model` / Settings → Minus Updates download
  `rknn/` into `/home/radxa/d1_models/minus-v0.3/` and verify it by sha256 (a hand-copied
  install is hashed once, then the `.minus_model.json` marker is trusted). Keep anything but
  the three graphs out of `rknn/`: every file there is part of the model the box installs.
- Training, export and conversion live in the training repo (`/mnt/sandbox-ssd/d1-ads/` on the
  Thor: `train_d1_ads.py`, `export_d1_onnx.py`, `to_rknn.py`; rknn-toolkit2 2.3.2, target rk3588, fp16).

On-disk layout:
```
/home/radxa/d1_models/minus-v0.3/
├── vision_fp16.rknn          # (1, 400, 768) patches → (1, 100, 1024) vision prefix   196 MB
├── decide_ad_fp16.rknn       # prefix → (no, yes) logits                              1.1 GB
└── decide_screen_fp16.rknn   # prefix → 5 screen-class logits                         1.4 GB
```

**Process-based architecture (`src/decider_worker.py`, `DeciderProcess`):**
- d1 runs in a separate process for hard timeout capability ('spawn' start method)
- **Soft/Hard timeout strategy** to avoid unnecessary restarts:
  - Soft timeout (3.0s): Returns immediately with "TIMEOUT", but worker keeps running
  - Hard timeout (4.0s): Only kills worker if inference is truly stuck
  - Restart threshold: 3 consecutive soft timeouts trigger a hard kill
  - Late responses are drained on next request and counters reset
- 4 warmup inferences at startup with varied content (noise, gradients, edges, mixed)
- Keepalive inference every 20s during idle to prevent NPU cold-start
- Concurrent callers (detection loop calling `detect_ad`, autonomous mode calling
  `query_image`) are serialized by `DeciderProcess._call_lock` so they cannot cross
  responses on the shared queue. See *Decider cross-thread race* in [ENGINEERING_NOTES.md](ENGINEERING_NOTES.md).

### Latency-based auto-recovery

`DeciderProcess` keeps a rolling window of the last 10 successful latencies and, if
`P95 > 3.0s` (~4× d1's healthy 0.8s), restarts the worker; if it is still slow within 180s,
a deep restart (8s NPU-release backoff). 60s cooldown prevents thrashing. The window and
recoveries surface on `/api/health` at `subsystems.d1.latency`. (Built for the Axera VLM's
"NPU drift" to 15s; d1 has not shown it.) NPU load per core: `sudo cat /sys/kernel/debug/rknpu/load`.

## Training data collection

Minus automatically collects training data for future d1 improvements, organized by type:

**Screenshot directories:**
- `screenshots/ads/` - OCR-detected ads
- `screenshots/non_ads/` - User paused = false positives. **d1-only blocks** save the *d1-triggering frame* (the last `is_ad=True` frame cached by the dispatch loop), not the current frame at pause time — see *User-Pause Feedback Loop for d1 Misclassifications* below. OCR-only and OCR+d1-both blocks save the current frame (unchanged behaviour).
- `screenshots/d1_spastic/` - d1 uncertainty cases (detected 2-5x then changed)
- `screenshots/static/` - Static screen suppression

**User-Pause Feedback Loop for d1 Misclassifications:**

When the user pauses ad blocking *during a d1-only block* (`blocking_source == "d1"`), Minus reads that as an explicit "this isn't actually an ad" signal and reacts with two coordinated actions:

1. **Save the trigger frame as training data.** The d1 dispatch loop caches the most recent frame that produced an `is_ad=True` verdict (`last_d1_ad_frame`, cleared when a block ends). On pause-during-d1-block, that cached frame goes to `screenshots/non_ads/`. The current frame is *not* used because by the time the user clicks pause the underlying video may have advanced past the misclassified moment — the trigger frame is what d1 actually got wrong.
2. **5-min d1 cooldown** (`D1_FALSE_POSITIVE_COOLDOWN = 300s`). The d1 dispatch loop skips inference entirely while paused, so the same misclassified content can't immediately re-trigger if the user clicks Resume before the cooldown expires. OCR keeps running normally — the cooldown is d1-only. The general blocking-paused timer is independent of this and uses the duration the user picked (1/2/5/10 min).

Scope is strict: only `blocking_source == "d1"` triggers the feedback path. `"ocr"` (OCR detected alone) and `"both"` (OCR + d1 agreed) fall through to the existing "save current frame, no d1 cooldown" behaviour — those aren't d1-alone misclassifications. Window is the entire block: works at any point from start to end of a d1-only block.

Falls back to the current frame if no d1-AD frame was cached (defensive — would require a block to fire without any `is_ad=True` verdict in the dispatch loop, which shouldn't happen in practice but is logged at WARN if it does).

`/api/status` exposes `d1_user_paused` and `d1_user_pause_remaining` so the UI can surface the cooldown state. See `tests/test_recent_features.py::TestD1FalsePositiveFeedback` for the 9 unit tests covering trigger-frame save, cooldown duration, d1 state clearing, source-scope guards, accessor edge cases, and the missing-frame fallback.

**Screenshot Quality Filtering (all categories):**

Every save goes through `_should_save()` which applies three layers of filtering:

| Layer | What it catches | Threshold |
|-------|----------------|-----------|
| Rate limiting | Rapid-fire saves | 5s minimum between saves per category |
| Blank rejection | Black/solid-color frames | Mean brightness < 15 or std dev < 10 |
| dHash dedup | Near-duplicate frames | Hamming distance < 10 bits (~85% similar) |

**dHash (Difference Hash):**
- Resize frame to 9x8 grayscale, compare adjacent pixels → 64-bit hash
- Two frames of the same ad with slightly different timestamps: hamming distance ~1-5
- A genuinely different scene: hamming distance ~20-30
- Keeps last 200 hashes per category for rolling dedup window

**Screenshot Review System (Tinder-style):**

The web UI includes a swipe-based review system for classifying screenshots:
- Each screenshot tab (Ads, Non-Ads, d1 Spastic, Static) has a 👀 review button
- Opens a full-screen modal with a 3-card visual stack
- **Swipe right** (or arrow key) = approve / classify as ad
- **Swipe left** (or arrow key) = reclassify / classify as not ad
- **Undo** (Ctrl+Z or button) reverses the last action
- Progress tracked in `/home/radxa/.minus_reviewed_screenshots.json` — shows oldest unreviewed first

| Category | Swipe Right | Swipe Left |
|----------|-------------|------------|
| Ads | Approved (correct) | Move to Non-Ads |
| Non-Ads | Approved (correct) | Move to Ads |
| d1 Spastic | Move to Ads | Move to Non-Ads |
| Static | Move to Ads | Move to Non-Ads |

**Review API:**
- `GET /api/screenshots/review/<category>` - Unreviewed items, oldest first
- `POST /api/screenshots/approve` - Mark as correctly labeled
- `POST /api/screenshots/classify` - Move between categories
- `POST /api/screenshots/undo` - Undo last action
