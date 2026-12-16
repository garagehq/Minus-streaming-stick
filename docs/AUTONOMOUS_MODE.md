# Autonomous Mode

Keeps YouTube playing unattended so Minus can collect ad-detection training data.

## Overview

Autonomous Mode keeps YouTube playing on streaming devices during scheduled hours so Minus can collect ad detection training data unattended. Device-agnostic design supports Fire TV, Roku, and Google TV. Uses d1 to understand screen state and take intelligent actions.

**How it works:**
1. **Schedule** — Configurable start/end hours (e.g., 22:00–06:00), or 24/7 mode
2. **OCR-based screen detection** — Before d1, checks OCR text for login/home screen keywords (d1 often misclassifies these static screens as "PLAYING")
3. **d1-guided keepalive** — Every 2 minutes, captures a frame and asks d1 to classify the screen state
4. **Roku ECP active app check** — Before d1, queries Roku's `/query/active-app` API to detect if YouTube exited or screensaver activated (more reliable than d1 for Roku)
5. **Frame-change + audio verification** — After d1 says "PLAYING", verifies with dHash frame comparison + audio flow check to catch paused videos d1 misclassifies
6. **Smart actions** — Based on combined signals, takes the minimum necessary action:

| Signal | Action | Command |
|--------|--------|---------|
| OCR: login screen keywords | Select account | `down` + `select` |
| OCR: home screen keywords + static | Select video | `down` + `select` |
| d1: PLAYING + frames changing | None | Video is fine |
| d1: PLAYING + static + no audio | Play | `play_pause` (paused video d1 missed) |
| d1: PLAYING + static + audio flowing | None | Music stream with static image (lo-fi) |
| d1: PAUSED + **audio flowing** | **None (audio veto)** | d1 misclassified — see *Autonomous Mode d1-Misclassification Traps* in [ENGINEERING_NOTES.md](ENGINEERING_NOTES.md) |
| d1: PAUSED + no audio | Play | `play_pause` key |
| d1: DIALOG | Dismiss | `back` (avoids selecting Sign in / toggling play_pause) |
| d1: MENU + **audio flowing** | **None (audio veto)** | Video is playing, refuses to interrupt — see [ENGINEERING_NOTES.md](ENGINEERING_NOTES.md) |
| d1: MENU + no audio + **player overlay visible** | **`play_pause`** | Paused video showing player overlay (Description/cc/Up next + `\d+:\d{2}`) → resume with play_pause (NOT `down+select`, would land on Sign in; NOT `back`, would exit). See [ENGINEERING_NOTES.md](ENGINEERING_NOTES.md). |
| d1: MENU + no audio + no overlay | Select video | `down` + `select` (real menu) |
| d1: SCREENSAVER | Wake + launch | `wakeup` + launch YouTube |
| Roku: screensaver overlay | Dismiss | `select` (wake from screensaver) |
| Roku: not on YouTube | Relaunch | `launch_app('youtube')` |

**Device-agnostic design:**
- `set_device_controller(controller, device_type)` accepts any controller
- Device type auto-detected from controller class name
- YouTube launch uses device-specific methods (Roku ECP `launch_app`, Android ADB intent)
- Skip command routes through active device controller

**Roku-specific features:**
- **Active app check** via ECP `/query/active-app` — definitively knows if YouTube is running
- **Screensaver detection** — checks for `<screensaver>` element in active-app response (Roku City screensaver overlays YouTube without closing it)
- **YouTube app ID**: 837

**OCR-based screen detection:**
d1 often misclassifies static YouTube screens (login, home) as "PLAYING". OCR keywords provide more reliable detection:

| Screen | Keywords | Action |
|--------|----------|--------|
| Login/account selection | `watch as guest`, `watchas guest`, `add a kid account`, `kid account`, `choose account`, `switch account` | `down` + `select` to choose account |
| Home/browse | `new to you`, `newtoyou`, `trending`, `subscriptions`, `library`, `views`, `year ago`, `month ago` | `down` + `select` to pick a video |

Login screen detection runs before d1 query. Home screen detection runs when d1 says "PLAYING" but frames are static.

**Frame-change verification (pause detection):**
- dHash (difference hash) compares two frames 3 seconds apart
- Hamming distance < 3 = truly static (paused or stuck)
- Audio flow check via ad_blocker's audio module (`0 <= last_buffer_age < 3s`) or ALSA `/proc/asound` status
- Note: `buffer_age = -1` means no audio ever received (not flowing), fixed to prevent false "audio flowing" detection
- Static frames + audio flowing = music stream (not paused) — prevents false play_pause
- Static frames + no audio = truly paused — sends play_pause after 2 consecutive checks

**d1 Screen Query Prompt:**
```
Look at this TV screen and classify it into exactly one category.
Answer with ONLY one of these words:
PLAYING, PAUSED, DIALOG, MENU, SCREENSAVER
```
This structured prompt returns in ~1.0s (vs 5-22s with descriptive prompts).

**Music mode (Aug 2026):** Settings → Autonomous Mode → *Music Videos* toggle (persisted `music_mode`, API `POST /api/autonomous/music-mode {"enabled": bool}`, surfaced in `GET /api/autonomous`). Steers playback toward music videos — they carry a far higher ad load on YouTube, so more ad training data per hour. Two mechanisms in `src/autonomous_mode.py`:
- **Seed deep-links on every (re)launch:** all recovery paths funnel through `_launch_youtube()`, which (when music mode is on) deep-links a rotating seed from `MUSIC_VIDEO_SEEDS` via Roku ECP `launch/837?contentId=<video id>` (`RokuController.launch_app_with_content`). YouTube autoplay then chains more music. Non-Roku controllers fall back to the plain launch. Round-robin rotation so one dead seed can't wedge the mode.
- **OCR drift steering (`_check_music_drift`):** in the verified-PLAYING branch, OCR text is scanned for `MUSIC_EVIDENCE_KEYWORDS` (vevo / official video / lyric / feat. / remix …). Cycles with <12 chars of text are neutral (titles only appear during overlays/end-cards), and text during an active ad block is ignored. After `_MUSIC_STEER_AFTER` (5) info-bearing misses, re-steer with the next seed. Toggling takes effect live — no service restart (verified with 12 Home-injection E2E cycles: 10 on → seed recovery 6-18s each, full rotation; live off → plain launch, no seeds; live on → seeds resume).

**Settings persistence:** `/home/radxa/.minus_autonomous_mode.json`
```json
{"enabled": true, "start_hour": 22, "end_hour": 6, "always_on": false, "music_mode": false}
```

**System settings:** `/home/radxa/.minus_system_settings.json`
```json
{"d1_preload": true}
```
d1 preload loads the model at startup before HDMI signal arrives (configurable in Settings tab).

**API endpoints:**
- `GET /api/autonomous` - Current status (active, schedule, stats, device_type, device_connected)
- `POST /api/autonomous/enable` / `disable` / `toggle`
- `POST /api/autonomous/start` - Start immediately (manual override)
- `POST /api/autonomous/schedule` - Set hours and always_on flag
- `GET /api/autonomous/logs` - Recent log entries
- `GET/POST /api/settings/d1-preload` - d1 preload toggle
- `GET/POST /api/settings/optimization` - Toggle block-duration falloff, HDMI reconnect grace, and greyscale preview. POST body: `{"key": "block_falloff"|"hdmi_reconnect_grace"|"greyscale_preview"|"block_requires_audio"|"block_only_with_sound", "enabled": true|false}`. Persisted to `~/.minus_system_settings.json`. Setting `greyscale_preview` here propagates to the running ad_blocker immediately via `/blocking/set?preview_grayscale=...` so the current block updates on the fly.
- `GET/POST /api/settings/replacement-modes` - Which content kinds the blocking overlay rolls into. POST body: `{"modes": ["vocab","fact","photos"]}`. Photos-only is allowed (the roll falls back to vocab at runtime if the photo pool is empty); only a fully-empty selection forces `vocab` back on. Persisted with the rest of system settings.
- `GET/POST /api/media/photos` - List all uploaded photos (GET) or upload a new one (POST multipart with `file` field). Server re-encodes to JPEG (max 1920px long edge, quality 85) under `~/.minus_media/photos/`. Count cap 200, size cap 200 MB (oldest evicted on add).
- `GET/DELETE /api/media/photos/<id>` - Download JPEG bytes inline (GET) or remove by id (DELETE). Id is sanitized to hex to prevent path traversal.

**Web UI:** Toggle button, schedule time selectors, 24/7 checkbox (auto-enables mode), stats display in Settings tab, d1 preload toggle.

**24h stability test results (Apr 10-11, 2026):**
- Memory: stable at ~1.65GB RSS, no leak (tested 21+ hours continuous)
- FD count: stable at ~35, no leak
- Autonomous actions: 10+ DIALOG dismissals, 6+ screensaver auto-dismissals, all successful
- Ads blocked: 15+ ad breaks (OCR+d1), all legitimate
- Audio-aware static detection: prevented 100+ false play_pause commands on lo-fi streams
- Audio restarts: 3 total (isolated, all self-recovered)
- Zero errors throughout
