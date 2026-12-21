# Minus - Visual Design Guide

## Design Philosophy

**Theme:** a paper terminal. Warm off-white paper, ink text, monospace type, a faint graph-paper grid. It should feel like a well-made instrument, not a hacker movie: welcoming first, technical on closer look.

**What carries the "terminal" feel:** the typefaces (VT323 for display, IBM Plex Mono for everything else), uppercase tracked headings, the blinking cursor after the logo, and the grid. Not neon, not glow.

**The TV stays dark.** The boot splash, INITIALIZING, NO SIGNAL and the blocking overlay keep their black background: a full white screen in a dark room is unpleasant, and NO SIGNAL has to be kind to OLEDs.

## Color Palette

### Light (default)

| Color | Hex | Usage |
|-------|-----|-------|
| **Paper** | `#f6f4ef` | Page background |
| **Card** | `#ffffff` | Sections |
| **Inset** | `#fbfaf7`, `#ebe8e1` | Nested elements, inputs, slider tracks |
| **Ink** | `#1d1d1f` | Text, headings, the active tab |
| **Text Secondary** | `#6b6a66` | Labels |
| **Text Muted** | `#9c9a94` | Help text, timestamps |
| **Border** | `#e7e3da` / `#d3cec3` | Hairlines / hover |

Cards have 12 px corners and a soft shadow; buttons and inputs 8 px. No glows or text shadows.

### State colours (shared with the LED strip)

One set of colours means the same thing on the box's LED strip, in the header strip of the web UI, and on the status card, footer and live-picture frame. They are CSS variables (`--st-*`) in `src/static/style.css`.

| State | Light | Dark | LED strip | Motion |
|-------|-------|------|-----------|--------|
| Watching (`idle`) | `#1f9d57` | `#00ff41` | green | solid |
| Blocking | `#e5484d` | `#ff0040` | red | an eye gliding end to end |
| Paused | `#d99a00` | `#ffcc00` | yellow | two bars, a pause sign |
| No signal | `#e8850c` | `#f5a623` | amber | slow breathing |
| Autonomous | `#2f6fed` | `#4c8dff` | blue | slow breathing |
| Wi-Fi setup | `#0e9fb5` | `#22d3ee` | cyan | ripple from the centre |
| Updating | `#8457e8` | `#a855f7` | purple | bar filling left to right |
| Starting | `#8e8c86` | `#e0e0e0` | white | comet |
| Error | `#e5484d` | `#ff0040` | red | fast blink |

Green is also the general accent (toggles, primary buttons). Red is otherwise reserved for the logo's cursor and destructive actions. The Wi-Fi setup page uses cyan as its accent for the same reason.

**The header strip.** Eight dots in the header mirror the strip on the box: same state, same colour, same animation (`.led-strip` in `style.css`; the renderers it copies are in `src/status_led_controller.py`). It shows the box's state even when the real LEDs are dark because the TV is off.

### Dark (optional)

The original black terminal theme is kept behind the sun/moon button in the header: black background, matrix green `#00ff41`, red `#ff0040`, square corners, scanlines. The choice is saved in the browser (`localStorage.theme`).

The log viewer stays dark in both themes.

### Names shown to people

The three detectors are shown as **Text** (OCR), **Sound** (ASR) and **Vision** (d1), for example `Blocking (Text + Vision + Sound)`. Code, API keys and logs keep `ocr` / `asr` / `d1`.

## Typography

### Fonts

| Font | Usage |
|------|-------|
| **VT323** | Logo, section titles, buttons, badges - Terminal/retro display font |
| **IBM Plex Mono** | Body text, data values, logs - Readable monospace |
| **DejaVu Sans Bold** | TV overlay vocabulary text - Clear, readable at distance |
| **DejaVu Sans Mono** | TV overlay stats - Monospace for alignment |

### Text Hierarchy

- **Logo "MINUS"**: VT323, 2.5-3rem, white-to-red gradient, blinking cursor
- **Section Headers**: VT323, 1.5rem, uppercase, white, letter-spacing 0.1em
- **Tab Navigation**: VT323, 1.1rem, uppercase
- **Body Text**: IBM Plex Mono, 14px, light gray
- **Labels**: IBM Plex Mono, 0.8rem, uppercase, muted
- **Data Values**: VT323, 1.3rem, accent colors with glow

## Visual Effects

### Glows & Shadows (Dark Mode)
- Active elements: `box-shadow: 0 0 15px rgba(color, 0.3)`
- Text glow: `text-shadow: 0 0 8px rgba(color, 0.4)`
- Blocking state: Red glow on borders and background

### Light Mode Adjustments
- Text glows disabled for cleaner appearance
- Subtle drop shadows instead of glow effects
- Grid pattern uses darker green: `rgba(0, 170, 46, 0.05)`
- Scanline overlay disabled (opacity: 0)

### Animations
- **Cursor blink**: 1s step-end infinite (logo cursor)
- **Pulse**: 1s infinite opacity (status indicators)
- **Glow pulse**: 2s infinite (connected status)
- **Blocking pulse**: 1s infinite background color shift
- **Theme transition**: 0.3s ease for smooth mode switching

### Background
- **Dark mode**: Pure black with subtle matrix grid pattern
  - Grid: 20px spacing, `rgba(0, 255, 65, 0.03)` lines
  - Scanline overlay: 30% opacity horizontal lines
- **Light mode**: Off-white with subtle green grid
  - Grid: 20px spacing, `rgba(0, 170, 46, 0.05)` lines
  - No scanline overlay

## Component Styling

### Buttons
- Transparent background with colored border
- Fill on hover with glow effect
- All uppercase VT323 text
- Keyboard shortcut hints in `<kbd>` tags

### Cards/Sections
- Dark card background (#0d0d0d)
- 1px border, subtle hover glow
- Section headers with bottom border

### Status Indicators
- Colored left border (3px) for state indication
- Background tint matching state color
- Badges: bordered, colored text, slight background tint

### Toggle Switches
- Dark track, moves to green glow when active
- Square/rectangular aesthetic (not rounded)

## TV Overlay Design

### YUV Color Values for ustreamer API

The TV overlay uses YUV color space via the ustreamer blocking API:

| Color | Hex | Y | U | V | Usage |
|-------|-----|---|---|---|-------|
| **White** | `#ffffff` | 235 | 128 | 128 | Header, translation text |
| **Purple** | `#a855f7` | 128 | 195 | 156 | Spanish word (prominent) |
| **Gray** | `#707070` | 112 | 128 | 128 | Pronunciation, example |
| **Matrix Green** | `#00ff41` | 151 | 82 | 30 | Available for stats |
| **Danger Red** | `#ff0040` | 84 | 117 | 250 | Available for alerts |
| **Black** | `#000000` | 16 | 128 | 128 | Background box |

**Multi-color API Parameters:**
```
text_y, text_u, text_v         # Default text color (white - header/translation)
word_y, word_u, word_v         # Spanish word color (purple)
secondary_y, secondary_u, secondary_v  # Pronunciation/example (gray)
```

### TV Overlay Fonts

Fonts are compiled into ustreamer - using clean, readable fonts for TV viewing:

| Element | Font | Path |
|---------|------|------|
| **Spanish Word** | IBM Plex Mono Bold | `/usr/share/fonts/truetype/ibm-plex/IBMPlexMono-Bold.ttf` |
| **Header/Translation/etc** | DejaVu Sans Bold | `/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf` |
| **Stats** | IBM Plex Mono Regular | `/usr/share/fonts/truetype/ibm-plex/IBMPlexMono-Regular.ttf` |
| **Fallback (word)** | IBM Plex Mono SemiBold | `/usr/share/fonts/truetype/ibm-plex/IBMPlexMono-SemiBold.ttf` |
| **Fallback (vocab)** | FreeSans Bold | `/usr/share/fonts/truetype/freefont/FreeSansBold.ttf` |
| **Fallback (stats)** | DejaVu Sans Mono | `/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf` |
| **Bitmap fallback** | font8x8 | Built-in 8x8 pixel font |

To change fonts, modify `FONT_PATH_*` defines in `/home/radxa/ustreamer-garagehq/src/libs/blocking.c` and recompile ustreamer with `make WITH_MPP=1`.

### Vocabulary Text Layout

The TV overlay vocabulary display matches the web UI "Current Word" card with per-line colors:

```
[ BLOCKING // SOURCE ]     <- White (header)

spanish_word               <- Purple (word_color)
(pronunciation)            <- Gray (secondary_color)

= english translation      <- White (text_color)

"Example sentence"         <- Gray (secondary_color)
```

**Color Detection:**
The ustreamer blocking code automatically detects line type by first character:
- Lines starting with `[` → white (header)
- Lines starting with `(` → gray (pronunciation)
- Lines starting with `=` → white (translation)
- Lines starting with `"` → gray (example)
- Other non-empty lines → purple (Spanish word)

### Blocking Overlay
The blocking overlay appears on the TV when ads are detected.

**Layout:**
```
+--------------------------------------------------+
|                                                  |
|              BLOCKING (SOURCE)                   |  <- Header (top center)
|                                                  |
|                  palabra                         |  <- Spanish word (large)
|              (pronunciation)                     |  <- Pronunciation
|              = translation                       |  <- English translation
|                                                  |
|         Example sentence in Spanish.             |  <- Example sentence
|                                                  |
|  +--------+                         +----------+ |
|  | STATS  |                         | PREVIEW  | |  <- Stats (BL), Preview (BR)
|  +--------+                         +----------+ |
+--------------------------------------------------+
```

**Header "BLOCKING (SOURCE)":**
- Font: DejaVu Sans Bold (or bitmap font for retro look)
- Color: White text
- Position: Top center
- Style: All caps, letter-spacing

**Vocabulary Text:**
- Spanish word: Large, purple/accent color, bold
- Pronunciation: Smaller, italic, muted
- Translation: White, preceded by "="
- Example: Italic, muted color
- Font: DejaVu Sans Bold for readability at TV distance

**Stats Dashboard (bottom-left):**
- Font: DejaVu Sans Mono (monospace for alignment)
- Color: Green (#00ff41) for values
- Content: Uptime, ads blocked, block time

**Preview Window (bottom-right):**
- Live preview of blocked content
- Border: Subtle, matches theme

**Background:**
- Pixelated/blurred capture of pre-ad screen
- Darkened (60% brightness)
- 20x downscale for pixelation effect

### Boot Splash, INITIALIZING and NO SIGNAL

The screens shown before there is a picture use the same look as the web UI:
black background with the faint 20 px matrix-green grid, scanlines (every
third row darkened 35%) and a soft vignette; VT323 for display type, IBM Plex
Mono for body text (both bundled in `assets/fonts/`, SIL OFL); the MINUS logo
in VT323 with a white-to-red (`#ffffff` -> `#ff0040`) vertical gradient and a
red glow; a blinking Matrix Green (`#00ff41`) block cursor. Art is rendered by
`tools/render_screens.py` into `assets/screens/minus/`.

| Screen | Content | Motion |
|--------|---------|--------|
| **Boot splash** (Plymouth) | MINUS logo (300 px) + cursor; 40-segment green bar `[ ▮▮▮░░░ ]` with a VT323 percentage; dim green `> starting <unit>` line (Plex Mono 26 px) | cursor blink 1 Hz; ~120 ms logo glitch (channel split + shifted slices) every 4-6 s; bar runs to 100% when Minus takes over |
| **INITIALIZING** | MINUS logo (150 px); INITIALIZING (VT323 170 px, soft white glow) + cursor; status lines `[ OK ] name  detail` (Plex Mono 30 px; OK green, `..` yellow, OFF dim, FAIL red) | cursor blink 1 Hz |
| **NO SIGNAL** | MINUS wordmark top left; NO SIGNAL (VT323 250 px, red glow), `> waiting for HDMI input` + cursor, a dim hint line | the block bounces DVD-style (120/80 px/s); CRT roll bar every 8 s; 1 s glitch on a corner hit |

## Responsive Considerations

- Mobile: Stack elements vertically, larger touch targets
- Desktop: Side-by-side layouts where appropriate
- TV Overlay: Large text readable from couch distance (~10ft)

## Accessibility Notes

- High contrast between text and backgrounds
- Status not conveyed by color alone (also text/icons)
- The header strip stops animating under `prefers-reduced-motion`
- Minimum text size: 14px for body, larger for TV overlays
