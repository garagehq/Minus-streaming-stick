# Minus - Visual Design Guide

## Design Philosophy

**Theme:** Hacker/Terminal aesthetic inspired by Mr. Robot
**Mood:** Dark, technical, purposeful, slightly retro-futuristic

## Color Palette

### Dark Mode (Default)

| Color | Hex | Usage |
|-------|-----|-------|
| **Background** | `#000000` | Primary background (pure black) |
| **Card Background** | `#0d0d0d` | Section/card backgrounds |
| **Secondary Background** | `#0a0a0a` | Nested elements, inputs |
| **Matrix Green** | `#00ff41` | Primary accent, success states, active elements |
| **Danger Red** | `#ff0040` | Blocking state, errors, destructive actions |
| **Purple** | `#a855f7` | VLM indicators, vocabulary highlights |
| **Warning Yellow** | `#ffcc00` | Paused state, warnings |
| **Text Primary** | `#e0e0e0` | Main text |
| **Text Secondary** | `#707070` | Labels, secondary info |
| **Text Muted** | `#505050` | Disabled, timestamps |
| **Border** | `#1a1a1a` | Default borders |
| **Border Highlight** | `#333333` | Hover/focus borders |

### Light Mode

| Color | Hex | Usage |
|-------|-----|-------|
| **Background** | `#f5f5f5` | Primary background (off-white) |
| **Card Background** | `#ffffff` | Section/card backgrounds |
| **Secondary Background** | `#ffffff` | Nested elements, inputs |
| **Accent Green** | `#00aa2e` | Primary accent (darker for readability) |
| **Danger Red** | `#cc0033` | Blocking state, errors |
| **Purple** | `#9333ea` | VLM indicators, vocabulary highlights |
| **Warning Yellow** | `#cc9900` | Paused state, warnings |
| **Text Primary** | `#1a1a1a` | Main text (dark) |
| **Text Secondary** | `#666666` | Labels, secondary info |
| **Text Muted** | `#999999` | Disabled, timestamps |
| **Border** | `#e0e0e0` | Default borders |
| **Border Highlight** | `#cccccc` | Hover/focus borders |

### Theme Toggle

The web UI includes a theme toggle button in the header (moon/sun icon):
- **Default**: Dark mode
- **Persistence**: User preference saved to localStorage
- **Toggle**: Click the moon (dark) or sun (light) icon to switch
- **Transition**: Smooth 0.3s transitions between themes

**Note**: The log viewer and terminal-style outputs remain dark even in light mode for readability.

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

## State Colors Summary

### Dark Mode
| State | Primary Color | Background Tint |
|-------|--------------|-----------------|
| Normal/Monitoring | Green `#00ff41` | None |
| Blocking | Red `#ff0040` | `rgba(255, 0, 64, 0.1)` |
| Paused | Yellow `#ffcc00` | `rgba(255, 204, 0, 0.05)` |
| VLM Active | Purple `#a855f7` | `rgba(168, 85, 247, 0.1)` |
| Error | Red `#ff0040` | None |
| Loading | Green (pulsing) | None |

### Light Mode
| State | Primary Color | Background Tint |
|-------|--------------|-----------------|
| Normal/Monitoring | Green `#00aa2e` | None |
| Blocking | Red `#cc0033` | `rgba(204, 0, 51, 0.1)` |
| Paused | Yellow `#cc9900` | `rgba(204, 153, 0, 0.05)` |
| VLM Active | Purple `#9333ea` | `rgba(147, 51, 234, 0.1)` |
| Error | Red `#cc0033` | None |
| Loading | Green (pulsing) | None |

*Note: Light mode uses darker accent colors for better contrast on light backgrounds.*

## Responsive Considerations

- Mobile: Stack elements vertically, larger touch targets
- Desktop: Side-by-side layouts where appropriate
- TV Overlay: Large text readable from couch distance (~10ft)

## Accessibility Notes

- High contrast between text and backgrounds
- Status not conveyed by color alone (also text/icons)
- Animations can be reduced if needed
- Minimum text size: 14px for body, larger for TV overlays
