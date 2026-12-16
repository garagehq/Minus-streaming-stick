# Ideas

Minus sits in the HDMI path with a 3-core NPU, a hardware video pipeline and an overlay compositor. Ad blocking is one use of that position. These are others, none of them built.

| Idea | What it would do | Needs |
|---|---|---|
| **Screen control** | Plug Minus into any HDMI device and drive it over USB HID while the models read the screen: automate set-top boxes, kiosks, test rigs, or repetitive tasks for people with motor impairments | USB gadget mode, an action planner |
| **3D adjustment** | Change depth strength on 3D content, convert 2D to 3D with a depth model, sync active glasses | IR emitter (prototyped), depth model |
| **Accessibility** | Live subtitles from speech recognition, spoken descriptions of the picture, a magnifier that follows the action, high-contrast mode | Audio output mixing |
| **Content filtering** | Skip or blur what a household doesn't want to see (spoilers, violence, flashing), recognise what's playing | A broader classifier |
| **Gaming overlays** | Input display, timers, map or hint overlays, low-latency passthrough stats | Game detection |
| **Sports** | Live stats, score tickers, alerts when a muted game gets interesting | Data APIs |
| **Smart home** | Dim lights when a film starts, pause when someone rings the door, show notifications on the TV | Home Assistant integration |
| **Learning** | More than Spanish cards: vocabulary from the show's own subtitles, quizzes during ad breaks, other languages | Subtitle OCR |
| **Work** | Meeting transcripts, a presentation timer, a focus mode over a monitor feed | Audio |
| **Creative effects** | Real-time filters, a green-screen key, CRT and scanline looks, done in the encoder | None |
| **Wellness** | Screen-time reminders, eye-strain breaks, volume levelling at night | None |
| **Privacy** | Blur faces or on-screen personal data before a stream is recorded or shared | Detection models |
| **Retro gaming** | Upscale 240p consoles, scanline filters, save-state and achievement overlays | Super-resolution model |
| **Several boxes** | One dashboard for many units, content that follows you between rooms, shared NPU load | Discovery, time sync |

## Likely first steps

1. USB HID gadget mode on the RK3588, for screen control.
2. Subtitles from the speech recognizer that already runs.
3. A plugin interface, so a feature like these doesn't have to live in `minus.py`.

Suggestions are welcome as GitHub issues.
