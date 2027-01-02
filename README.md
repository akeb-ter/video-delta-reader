<p align="center">
  <img src="docs/assets/logo.svg" width="112" height="112" alt="Video Delta Reader logo" />
</p>

<h1 align="center">Video Delta Reader (<code>vdr</code>)</h1>

<p align="center">
  <strong>Read 2-hour videos in 98% fewer tokens. Pure-Rust CLI &amp; MCP server.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-MIT-000000.svg?style=flat-square" alt="License: MIT" />
  <img src="https://img.shields.io/badge/version-v0.7.0-FF4444.svg?style=flat-square" alt="Version v0.7.0" />
  <img src="https://img.shields.io/badge/MCP_Registry-io.github.akeb--ter%2Fvideo--delta--reader-111111?style=flat-square" alt="MCP Registry" />
  <a href="https://akeb-ter.github.io/video-delta-reader/"><img src="https://img.shields.io/badge/docs_%26_demo-GitHub_Pages-22C55E?style=flat-square" alt="Docs & Live Demo" /></a>
</p>

<div align="center">

[![Reviewed by HOL Guard](https://img.shields.io/badge/HOL_Guard%20|%20Video_Delta_Reader_vdr-2E5AAC?logo=shield&logoColor=white)](https://hol.org/guard/extensions/mcp.video-delta-reader)

</div>

Most LLM video tools brute-force visual understanding by dumping 1 FPS frames or huge contact sheets into the context window—burning **millions of vision tokens** on static backgrounds and unreadable downscaled text.

**`vdr`** (`4.07 MB` single Rust binary) replaces brute-force frame dumping with **Temporal Delta Compression + Zoom-On-Demand**:

1. **Stage 1 — `video_index` (0 vision tokens):** Decodes frames locally via `ffmpeg`, detects scene cuts & split-screen quadrants, scores motion deltas, builds pure-visual layout & `hue_drift` summaries, classifies audio (`speech|music|sfx|silent`), runs optional local OCR, and returns a compact JSON timeline.
2. **Stage 2 — `video_inspect` (Targeted vision tokens):** Extracts native-resolution ROI crops, `≤ 768px`-tall adaptive portrait/landscape collages, paginated `3×3` whole-video storyboards (`--whole`), or multi-layer temporal reveal transforms (`--reveal layers | bg-comp | auto`).

---

> ### Hosted Cloud MCP & Custom B2B Pipelines
> - **Hosted Cloud MCP (Early Access Waitlist):** YouTube/Drive/S3 URL ingestion, fast GPU Whisper transcription, and persistent multi-video RAG memory → **[Join Waitlist](https://tally.so/r/o9o0Z5?src=page)**
> - **Custom B2B Video Pipelines:** Agency auto-assembly, UGC ad intelligence, dashcam/CCTV review → **[akebkel.dev@gmail.com](mailto:akebkel.dev@gmail.com)**

---

## Demo Video

<p align="center">
  <img src="docs/assets/demo-teaser.gif" width="720" alt="Video Delta Reader 48-second demo teaser" />
</p>

> **[▶ Watch the Full 48-Second Demo on GitHub Pages](https://akeb-ter.github.io/video-delta-reader/#demo)**

---

## Visual Proof #1: Multi-Layer Ghost Font Reveal

Frontier VLMs fail to read [Mixfont's Ghost Font](https://www.mixfont.com/ghost-font) even on raw frames because static frames look like pure random noise. `vdr`'s pure-Rust motion-compensated residual engine (`--reveal layers` / `bg-comp`) separates the moving foreground message (**`ONLY A HUMAN CAN READ THIS`**) from the static decoy (**`WRITTEN IN GHOST FONT`**) locally with zero API calls:

![vdr Ghost Font multi-layer reveal separating moving foreground from static decoy](docs/assets/ghost-font-reveal.png)

---

## Visual Proof #2: 12-Video Benchmark (98.46% Weighted Token Reduction)

![Token cost scaling curve and reduction percentages across 12 real videos](docs/assets/token-curve.svg)

Measured across 12 YouTube videos (**7,523.46 s / 2.09 hours**) covering coding tutorials, zero-speech construction, vertical Shorts, 4K CCTV, dashcams, sports telemetry, optical illusions, and fast-cut commercials. *(Videos #4, #6, and #7 refreshed on `vdr v0.7.0` with adaptive `≤ 768px` portrait collages & gated temporal probing; full 12-video suite totals reflect the refreshed runs.)*

| Video | Duration | Index Time | VDR Total | Baseline A (1 FPS Video) | Baseline B (OAI / Claude 1080p) | Savings (vs A / vs B-OAI) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Central Park Road Race**\*** (`640×360`) | 70m 19s | 50.0s | **5,676** | 1,244,686 | 4,662,299 / 6,582,069 | **99.54% / 99.88%** |
| **Survival Shelter Build** (`1920×1080`) | 20m 48s | 130.4s | **2,581** | 368,051 | 1,378,633 / 1,946,305 | **99.30% / 99.81%** |
| **Essence of Calculus** (`1280×720`) | 17m 04s | 42.4s | **1,500** | 302,183 | 1,131,905 / 1,597,983 | **99.50% / 99.87%** |
| **Silent ASMR Cooking** (`608×1080`, `v0.7.0`) | 17.9s | 4.2s | **1,334** | 5,282 | 19,783 / 27,929 | **74.7% / 93.3%** |
| **Red Light Dashcam** (`608×1080`, `v0.7.0`) | 12.2s | 0.7s | **766** | 3,604 | 13,497 / 19,054 | **78.7% / 94.3%** |
| **Broken Traffic Lights** (`608×1080`, `v0.7.0`) | 12.0s | 1.2s | **836** | 3,528 | 13,214 / 18,655 | **76.3% / 93.7%** |
| **12-Video Suite Total** | **2.09 hr** | **476.2s (15.8× RT)** | **34,183** | **2,219,424** | **8,313,439 / 11,736,620** | **98.46% / 99.59%** |

*\*Source footnote:* The 1h 10m Central Park Road Race (#9) source stream downloaded for benchmarking was `640×360` resolution; `vdr` located the final sprint finish and peak telemetry HUD (`601 W`, `48 km/h`, `197 bpm`) in 2 inspect calls without scanning the full hour blindly. Baseline B numbers reflect standard 1 FPS `1080p` vision-API frame costs (`1,105 tok/s` OpenAI, `1,560 tok/s` Claude).

<details>
<summary><strong>All 12 Benchmark Video Sources</strong></summary>

1. [Rust in 100 Seconds](https://www.youtube.com/watch?v=5C_HPTJg5ek) — Coding / tiny text (`1920×1080`, 148.6s)
2. [Screen Recording Auto-Zoom Demo](https://www.youtube.com/watch?v=Mt1uAzcCxJ0) — Rapid UI / pan-zoom (`1920×1080`, 95.3s)
3. [Survival Shelter Build (No Talking)](https://www.youtube.com/watch?v=skcqFTi3s_A) — Zero-speech progression (`1920×1080`, 1,247.6s)
4. [Silent ASMR Cooking](https://www.youtube.com/watch?v=86NHFK1RAJ0) — Zero-speech vertical Short (`608×1080`, 17.9s)
5. [4K Fixed Traffic CCTV](https://www.youtube.com/watch?v=eO19UTm93GQ) — CCTV / license plate ROI (`3840×2160`, 47.7s)
6. [Red Light Violation Dashcam](https://www.youtube.com/watch?v=I01ORKkV-C4) — Vertical dashcam (`608×1080`, 12.2s)
7. [Broken Traffic Lights Intersection](https://www.youtube.com/watch?v=goeU8KsBkcE) — Dense multi-car motion (`608×1080`, 12.0s)
8. [UAE Tour Sprint On-Bike POV](https://www.youtube.com/watch?v=BFvhh5kx6sA) — High-motion sports POV (`1920×1080`, 45.1s)
9. [Central Park Road Race (1h 10m + Telemetry)](https://www.youtube.com/watch?v=sbP5Uhx7ebE) — Long-form telemetry (`640×360`, 4,219.3s)
10. [The Monkey Business Illusion](https://www.youtube.com/watch?v=IGQmdoK_ZfY) — Subtle background changes (`854×480`, 101.6s)
11. [The Essence of Calculus (3Blue1Brown)](https://www.youtube.com/watch?v=WUvTyaaNkzM) — Animated math / equations (`1280×720`, 1,024.4s)
12. [NIKE Commercial Editing Breakdown](https://www.youtube.com/watch?v=XHfyp-v4ctw) — Fast-cut pacing (`1920×960`, 551.8s)

</details>

---

## Use Cases

| Use Case | What `vdr` Does |
| :--- | :--- |
| **Coding Tutorials & Rapid UI** | Detects subtle IDE/terminal edits (`--detail edge`), runs local OCR, and crops exact code blocks at native resolution instead of blurry full-frame contact sheets. |
| **Silent / Visual Progression** | Turns zero-speech videos (cooking, builds, product demos) into pure-visual scene summaries + paginated `3×3` `--whole` storyboards with zero audio required. |
| **Dashcam & CCTV Review** | Pinpoints crossing/motion events, splits quadrants automatically, and zooms into license plates or traffic lights via `--roi-from-event <id>`. |
| **Sports Telemetry & Long-Form** | Indexes 1–3 hour races, podcasts, or workshops in seconds on CPU, jumps straight to the final sprint, and reads HUD watts/speed/HR without scanning the whole file. |
| **Ad & Editing Breakdowns** | Maps scene cuts for cut-per-minute pacing analysis and pulls hook shots from the opening seconds of commercials or Shorts (`≤768px` portrait collages). |
| **Optical Illusions & Hidden Motion** | Separates moving foreground messages from static noise or decoy trails (`--reveal layers \| bg-comp`), catching cues single-frame VLMs miss. |

---

## 30-Second Quickstart

### Prompt for Your AI Agent (1-Copy Setup)

Paste this directly into **Claude Code**, **Cursor**, **Antigravity**, or **Codex** to install and configure `vdr`:

```text
Install and configure Video Delta Reader (vdr) from https://github.com/akeb-ter/video-delta-reader:
1. Check if `ffmpeg` and `ffprobe` are on PATH (if missing, install via winget on Windows, brew on macOS, or apt on Linux).
2. Add the MCP server `{ "command": "npx", "args": ["-y", "vdr-mcp"] }` to my MCP config as `vdr`.
3. Install the `/vdr` slash command from `commands/vdr.md` (or `.claude/commands/vdr.md` for Claude Code) so I can run `/vdr <video_path_or_url> [question]`.
4. Whenever I ask you to analyze a local video, always call `video_index` first to read the compact JSON timeline, then call `video_inspect` sparingly on specific timestamps/ROIs (use `return_mode: "path"` if you can read local PNG files, or `mode: "whole"` for silent videos).
```

### Slash Command (`/vdr`)

Drop [`commands/vdr.md`](commands/vdr.md) (pre-wired for Claude Code at [`.claude/commands/vdr.md`](.claude/commands/vdr.md)) into your agent commands folder and run:

```text
/vdr race.mp4 "find the sprint peak and read watts/HR"
/vdr silent_cooking.mp4 "list every step from visuals only"
```

### Prerequisites

`ffmpeg` and `ffprobe` on `PATH` (actionable OS install hints are printed if missing):
- **Windows:** `winget install Gyan.FFmpeg`
- **macOS:** `brew install ffmpeg`
- **Linux (Debian/Ubuntu):** `sudo apt install ffmpeg`

*(Optional local OCR: built-in WinRT OCR on Windows; auto-detects `tesseract` in `PATH` on macOS/Linux; gracefully skips with a non-fatal `ocr_note` if absent.)*

### Option A — MCP Server (`npx -y vdr-mcp`)

Add to **Claude Desktop**, **Cursor**, or **Antigravity** MCP config:

```json
{
  "mcpServers": {
    "vdr": {
      "command": "npx",
      "args": ["-y", "vdr-mcp"]
    }
  }
}
```

Exposes strictly **2 tools** over `stdio` (local files only):
- **`video_index`** — Stage 1 compact JSON timeline (`level`, `start`, `end`, `max_tokens`, `detail`, `ocr`, `roi`).
- **`video_inspect`** — Stage 2 targeted frames, ROI crops, collages, `mode: "auto" | "whole"` visual storyboards, and `--reveal` transforms. Defaults to inline base64 PNG (`return_mode: "image"`); pass `return_mode: "path"` for terminal agents.

### Option B — Rust CLI + Agent Skill (`SKILL.md`)

```bash
# Install from crates.io (or build from source)
cargo install video-delta-reader

# Verify ffmpeg, ffprobe, and OCR backend
vdr doctor

# Stage 1: Index a local video (or URL via optional yt-dlp in CLI)
vdr index tutorial.mp4 --detail edge --ocr auto

# Stage 2: Inspect targeted ROI crops in one labeled collage, or whole silent video
vdr inspect tutorial.mp4 --times 12.5,42.5,89.0 --rois "0.5,0.6,0.5,0.4;0,0.2,0.9,0.35;0,0,1,1" --collage
vdr inspect silent_clip.mp4 --whole --page all
vdr inspect ghost_font.mp4 --time 0.2 --reveal layers
```

---

## Architecture

![Video Delta Reader architecture flowchart](docs/assets/architecture.svg)

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, CI checks, and PR guidelines.

## License

Licensed under the [MIT License](LICENSE).
