# Video Delta Reader (`vdr`)

**Read 2-hour videos in 98% fewer tokens. Pure-Rust CLI & MCP server.**

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Release](https://img.shields.io/github/v/release/akeb-ter/video-delta-reader?include_prereleases)
![MCP Registry](https://img.shields.io/badge/MCP_Registry-io.github.akeb--ter%2Fvideo--delta--reader-purple)

Most LLM video tools brute-force visual understanding by dumping 1 FPS frames or huge contact sheets into the context window—burning **millions of vision tokens** on static backgrounds and unreadable downscaled text.

**`vdr`** (`4.07 MB` single Rust binary) replaces brute-force frame dumping with **Temporal Delta Compression + Zoom-On-Demand**:

1. **Stage 1 — `video_index` (0 vision tokens):** Decodes frames locally via `ffmpeg`, detects scene cuts & split-screen quadrants, scores motion deltas, builds pure-visual layout & `hue_drift` summaries, classifies audio (`speech|music|sfx|silent`), runs optional local OCR, and returns a compact JSON timeline.
2. **Stage 2 — `video_inspect` (Targeted vision tokens):** Extracts native-resolution ROI crops, `≤ 768px`-tall adaptive portrait/landscape collages, paginated `3×3` whole-video storyboards (`--whole`), or multi-layer temporal reveal transforms (`--reveal layers | bg-comp | auto`).

---

> ### Hosted Cloud MCP & Custom B2B Pipelines
> - **Hosted Cloud MCP (Early Access Waitlist):** YouTube/Drive/S3 URL ingestion, fast GPU Whisper transcription, and persistent multi-video RAG memory → **[Join Waitlist](https://tally.so/r/TODO-REPLACE-WITH-LIVE-TALLY-URL)** <!-- TODO: replace with live Tally waitlist URL -->
> - **Custom B2B Video Pipelines:** Agency auto-assembly, UGC ad intelligence, dashcam/CCTV review → **[Contact Us](mailto:TODO@example.com)** <!-- TODO: replace with live B2B email -->

---

## Visual Proof #1: Multi-Layer Ghost Font Reveal

Frontier VLMs fail to read Mixfont's Ghost Font even on raw frames because static frames look like pure random noise. `vdr`'s pure-Rust motion-compensated residual engine (`--reveal layers` / `bg-comp`) separates the moving foreground message (**`ONLY A HUMAN CAN READ THIS`**) from the static decoy (**`WRITTEN IN GHOST FONT`**) locally with zero API calls:

![vdr Ghost Font multi-layer reveal separating moving foreground from static decoy](docs/assets/ghost-font-reveal.png)

---

## Visual Proof #2: 12-Video Benchmark (98.46% Weighted Token Reduction)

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

---

## 30-Second Quickstart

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

```
Local Video (.mp4 / .mkv / .mov)  [+ http(s):// via yt-dlp in CLI only]
        │
        ├──► ffmpeg rawvideo (rgb24, <=320px) ──► Tile delta + cut + split-screen + hue_drift
        │                                                       │
        └──► ffmpeg PCM (16kHz mono s16le) ─────► RMS energy + audio class (speech/music/sfx/silent)
                                                                │
                                                                ▼
                                                Timeline Packer + OS BLAKE3 Cache
                                                                │
                        ┌───────────────────────────────────────┴───────────────────────────────┐
                        ▼                                                                       ▼
         vdr mcp (stdio, rmcp v3)                                              vdr CLI (index / inspect)
   video_index + video_inspect (image | path)                                   JSON timeline + PNG/collage
```

## License

Licensed under the [MIT License](LICENSE).
