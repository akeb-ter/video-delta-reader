# Video Delta Reader (`vdr`)

**Temporal Delta Compression + Zoom-On-Demand for LLM video understanding.**

Most LLM video tools brute-force visual understanding by dumping 1 FPS frames or huge contact sheets into the context window—burning tens of thousands of vision tokens on static backgrounds, talking heads, and unreadable downscaled code.

`vdr` replaces brute-force frame dumping with a **zero-token Rust pre-pass** + **targeted ROI frame inspection**, optimized first for **coding tutorials and screen recordings**:

1. **Local Pre-Pass (`vdr index`, 0 API tokens)**: Decodes downscaled `320×180` grayscale frames via `ffmpeg`, computes `16×9` tile-grid deltas + luminance histogram cuts + optional Sobel edge diffs + streaming PCM RMS energy, and emits a compact JSON Event Stream with settled timestamps (`suggested_ts`) and normalized `changed_roi` bounding boxes.
2. **Stage 1 — Index Read (~300–1,500 text tokens)**: The LLM reads the timeline (`chapters` → `scenes` → `events` with automatic token-budget protection for 1–3 hour videos).
3. **Stage 2 — Zoom-On-Demand (`vdr inspect`)**: The LLM inspects only 3–5 targeted moments, passing `changed_roi` directly into `--roi` so full frames stay capped at 720p (`1280`px) while code/terminal crops stay crisp at native resolution (up to `1568`px).

---

## Architecture

```
Video (.mp4 / .mkv / .mov / http(s):// via yt-dlp)
        │
        ├──► ffmpeg rawvideo (320x180 gray @ 2fps) ──► 16x9 tile delta + histogram cut + scroll/edge
        │                                                       │
        └──► ffmpeg PCM (16kHz mono s16le) ─────────► RMS energy + optional whisper-rs
                                                                │
                                                                ▼
                                                Timeline Packer + OS BLAKE3 Cache
                                                                │
                        ┌───────────────────────────────────────┴───────────────────────────────┐
                        ▼                                                                       ▼
         vdr index <video>                                                       vdr inspect <video> --time t --roi x,y,w,h
    [Compact JSON Event Stream]                                                 [Capped Full PNG / Native-Res ROI PNG]
```

---

## Prerequisites

- **Required**: `ffmpeg` and `ffprobe` on `PATH` (or pass `--ffmpeg-path` / `--ffprobe-path`).
  - Windows: `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
  - Ubuntu/Debian: `sudo apt install ffmpeg`
- **Optional (URLs)**: `yt-dlp` on `PATH` for `http(s)://` inputs (`--no-playlist`, cached locally).
- **Optional (Local STT)**: Build with `--features whisper` to enable `whisper-rs` with on-demand `tiny.en`/`tiny`/`base.en`/`base` model downloads (requires CMake + C++ toolchain + LLVM/libclang).

Verify your setup anytime with:

```bash
vdr doctor
```

---

## Installation & Build

```bash
# Default lean build (~3-5 MB binary, zero C++ build deps)
cargo build --release

# Optional Whisper speech-to-text support
cargo build --release --features whisper
```

---

## Quickstart

```bash
# 1. Index a local coding tutorial (cached in OS cache dir after first run)
vdr index tutorial.mp4

# 2. High-detail Sobel edge mode + zero-config OS OCR + external/YouTube subtitles
vdr index tutorial.mp4 --detail edge --ocr auto --transcript-file tutorial.vtt

# 3. Drill down into a specific window of a 2-hour recording
vdr index long_workshop.mp4 --level events --start 1200 --end 1380

# 4. Pack 3 targeted ROI crops into one labeled Stage-2 collage image
vdr inspect tutorial.mp4 --times 12.5,42.5,89.0 --rois "0.5,0.6,0.5,0.4;0,0.2,0.9,0.35;0,0,1,1" --collage

# 5. Cache management
vdr cache list
vdr cache clear
```

---

## Benchmark: 1 FPS vs. Contact Sheet vs. `vdr`

Run the included offline token & accuracy rubric comparison:

```bash
python benches/token_compare.py --video tutorial.mp4 --vdr-bin target/release/vdr
```

Add `--rubric benches/rubrics/example_coding_tutorial.json` (and optionally `--run-llm --provider anthropic|openai|gemini`) to score timestamp recall and factual QA accuracy alongside token savings.

---

## Roadmap

- **v0.1.0**: Lean Rust CLI (`index`, `inspect`, `doctor`, `cache`), `SKILL.md`, OS cache, `yt-dlp` URL support, optional `whisper-rs`, and CI/CD release matrix ([archived benchmark](docs/reports/v0.1.0-youtube-benchmark.md)).
- **v0.2.0 (Current)**: `--ocr auto` (`tesseract` / Windows WinRT OCR / macOS Vision), `--collage` multi-ROI frame packing, cursor-jitter ROI filtering, index token compression, automatic YouTube subtitle fetching + rolling `.vtt` deduplication, and non-HLS stream resilience.
- **v0.3.0**: Native `vdr mcp` stdio JSON-RPC server reusing the `video_delta_reader` library crate.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
