# Video Delta Reader (`vdr`)

**Temporal Delta Compression + Zoom-On-Demand for LLM video understanding.**

Most LLM video tools brute-force visual understanding by dumping 1 FPS frames or huge contact sheets into the context window—burning tens of thousands of vision tokens on static backgrounds, talking heads, and unreadable downscaled code.

`vdr` replaces brute-force frame dumping with a **zero-token Rust pre-pass** + **targeted ROI frame inspection**, optimized first for **coding tutorials and screen recordings**:

1. **Local Pre-Pass (`vdr index`, 0 API tokens)**: Decodes rotated-aware `rgb24` frames via `ffmpeg` (`320×180` landscape, `180×320` portrait), detects luma + pure-color changes, extracts zero-API pure-visual scene metadata (`visual.summary`, `colors`, `3×3` ASCII layout `grid`, `repeat_of` shot recurrence, `evolving` takes), classifies audio (`speech|music|sfx|silent`), and aligns multilingual subtitles.
2. **Stage 1 — Index Read (~300–1,500 text tokens)**: The LLM reads the timeline (`chapters` → `scenes` → `events` with automatic token-budget protection for 1–3 hour videos).
3. **Stage 2 — Zoom-On-Demand (`vdr inspect`)**: Use `vdr inspect --whole` to cover every unique visual scene in paginated `3×3` storyboards (even with zero audio or text), `vdr inspect --auto` for a quick 6-tile digest, or `--roi` / `--collage` for crisp code crops.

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

# 4. Inspect the WHOLE silent/textless video visually via paginated 3x3 sheets (skips repeat shots)
vdr inspect clip.mp4 --whole --page all

# 5. Pack 3 targeted ROI crops into one labeled Stage-2 collage image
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
- **v0.2.0**: `--ocr auto` (`tesseract` / Windows WinRT OCR / macOS Vision), `--collage` multi-ROI frame packing, cursor-jitter ROI filtering, index token compression, automatic YouTube subtitle fetching + rolling `.vtt` deduplication, and non-HLS stream resilience.
- **v0.3.0**: Universal video support (`--profile auto|screen|talking|action`, portrait `9:16` Shorts grids, anti-flicker smoothing, strict scroll gating), `vdr inspect --auto` storyboard collage, batched Windows OCR, exact midpoint subtitle attribution, `--sub-lang` multilingual captions, and pure-Rust `audio_tag` (`speech`/`music`/`sfx`/`silent`) + Whisper upgrades.
- **v0.4.0**: Visual-only whole-video engine (`rgb24` chroma+luma delta, pure-visual scene `visual` swatches + `3×3` layout grid + `repeat_of` shot recurrence + `evolving` take exit keyframes), paginated `3×3` `vdr inspect --whole` storyboards, instant cache reuse pointer, rotated phone metadata fix, and sidecar cleanup.
- **v0.5.0**: Pure-Rust native-resolution temporal & optical-illusion reveal engine (`--temporal-probe off|auto|on`, `--reveal auto|diff|mean|std|trails|bg-sub|squint|stereogram|contrast|rgb-split|sheet`), automatic reveal tile insertion in `--whole`, optional OCR on revealed flicker regions, and `benches/temporal_compare.py` A/B benchmark suite.
- **v0.6.0**: Coarse-to-fine multi-layer motion engine (`src/motion.rs`: per-pair global translation `dx_t,dy_t`, 4-DOF similarity rotation/zoom RANSAC, tiled block-matching flow, velocity clustering), anti-decoy multi-layer `signals[]` + `--reveal bg-comp|flow|layers`, morph-cleaned + dark-on-white auto-inverted layer OCR (`[bg-comp]`, `[trails]`), and EOF window step-back fix.
- **v0.6.1 (Current, `SCHEMA_VERSION = 7`)**: Adaptive `<= 768px`-tall portrait collage packing (halving Shorts/Reels vision tokens from `1,548 → 774`), false-positive gating on `--temporal-probe auto` for natural textures, `pre_downgrade_tokens` fix in `drill_down_hint`, refined auto-profile detection, split-screen active-quadrant cut detection + `vdr index --roi`, `hue_drift` background color-shift descriptors, and `vdr inspect --roi-from-event <id>`.
- **v0.7.0 (Next)**: Native `vdr mcp` stdio JSON-RPC server reusing the `video_delta_reader` library crate.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
