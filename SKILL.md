---
name: video-delta-reader
description: Read and inspect local or remote videos token-efficiently using Temporal Delta Compression and Zoom-On-Demand (`vdr`). Use whenever analyzing coding tutorials, screen recordings, demos, or long videos instead of extracting 1 FPS frames or contact sheets.
---

# Video Delta Reader (`vdr`) Skill

Never dump 1 FPS frames or contact sheets into context. Always use the **2-stage Temporal Delta Compression + Zoom-On-Demand** loop via `vdr` (CLI or native MCP server `vdr mcp` / `npx -y vdr-mcp` exposing `video_index` and `video_inspect`).

> **MCP tip:** For terminal agents (Antigravity, Claude Code), pass `return_mode: "path"` to `video_inspect` to read the PNG from disk, or omit it for inline base64 `ImageContent` (ideal for Claude Desktop/Cursor). `vdr mcp` accepts **local files only**.
>
> **Slash command:** Install `commands/vdr.md` (or `.claude/commands/vdr.md` for Claude Code) to invoke `/vdr <video_path_or_url> [question]` directly in chat.

## Prerequisites Check

If `vdr` fails with a missing tool error, run:

```bash
vdr doctor
```

`ffmpeg` and `ffprobe` must be on `PATH` (or supplied via `--ffmpeg-path`). Remote `http(s)://` URLs additionally require `yt-dlp`.

---

## Strict 3-Step Protocol

### Step 1 — Index First (Zero Vision Tokens)

Always map the full video timeline as structured JSON first:

```bash
vdr index "<video_path_or_url>"
```

- **Default (`--profile auto`)**: Automatically adapts across screen recordings, talking heads, fast-cut action/cinema, and vertical `9:16` Shorts/Reels. Override with `--profile screen|talking|action`.
- **Temporal/Flicker Probe (`--temporal-probe auto|off|on`)**: Defaults to `auto`, probing short native-res windows (`--window-sec 1.0`) inside static, textured, or noisy scenes to catch hidden flicker/motion-contrast illusions missed by 2 fps downscaled frames.
- For subtle IDE syntax/terminal edits, add `--detail edge`.
- For split-screen / picture-in-picture videos (e.g., an editor preview pane above a timeline), pass `--roi <x,y,w,h>` to scope indexing directly to the video pane (active-quadrant cuts are also auto-detected).
- For silent coding videos or flicker-hidden text, add `--ocr auto` (runs batched OS OCR on keyframes and revealed temporal crops).
- For `http(s)://` URLs (like YouTube), `vdr index` automatically fetches and deduplicates subtitles (`--sub-lang auto` tries English then native video language, or pass e.g. `--sub-lang ja,en`; disable with `--no-subs`).
- If the video is long (1–3 hours) and `meta.auto_downgraded` is `true`, read the `chapters` overview first, then drill into the relevant time window:

```bash
vdr index "<video>" --level scenes --start 600 --end 900
vdr index "<video>" --level events --start 710 --end 760
```

### Step 2 — Locate Candidate Moments From the Event Stream

Use the JSON fields to decide **which exact second** and **which screen region** to inspect:

- `suggested_ts`: Settled post-transition frame (avoids mid-cut blur or half-rendered screens).
- `changed_roi`: Normalized `[x, y, w, h]` (`0.0..1.0`) bounding box of what changed.
- `change_pattern`: `full_cut`, `scroll`, `local_edit`, `minor`, or `static`.
- `peak_tile_score` / `motion_score`: High `peak_tile_score` with low `motion_score` signals a localized edit (e.g., terminal output or a few lines of code).
- `visual`: Pure-visual descriptor computed zero-API from pixel telemetry (`summary` like `"dark/flat_ui"`, top-2 `colors`, `3×3` ASCII `grid`, `repeat_of` shot recurrence ID, `evolving` long-take flag, and `hue_drift` background color-shift note like `"red->amber (+32°)"`) — lets you understand scene transitions even with zero audio or text.
- `temporal` / `signals[]`: Native-res anomaly & motion-layer descriptors (`kind`, `roi`, `score`, `recommended_mode`, `layer_label`, `motion_dx`, `motion_dy`) when a scene contains kinetic motion-defined text, rotation/zoom camouflage, flicker-masked text, or decoy static `trails`.
- `audio_peak_db` / `audio_tag` / `silence_spans` / `transcript` / `ocr_snippet`: Cross-reference speech, music, SFX, or layer-tagged OCR (`[bg-comp]`, `[trails]`, `[reveal]`) cues when present.

### Step 3 — Zoom-On-Demand (Budget: Max 3–5 Frames Per Query)

Inspect only the timestamps that require visual verification (reading code, compiler errors, UI labels):

```bash
# Full-video pure-visual inspection (zero audio/text required):
# Renders paginated 3x3 sheets covering all visually distinct scenes (appends reveal tiles when `temporal` is flagged):
vdr inspect "<video>" --whole --format json

# Temporal / optical-illusion reveal (when still frames show static noise, camouflage, faint shapes, or stereograms):
vdr inspect "<video>" --time <t> --roi <x,y,w,h> --reveal bg-comp --window-sec 1.0 --format json
vdr inspect "<video>" --time <t> --reveal layers --format json
vdr inspect "<video>" --time <t> --reveal auto --format json
vdr inspect "<video>" --time <t> --reveal sheet --format json

# Quick 6-tile overview collage:
vdr inspect "<video>" --auto --max-tiles 6 --format json

# Or inspect specific settled ROI crops into one collage:
vdr inspect "<video>" --times 18.5,42.5,89.0 --rois "0,0.22,0.94,0.33;0.56,0.11,0.38,0.78;0,0.5,1,0.5" --collage --format json

# Or inspect one settled ROI crop (or pull `changed_roi` + `suggested_ts` directly by event ID):
vdr inspect "<video>" --time <suggested_ts> --roi <x,y,w,h> --format json
vdr inspect "<video>" --roi-from-event <id> --format json
```

- **Never stop at a static/random-dot noise frame OR a single decoy tile.** If `event.temporal` / `event.signals` is flagged or a frame looks like dense monochrome static/snow, run `vdr inspect --time <t> --reveal <recommended_mode>` (prefer `--reveal layers` or `--reveal bg-comp` when kinetic motion / scrolling textures exist so decoy `trails` text never masks the moving foreground).
- **Prefer `--collage` with `--times` and `--rois` when checking multiple moments** — it packs up to 6 labeled native-resolution crops (`t=...s`) into one composite image capped at `1568`px long edge.
- **Always pass `--roi` / `--rois` when inspecting small text or terminal output.** Full frames are capped at `1280`px to save tokens, whereas ROI crops preserve source detail.
- Read the resulting PNG at `output_path` using your image/file reader tool.
- Stay within **3–5 `vdr inspect` calls per user question** unless the user explicitly asks for exhaustive frame-by-frame analysis.

---

## Command Reference

```bash
# Default scene-level index (cached in OS cache dir; follow-up queries take <10ms)
vdr index demo.mp4

# High-sensitivity edge mode + built-in OS OCR for silent coding demos
vdr index demo.mp4 --detail edge --ocr auto

# Pack 3 ROI crops into a single labeled collage image
vdr inspect demo.mp4 --times 12.5,42.5,89.0 --rois "0,0.2,1,0.4;0.5,0.5,0.5,0.5;0,0,1,1" --collage

# Extract crisp ROI crop using changed_roi from index output
vdr inspect demo.mp4 --time 42.5 --roi 0.5,0.6667,0.5,0.3333

# Extract full frame (capped at 1280px long-edge) to a custom path
vdr inspect demo.mp4 --time 18.0 --out frame18.png --format path

# Check cache usage or clear stale entries
vdr cache list
vdr cache clear
```
