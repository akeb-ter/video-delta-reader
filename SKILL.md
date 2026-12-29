---
name: video-delta-reader
description: Read and inspect local or remote videos token-efficiently using Temporal Delta Compression and Zoom-On-Demand (`vdr`). Use whenever analyzing coding tutorials, screen recordings, demos, or long videos instead of extracting 1 FPS frames or contact sheets.
---

# Video Delta Reader (`vdr`) Skill

Never dump 1 FPS frames or contact sheets into context. Always use the **2-stage Temporal Delta Compression + Zoom-On-Demand** loop via `vdr`.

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

- For subtle IDE syntax/terminal edits, add `--detail edge`.
- If an `.srt` or `.vtt` file exists alongside the video, pass `--transcript-file "<subs.vtt>"`.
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
- `audio_peak_db` / `silence_spans` / `transcript` / `ocr_snippet`: Cross-reference speech cues or silent visual bursts.

### Step 3 — Zoom-On-Demand (Budget: Max 3–5 Frames Per Query)

Inspect only the timestamps that require visual verification (reading code, compiler errors, UI labels):

```bash
vdr inspect "<video>" --time <suggested_ts> --roi <x,y,w,h> --format json
```

- **Always pass `--roi <changed_roi>` when inspecting small text or terminal output.** `vdr inspect` downscales full frames to 720p (`1280`px) to save tokens, whereas `--roi` preserves native source resolution (up to `1568`px) so small fonts remain razor-sharp.
- Read the resulting PNG at `output_path` using your image/file reader tool.
- Stay within **3–5 `vdr inspect` calls per user question** unless the user explicitly asks for exhaustive frame-by-frame analysis.

---

## Command Reference

```bash
# Default scene-level index (cached in OS cache dir; follow-up queries take <10ms)
vdr index demo.mp4

# High-sensitivity edge mode for faint UI/code diffs
vdr index demo.mp4 --detail edge --sample-fps 3

# Extract crisp ROI crop using changed_roi from index output
vdr inspect demo.mp4 --time 42.5 --roi 0.5,0.6667,0.5,0.3333

# Extract full frame (capped at 1280px long-edge) to a custom path
vdr inspect demo.mp4 --time 18.0 --out frame18.png --format path

# Check cache usage or clear stale entries
vdr cache list
vdr cache clear
```
