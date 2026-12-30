---
description: Read and analyze a local video or URL token-efficiently using Video Delta Reader (vdr)
argument-hint: <video_path_or_url> [question]
---

Analyze the video provided in `$ARGUMENTS` using **Video Delta Reader (`vdr`)** with its strict 2-stage protocol — **never** dump 1 FPS frames or contact sheets first.

## Protocol

1. **Stage 1 — Compact Index (`0` vision tokens):**
   - **If MCP (`vdr`) is available and the input is a local file:** call `video_index` on the path (`detail: "edge"` for coding/UI tutorials, `ocr: "auto"` when text may appear).
   - **Otherwise (or for YouTube/HTTP URLs):** run `vdr index "<path_or_url>" --detail edge --ocr auto` (for URLs, `yt-dlp` must be installed).
   - If the index auto-downgrades to `chapters` or `scenes`, drill down on the relevant timestamp window with `--level scenes|events --start <t0> --end <t1>`.

2. **Stage 2 — Targeted Visual Inspection:**
   - Read the JSON timeline first (`events`, `changed_roi`, `suggested_ts`, `audio_class`, `visual`, `ocr_snippet`, `temporal`).
   - **Normal / spoken / UI videos:** call `video_inspect` (or `vdr inspect`) sparingly (default budget: 1–5 frames or 1 collage) at `suggested_ts` / `changed_roi`.
   - **Silent / visual-only videos (no speech, no text):** call `video_inspect` with `mode: "whole"` (`--whole --page all`) to inspect the adaptive `≤768px` storyboard strip.
   - **Hidden motion / optical illusions / Ghost Font:** when `temporal` signals appear, call `video_inspect` with `reveal: "layers"` (or `vdr inspect --reveal layers`).
   - For terminal agents that can read local image files, prefer `return_mode: "path"` to keep token overhead minimal.

3. **Answer:**
   - Answer the user's question concisely, citing exact timestamps (`t=...s`) and verified details actually seen in the index or inspected frames.
   - Do not guess visual details from uninspected frames.
