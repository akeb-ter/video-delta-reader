#!/usr/bin/env python3
"""Benchmark `--temporal-probe off` vs `auto` vs `on` across video categories + synthetics.

Generates synthetic test clips for:
  1. flicker_hidden: static text/block masked inside 30fps dot flicker (normal misses, diff catches)
  2. uniform_noise: pure stationary 30fps TV static (negative control; must NOT false-positive)
  3. squint_low_contrast: ultra-faint 4-luma-step shape on gray background
  4. moving_trails: small fast object crossing frame horizontally
  5. stereogram: shifted periodic random-dot strip pattern

And optionally evaluates user-supplied real clips / YouTube URLs / directories.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _rand_byte(seed: int) -> int:
    x = ((seed * 6364136223846793005) + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 33
    x = (x * 0xFF51AFD7ED558CCD) & 0xFFFFFFFFFFFFFFFF
    return 245 if (x & 1) == 0 else 10


def _encode_gray_frames(ffmpeg: str, w: int, h: int, fps: int, frames: list[bytes], out_path: Path) -> None:
    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "pipe:0", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(f)
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg synthetic encode failed for {out_path}")


def generate_synthetics(ffmpeg: str, work_dir: Path) -> list[dict]:
    work_dir.mkdir(parents=True, exist_ok=True)
    w, h = 256, 192
    specs = []

    # 1. Flicker-hidden block in dot noise
    frames = []
    for t in range(45):
        buf = bytearray(w * h)
        for y in range(h):
            for x in range(w):
                i = y * w + x
                if 20 <= y < 172 and 24 <= x < 232:
                    in_fg = 56 <= y < 136 and 64 <= x < 192
                    buf[i] = _rand_byte(i) if in_fg else _rand_byte(i ^ (t * 999983))
                else:
                    buf[i] = 18
        frames.append(bytes(buf))
    p1 = work_dir / "syn_flicker_hidden.mp4"
    _encode_gray_frames(ffmpeg, w, h, 30, frames, p1)
    specs.append({"name": "syn_flicker_hidden", "input": str(p1), "expect_signal": True, "expected_reveal": "diff"})

    # 2. Pure uniform random static (negative control)
    frames = []
    for t in range(45):
        buf = bytearray(_rand_byte((i) ^ (t * 999983)) for i in range(w * h))
        frames.append(bytes(buf))
    p2 = work_dir / "syn_uniform_noise.mp4"
    _encode_gray_frames(ffmpeg, w, h, 30, frames, p2)
    specs.append({"name": "syn_uniform_noise", "input": str(p2), "expect_signal": False, "expected_reveal": None})

    # 3. Fast transient moving dot across quiet dark room
    frames = []
    for t in range(30):
        buf = bytearray([20] * (w * h))
        cx = 20 + t * 7
        for y in range(88, 104):
            for x in range(cx, min(cx + 12, w)):
                buf[y * w + x] = 235
        frames.append(bytes(buf))
    p3 = work_dir / "syn_moving_trails.mp4"
    _encode_gray_frames(ffmpeg, w, h, 30, frames, p3)
    specs.append({"name": "syn_moving_trails", "input": str(p3), "expect_signal": None, "expected_reveal": "trails"})

    # 4. Ultra-low-contrast squint shape (luminance step 100 vs 105)
    base = bytearray([100] * (w * h))
    for y in range(48, 144):
        for x in range(64, 192):
            base[y * w + x] = 105
    p4 = work_dir / "syn_squint_low_contrast.mp4"
    _encode_gray_frames(ffmpeg, w, h, 30, [bytes(base)] * 30, p4)
    specs.append({"name": "syn_squint_low_contrast", "input": str(p4), "expect_signal": False, "expected_reveal": "contrast"})

    # 5. Magic-Eye horizontal autostereogram strip
    period = 32
    sbuf = bytearray(w * h)
    for y in range(h):
        for x in range(w):
            in_band = 50 <= y < 140 and 70 <= x < 186
            p = period - 6 if in_band else period
            sbuf[y * w + x] = _rand_byte(y * 997 + x) if x < p else sbuf[y * w + x - p]
    p5 = work_dir / "syn_stereogram.mp4"
    _encode_gray_frames(ffmpeg, w, h, 30, [bytes(sbuf)] * 30, p5)
    specs.append({"name": "syn_stereogram", "input": str(p5), "expect_signal": False, "expected_reveal": "stereogram"})

    # 6. Kinetic RDK scroll + decoy static trails overlay (simulates MixFont Ghost Font illusion)
    rw, rh = 640, 360
    tex_bg = bytearray(_rand_byte(i + 17) for i in range(rw * rh))
    tex_fg = bytearray(_rand_byte(i + 99991) for i in range(rw * rh))
    frames = []
    for t in range(30):
        buf = bytearray(rw * rh)
        sy_bg = t * 4
        sy_fg = -t * 4
        for y in range(rh):
            rb = ((y + sy_bg) % rh) * rw
            rf = ((y + sy_fg) % rh) * rw
            in_y_fg = 130 <= y < 230
            in_y_decoy = 36 <= y < 92
            for x in range(rw):
                if in_y_fg and 180 <= x < 460:
                    v = tex_fg[rf + x]
                else:
                    v = tex_bg[rb + x]
                if in_y_decoy and 120 <= x < 520 and v > 105:
                    v = 105
                buf[y * rw + x] = v
        frames.append(bytes(buf))
    p6 = work_dir / "syn_rdk_scroll_decoy.mp4"
    _encode_gray_frames(ffmpeg, rw, rh, 30, frames, p6)
    specs.append({"name": "syn_rdk_scroll_decoy", "input": str(p6), "expect_signal": True, "expected_reveal": "layers"})

    # 7. Horizontal kinetic RDK scroll (dx=+5)
    frames = []
    for t in range(24):
        buf = bytearray(w * h)
        sx_bg = t * 5
        sx_fg = -t * 5
        for y in range(h):
            in_y = 60 <= y < 132
            for x in range(w):
                if in_y and 64 <= x < 192:
                    buf[y * w + x] = tex_fg[y * rw + ((x + sx_fg) % w)]
                else:
                    buf[y * w + x] = tex_bg[y * rw + ((x + sx_bg) % w)]
        frames.append(bytes(buf))
    p7 = work_dir / "syn_rdk_horizontal.mp4"
    _encode_gray_frames(ffmpeg, w, h, 30, frames, p7)
    specs.append({"name": "syn_rdk_horizontal", "input": str(p7), "expect_signal": True, "expected_reveal": "bg_comp"})

    # 8. Multi-speed 2-layer foreground scene
    frames = []
    for t in range(24):
        buf = bytearray(tex_bg[: w * h])
        for y in range(32, 84):
            for x in range(32, 112):
                buf[y * w + x] = tex_bg[y * rw + ((x + t * 5) % w)]
        for y in range(110, 168):
            for x in range(120, 224):
                buf[y * w + x] = tex_bg[((y - t * 5) % h) * rw + x]
        frames.append(bytes(buf))
    p8 = work_dir / "syn_multi_speed_layers.mp4"
    _encode_gray_frames(ffmpeg, w, h, 30, frames, p8)
    specs.append({"name": "syn_multi_speed_layers", "input": str(p8), "expect_signal": True, "expected_reveal": "layers"})

    return specs


def run_vdr_index(vdr_bin: str, inp: str, probe: str, cache_dir: Path, extra_flags: list[str]) -> tuple[dict, float]:
    cmd = [
        vdr_bin, "index", inp,
        "--no-audio", "--no-subs", "--no-cache",
        "--temporal-probe", probe,
        "--cache-dir", str(cache_dir),
        *extra_flags,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    dt = time.perf_counter() - t0
    return json.loads(proc.stdout), dt


def run_vdr_reveal(vdr_bin: str, inp: str, mode: str, ts: float, cache_dir: Path) -> tuple[dict, float]:
    cmd = [
        vdr_bin, "inspect", inp,
        "--time", f"{ts:.3f}",
        "--reveal", mode,
        "--format", "json",
        "--cache-dir", str(cache_dir),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    dt = time.perf_counter() - t0
    return json.loads(proc.stdout), dt


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark vdr normal (--temporal-probe off) vs auto vs on.")
    parser.add_argument("--vdr-bin", default="target/release/vdr", help="Path to vdr executable")
    parser.add_argument("--cache-dir", default=None, help="Shared cache dir (uses isolated temp dir if omitted)")
    parser.add_argument("--target", action="append", default=[], help="Extra <name>=<path_or_url> targets")
    parser.add_argument("--ocr", default=None, help="Optional --ocr mode (e.g. auto) for OCR hit check")
    args = parser.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("error: ffmpeg not found on PATH", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="vdr_tbench_") as tmp_str:
        tmp = Path(tmp_str)
        cache_dir = Path(args.cache_dir) if args.cache_dir else (tmp / "cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        targets = generate_synthetics(ffmpeg, tmp / "clips")
        for spec in args.target:
            if "=" in spec:
                name, path = spec.split("=", 1)
            else:
                name, path = Path(spec).stem, spec
            targets.append({"name": name, "input": path, "expect_signal": None, "expected_reveal": None})

        extra = ["--ocr", args.ocr] if args.ocr else []
        rows = []
        for item in targets:
            row = {"name": item["name"], "expect_signal": item["expect_signal"]}
            for mode in ("off", "auto", "on"):
                res, dt = run_vdr_index(args.vdr_bin, item["input"], mode, cache_dir, extra)
                meta = res.get("meta", {})
                sigs = [ev["temporal"] for ev in res.get("events", []) if ev.get("temporal")]
                ocrs = [ev.get("ocr_snippet") for ev in res.get("events", []) if ev.get("ocr_snippet")]
                row[mode] = {
                    "sec": round(dt, 3),
                    "tokens": meta.get("estimated_tokens", 0),
                    "scenes": meta.get("total_scenes", 0),
                    "probed": meta.get("temporal_windows_probed", 0),
                    "signals": len(sigs),
                    "kinds": sorted({s["kind"] for s in sigs}),
                    "ocr": ocrs[0] if ocrs else "",
                }
            auto_rev, rev_dt = run_vdr_reveal(args.vdr_bin, item["input"], "auto", 0.2, cache_dir)
            row["reveal_auto_picked"] = auto_rev.get("reveal_mode_used")
            row["reveal_sec"] = round(rev_dt, 3)
            row["reveal_scores"] = auto_rev.get("reveal_scores")
            rows.append(row)

        print("| Target | Profile | Off (s / tok) | Auto (s / tok / sig) | On (s / tok / sig) | Expect Sig | Auto Reveal (s) |")
        print("|---|---|---|---|---|---|---|")
        for r in rows:
            o, a, n = r["off"], r["auto"], r["on"]
            off_s = f"{o['sec']}s / {o['tokens']}"
            auto_s = f"{a['sec']}s / {a['tokens']} / {a['signals']} ({a['probed']}w)"
            on_s = f"{n['sec']}s / {n['tokens']} / {n['signals']} ({n['probed']}w)"
            exp = "any" if r["expect_signal"] is None else ("yes" if r["expect_signal"] else "no")
            print(f"| `{r['name']}` | {o['scenes']} sc | {off_s} | {auto_s} | {on_s} | {exp} | `{r['reveal_auto_picked']}` ({r['reveal_sec']}s) |")

        print("\n### Detailed Signals & OCR Check")
        print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
