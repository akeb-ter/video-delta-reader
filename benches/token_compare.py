#!/usr/bin/env python3
"""
Token-cost and QA-accuracy benchmark comparing:
  1. Brute-force 1 FPS full frames
  2. 4x4 Contact Sheets (1920x1080)
  3. Video Delta Reader (vdr index JSON + targeted ROI inspect frames)

Offline mode runs with zero API keys. Pass --run-llm with a rubric JSON to
score answer accuracy via Anthropic / OpenAI / Gemini APIs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any


def estimate_vision_tokens(width: int, height: int, provider: str) -> int:
    """Deterministic provider-calibrated vision token estimator."""
    w, h = max(1, width), max(1, height)
    if provider == "anthropic":
        # Claude scales long edge <= 1568 and charges ~ceil(w * h / 750)
        scale = min(1.0, 1568.0 / max(w, h))
        sw, sh = int(w * scale), int(h * scale)
        return math.ceil((sw * sh) / 750.0)
    if provider == "openai":
        # GPT-4o high detail: scale fit 2048, shortest side <= 768, 85 + 170 * 512px tiles
        scale_box = min(1.0, 2048.0 / max(w, h))
        sw, sh = w * scale_box, h * scale_box
        scale_short = min(1.0, 768.0 / min(sw, sh))
        sw, sh = int(sw * scale_short), int(sh * scale_short)
        tiles = math.ceil(sw / 512.0) * math.ceil(sh / 512.0)
        return 85 + 170 * tiles
    if provider == "gemini":
        # Gemini: <= 384x384 = 258 tokens; otherwise 768x768 grid tiles * 258
        if w <= 384 and h <= 384:
            return 258
        tiles = math.ceil(w / 768.0) * math.ceil(h / 768.0)
        return 258 * tiles
    raise ValueError(f"unsupported provider: {provider}")


def run_vdr_index(vdr_bin: str, video: str) -> tuple[dict[str, Any], str]:
    proc = subprocess.run(
        [vdr_bin, "index", video],
        capture_output=True,
        text=True,
        check=True,
    )
    raw = proc.stdout.strip()
    return json.loads(raw), raw


def parse_resolution(res: str) -> tuple[int, int]:
    parts = res.lower().split("x")
    if len(parts) != 2:
        return 1920, 1080
    return int(parts[0]), int(parts[1])


def evaluate_rubric_recall(index_data: dict[str, Any], rubric: dict[str, Any]) -> dict[str, Any]:
    events = index_data.get("events", [])
    questions = rubric.get("questions", [])
    hits = 0
    details = []
    for q in questions:
        target_ts = float(q["expected_ts"])
        tol = float(q.get("tolerance_sec", 2.0))
        matched = any(
            abs(ev.get("suggested_ts", -1e9) - target_ts) <= tol
            or (ev["start"] - tol <= target_ts <= ev["end"] + tol)
            for ev in events
        )
        if matched:
            hits += 1
        details.append({"id": q["id"], "expected_ts": target_ts, "recalled": matched})
    recall = (hits / len(questions)) if questions else 1.0
    return {"recall": recall, "hits": hits, "total": len(questions), "details": details}


def maybe_run_llm_eval(
    provider: str,
    model: str | None,
    index_raw: str,
    rubric: dict[str, Any],
) -> dict[str, Any]:
    """Optional online LLM accuracy scorer using stdlib urllib (zero extra deps)."""
    questions = rubric.get("questions", [])
    if not questions:
        return {"skipped": "no questions in rubric"}

    prompt = (
        "You are evaluating a video timeline index JSON. Answer each question concisely "
        "using ONLY the provided timeline.\n\nTIMELINE:\n"
        f"{index_raw}\n\nQUESTIONS:\n"
        + "\n".join(f"- {q['id']}: {q['prompt']}" for q in questions)
    )

    if provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            return {"error": "OPENAI_API_KEY is not set"}
        payload = {
            "model": model or "gpt-4o-mini",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"]
    elif provider == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            return {"error": "ANTHROPIC_API_KEY is not set"}
        payload = {
            "model": model or "claude-3-5-haiku-latest",
            "max_tokens": 600,
            "messages": [{"role": "user", "content": prompt}],
        }
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["content"][0]["text"]
    elif provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            return {"error": "GEMINI_API_KEY is not set"}
        m = model or "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={api_key}"
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["candidates"][0]["content"]["parts"][0]["text"]
    else:
        return {"error": f"unsupported provider {provider}"}

    lower = text.lower()
    passed = 0
    for q in questions:
        must_include = [s.lower() for s in q.get("must_include", [])]
        if all(tok in lower for tok in must_include):
            passed += 1
    return {
        "provider": provider,
        "qa_accuracy": passed / len(questions),
        "passed": passed,
        "total": len(questions),
        "raw_response": text,
    }


def compute_comparison(
    index_data: dict[str, Any],
    index_raw: str,
    inspect_frames: int,
    provider: str,
    collage: bool = False,
) -> dict[str, Any]:
    meta = index_data["meta"]
    duration = max(1.0, float(meta["duration_sec"]))
    src_w, src_h = parse_resolution(meta["resolution"])

    # 1 FPS baseline (often downscaled to 1280x720 by typical pipelines)
    fps1_frames = math.ceil(duration)
    fps1_tokens = fps1_frames * estimate_vision_tokens(min(src_w, 1280), min(src_h, 720), provider)

    # 4x4 contact sheets (16 seconds per 1920x1080 composite image)
    sheet_count = max(1, math.ceil(duration / 16.0))
    sheet_tokens = sheet_count * estimate_vision_tokens(min(src_w, 1920), min(src_h, 1080), provider)

    # VDR Stage 1 text + Stage 2 targeted ROI crops (individual or single packed collage)
    vdr_text_tokens = math.ceil(len(index_raw) / 4.0)
    roi_dims: list[tuple[int, int]] = []
    for ev in index_data.get("events", []):
        roi = ev.get("changed_roi")
        if roi:
            rw = max(64, int(round(src_w * float(roi[2]))))
            rh = max(64, int(round(src_h * float(roi[3]))))
            roi_dims.append((min(rw, 1568), min(rh, 1568)))

    if not roi_dims:
        roi_dims = [(min(src_w, 1280), min(src_h, 720))]

    if collage:
        # Packed composite collage capped at 1568px long edge (typically ~1568x900 for 2x2 ROIs)
        vdr_vision_tokens = estimate_vision_tokens(1568, 900, provider)
    else:
        vdr_vision_tokens = sum(
            estimate_vision_tokens(*roi_dims[i % len(roi_dims)], provider)
            for i in range(inspect_frames)
        )
    vdr_total = vdr_text_tokens + vdr_vision_tokens

    savings_vs_1fps = 100.0 * (1.0 - (vdr_total / max(1, fps1_tokens)))
    savings_vs_sheets = 100.0 * (1.0 - (vdr_total / max(1, sheet_tokens)))

    return {
        "provider": provider,
        "duration_sec": duration,
        "resolution": meta["resolution"],
        "1fps": {"frames": fps1_frames, "tokens": fps1_tokens},
        "contact_sheet_4x4": {"sheets": sheet_count, "tokens": sheet_tokens},
        "vdr": {
            "index_text_tokens": vdr_text_tokens,
            "inspect_frames": inspect_frames,
            "inspect_vision_tokens": vdr_vision_tokens,
            "total_tokens": vdr_total,
            "savings_vs_1fps_pct": round(savings_vs_1fps, 2),
            "savings_vs_sheets_pct": round(savings_vs_sheets, 2),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare token cost & recall for VDR vs 1 FPS / contact sheets")
    parser.add_argument("--video", help="Path or URL to video (runs vdr index)")
    parser.add_argument("--vdr-json", help="Precomputed vdr index JSON path (skips running vdr)")
    parser.add_argument("--vdr-bin", default="vdr", help="Path to vdr executable")
    parser.add_argument("--inspect-frames", type=int, default=3, help="Simulated Stage-2 ROI inspect count")
    parser.add_argument("--collage", action="store_true", help="Model Stage-2 as 1 composite collage image instead of N separate images")
    parser.add_argument("--provider", choices=["anthropic", "openai", "gemini"], default="anthropic")
    parser.add_argument("--model", help="Override LLM model for --run-llm")
    parser.add_argument("--rubric", help="Path to QA rubric JSON file")
    parser.add_argument("--run-llm", action="store_true", help="Run online LLM accuracy evaluation")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args()

    if not args.video and not args.vdr_json:
        parser.error("pass either --video or --vdr-json")

    if args.vdr_json:
        raw = Path(args.vdr_json).read_text(encoding="utf-8-sig")
        index_data = json.loads(raw)
    else:
        index_data, raw = run_vdr_index(args.vdr_bin, args.video)

    result = compute_comparison(
        index_data,
        raw,
        args.inspect_frames,
        args.provider,
        collage=args.collage,
    )

    if args.rubric:
        rubric = json.loads(Path(args.rubric).read_text(encoding="utf-8"))
        result["rubric_recall"] = evaluate_rubric_recall(index_data, rubric)
        if args.run_llm:
            result["llm_eval"] = maybe_run_llm_eval(args.provider, args.model, raw, rubric)

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    v = result["vdr"]
    print(f"### VDR Token Benchmark ({result['resolution']}, {result['duration_sec']}s, provider={result['provider']})\n")
    print("| Method | Payload | Est. Tokens | vs. VDR |")
    print("| :--- | :--- | ---: | ---: |")
    print(f"| 1 FPS Full Frames | {result['1fps']['frames']} frames | {result['1fps']['tokens']:,} | {result['1fps']['tokens'] - v['total_tokens']:+,} |")
    print(f"| 4x4 Contact Sheets | {result['contact_sheet_4x4']['sheets']} sheets | {result['contact_sheet_4x4']['tokens']:,} | {result['contact_sheet_4x4']['tokens'] - v['total_tokens']:+,} |")
    print(
        f"| **VDR (Index + {v['inspect_frames']} ROI crops)** | "
        f"{v['index_text_tokens']} text + {v['inspect_vision_tokens']} vision | "
        f"**{v['total_tokens']:,}** | **{v['savings_vs_1fps_pct']}% saved vs 1 FPS** |"
    )
    if "rubric_recall" in result:
        rr = result["rubric_recall"]
        print(f"\nTimestamp/Window Recall: {rr['hits']}/{rr['total']} ({rr['recall'] * 100:.1f}%)")
    if "llm_eval" in result:
        print(f"\nLLM Eval: {json.dumps(result['llm_eval'], indent=2)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
