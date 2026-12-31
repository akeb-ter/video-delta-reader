# Contributing to Video Delta Reader (`vdr`)

Thanks for helping improve `vdr`! This guide covers local setup, required checks, architecture boundaries, and pull request rules.

## Prerequisites

- **Rust**: `1.88+` (2024 edition, see `Cargo.toml`) with `rustfmt` and `clippy`
- **FFmpeg**: `ffmpeg` and `ffprobe` available on your `PATH` (verify with `vdr doctor`)
- **Python 3.12+** *(optional)*: required only to run `benches/token_compare.py`
- **C/C++ build toolchain** *(optional)*: required only if building `--features whisper` (`whisper-rs`)

## Local Setup & Checks

Clone the repo and run the same checks enforced by [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

```bash
git clone https://github.com/akeb-ter/video-delta-reader.git
cd video-delta-reader

# Formatting & lints (CI fails on any warning)
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings

# Unit & integration tests
cargo test --all-targets

# Release build
cargo build --release
```

### Optional Checks

- **Whisper feature build** (when touching `src/whisper.rs` or `src/audio.rs`):
  ```bash
  cargo test --features whisper
  ```
- **Benchmark smoke test** (required when modifying `src/delta.rs`, `src/temporal.rs`, `src/inspect.rs`, or `src/timeline.rs`):
  ```bash
  python benches/token_compare.py --video path/to/sample.mp4 --vdr-bin target/release/vdr
  ```

## Architecture Map

| Path | Responsibility |
| --- | --- |
| `src/main.rs` / `src/lib.rs` | CLI entrypoint (`clap`) and library exports |
| `src/config.rs` | Thresholds, `SCHEMA_VERSION`, and runtime configuration |
| `src/source.rs` / `src/ffmpeg.rs` | Local/URL source resolution and `ffmpeg`/`ffprobe` subprocess pipes |
| `src/delta.rs` | Downscaled frame differencing, histogram cuts, border HSV drift, edge mode |
| `src/temporal.rs` | Windowed temporal aggregation (`WindowAccum`), motion/ghost detection |
| `src/motion.rs` | Motion scoring and spike grouping |
| `src/audio.rs` / `src/whisper.rs` | 16 kHz PCM RMS energy windows, silence detection, optional Whisper STT |
| `src/ocr.rs` | Optional on-frame OCR extraction |
| `src/timeline.rs` | Chapter/event packing, token budgeting, and JSON serialization |
| `src/inspect.rs` | Stage 2 frame extraction, normalized ROI cropping, collages, `--reveal` modes |
| `src/cache.rs` | Partial-hash (`64 KiB`) local index caching |
| `src/mcp.rs` | Stdio MCP server (`video_index`, `video_inspect`) |
| `src/error.rs` | Typed error definitions (`thiserror`) |
| `SKILL.md` / `server.json` | Agent skill instructions and MCP registry metadata |
| `benches/token_compare.py` | Token-cost comparison harness against 1 FPS baselines |

## Contract & Token-Budget Guardrails

`vdr` is an interface for LLM agents; keeping its outputs predictable and token-lean is critical:

1. **JSON Schema (`SCHEMA_VERSION`)**: Do not make breaking changes to `vdr index` JSON output without bumping `SCHEMA_VERSION` in `src/config.rs` and explaining the migration in your PR.
2. **Agent & MCP Sync**: If you add, rename, or change CLI flags, MCP parameters (`video_index` / `video_inspect`), or output fields, update `SKILL.md`, `README.md`, and `server.json` in the same PR.
3. **Token & Accuracy Regressions**: Any PR touching delta detection, temporal probing, timeline packing, or frame inspection (`src/delta.rs`, `src/temporal.rs`, `src/timeline.rs`, `src/inspect.rs`) must include `benches/token_compare.py` before/after output in the PR description.

## Workflow & Pull Requests

1. **Open an issue first** before starting large features, new CLI subcommands, or schema changes so we can align on design before you invest time. Small bug fixes, docs, and test improvements can go straight to a PR.
2. **Branch from `main`** and keep PRs focused on a single concern.
3. **Use Conventional Commits** in commit messages and PR titles:
   - `feat:` new capability or flag
   - `fix:` bug fix
   - `perf:` speed or token-efficiency improvement
   - `docs:` README, `SKILL.md`, or `CONTRIBUTING.md` updates
   - `refactor:` / `test:` / `chore:` internal cleanup, tests, or CI
4. **Complete the [PR template checklist](.github/pull_request_template.md)** before requesting review.

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
