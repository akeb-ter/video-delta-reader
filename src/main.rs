use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};

use video_delta_reader::cache::{cache_stats, clear_cache, resolve_cache_dir};
use video_delta_reader::config::{
    DEFAULT_BUDGET_WARN, DEFAULT_MAX_TOKENS, DeltaProfile, DetailMode, IndexConfig, IndexLevel,
    InspectConfig, InspectFormat, NormalizedRoi, PixelRect, RevealMode, TemporalProbeMode,
    VideoProfilePreset,
};
use video_delta_reader::error::Result;
use video_delta_reader::{check_environment, index_video, inspect_frame};

#[derive(Parser)]
#[command(
    name = "vdr",
    version,
    about = "Video Delta Reader — Temporal Delta Compression + Zoom-On-Demand for LLM agents"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run zero-token delta/audio pre-pass and emit a compact JSON timeline.
    Index(IndexArgs),
    /// Fast-seek to a timestamp and extract a cropped/capped PNG frame.
    Inspect(InspectArgs),
    /// Check system prerequisites (ffmpeg, ffprobe, yt-dlp, whisper, cache).
    Doctor(DoctorArgs),
    /// Inspect or clear the local vdr cache.
    Cache(CacheArgs),
    /// Run native MCP server over stdio exposing `video_index` and `video_inspect`.
    Mcp,
}

#[derive(Args)]
struct IndexArgs {
    /// Local video file path or http(s):// URL (requires yt-dlp for URLs).
    input: String,

    /// Frame sampling rate for the delta pre-pass.
    #[arg(long, default_value_t = 2.0)]
    sample_fps: f64,

    /// Visual analysis mode ('standard' or 'edge' Sobel filter).
    #[arg(long, value_enum, default_value_t = DetailMode::Standard)]
    detail: DetailMode,

    /// Video content preset ('auto', 'screen', 'talking', or 'action').
    #[arg(long, value_enum, default_value_t = VideoProfilePreset::Auto)]
    profile: VideoProfilePreset,

    /// Normalized ROI crop `x,y,w,h` in 0.0..1.0 to restrict delta analysis (useful for split-screen/PiP).
    #[arg(long)]
    roi: Option<String>,

    /// Granularity level ('chapters', 'scenes', or 'events').
    #[arg(long, value_enum, default_value_t = IndexLevel::Scenes)]
    level: IndexLevel,

    /// Window start timestamp in seconds.
    #[arg(long)]
    start: Option<f64>,

    /// Window end timestamp in seconds.
    #[arg(long)]
    end: Option<f64>,

    /// Soft token ceiling triggering auto-downgrade to coarser hierarchy.
    #[arg(long, default_value_t = DEFAULT_MAX_TOKENS)]
    max_tokens: usize,

    /// Skip audio RMS and speech processing.
    #[arg(long)]
    no_audio: bool,

    /// Skip automatic subtitle fetching/alignment for remote URLs.
    #[arg(long)]
    no_subs: bool,

    /// Subtitle language(s) for remote URLs ('auto' prefers en + video native language, or pass e.g. 'ja,en').
    #[arg(long, default_value = "auto")]
    sub_lang: String,

    /// Optional Whisper GGML model (tiny.en, tiny, base.en, base; requires --features whisper).
    #[arg(long)]
    whisper_model: Option<String>,

    /// Optional Whisper language code (e.g. 'en', 'es', 'ja'; omit for auto-detect on multilingual models).
    #[arg(long)]
    whisper_lang: Option<String>,

    /// Optional .srt or .vtt transcript file to align with scenes.
    #[arg(long)]
    transcript_file: Option<PathBuf>,

    /// Optional OCR mode (`auto` for tesseract/OS OCR, or custom `<cmd> <png>` binary).
    #[arg(long, alias = "ocr-cmd")]
    ocr: Option<String>,

    /// Native-resolution temporal/flicker probe mode (`off`, `auto`, or `on`).
    #[arg(long, value_enum, default_value_t = TemporalProbeMode::Auto)]
    temporal_probe: TemporalProbeMode,

    /// Native-resolution temporal probe window duration in seconds (default 1.0).
    #[arg(long, default_value_t = 1.0)]
    window_sec: f64,

    /// Bypass cache read/write for this run.
    #[arg(long)]
    no_cache: bool,

    /// Override OS cache directory.
    #[arg(long)]
    cache_dir: Option<PathBuf>,

    /// Override ffmpeg binary path.
    #[arg(long)]
    ffmpeg_path: Option<PathBuf>,

    /// Override ffprobe binary path.
    #[arg(long)]
    ffprobe_path: Option<PathBuf>,

    /// Pretty-print JSON output (compact single-line by default for token efficiency).
    #[arg(long)]
    pretty: bool,
}

#[derive(Args)]
struct InspectArgs {
    /// Local video file path or http(s):// URL.
    input: String,

    /// Single timestamp in seconds to extract.
    #[arg(long, required_unless_present_any = ["times", "auto", "whole", "roi_from_event"])]
    time: Option<f64>,

    /// Comma-separated timestamps (e.g. `12.5,45.0,88.5`) to pack into one collage image.
    #[arg(long, value_delimiter = ',')]
    times: Vec<f64>,

    /// Automatically pick up to `--max-tiles` diverse settled scene keyframes into 1 storyboard collage.
    #[arg(long)]
    auto: bool,

    /// Inspect the entire video visually using paginated 3x3 storyboards (skips repeat shots by default).
    #[arg(long)]
    whole: bool,

    /// Include repeat_of duplicate scenes when running `--whole`.
    #[arg(long)]
    include_repeats: bool,

    /// Page selector for `--whole` ('all', '2', or '1-3').
    #[arg(long)]
    page: Option<String>,

    /// Maximum storyboard pages rendered in one `--whole` call.
    #[arg(long, default_value_t = 5)]
    max_pages: usize,

    /// Tiles per `--whole` storyboard page (up to 9 = 3x3).
    #[arg(long, default_value_t = 9)]
    tiles_per_page: usize,

    /// Maximum tiles included in `--auto` storyboard collage (1..=6).
    #[arg(long, default_value_t = 6)]
    max_tiles: usize,

    /// Temporal or spatial-illusion reveal transform (`auto`, `diff`, `mean`, `std`, `trails`, `bg-sub`, `bg-comp`, `flow`, `layers`, `squint`, `stereogram`, `contrast`, `rgb-split`, `sheet`).
    #[arg(long, value_enum)]
    reveal: Option<RevealMode>,

    /// Temporal window duration in seconds for `--reveal` transforms (default 1.0).
    #[arg(long, default_value_t = 1.0)]
    window_sec: f64,

    /// Force-invert reveal grayscale polarity (`--invert` or `--no-invert`).
    #[arg(long, conflicts_with = "no_invert")]
    invert: bool,

    /// Force non-inverted reveal grayscale polarity.
    #[arg(long, conflicts_with = "invert")]
    no_invert: bool,

    /// Normalized ROI crop `x,y,w,h` in 0.0..1.0 (matches `changed_roi` directly).
    #[arg(long, conflicts_with = "roi_px")]
    roi: Option<String>,

    /// Semicolon-separated normalized ROIs matching `--times` (`x,y,w,h;x,y,w,h`).
    #[arg(long, value_delimiter = ';', conflicts_with = "roi_px")]
    rois: Vec<String>,

    /// Raw pixel ROI crop `x,y,w,h`.
    #[arg(long, conflicts_with = "roi")]
    roi_px: Option<String>,

    /// Pull `changed_roi` (and default timestamp if `--time` omitted) from an indexed event ID.
    #[arg(long, conflicts_with_all = ["roi", "roi_px"])]
    roi_from_event: Option<usize>,

    /// Pack extracted tiles into one labeled composite collage PNG.
    #[arg(long)]
    collage: bool,

    /// Max long-edge dimension in pixels (defaults: 1280 full, 1568 ROI; 0 disables scaling).
    #[arg(long)]
    max_dim: Option<u32>,

    /// Destination PNG file path (defaults to `<cache_dir>/frames/...`).
    #[arg(long)]
    out: Option<PathBuf>,

    /// Output format: json metadata, bare file path, or json+base64 PNG.
    #[arg(long, value_enum, default_value_t = InspectFormat::Json)]
    format: InspectFormat,

    /// Soft warning threshold for inspect calls per video (0 disables warning).
    #[arg(long, default_value_t = DEFAULT_BUDGET_WARN)]
    budget_warn: u32,

    /// Override OS cache directory.
    #[arg(long)]
    cache_dir: Option<PathBuf>,

    /// Override ffmpeg binary path.
    #[arg(long)]
    ffmpeg_path: Option<PathBuf>,

    /// Override ffprobe binary path.
    #[arg(long)]
    ffprobe_path: Option<PathBuf>,
}

#[derive(Args)]
struct DoctorArgs {
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    #[arg(long)]
    ffmpeg_path: Option<PathBuf>,
    #[arg(long)]
    ffprobe_path: Option<PathBuf>,
}

#[derive(Args)]
struct CacheArgs {
    #[command(subcommand)]
    action: CacheAction,
    #[arg(long, global = true)]
    cache_dir: Option<PathBuf>,
}

#[derive(Subcommand)]
enum CacheAction {
    /// Print resolved cache directory path.
    Path,
    /// Show cached file counts and total size.
    List,
    /// Delete cached indexes, frames, and state.
    Clear {
        /// Also delete downloaded URL videos and Whisper models.
        #[arg(long)]
        all: bool,
    },
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Index(args) => {
            let roi = args.roi.as_deref().map(NormalizedRoi::parse).transpose()?;
            let cfg = IndexConfig {
                sample_fps: args.sample_fps,
                detail: args.detail,
                profile_preset: args.profile,
                roi,
                level: args.level,
                start_sec: args.start,
                end_sec: args.end,
                max_tokens: args.max_tokens,
                no_audio: args.no_audio,
                no_subs: args.no_subs,
                sub_lang: args.sub_lang,
                whisper_model: args.whisper_model,
                whisper_lang: args.whisper_lang,
                transcript_file: args.transcript_file,
                ocr_cmd: args.ocr,
                temporal_probe: args.temporal_probe,
                temporal_window_sec: args.window_sec,
                no_cache: args.no_cache,
                cache_dir: args.cache_dir,
                ffmpeg_path: args.ffmpeg_path,
                ffprobe_path: args.ffprobe_path,
                profile: DeltaProfile::default(),
            };
            let resp = index_video(&args.input, &cfg)?;
            let out = if args.pretty {
                serde_json::to_string_pretty(&resp)?
            } else {
                serde_json::to_string(&resp)?
            };
            println!("{out}");
        }
        Commands::Inspect(args) => {
            let roi = args.roi.as_deref().map(NormalizedRoi::parse).transpose()?;
            let rois = args
                .rois
                .iter()
                .map(|r| NormalizedRoi::parse(r))
                .collect::<Result<Vec<_>>>()?;
            let roi_px = args.roi_px.as_deref().map(PixelRect::parse).transpose()?;
            let time_sec = args
                .time
                .unwrap_or_else(|| args.times.first().copied().unwrap_or(0.0));
            let reveal_invert = if args.invert {
                Some(true)
            } else if args.no_invert {
                Some(false)
            } else {
                None
            };
            let cfg = InspectConfig {
                time_sec,
                times_sec: args.times,
                roi,
                rois,
                roi_px,
                roi_from_event: args.roi_from_event,
                collage: args.collage,
                auto_storyboard: args.auto,
                whole_video: args.whole,
                include_repeats: args.include_repeats,
                page: args.page,
                max_pages: args.max_pages,
                tiles_per_page: args.tiles_per_page,
                max_tiles: args.max_tiles,
                reveal: args.reveal,
                window_sec: args.window_sec,
                reveal_invert,
                max_dim: args.max_dim,
                out_path: args.out,
                format: args.format,
                budget_warn: args.budget_warn,
                cache_dir: args.cache_dir,
                ffmpeg_path: args.ffmpeg_path,
                ffprobe_path: args.ffprobe_path,
            };
            let out = inspect_frame(&args.input, &cfg)?;
            match args.format {
                InspectFormat::Path => println!("{}", out.output_path),
                InspectFormat::Json | InspectFormat::Base64 => {
                    println!("{}", serde_json::to_string_pretty(&out)?);
                }
            }
        }
        Commands::Doctor(args) => {
            let report = check_environment(
                args.ffmpeg_path.as_deref(),
                args.ffprobe_path.as_deref(),
                args.cache_dir.as_deref(),
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Cache(args) => {
            let dir = resolve_cache_dir(args.cache_dir.as_deref())?;
            match args.action {
                CacheAction::Path => println!("{}", dir.display()),
                CacheAction::List => {
                    let stats = cache_stats(&dir)?;
                    println!("{}", serde_json::to_string_pretty(&stats)?);
                }
                CacheAction::Clear { all } => {
                    clear_cache(&dir, all)?;
                    println!("cleared cache at {}", dir.display());
                }
            }
        }
        Commands::Mcp => {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            rt.block_on(video_delta_reader::mcp::run_stdio_server())?;
        }
    }
    Ok(())
}
