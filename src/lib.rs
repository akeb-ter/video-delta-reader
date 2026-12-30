pub mod audio;
pub mod cache;
pub mod config;
pub mod delta;
pub mod error;
pub mod ffmpeg;
pub mod inspect;
pub mod mcp;
pub mod motion;
pub mod ocr;
pub mod source;
pub mod temporal;
pub mod timeline;

#[cfg(feature = "whisper")]
pub mod whisper;

use std::path::Path;

use crate::audio::analyze_audio;
use crate::cache::{
    compute_index_cache_key, fast_file_fingerprint, read_cached_json, resolve_cache_dir,
    write_cached_json, write_last_index_key,
};
use crate::config::{DeltaProfile, IndexConfig};
use crate::delta::DeltaAnalyzer;
use crate::error::{Result, VdrError};
use crate::ffmpeg::{DoctorReport, RgbFrameReader, ToolPaths, probe_video, run_doctor};
use crate::inspect::InspectOutput;
use crate::source::resolve_source_full;
use crate::timeline::{CachedIndex, VideoIndexResponse, build_cached_index, project_index};

/// Runs or retrieves the cached pre-pass timeline index for a local file or `http(s)://` URL.
pub fn index_video(input: &str, cfg: &IndexConfig) -> Result<VideoIndexResponse> {
    if !cfg.sample_fps.is_finite() || cfg.sample_fps <= 0.0 || cfg.sample_fps > 30.0 {
        return Err(VdrError::InvalidInput(format!(
            "--sample-fps must be in (0.0, 30.0], got {}",
            cfg.sample_fps
        )));
    }
    if let (Some(s), Some(e)) = (cfg.start_sec, cfg.end_sec)
        && e < s
    {
        return Err(VdrError::InvalidInput(format!(
            "--end ({e}) must be >= --start ({s})"
        )));
    }

    let cache_dir = resolve_cache_dir(cfg.cache_dir.as_deref())?;
    let want_subs = !cfg.no_subs && cfg.transcript_file.is_none() && !cfg.no_audio;
    let source = resolve_source_full(input, &cache_dir, want_subs, &cfg.sub_lang)?;
    let file_fp = fast_file_fingerprint(&source.local_path)?;
    let cache_key = compute_index_cache_key(&file_fp, cfg)?;

    if !cfg.no_cache
        && let Some(cached) = read_cached_json::<CachedIndex>(&cache_dir, &cache_key)?
    {
        let _ = write_last_index_key(&cache_dir, &file_fp, &cache_key);
        return project_index(&cached, cfg, true);
    }

    let tools = ToolPaths::discover(cfg.ffmpeg_path.as_deref(), cfg.ffprobe_path.as_deref())?;
    let meta = probe_video(&tools, &source.local_path)?;
    let index_roi_px = cfg
        .roi
        .map(|r| r.to_pixel_rect(meta.width, meta.height))
        .transpose()?;
    let (analysis_src_w, analysis_src_h) = match index_roi_px {
        Some(r) => (r.w, r.h),
        None => (meta.width, meta.height),
    };
    let eff_profile = if analysis_src_w > 0 && analysis_src_h > 0 {
        DeltaProfile::for_video(analysis_src_w, analysis_src_h, cfg.profile_preset)
    } else {
        cfg.profile.clone()
    };

    let mut frame_reader = RgbFrameReader::open_rgb24_with_roi(
        &tools,
        &source.local_path,
        cfg.sample_fps,
        eff_profile.analysis_width,
        eff_profile.analysis_height,
        index_roi_px,
    )?;
    let mut analyzer = DeltaAnalyzer::new(eff_profile.clone(), cfg.detail, cfg.sample_fps);
    let mut frame_buf = Vec::new();
    while frame_reader.next_frame(&mut frame_buf)? {
        analyzer.push_rgb_frame(&frame_buf);
    }
    let delta = analyzer.finish();

    let audio = analyze_audio(
        &tools,
        &source.local_path,
        meta.has_audio,
        cfg,
        &cache_dir,
        source.subtitle_path.as_deref(),
    )?;
    let mut eff_cfg = cfg.clone();
    eff_cfg.profile = eff_profile;
    let cached = build_cached_index(
        &source.display_name,
        &meta,
        &delta,
        &audio,
        &eff_cfg,
        &tools,
        &source.local_path,
    )?;

    if !cfg.no_cache {
        write_cached_json(&cache_dir, &cache_key, &cached)?;
        write_last_index_key(&cache_dir, &file_fp, &cache_key)?;
    }

    project_index(&cached, cfg, false)
}

/// Inspects a single frame (full or ROI-cropped) at the specified timestamp.
pub fn inspect_frame(input: &str, cfg: &config::InspectConfig) -> Result<InspectOutput> {
    inspect::inspect_frame(input, cfg)
}

/// Checks local tool availability (`ffmpeg`, `ffprobe`, `yt-dlp`, whisper feature, cache path).
pub fn check_environment(
    ffmpeg_override: Option<&Path>,
    ffprobe_override: Option<&Path>,
    cache_dir_override: Option<&Path>,
) -> Result<DoctorReport> {
    let cache_dir = resolve_cache_dir(cache_dir_override)?;
    Ok(run_doctor(ffmpeg_override, ffprobe_override, &cache_dir))
}
