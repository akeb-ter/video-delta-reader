use std::path::PathBuf;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde::{Deserialize, Serialize};

use crate::cache::{bump_inspect_count, fast_file_fingerprint, resolve_cache_dir};
use crate::config::{
    DEFAULT_FULL_FRAME_MAX_DIM, DEFAULT_ROI_MAX_DIM, InspectConfig, InspectFormat, PixelRect,
};
use crate::error::{Result, VdrError};
use crate::ffmpeg::{ToolPaths, extract_single_frame_png, probe_video};
use crate::source::resolve_source;

/// Structured output returned by `vdr inspect`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InspectOutput {
    pub source: String,
    pub timestamp_sec: f64,
    pub source_resolution: String,
    pub frame_width: u32,
    pub frame_height: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roi_px: Option<PixelRect>,
    pub max_dim_applied: u32,
    pub output_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base64_png: Option<String>,
    pub inspect_count: u32,
    pub budget_warn_threshold: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_warning: Option<String>,
}

/// Extracts a high-res or ROI-cropped PNG frame at `cfg.time_sec` with resolution & budget guardrails.
pub fn inspect_frame(input: &str, cfg: &InspectConfig) -> Result<InspectOutput> {
    if !cfg.time_sec.is_finite() || cfg.time_sec < 0.0 {
        return Err(VdrError::InvalidInput(format!(
            "--time must be a non-negative finite number, got {}",
            cfg.time_sec
        )));
    }

    let cache_dir = resolve_cache_dir(cfg.cache_dir.as_deref())?;
    let source = resolve_source(input, &cache_dir)?;
    let tools = ToolPaths::discover(cfg.ffmpeg_path.as_deref(), cfg.ffprobe_path.as_deref())?;
    let meta = probe_video(&tools, &source.local_path)?;

    if meta.duration_sec > 0.0 && cfg.time_sec > meta.duration_sec + 0.5 {
        return Err(VdrError::InvalidInput(format!(
            "requested timestamp {:.3}s exceeds video duration {:.3}s",
            cfg.time_sec, meta.duration_sec
        )));
    }

    let roi_px = resolve_effective_roi(cfg, meta.width, meta.height)?;
    let has_roi = roi_px.is_some();
    let max_dim = cfg.max_dim.unwrap_or(if has_roi {
        DEFAULT_ROI_MAX_DIM
    } else {
        DEFAULT_FULL_FRAME_MAX_DIM
    });

    let encoded =
        extract_single_frame_png(&tools, &source.local_path, cfg.time_sec, roi_px, max_dim)?;

    let file_fp = fast_file_fingerprint(&source.local_path)?;
    let out_path = match &cfg.out_path {
        Some(p) => {
            if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            p.clone()
        }
        None => default_frame_path(&cache_dir, &source.source_id, cfg.time_sec, roi_px)?,
    };
    std::fs::write(&out_path, &encoded.bytes)?;

    let inspect_count = bump_inspect_count(&cache_dir, &file_fp)?;
    let budget_warning = if cfg.budget_warn > 0 && inspect_count > cfg.budget_warn {
        let msg = format!(
            "soft budget warning: {inspect_count} inspect calls on '{}' (default budget: {})",
            source.display_name, cfg.budget_warn
        );
        eprintln!("[vdr] {msg}");
        Some(msg)
    } else {
        None
    };

    let base64_png = if cfg.format == InspectFormat::Base64 {
        Some(BASE64.encode(&encoded.bytes))
    } else {
        None
    };

    Ok(InspectOutput {
        source: source.display_name,
        timestamp_sec: cfg.time_sec,
        source_resolution: format!("{}x{}", meta.width, meta.height),
        frame_width: encoded.width,
        frame_height: encoded.height,
        roi_px,
        max_dim_applied: max_dim,
        output_path: out_path.display().to_string(),
        base64_png,
        inspect_count,
        budget_warn_threshold: cfg.budget_warn,
        budget_warning,
    })
}

/// Computes pixel ROI from either normalized `roi` or raw `roi_px`.
pub fn resolve_effective_roi(
    cfg: &InspectConfig,
    width: u32,
    height: u32,
) -> Result<Option<PixelRect>> {
    if let Some(norm) = cfg.roi {
        return Ok(Some(norm.to_pixel_rect(width, height)?));
    }
    if let Some(px) = cfg.roi_px {
        return Ok(Some(px.clamp_to(width, height)?));
    }
    Ok(None)
}

fn default_frame_path(
    cache_dir: &std::path::Path,
    source_id: &str,
    ts_sec: f64,
    roi_px: Option<PixelRect>,
) -> Result<PathBuf> {
    let dir = cache_dir.join("frames");
    std::fs::create_dir_all(&dir)?;
    let prefix: String = source_id.chars().take(12).collect();
    let ts_ms = (ts_sec * 1000.0).round() as u64;
    let roi_tag = match roi_px {
        Some(r) => format!("r{}x{}_{}x{}", r.x, r.y, r.w, r.h),
        None => "full".to_string(),
    };
    Ok(dir.join(format!("{prefix}_{ts_ms}ms_{roi_tag}.png")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::NormalizedRoi;

    #[test]
    fn resolves_normalized_and_pixel_rois() {
        let cfg_norm = InspectConfig {
            time_sec: 1.0,
            roi: Some(NormalizedRoi {
                x: 0.5,
                y: 0.0,
                w: 0.5,
                h: 0.5,
            }),
            roi_px: None,
            max_dim: None,
            out_path: None,
            format: InspectFormat::Json,
            budget_warn: 5,
            cache_dir: None,
            ffmpeg_path: None,
            ffprobe_path: None,
        };
        assert_eq!(
            resolve_effective_roi(&cfg_norm, 1920, 1080).unwrap(),
            Some(PixelRect {
                x: 960,
                y: 0,
                w: 960,
                h: 540
            })
        );

        let cfg_px = InspectConfig {
            roi: None,
            roi_px: Some(PixelRect {
                x: 1800,
                y: 1000,
                w: 500,
                h: 500,
            }),
            ..cfg_norm
        };
        assert_eq!(
            resolve_effective_roi(&cfg_px, 1920, 1080).unwrap(),
            Some(PixelRect {
                x: 1800,
                y: 1000,
                w: 120,
                h: 80
            })
        );
    }
}
