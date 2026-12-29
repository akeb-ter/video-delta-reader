use std::path::PathBuf;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde::{Deserialize, Serialize};

use crate::cache::{bump_inspect_count, fast_file_fingerprint, resolve_cache_dir};
use crate::config::{
    DEFAULT_FULL_FRAME_MAX_DIM, DEFAULT_ROI_MAX_DIM, IndexConfig, IndexLevel, InspectConfig,
    InspectFormat, NormalizedRoi, PixelRect,
};
use crate::error::{Result, VdrError};
use crate::ffmpeg::{
    ToolPaths, decode_single_frame_image, extract_single_frame_png, pack_collage_png, probe_video,
};
use crate::source::resolve_source_with_options;
use crate::timeline::TimelineEvent;

/// Metadata for a single tile inside a `--collage` inspect image.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CollageItemMeta {
    pub timestamp_sec: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roi_px: Option<PixelRect>,
}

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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub collage_items: Option<Vec<CollageItemMeta>>,
    pub max_dim_applied: u32,
    pub output_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base64_png: Option<String>,
    pub inspect_count: u32,
    pub budget_warn_threshold: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_warning: Option<String>,
}

/// Extracts a high-res frame, ROI crop, multi-timestamp collage, or `--auto` storyboard.
pub fn inspect_frame(input: &str, cfg: &InspectConfig) -> Result<InspectOutput> {
    let cache_dir = resolve_cache_dir(cfg.cache_dir.as_deref())?;
    let source = resolve_source_with_options(input, &cache_dir, false)?;
    let tools = ToolPaths::discover(cfg.ffmpeg_path.as_deref(), cfg.ffprobe_path.as_deref())?;
    let meta = probe_video(&tools, &source.local_path)?;

    let (times, auto_rois): (Vec<f64>, Vec<Option<NormalizedRoi>>) = if cfg.auto_storyboard {
        let max_tiles = cfg.max_tiles.clamp(1, 6);
        let idx_cfg = IndexConfig {
            level: IndexLevel::Scenes,
            no_subs: true,
            cache_dir: cfg.cache_dir.clone(),
            ffmpeg_path: cfg.ffmpeg_path.clone(),
            ffprobe_path: cfg.ffprobe_path.clone(),
            ..Default::default()
        };
        let index = crate::index_video(input, &idx_cfg)?;
        let picked =
            pick_auto_storyboard_targets(&index.events, index.meta.duration_sec, max_tiles);
        let ts = picked.iter().map(|(t, _)| *t).collect();
        let rs = picked.into_iter().map(|(_, r)| r).collect();
        (ts, rs)
    } else if cfg.times_sec.is_empty() {
        (vec![cfg.time_sec], vec![cfg.roi])
    } else {
        (cfg.times_sec.clone(), Vec::new())
    };

    if times.len() > 6 {
        return Err(VdrError::InvalidInput(format!(
            "collage inspect supports at most 6 timestamps per call, got {}",
            times.len()
        )));
    }
    for &t in &times {
        if !t.is_finite() || t < 0.0 {
            return Err(VdrError::InvalidInput(format!(
                "--time / --times must be non-negative finite numbers, got {t}"
            )));
        }
        if meta.duration_sec > 0.0 && t > meta.duration_sec + 0.5 {
            return Err(VdrError::InvalidInput(format!(
                "requested timestamp {t:.3}s exceeds video duration {:.3}s",
                meta.duration_sec
            )));
        }
    }

    let is_collage = cfg.auto_storyboard || cfg.collage || times.len() > 1;
    let file_fp = fast_file_fingerprint(&source.local_path)?;

    let (encoded, primary_roi_px, collage_items, default_name, max_dim, primary_ts) = if is_collage
    {
        let mut tiles = Vec::with_capacity(times.len());
        let mut items_meta = Vec::with_capacity(times.len());
        let mut any_roi = false;
        for (idx, &ts) in times.iter().enumerate() {
            let norm_opt = if cfg.auto_storyboard {
                auto_rois.get(idx).copied().flatten().or(cfg.roi)
            } else {
                cfg.rois.get(idx).copied().or(cfg.roi)
            };
            let item_roi = if let Some(norm) = norm_opt {
                any_roi = true;
                Some(norm.to_pixel_rect(meta.width, meta.height)?)
            } else if let Some(px) = cfg.roi_px {
                any_roi = true;
                Some(px.clamp_to(meta.width, meta.height)?)
            } else {
                None
            };
            let img = decode_single_frame_image(&tools, &source.local_path, ts, item_roi)?;
            tiles.push((ts, img));
            items_meta.push(CollageItemMeta {
                timestamp_sec: ts,
                roi_px: item_roi,
            });
        }
        let default_cap = if any_roi || times.len() > 1 {
            DEFAULT_ROI_MAX_DIM
        } else {
            DEFAULT_FULL_FRAME_MAX_DIM
        };
        let cap = cfg.max_dim.unwrap_or(default_cap);
        let png = pack_collage_png(&tiles, cap)?;
        let out_fallback = default_collage_path(&cache_dir, &source.source_id, &times)?;
        (png, None, Some(items_meta), out_fallback, cap, times[0])
    } else {
        let ts = times[0];
        let roi_px = resolve_effective_roi(cfg, meta.width, meta.height)?;
        let max_dim = cfg.max_dim.unwrap_or(if roi_px.is_some() {
            DEFAULT_ROI_MAX_DIM
        } else {
            DEFAULT_FULL_FRAME_MAX_DIM
        });
        let png = extract_single_frame_png(&tools, &source.local_path, ts, roi_px, max_dim)?;
        let out_fallback = default_frame_path(&cache_dir, &source.source_id, ts, roi_px)?;
        (png, roi_px, None, out_fallback, max_dim, ts)
    };

    let out_path = match &cfg.out_path {
        Some(p) => {
            if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            p.clone()
        }
        None => default_name,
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
        timestamp_sec: primary_ts,
        source_resolution: format!("{}x{}", meta.width, meta.height),
        frame_width: encoded.width,
        frame_height: encoded.height,
        roi_px: primary_roi_px,
        collage_items,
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

/// Picks up to `max_tiles` temporally diverse, settled scene keyframes across the video
/// for zero-guesswork visual overview of general/non-text recordings.
pub fn pick_auto_storyboard_targets(
    events: &[TimelineEvent],
    duration_sec: f64,
    max_tiles: usize,
) -> Vec<(f64, Option<NormalizedRoi>)> {
    let limit = max_tiles.clamp(1, 6);
    if events.is_empty() {
        return vec![((duration_sec * 0.25).max(0.0), None)];
    }
    if events.len() <= limit {
        return events.iter().map(|e| (e.suggested_ts, None)).collect();
    }

    let mut chosen: Vec<usize> = vec![0];
    let norm_dur = duration_sec.max(1.0);
    while chosen.len() < limit {
        let mut best_idx = None;
        let mut best_score = -1.0f64;
        for (i, ev) in events.iter().enumerate() {
            if chosen.contains(&i) {
                continue;
            }
            let min_dist = chosen
                .iter()
                .map(|&c| (ev.suggested_ts - events[c].suggested_ts).abs() / norm_dur)
                .min_by(f64::total_cmp)
                .unwrap_or(0.0);
            let salience = 0.3 + ev.peak_tile_score.min(1.0) * 0.7;
            let score = min_dist * salience;
            if score > best_score {
                best_score = score;
                best_idx = Some(i);
            }
        }
        match best_idx {
            Some(idx) => chosen.push(idx),
            None => break,
        }
    }
    chosen.sort_unstable();
    chosen
        .into_iter()
        .map(|i| (events[i].suggested_ts, None))
        .collect()
}

fn default_collage_path(
    cache_dir: &std::path::Path,
    source_id: &str,
    times: &[f64],
) -> Result<PathBuf> {
    let dir = cache_dir.join("frames");
    std::fs::create_dir_all(&dir)?;
    let prefix: String = source_id.chars().take(12).collect();
    let tag: String = times
        .iter()
        .map(|t| format!("{}ms", (t * 1000.0).round() as u64))
        .collect::<Vec<_>>()
        .join("_");
    Ok(dir.join(format!("{prefix}_collage_{tag}.png")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::NormalizedRoi;

    #[test]
    fn resolves_normalized_and_pixel_rois() {
        let cfg_norm = InspectConfig {
            time_sec: 1.0,
            times_sec: Vec::new(),
            roi: Some(NormalizedRoi {
                x: 0.5,
                y: 0.0,
                w: 0.5,
                h: 0.5,
            }),
            rois: Vec::new(),
            roi_px: None,
            collage: false,
            auto_storyboard: false,
            max_tiles: 6,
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
