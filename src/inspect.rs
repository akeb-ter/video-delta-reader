use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde::{Deserialize, Serialize};

use crate::cache::{
    bump_inspect_count, fast_file_fingerprint, read_latest_cached_index, resolve_cache_dir,
};
use crate::config::{
    DEFAULT_FULL_FRAME_MAX_DIM, DEFAULT_ROI_MAX_DIM, IndexConfig, IndexLevel, InspectConfig,
    InspectFormat, NormalizedRoi, PixelRect, RevealMode,
};
use crate::error::{Result, VdrError};
use crate::ffmpeg::{
    ToolPaths, VideoMeta, decode_single_frame_image, encode_capped_png, extract_single_frame_png,
    pack_collage_png, pack_labeled_collage_png, probe_video,
};
use crate::motion::LayerMeta;
use crate::source::resolve_source_with_options;
use crate::temporal::run_reveal_transform;
use crate::timeline::{CachedIndex, TimelineEvent};

/// Metadata for a single tile inside a collage or storyboard image.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CollageItemMeta {
    pub timestamp_sec: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roi_px: Option<PixelRect>,
}

/// Metadata for one rendered page of a `vdr inspect --whole` run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InspectPageMeta {
    pub page: usize,
    pub output_path: String,
    pub frame_width: u32,
    pub frame_height: u32,
    pub items: Vec<CollageItemMeta>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pages: Option<Vec<InspectPageMeta>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_pages: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped_repeats: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reveal_mode_used: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reveal_scores: Option<BTreeMap<String, f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layers: Option<Vec<LayerMeta>>,
    pub max_dim_applied: u32,
    pub output_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base64_png: Option<String>,
    pub inspect_count: u32,
    pub budget_warn_threshold: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_warning: Option<String>,
}

/// Extracts a single frame, ROI crop, collage, `--auto` overview, or `--whole` paginated storyboards.
pub fn inspect_frame(input: &str, cfg: &InspectConfig) -> Result<InspectOutput> {
    let cache_dir = resolve_cache_dir(cfg.cache_dir.as_deref())?;
    let source = resolve_source_with_options(input, &cache_dir, false)?;
    let tools = ToolPaths::discover(cfg.ffmpeg_path.as_deref(), cfg.ffprobe_path.as_deref())?;
    let meta = probe_video(&tools, &source.local_path)?;
    let file_fp = fast_file_fingerprint(&source.local_path)?;

    let (resolved_time_sec, resolved_event_roi) = if let Some(ev_id) = cfg.roi_from_event {
        let (ev_ts, ev_roi) =
            resolve_event_roi_and_ts(input, &cache_dir, &file_fp, cfg, meta.duration_sec, ev_id)?;
        let ts = if cfg.times_sec.is_empty() && cfg.time_sec == 0.0 {
            ev_ts
        } else {
            cfg.time_sec
        };
        (ts, Some(ev_roi))
    } else {
        (cfg.time_sec, None)
    };

    if cfg.whole_video {
        return inspect_whole_video(
            input,
            &source.display_name,
            &source.source_id,
            &source.local_path,
            &meta,
            &tools,
            &cache_dir,
            &file_fp,
            cfg,
        );
    }

    if let Some(reveal_mode) = cfg.reveal {
        let mut eff_cfg = cfg.clone();
        if eff_cfg.roi.is_none() && eff_cfg.roi_px.is_none() {
            eff_cfg.roi = resolved_event_roi;
        }
        if eff_cfg.time_sec == 0.0 {
            eff_cfg.time_sec = resolved_time_sec;
        }
        return inspect_reveal(
            &source.display_name,
            &source.source_id,
            &source.local_path,
            &meta,
            &tools,
            &cache_dir,
            &file_fp,
            reveal_mode,
            &eff_cfg,
        );
    }

    let (times, auto_rois): (Vec<f64>, Vec<Option<NormalizedRoi>>) = if cfg.auto_storyboard {
        let max_tiles = cfg.max_tiles.clamp(1, 6);
        let (scenes, dur) =
            load_or_build_scenes(input, &cache_dir, &file_fp, cfg, meta.duration_sec)?;
        let picked = pick_auto_storyboard_targets(&scenes, dur, max_tiles);
        let ts = picked.iter().map(|(t, _)| *t).collect();
        let rs = picked.into_iter().map(|(_, r)| r).collect();
        (ts, rs)
    } else if cfg.times_sec.is_empty() {
        (
            vec![resolved_time_sec],
            vec![cfg.roi.or(resolved_event_roi)],
        )
    } else {
        (cfg.times_sec.clone(), Vec::new())
    };

    if times.len() > 9 {
        return Err(VdrError::InvalidInput(format!(
            "single collage inspect supports at most 9 timestamps (use --whole for full paginated sheets), got {}",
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
        let mut roi_px = resolve_effective_roi(cfg, meta.width, meta.height)?;
        if roi_px.is_none()
            && let Some(ev_roi) = resolved_event_roi
        {
            roi_px = Some(ev_roi.to_pixel_rect(meta.width, meta.height)?);
        }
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
        pages: None,
        total_pages: None,
        skipped_repeats: None,
        reveal_mode_used: None,
        reveal_scores: None,
        layers: None,
        max_dim_applied: max_dim,
        output_path: out_path.display().to_string(),
        base64_png,
        inspect_count,
        budget_warn_threshold: cfg.budget_warn,
        budget_warning,
    })
}

#[derive(Clone, Debug)]
enum WholeTarget {
    Normal(f64),
    Reveal {
        ts: f64,
        roi: [f64; 4],
        mode: RevealMode,
    },
}

#[allow(clippy::too_many_arguments)]
fn inspect_reveal(
    display_name: &str,
    source_id: &str,
    local_path: &Path,
    meta: &VideoMeta,
    tools: &ToolPaths,
    cache_dir: &Path,
    file_fp: &str,
    mode: RevealMode,
    cfg: &InspectConfig,
) -> Result<InspectOutput> {
    if !cfg.time_sec.is_finite() || cfg.time_sec < 0.0 {
        return Err(VdrError::InvalidInput(format!(
            "--time must be non-negative finite, got {}",
            cfg.time_sec
        )));
    }
    if meta.duration_sec > 0.0 && cfg.time_sec > meta.duration_sec + 0.5 {
        return Err(VdrError::InvalidInput(format!(
            "requested timestamp {:.3}s exceeds video duration {:.3}s",
            cfg.time_sec, meta.duration_sec
        )));
    }

    let roi_px = resolve_effective_roi(cfg, meta.width, meta.height)?;
    let max_dim = cfg.max_dim.unwrap_or(DEFAULT_ROI_MAX_DIM);
    let rendered = run_reveal_transform(
        tools,
        local_path,
        meta,
        cfg.time_sec,
        cfg.window_sec,
        roi_px,
        mode,
        cfg.reveal_invert,
    )?;
    let encoded = encode_capped_png(rendered.image, max_dim)?;

    let out_path = match &cfg.out_path {
        Some(p) => {
            if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            p.clone()
        }
        None => default_reveal_path(cache_dir, source_id, cfg.time_sec, &rendered.mode_used)?,
    };
    std::fs::write(&out_path, &encoded.bytes)?;

    let inspect_count = bump_inspect_count(cache_dir, file_fp)?;
    let budget_warning = if cfg.budget_warn > 0 && inspect_count > cfg.budget_warn {
        let msg = format!(
            "soft budget warning: {inspect_count} inspect calls on '{}' (default budget: {})",
            display_name, cfg.budget_warn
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
        source: display_name.to_string(),
        timestamp_sec: cfg.time_sec,
        source_resolution: format!("{}x{}", meta.width, meta.height),
        frame_width: encoded.width,
        frame_height: encoded.height,
        roi_px,
        collage_items: None,
        pages: None,
        total_pages: None,
        skipped_repeats: None,
        reveal_mode_used: Some(rendered.mode_used),
        reveal_scores: rendered.scores,
        layers: rendered.layers,
        max_dim_applied: max_dim,
        output_path: out_path.display().to_string(),
        base64_png,
        inspect_count,
        budget_warn_threshold: cfg.budget_warn,
        budget_warning,
    })
}

fn default_reveal_path(
    cache_dir: &Path,
    source_id: &str,
    ts_sec: f64,
    mode_used: &str,
) -> Result<PathBuf> {
    let dir = cache_dir.join("frames");
    std::fs::create_dir_all(&dir)?;
    let prefix: String = source_id.chars().take(12).collect();
    let ts_ms = (ts_sec * 1000.0).round() as u64;
    Ok(dir.join(format!("{prefix}_{ts_ms}ms_reveal_{mode_used}.png")))
}

#[allow(clippy::too_many_arguments)]
fn inspect_whole_video(
    input: &str,
    display_name: &str,
    source_id: &str,
    local_path: &Path,
    meta: &VideoMeta,
    tools: &ToolPaths,
    cache_dir: &Path,
    file_fp: &str,
    cfg: &InspectConfig,
) -> Result<InspectOutput> {
    let (scenes, dur) = load_or_build_scenes(input, cache_dir, file_fp, cfg, meta.duration_sec)?;
    let (targets, skipped_repeats) =
        build_whole_targets_with_reveals(&scenes, dur, cfg.include_repeats);
    let per_page = cfg.tiles_per_page.clamp(1, 9);
    let chunks: Vec<&[WholeTarget]> = targets.chunks(per_page).collect();
    let total_pages = chunks.len().max(1);
    let selected_pages =
        parse_page_selector(cfg.page.as_deref(), total_pages, cfg.max_pages.max(1))?;

    let cap = cfg.max_dim.unwrap_or(DEFAULT_ROI_MAX_DIM);
    let roi_px = resolve_effective_roi(cfg, meta.width, meta.height)?;
    let mut rendered_pages = Vec::with_capacity(selected_pages.len());
    let mut first_base64 = None;
    let mut inspect_count = 0u32;

    for &page_num in &selected_pages {
        let slice = chunks[page_num - 1];
        let mut tiles = Vec::with_capacity(slice.len());
        let mut items = Vec::with_capacity(slice.len());
        for target in slice {
            match target {
                WholeTarget::Normal(ts) => {
                    let img = decode_single_frame_image(tools, local_path, *ts, roi_px)?;
                    tiles.push((format!("t={ts:.2}s"), img));
                    items.push(CollageItemMeta {
                        timestamp_sec: *ts,
                        roi_px,
                    });
                }
                WholeTarget::Reveal { ts, roi, mode } => {
                    let item_roi = roi_px.or_else(|| {
                        NormalizedRoi {
                            x: roi[0],
                            y: roi[1],
                            w: roi[2],
                            h: roi[3],
                        }
                        .to_pixel_rect(meta.width, meta.height)
                        .ok()
                    });
                    let rendered = run_reveal_transform(
                        tools,
                        local_path,
                        meta,
                        *ts,
                        cfg.window_sec,
                        item_roi,
                        *mode,
                        cfg.reveal_invert,
                    )?;
                    tiles.push((
                        format!("t={ts:.2}s [{}]", rendered.mode_used),
                        rendered.image,
                    ));
                    items.push(CollageItemMeta {
                        timestamp_sec: *ts,
                        roi_px: item_roi,
                    });
                }
            }
        }
        let png = pack_labeled_collage_png(&tiles, cap)?;
        let out_path = whole_page_output_path(
            cfg.out_path.as_deref(),
            cache_dir,
            source_id,
            page_num,
            selected_pages.len(),
        )?;
        if let Some(parent) = out_path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&out_path, &png.bytes)?;
        if first_base64.is_none() && cfg.format == InspectFormat::Base64 {
            first_base64 = Some(BASE64.encode(&png.bytes));
        }
        inspect_count = bump_inspect_count(cache_dir, file_fp)?;
        rendered_pages.push(InspectPageMeta {
            page: page_num,
            output_path: out_path.display().to_string(),
            frame_width: png.width,
            frame_height: png.height,
            items,
        });
    }

    let budget_warning = if selected_pages.len() < total_pages {
        Some(format!(
            "showing {} of {total_pages} storyboard pages (use `--page {}-{} ` for remaining scenes)",
            selected_pages.len(),
            selected_pages.last().copied().unwrap_or(1) + 1,
            total_pages
        ))
    } else {
        None
    };

    let primary = rendered_pages
        .first()
        .cloned()
        .ok_or_else(|| VdrError::InvalidInput("no storyboard pages selected".into()))?;

    let first_ts = match targets.first() {
        Some(WholeTarget::Normal(ts)) | Some(WholeTarget::Reveal { ts, .. }) => *ts,
        None => 0.0,
    };

    Ok(InspectOutput {
        source: display_name.to_string(),
        timestamp_sec: first_ts,
        source_resolution: format!("{}x{}", meta.width, meta.height),
        frame_width: primary.frame_width,
        frame_height: primary.frame_height,
        roi_px,
        collage_items: Some(primary.items.clone()),
        pages: Some(rendered_pages),
        total_pages: Some(total_pages),
        skipped_repeats: Some(skipped_repeats),
        reveal_mode_used: None,
        reveal_scores: None,
        layers: None,
        max_dim_applied: cap,
        output_path: primary.output_path,
        base64_png: first_base64,
        inspect_count,
        budget_warn_threshold: cfg.budget_warn,
        budget_warning,
    })
}

fn build_whole_targets_with_reveals(
    scenes: &[TimelineEvent],
    duration_sec: f64,
    include_repeats: bool,
) -> (Vec<WholeTarget>, usize) {
    if scenes.is_empty() {
        return (vec![WholeTarget::Normal((duration_sec * 0.25).max(0.0))], 0);
    }
    let mut targets = Vec::new();
    let mut skipped_repeats = 0usize;
    for sc in scenes {
        let is_repeat = sc.visual.as_ref().and_then(|v| v.repeat_of).is_some();
        if is_repeat && !include_repeats {
            skipped_repeats += 1;
            continue;
        }
        targets.push(WholeTarget::Normal(sc.suggested_ts));
        if let Some(sig) = &sc.temporal {
            let mode = match sig.recommended_mode.as_str() {
                "bg_comp" => RevealMode::BgComp,
                "flow" => RevealMode::Flow,
                "layers" => RevealMode::Layers,
                "trails" => RevealMode::Trails,
                "std" => RevealMode::Std,
                _ => RevealMode::Diff,
            };
            let probe_ts = (sc.start + 0.2).min((sc.end - 0.3).max(sc.start));
            targets.push(WholeTarget::Reveal {
                ts: probe_ts,
                roi: sig.roi,
                mode,
            });
        }
        if let Some(end_ts) = sc.end_suggested_ts
            && (end_ts - sc.suggested_ts).abs() >= 2.0
        {
            targets.push(WholeTarget::Normal(end_ts));
        }
    }
    if targets.is_empty() {
        targets.push(WholeTarget::Normal(scenes[0].suggested_ts));
    }
    (targets, skipped_repeats)
}

fn load_or_build_index(
    input: &str,
    cache_dir: &Path,
    file_fp: &str,
    cfg: &InspectConfig,
    fallback_dur: f64,
) -> Result<(CachedIndex, f64)> {
    if let Some(cached) = read_latest_cached_index::<CachedIndex>(cache_dir, file_fp)? {
        let dur = cached.duration_sec.max(fallback_dur);
        return Ok((cached, dur));
    }
    let idx_cfg = IndexConfig {
        level: IndexLevel::Scenes,
        no_subs: true,
        cache_dir: cfg.cache_dir.clone(),
        ffmpeg_path: cfg.ffmpeg_path.clone(),
        ffprobe_path: cfg.ffprobe_path.clone(),
        ..Default::default()
    };
    let index = crate::index_video(input, &idx_cfg)?;
    let cached = read_latest_cached_index::<CachedIndex>(cache_dir, file_fp)?
        .ok_or_else(|| VdrError::Cache("failed to locate index after build".into()))?;
    let dur = cached
        .duration_sec
        .max(fallback_dur)
        .max(index.meta.duration_sec);
    Ok((cached, dur))
}

fn load_or_build_scenes(
    input: &str,
    cache_dir: &Path,
    file_fp: &str,
    cfg: &InspectConfig,
    fallback_dur: f64,
) -> Result<(Vec<TimelineEvent>, f64)> {
    let (cached, dur) = load_or_build_index(input, cache_dir, file_fp, cfg, fallback_dur)?;
    Ok((cached.scenes, dur))
}

fn resolve_event_roi_and_ts(
    input: &str,
    cache_dir: &Path,
    file_fp: &str,
    cfg: &InspectConfig,
    fallback_dur: f64,
    event_id: usize,
) -> Result<(f64, NormalizedRoi)> {
    let (cached, _) = load_or_build_index(input, cache_dir, file_fp, cfg, fallback_dur)?;
    let found = cached
        .scenes
        .iter()
        .chain(cached.events.iter())
        .chain(cached.chapters.iter())
        .find(|e| e.id == event_id)
        .ok_or_else(|| {
            VdrError::InvalidInput(format!(
                "event id {event_id} not found in cached scenes/events/chapters"
            ))
        })?;
    let arr = found.changed_roi.ok_or_else(|| {
        VdrError::InvalidInput(format!(
            "event id {event_id} has no `changed_roi` (static/empty)"
        ))
    })?;
    Ok((
        found.suggested_ts,
        NormalizedRoi {
            x: arr[0],
            y: arr[1],
            w: arr[2],
            h: arr[3],
        },
    ))
}

/// Builds complete non-redundant timestamps covering every unique scene (plus exit frames for slow evolving scenes).
pub fn build_whole_video_targets(
    scenes: &[TimelineEvent],
    duration_sec: f64,
    include_repeats: bool,
) -> (Vec<f64>, usize) {
    if scenes.is_empty() {
        return (vec![(duration_sec * 0.25).max(0.0)], 0);
    }
    let mut targets = Vec::new();
    let mut skipped_repeats = 0usize;
    for sc in scenes {
        let is_repeat = sc.visual.as_ref().and_then(|v| v.repeat_of).is_some();
        if is_repeat && !include_repeats {
            skipped_repeats += 1;
            continue;
        }
        targets.push(sc.suggested_ts);
        if let Some(end_ts) = sc.end_suggested_ts
            && (end_ts - sc.suggested_ts).abs() >= 2.0
        {
            targets.push(end_ts);
        }
    }
    if targets.is_empty() {
        targets.push(scenes[0].suggested_ts);
    }
    (targets, skipped_repeats)
}

fn parse_page_selector(
    spec: Option<&str>,
    total_pages: usize,
    max_pages: usize,
) -> Result<Vec<usize>> {
    let raw = spec.unwrap_or("all").trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("all") {
        let cap = total_pages.min(max_pages.max(1));
        return Ok((1..=cap).collect());
    }
    if let Some((a_str, b_str)) = raw.split_once('-') {
        let a: usize = a_str
            .trim()
            .parse()
            .map_err(|_| VdrError::InvalidInput(format!("invalid page range '{raw}'")))?;
        let b: usize = b_str
            .trim()
            .parse()
            .map_err(|_| VdrError::InvalidInput(format!("invalid page range '{raw}'")))?;
        if a == 0 || b < a || a > total_pages {
            return Err(VdrError::InvalidInput(format!(
                "page range '{raw}' out of bounds (total_pages={total_pages})"
            )));
        }
        let end = b.min(total_pages);
        return Ok((a..=end).collect());
    }
    let page: usize = raw
        .parse()
        .map_err(|_| VdrError::InvalidInput(format!("invalid page number '{raw}'")))?;
    if page == 0 || page > total_pages {
        return Err(VdrError::InvalidInput(format!(
            "requested page {page} exceeds total_pages {total_pages}"
        )));
    }
    Ok(vec![page])
}

fn whole_page_output_path(
    out_opt: Option<&Path>,
    cache_dir: &Path,
    source_id: &str,
    page: usize,
    rendered_count: usize,
) -> Result<PathBuf> {
    if let Some(p) = out_opt {
        if rendered_count <= 1 {
            return Ok(p.to_path_buf());
        }
        let stem = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("storyboard");
        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("png");
        let parent = p.parent().unwrap_or_else(|| Path::new(""));
        return Ok(parent.join(format!("{stem}_p{page}.{ext}")));
    }
    let dir = cache_dir.join("frames");
    std::fs::create_dir_all(&dir)?;
    let prefix: String = source_id.chars().take(12).collect();
    Ok(dir.join(format!("{prefix}_whole_p{page}.png")))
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

/// Picks up to `max_tiles` temporally diverse, settled non-repeat scene keyframes across the video.
pub fn pick_auto_storyboard_targets(
    events: &[TimelineEvent],
    duration_sec: f64,
    max_tiles: usize,
) -> Vec<(f64, Option<NormalizedRoi>)> {
    let limit = max_tiles.clamp(1, 6);
    if events.is_empty() {
        return vec![((duration_sec * 0.25).max(0.0), None)];
    }
    let unique: Vec<&TimelineEvent> = events
        .iter()
        .filter(|e| e.visual.as_ref().and_then(|v| v.repeat_of).is_none())
        .collect();
    let pool: Vec<&TimelineEvent> = if unique.is_empty() {
        events.iter().collect()
    } else {
        unique
    };
    if pool.len() <= limit {
        return pool.iter().map(|e| (e.suggested_ts, None)).collect();
    }

    let mut chosen: Vec<usize> = vec![0];
    let norm_dur = duration_sec.max(1.0);
    while chosen.len() < limit {
        let mut best_idx = None;
        let mut best_score = -1.0f64;
        for (i, ev) in pool.iter().enumerate() {
            if chosen.contains(&i) {
                continue;
            }
            let min_dist = chosen
                .iter()
                .map(|&c| (ev.suggested_ts - pool[c].suggested_ts).abs() / norm_dur)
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
        .map(|i| (pool[i].suggested_ts, None))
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
            roi: Some(NormalizedRoi {
                x: 0.5,
                y: 0.0,
                w: 0.5,
                h: 0.5,
            }),
            ..Default::default()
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
