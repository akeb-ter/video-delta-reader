use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::audio::{
    AudioAnalysis, AudioTag, audio_peak_in_span, classify_audio_span, dominant_audio_class,
    transcript_in_span,
};
use crate::config::{
    IndexConfig, IndexLevel, RevealMode, SCHEMA_VERSION, TemporalProbeMode, VideoProfilePreset,
    round4,
};
use crate::delta::{
    ChangePattern, DeltaAnalysis, FrameDeltaSample, hist_l1_slice, pick_settled_timestamp,
};
use crate::error::Result;
use crate::ffmpeg::{ToolPaths, VideoMeta};
use crate::motion::prepare_for_ocr;
use crate::ocr::{detect_ocr_backend, extract_ocr_batch, extract_ocr_on_images, missing_ocr_note};
use crate::temporal::{TemporalSignal, probe_candidate_scenes, run_reveal_transform};

/// Compact JSON Event Stream response returned by `vdr index`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VideoIndexResponse {
    pub schema_version: u32,
    pub meta: IndexMeta,
    pub audio: AudioSummary,
    pub events: Vec<TimelineEvent>,
}

/// Video & query metadata attached to the index response.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IndexMeta {
    pub source: String,
    pub duration_sec: f64,
    pub resolution: String,
    pub fps: f64,
    pub sample_fps: f64,
    pub detail_mode: String,
    pub detected_profile: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temporal_probe: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temporal_windows_probed: Option<usize>,
    pub level: IndexLevel,
    pub requested_level: IndexLevel,
    pub auto_downgraded: bool,
    pub window: TimeWindow,
    pub total_events: usize,
    pub total_scenes: usize,
    pub total_chapters: usize,
    pub estimated_tokens: usize,
    pub cache_hit: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ocr_note: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drill_down_hint: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TimeWindow {
    pub start: f64,
    pub end: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AudioSummary {
    pub has_audio: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_db: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_class: Option<AudioTag>,
    pub transcript_source: String,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub silence_spans: Vec<[f64; 2]>,
}

/// Pure-visual summary computed zero-API from pixel telemetry (`v4` schema).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VisualSummary {
    pub summary: String,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub colors: Vec<String>,
    pub grid: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repeat_of: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evolving: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hue_drift: Option<String>,
}

/// Single event, scene, or chapter in the JSON Event Stream.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TimelineEvent {
    pub id: usize,
    pub start: f64,
    pub end: f64,
    #[serde(rename = "type")]
    pub event_type: String,
    pub motion_score: f64,
    pub peak_tile_score: f64,
    pub change_pattern: ChangePattern,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub changed_roi: Option<[f64; 4]>,
    pub suggested_ts: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_suggested_ts: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visual: Option<VisualSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_peak_db: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_tag: Option<AudioTag>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transcript: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ocr_snippet: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temporal: Option<TemporalSignal>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub signals: Vec<TemporalSignal>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Full cached pre-pass representation supporting instant slicing across all 3 levels.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CachedIndex {
    pub schema_version: u32,
    pub source: String,
    pub duration_sec: f64,
    pub resolution: String,
    pub fps: f64,
    pub sample_fps: f64,
    pub detail_mode: String,
    pub detected_profile: String,
    #[serde(default)]
    pub temporal_probe: String,
    #[serde(default)]
    pub temporal_windows_probed: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ocr_note: Option<String>,
    pub audio: AudioSummary,
    pub events: Vec<TimelineEvent>,
    pub scenes: Vec<TimelineEvent>,
    pub chapters: Vec<TimelineEvent>,
}

/// Builds the full multi-level timeline from delta analysis, audio analysis, and optional OCR.
pub fn build_cached_index(
    source_name: &str,
    video_meta: &VideoMeta,
    delta: &DeltaAnalysis,
    audio: &AudioAnalysis,
    cfg: &IndexConfig,
    tools: &ToolPaths,
    video_path: &Path,
) -> Result<CachedIndex> {
    let effective_duration = if video_meta.duration_sec > 0.0 {
        video_meta.duration_sec
    } else {
        delta.samples.len() as f64 / delta.sample_fps.max(0.01)
    };

    let audio_class = dominant_audio_class(&audio.windows);
    let detected_profile =
        resolve_effective_profile(cfg.profile_preset, delta, effective_duration, audio_class);
    let min_scene_sec = match detected_profile.as_str() {
        "action" => 2.0,
        "talking" => 2.5,
        _ => 0.0,
    };

    let events = build_events(
        &delta.samples,
        effective_duration,
        delta.sample_fps,
        audio,
        cfg.profile.settle_delta_threshold,
    );
    let mut scenes = build_scenes(
        &delta.samples,
        effective_duration,
        delta.sample_fps,
        audio,
        cfg.profile.settle_delta_threshold,
        min_scene_sec,
        &detected_profile,
    );

    let temporal_windows_probed = if cfg.temporal_probe != TemporalProbeMode::Off {
        probe_candidate_scenes(
            tools,
            video_path,
            video_meta,
            &mut scenes,
            cfg.temporal_probe,
            cfg.temporal_window_sec,
        )?
    } else {
        0
    };

    let mut ocr_note: Option<String> = None;
    if let Some(ocr_cmd) = &cfg.ocr_cmd {
        if ocr_cmd.eq_ignore_ascii_case("auto") && detect_ocr_backend().is_none() {
            let note = missing_ocr_note();
            eprintln!("warning: {note}");
            ocr_note = Some(note);
        }
        let targets: Vec<(usize, f64, Option<crate::config::PixelRect>)> = scenes
            .iter()
            .enumerate()
            .map(|(idx, scene)| {
                let roi_px = scene.changed_roi.and_then(|arr| {
                    crate::config::NormalizedRoi {
                        x: arr[0],
                        y: arr[1],
                        w: arr[2],
                        h: arr[3],
                    }
                    .to_pixel_rect(video_meta.width, video_meta.height)
                    .ok()
                });
                (idx, scene.suggested_ts, roi_px)
            })
            .collect();
        if let Ok(results) = extract_ocr_batch(tools, video_path, &targets, ocr_cmd) {
            for (idx, snippet) in results {
                if let Some(scene) = scenes.get_mut(idx) {
                    scene.ocr_snippet = snippet;
                }
            }
        }

        // Also run layer-tagged OCR on temporal/kinetic reveals (with dark-on-white auto-inversion).
        let mut reveal_tasks: Vec<(usize, &'static str, image::DynamicImage)> = Vec::new();
        for (idx, scene) in scenes.iter().enumerate() {
            let sig_list: Vec<&TemporalSignal> = if !scene.signals.is_empty() {
                scene.signals.iter().collect()
            } else if let Some(s) = &scene.temporal {
                vec![s]
            } else {
                continue;
            };

            let start = (scene.start + 0.2).min((scene.end - 0.3).max(scene.start));
            let mut ran_bg_comp = false;
            let mut ran_trails = false;
            let mut ran_classic = false;
            for sig in sig_list {
                let roi_px = crate::config::NormalizedRoi {
                    x: sig.roi[0],
                    y: sig.roi[1],
                    w: sig.roi[2],
                    h: sig.roi[3],
                }
                .to_pixel_rect(video_meta.width, video_meta.height)
                .ok();

                match sig.kind.as_str() {
                    "kinetic_scroll" | "kinetic_similarity" | "multi_layer_motion" => {
                        if !ran_bg_comp {
                            ran_bg_comp = true;
                            if let Ok(rendered) = run_reveal_transform(
                                tools,
                                video_path,
                                video_meta,
                                start,
                                cfg.temporal_window_sec,
                                roi_px,
                                RevealMode::BgComp,
                                None,
                            ) {
                                reveal_tasks.push((
                                    idx,
                                    "bg-comp",
                                    prepare_for_ocr(&rendered.image.to_luma8()),
                                ));
                            }
                        }
                    }
                    "static_trails_layer" => {
                        if !ran_trails {
                            ran_trails = true;
                            if let Ok(rendered) = run_reveal_transform(
                                tools,
                                video_path,
                                video_meta,
                                start,
                                cfg.temporal_window_sec,
                                None,
                                RevealMode::Trails,
                                None,
                            ) {
                                reveal_tasks.push((
                                    idx,
                                    "trails",
                                    prepare_for_ocr(&rendered.image.to_luma8()),
                                ));
                            }
                        }
                    }
                    "velocity_layer" => {}
                    _ => {
                        if !ran_classic {
                            ran_classic = true;
                            let mode = match sig.recommended_mode.as_str() {
                                "trails" => RevealMode::Trails,
                                "std" => RevealMode::Std,
                                _ => RevealMode::Diff,
                            };
                            if let Ok(rendered) = run_reveal_transform(
                                tools,
                                video_path,
                                video_meta,
                                start,
                                cfg.temporal_window_sec,
                                roi_px,
                                mode,
                                None,
                            ) {
                                reveal_tasks.push((
                                    idx,
                                    "reveal",
                                    prepare_for_ocr(&rendered.image.to_luma8()),
                                ));
                            }
                        }
                    }
                }
            }
        }
        if !reveal_tasks.is_empty() {
            let imgs: Vec<(usize, image::DynamicImage)> = reveal_tasks
                .iter()
                .enumerate()
                .map(|(task_id, (_, _, img))| (task_id, img.clone()))
                .collect();
            if let Ok(rev_results) = extract_ocr_on_images(&imgs, ocr_cmd) {
                for (task_id, snippet_opt) in rev_results {
                    let Some((scene_idx, tag, _)) = reveal_tasks.get(task_id) else {
                        continue;
                    };
                    if let (Some(scene), Some(rev_txt)) = (scenes.get_mut(*scene_idx), snippet_opt)
                    {
                        let tagged = format!("[{tag}] {rev_txt}");
                        let merged = match scene.ocr_snippet.take() {
                            Some(existing) if !existing.is_empty() => {
                                format!("{existing} | {tagged}")
                            }
                            _ => tagged,
                        };
                        scene.ocr_snippet = Some(merged.chars().take(320).collect());
                    }
                }
            }
        }
    }

    let chapters = build_chapters(&scenes, audio);

    Ok(CachedIndex {
        schema_version: SCHEMA_VERSION,
        source: source_name.to_string(),
        duration_sec: round4(effective_duration),
        resolution: format!("{}x{}", video_meta.width, video_meta.height),
        fps: round4(video_meta.fps),
        sample_fps: round4(delta.sample_fps),
        detail_mode: cfg.detail.as_str().to_string(),
        detected_profile,
        temporal_probe: cfg.temporal_probe.as_str().to_string(),
        temporal_windows_probed,
        ocr_note,
        audio: AudioSummary {
            has_audio: audio.has_audio,
            peak_db: audio.peak_db,
            audio_class,
            transcript_source: audio.transcript_source.clone(),
            silence_spans: compact_silence_spans(&audio.silence_spans),
        },
        events,
        scenes,
        chapters,
    })
}

/// Projects a [`CachedIndex`] into the requested window, level, and token budget.
pub fn project_index(
    cached: &CachedIndex,
    cfg: &IndexConfig,
    cache_hit: bool,
) -> Result<VideoIndexResponse> {
    let win_start = cfg.start_sec.unwrap_or(0.0).max(0.0);
    let win_end = cfg
        .end_sec
        .unwrap_or(cached.duration_sec)
        .min(cached.duration_sec)
        .max(win_start);

    let levels_to_try: Vec<IndexLevel> = match cfg.level {
        IndexLevel::Events => vec![IndexLevel::Events, IndexLevel::Scenes, IndexLevel::Chapters],
        IndexLevel::Scenes => vec![IndexLevel::Scenes, IndexLevel::Chapters],
        IndexLevel::Chapters => vec![IndexLevel::Chapters],
    };

    let mut chosen_level = cfg.level;
    let mut chosen_events = Vec::new();
    let mut est_tokens = 0usize;
    let mut pre_downgrade_tokens = 0usize;

    for (idx, &lvl) in levels_to_try.iter().enumerate() {
        let slice = slice_window(level_items(cached, lvl), win_start, win_end);
        let resp = assemble_response(
            cached,
            lvl,
            cfg.level,
            lvl != cfg.level,
            win_start,
            win_end,
            0,
            cache_hit,
            None,
            slice.clone(),
        );
        est_tokens = estimate_json_tokens(&resp)?;
        if idx == 0 {
            pre_downgrade_tokens = est_tokens;
        }
        chosen_level = lvl;
        chosen_events = slice;
        if est_tokens <= cfg.max_tokens || idx + 1 == levels_to_try.len() {
            break;
        }
    }

    let auto_downgraded = chosen_level != cfg.level;
    let drill_down_hint = if auto_downgraded {
        Some(format!(
            "Auto-downgraded from '{}' to '{}' (~{} tokens > max_tokens {}). Drill down with `--level {} --start <t0> --end <t1>`; inspect via `vdr inspect <src> --time <suggested_ts> --roi <changed_roi>` (or `--times ... --collage`).",
            cfg.level.as_str(),
            chosen_level.as_str(),
            pre_downgrade_tokens,
            cfg.max_tokens,
            cfg.level.as_str()
        ))
    } else if chosen_level == IndexLevel::Chapters && cached.scenes.len() > cached.chapters.len() {
        Some("Drill down: `--level scenes --start <t0> --end <t1>`; inspect via `--time <suggested_ts> --roi <changed_roi>`.".into())
    } else if chosen_level == IndexLevel::Scenes && cached.events.len() > cached.scenes.len() {
        Some("Fine edits: `--level events --start <t0> --end <t1>`; inspect via `vdr inspect --times t1,t2 --collage`.".into())
    } else {
        None
    };

    let mut final_resp = assemble_response(
        cached,
        chosen_level,
        cfg.level,
        auto_downgraded,
        win_start,
        win_end,
        est_tokens,
        cache_hit,
        drill_down_hint,
        chosen_events,
    );
    final_resp.meta.estimated_tokens = estimate_json_tokens(&final_resp)?;
    Ok(final_resp)
}

#[allow(clippy::too_many_arguments)]
fn assemble_response(
    cached: &CachedIndex,
    level: IndexLevel,
    requested_level: IndexLevel,
    auto_downgraded: bool,
    win_start: f64,
    win_end: f64,
    estimated_tokens: usize,
    cache_hit: bool,
    drill_down_hint: Option<String>,
    events: Vec<TimelineEvent>,
) -> VideoIndexResponse {
    VideoIndexResponse {
        schema_version: cached.schema_version,
        meta: IndexMeta {
            source: cached.source.clone(),
            duration_sec: cached.duration_sec,
            resolution: cached.resolution.clone(),
            fps: cached.fps,
            sample_fps: cached.sample_fps,
            detail_mode: cached.detail_mode.clone(),
            detected_profile: cached.detected_profile.clone(),
            temporal_probe: (!cached.temporal_probe.is_empty() && cached.temporal_probe != "off")
                .then(|| cached.temporal_probe.clone()),
            temporal_windows_probed: (cached.temporal_windows_probed > 0)
                .then_some(cached.temporal_windows_probed),
            level,
            requested_level,
            auto_downgraded,
            window: TimeWindow {
                start: round4(win_start),
                end: round4(win_end),
            },
            total_events: cached.events.len(),
            total_scenes: cached.scenes.len(),
            total_chapters: cached.chapters.len(),
            estimated_tokens,
            cache_hit,
            ocr_note: cached.ocr_note.clone(),
            drill_down_hint,
        },
        audio: cached.audio.clone(),
        events,
    }
}

fn level_items(cached: &CachedIndex, level: IndexLevel) -> &[TimelineEvent] {
    match level {
        IndexLevel::Events => &cached.events,
        IndexLevel::Scenes => &cached.scenes,
        IndexLevel::Chapters => &cached.chapters,
    }
}

fn slice_window(items: &[TimelineEvent], start: f64, end: f64) -> Vec<TimelineEvent> {
    items
        .iter()
        .filter(|e| e.end >= start && e.start <= end)
        .cloned()
        .collect()
}

fn estimate_json_tokens(resp: &VideoIndexResponse) -> Result<usize> {
    let bytes = serde_json::to_vec(resp)?;
    Ok(bytes.len().div_ceil(4))
}

fn build_events(
    samples: &[FrameDeltaSample],
    duration: f64,
    sample_fps: f64,
    audio: &AudioAnalysis,
    settle_threshold: f64,
) -> Vec<TimelineEvent> {
    if samples.is_empty() {
        return Vec::new();
    }
    let dt = 1.0 / sample_fps.max(0.01);
    let mut events = Vec::new();
    let mut idx = 0usize;
    let mut next_id = 1usize;

    while idx < samples.len() {
        let s = &samples[idx];
        let is_active = !matches!(s.pattern, ChangePattern::Static | ChangePattern::Minor);

        let start_idx = idx;
        let mut end_idx = idx;

        if is_active {
            // Merge contiguous non-static bursts of compatible visual change (max 6s per event).
            while end_idx + 1 < samples.len() {
                let nxt = &samples[end_idx + 1];
                let nxt_active =
                    !matches!(nxt.pattern, ChangePattern::Static | ChangePattern::Minor);
                let span_sec = (end_idx + 1 - start_idx) as f64 * dt;
                if !nxt_active || nxt.is_scene_cut || span_sec >= 6.0 {
                    break;
                }
                end_idx += 1;
            }
        } else {
            // Merge quiet/static intervals up to 60s so silent videos still get periodic anchors.
            while end_idx + 1 < samples.len() {
                let nxt = &samples[end_idx + 1];
                let nxt_active =
                    !matches!(nxt.pattern, ChangePattern::Static | ChangePattern::Minor);
                let span_sec = (end_idx + 1 - start_idx) as f64 * dt;
                if nxt_active || span_sec >= 60.0 {
                    break;
                }
                end_idx += 1;
            }
        }

        let start = round4(samples[start_idx].timestamp);
        let end = round4(((samples[end_idx].timestamp + dt).min(duration)).max(start));
        let slice = &samples[start_idx..=end_idx];

        let dominant = slice
            .iter()
            .max_by(|a, b| a.peak_tile_score.total_cmp(&b.peak_tile_score))
            .unwrap_or(&samples[start_idx]);

        let mean_motion =
            slice.iter().map(|x| x.motion_score).sum::<f64>() / slice.len().max(1) as f64;
        let peak_tile = slice
            .iter()
            .map(|x| x.peak_tile_score)
            .max_by(f64::total_cmp)
            .unwrap_or(0.0);

        let union_roi = slice
            .iter()
            .filter_map(|x| x.changed_roi)
            .reduce(merge_rois);

        let suggested_ts = round4(pick_settled_timestamp(
            samples,
            start_idx,
            (end_idx + 2).min(samples.len() - 1),
            settle_threshold,
        ));

        let event_type = if slice.iter().any(|x| x.is_scene_cut) {
            "scene_cut"
        } else {
            match dominant.pattern {
                ChangePattern::FullCut => "scene_cut",
                ChangePattern::Scroll => "scroll",
                ChangePattern::LocalEdit => "local_edit",
                ChangePattern::Minor | ChangePattern::Static => "scene",
            }
        };

        let note = build_event_note(event_type, peak_tile, audio, start, end);

        let is_final = end_idx + 1 == samples.len();
        events.push(TimelineEvent {
            id: next_id,
            start,
            end,
            event_type: event_type.to_string(),
            motion_score: round4(mean_motion),
            peak_tile_score: round4(peak_tile),
            change_pattern: dominant.pattern,
            changed_roi: union_roi,
            suggested_ts,
            end_suggested_ts: None,
            visual: None,
            audio_peak_db: audio_peak_in_span(&audio.windows, start, end),
            audio_tag: classify_audio_span(&audio.windows, start, end),
            transcript: transcript_in_span(&audio.segments, start, end, is_final),
            ocr_snippet: None,
            temporal: None,
            signals: Vec::new(),
            note,
        });

        next_id += 1;
        idx = end_idx + 1;
    }

    events
}

fn resolve_effective_profile(
    preset: VideoProfilePreset,
    delta: &DeltaAnalysis,
    duration: f64,
    audio_class: Option<AudioTag>,
) -> String {
    if preset != VideoProfilePreset::Auto {
        return preset.as_str().to_string();
    }
    if delta.samples.is_empty() || duration <= 0.0 {
        return "screen".to_string();
    }
    let n = delta.samples.len() as f64;
    let cuts = delta.samples.iter().filter(|s| s.is_scene_cut).count() as f64;
    let cuts_per_min = cuts / (duration / 60.0).max(0.1);
    let mean_motion = delta.samples.iter().map(|s| s.motion_score).sum::<f64>() / n;
    let local_edit_frac = delta
        .samples
        .iter()
        .filter(|s| s.pattern == ChangePattern::LocalEdit)
        .count() as f64
        / n;
    let static_majority_frac = delta
        .samples
        .iter()
        .filter(|s| s.active_tile_fraction < 0.25 && s.hist_distance < 0.15)
        .count() as f64
        / n;
    let high_peak_frac = delta
        .samples
        .iter()
        .filter(|s| s.peak_tile_score >= 0.70)
        .count() as f64
        / n;

    if cuts_per_min >= 5.0 || (mean_motion >= 0.04 && static_majority_frac < 0.60) {
        "action".to_string()
    } else if (static_majority_frac >= 0.60 && cuts_per_min < 8.0)
        || (mean_motion < 0.015 && local_edit_frac >= 0.05)
    {
        "screen".to_string()
    } else if audio_class == Some(AudioTag::Speech) && cuts_per_min < 2.5 && high_peak_frac < 0.50 {
        "talking".to_string()
    } else {
        "screen".to_string()
    }
}

fn build_scenes(
    samples: &[FrameDeltaSample],
    duration: f64,
    sample_fps: f64,
    audio: &AudioAnalysis,
    settle_threshold: f64,
    min_scene_sec: f64,
    detected_profile: &str,
) -> Vec<TimelineEvent> {
    if samples.is_empty() {
        return Vec::new();
    }
    let dt = 1.0 / sample_fps.max(0.01);
    let mut scenes = Vec::new();
    let mut scene_start_idx = 0usize;
    let mut next_id = 1usize;

    for i in 1..=samples.len() {
        let is_end = i == samples.len();
        let is_cut = !is_end && samples[i].is_scene_cut;
        let span_sec = if is_end {
            duration - samples[scene_start_idx].timestamp
        } else {
            samples[i].timestamp - samples[scene_start_idx].timestamp
        };
        let split_long = !is_end && span_sec >= 45.0;

        if is_end || is_cut || split_long {
            let end_idx = i - 1;
            let slice = &samples[scene_start_idx..=end_idx];
            let start = round4(samples[scene_start_idx].timestamp);
            let end = if is_end {
                round4(duration.max(start))
            } else {
                round4(samples[i].timestamp.max(start))
            };

            let mean_motion =
                slice.iter().map(|x| x.motion_score).sum::<f64>() / slice.len().max(1) as f64;
            let peak_tile = slice
                .iter()
                .map(|x| x.peak_tile_score)
                .max_by(f64::total_cmp)
                .unwrap_or(0.0);
            let dominant = slice
                .iter()
                .max_by(|a, b| a.peak_tile_score.total_cmp(&b.peak_tile_score))
                .unwrap_or(&samples[scene_start_idx]);
            // For localized edit scenes, prefer tight local-edit ROIs instead of whole-scene unions
            // that get polluted by a single entrance transition.
            let changed_roi = if dominant.pattern == ChangePattern::LocalEdit {
                slice
                    .iter()
                    .filter(|x| !x.is_scene_cut && x.pattern == ChangePattern::LocalEdit)
                    .filter_map(|x| x.changed_roi)
                    .reduce(merge_rois)
                    .or_else(|| {
                        slice
                            .iter()
                            .filter_map(|x| x.changed_roi)
                            .reduce(merge_rois)
                    })
            } else {
                slice
                    .iter()
                    .filter_map(|x| x.changed_roi)
                    .reduce(merge_rois)
            };

            // Pick the settled frame right after the strongest edit/cut inside the scene.
            let anchor_offset = slice
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.peak_tile_score.total_cmp(&b.peak_tile_score))
                .map(|(off, _)| off)
                .unwrap_or(0);
            let suggested_ts = round4(pick_settled_timestamp(
                samples,
                scene_start_idx + anchor_offset,
                end_idx,
                settle_threshold,
            ));

            let event_type = if samples[scene_start_idx].is_scene_cut {
                "scene_cut"
            } else {
                "scene"
            };
            let _ = dt;

            let anchor_sample = samples
                .iter()
                .min_by(|a, b| {
                    (a.timestamp - suggested_ts)
                        .abs()
                        .total_cmp(&(b.timestamp - suggested_ts).abs())
                })
                .unwrap_or(&samples[scene_start_idx]);
            let start_hist = &samples[scene_start_idx].visual.hist_vec;
            let end_hist = &samples[end_idx].visual.hist_vec;
            let hue_drift = if (end - start) >= 15.0 {
                compute_hue_drift(slice)
            } else {
                None
            };
            let is_evolving = ((end - start) >= 25.0
                && hist_l1_slice(start_hist, end_hist) >= 0.25)
                || hue_drift.is_some();
            let end_suggested_ts = if is_evolving {
                Some(round4(pick_settled_timestamp(
                    samples,
                    end_idx.saturating_sub(4).max(scene_start_idx),
                    end_idx,
                    settle_threshold,
                )))
            } else {
                None
            };
            let visual = Some(VisualSummary {
                summary: anchor_sample.visual.brightness_style.clone(),
                colors: anchor_sample.visual.colors.clone(),
                grid: anchor_sample.visual.grid.clone(),
                repeat_of: None,
                evolving: is_evolving.then_some(true),
                hue_drift,
            });

            scenes.push(TimelineEvent {
                id: next_id,
                start,
                end,
                event_type: event_type.to_string(),
                motion_score: round4(mean_motion),
                peak_tile_score: round4(peak_tile),
                change_pattern: dominant.pattern,
                changed_roi,
                suggested_ts,
                end_suggested_ts,
                visual,
                audio_peak_db: audio_peak_in_span(&audio.windows, start, end),
                audio_tag: classify_audio_span(&audio.windows, start, end),
                transcript: transcript_in_span(&audio.segments, start, end, is_end),
                ocr_snippet: None,
                temporal: None,
                signals: Vec::new(),
                note: build_event_note(event_type, peak_tile, audio, start, end),
            });

            next_id += 1;
            scene_start_idx = i;
        }
    }

    let mut out = if min_scene_sec > 0.0 {
        coalesce_short_scenes(scenes, min_scene_sec, audio)
    } else {
        scenes
    };
    if detected_profile != "screen" {
        mark_repeat_scenes(&mut out, samples);
    }
    out
}

fn mark_repeat_scenes(scenes: &mut [TimelineEvent], samples: &[FrameDeltaSample]) {
    if scenes.len() <= 1 || samples.is_empty() {
        return;
    }
    let scene_hists: Vec<&[f64]> = scenes
        .iter()
        .map(|sc| {
            samples
                .iter()
                .min_by(|a, b| {
                    (a.timestamp - sc.suggested_ts)
                        .abs()
                        .total_cmp(&(b.timestamp - sc.suggested_ts).abs())
                })
                .map(|s| s.visual.hist_vec.as_slice())
                .unwrap_or(&[])
        })
        .collect();

    for j in 2..scenes.len() {
        // Coding/terminal edits (`LocalEdit`) modify text on top of the same theme; never collapse them.
        if scenes[j].change_pattern == ChangePattern::LocalEdit {
            continue;
        }
        let grid_j = scenes[j].visual.as_ref().map(|v| v.grid.as_str());
        for i in 0..(j - 1) {
            if scenes[i]
                .visual
                .as_ref()
                .is_some_and(|v| v.repeat_of.is_some())
            {
                continue;
            }
            let grid_i = scenes[i].visual.as_ref().map(|v| v.grid.as_str());
            if grid_i != grid_j {
                continue;
            }
            let sim = 1.0 - hist_l1_slice(scene_hists[i], scene_hists[j]);
            if sim >= 0.96 {
                let first_id = scenes[i].id;
                if let Some(v) = &mut scenes[j].visual {
                    v.repeat_of = Some(first_id);
                }
                break;
            }
        }
    }
}

fn coalesce_short_scenes(
    raw: Vec<TimelineEvent>,
    min_sec: f64,
    audio: &AudioAnalysis,
) -> Vec<TimelineEvent> {
    if raw.len() <= 1 {
        return raw;
    }
    let mut merged: Vec<TimelineEvent> = Vec::with_capacity(raw.len());
    for sc in raw {
        if let Some(prev) = merged.last_mut()
            && (prev.end - prev.start) < min_sec
        {
            let d_prev = (prev.end - prev.start).max(0.1);
            let d_sc = (sc.end - sc.start).max(0.1);
            prev.motion_score =
                round4((prev.motion_score * d_prev + sc.motion_score * d_sc) / (d_prev + d_sc));
            if sc.peak_tile_score >= prev.peak_tile_score {
                prev.peak_tile_score = sc.peak_tile_score;
                prev.suggested_ts = sc.suggested_ts;
                prev.change_pattern = sc.change_pattern;
                prev.changed_roi = sc.changed_roi;
                prev.visual = sc.visual;
            }
            if sc.end_suggested_ts.is_some() {
                prev.end_suggested_ts = sc.end_suggested_ts;
            }
            prev.end = sc.end;
            prev.audio_peak_db = audio_peak_in_span(&audio.windows, prev.start, prev.end);
            prev.audio_tag = classify_audio_span(&audio.windows, prev.start, prev.end);
            continue;
        }
        merged.push(sc);
    }
    let total = merged.len();
    for (idx, sc) in merged.iter_mut().enumerate() {
        sc.id = idx + 1;
        sc.transcript = transcript_in_span(&audio.segments, sc.start, sc.end, idx + 1 == total);
    }
    merged
}

fn build_chapters(scenes: &[TimelineEvent], audio: &AudioAnalysis) -> Vec<TimelineEvent> {
    if scenes.is_empty() {
        return Vec::new();
    }
    const TARGET_CHAPTER_SEC: f64 = 150.0;
    const MAX_CHAPTER_SEC: f64 = 240.0;

    let mut chapters = Vec::new();
    let mut group_start = 0usize;
    let mut next_id = 1usize;

    for i in 1..=scenes.len() {
        let is_end = i == scenes.len();
        let span = if is_end {
            scenes[scenes.len() - 1].end - scenes[group_start].start
        } else {
            scenes[i].start - scenes[group_start].start
        };
        let cut_boundary = !is_end
            && scenes[i].change_pattern == ChangePattern::FullCut
            && span >= TARGET_CHAPTER_SEC;
        let force_split = !is_end && span >= MAX_CHAPTER_SEC;

        if is_end || cut_boundary || force_split {
            let group = &scenes[group_start..i];
            let start = group.first().map_or(0.0, |s| s.start);
            let end = group.last().map_or(start, |s| s.end);
            let mean_motion =
                group.iter().map(|s| s.motion_score).sum::<f64>() / group.len().max(1) as f64;
            let peak_tile = group
                .iter()
                .map(|s| s.peak_tile_score)
                .max_by(f64::total_cmp)
                .unwrap_or(0.0);
            let best_scene = group
                .iter()
                .max_by(|a, b| a.peak_tile_score.total_cmp(&b.peak_tile_score))
                .unwrap_or(&group[0]);
            let union_roi = group
                .iter()
                .filter_map(|s| s.changed_roi)
                .reduce(merge_rois);

            let transcript_preview =
                transcript_in_span(&audio.segments, start, end, is_end).map(|t| {
                    if t.chars().count() > 220 {
                        let prefix: String = t.chars().take(217).collect();
                        format!("{prefix}...")
                    } else {
                        t
                    }
                });

            chapters.push(TimelineEvent {
                id: next_id,
                start,
                end,
                event_type: "chapter".to_string(),
                motion_score: round4(mean_motion),
                peak_tile_score: round4(peak_tile),
                change_pattern: best_scene.change_pattern,
                changed_roi: union_roi,
                suggested_ts: best_scene.suggested_ts,
                end_suggested_ts: None,
                visual: best_scene.visual.clone(),
                audio_peak_db: audio_peak_in_span(&audio.windows, start, end),
                audio_tag: classify_audio_span(&audio.windows, start, end),
                transcript: transcript_preview,
                ocr_snippet: None,
                temporal: None,
                signals: Vec::new(),
                note: Some(format!(
                    "contains {} scenes; drill down with `--level scenes --start {} --end {}`",
                    group.len(),
                    start,
                    end
                )),
            });

            next_id += 1;
            group_start = i;
        }
    }

    chapters
}

fn build_event_note(
    event_type: &str,
    peak_tile_score: f64,
    audio: &AudioAnalysis,
    start: f64,
    end: f64,
) -> Option<String> {
    let silent = audio
        .silence_spans
        .iter()
        .any(|[s0, s1]| *s0 <= start && *s1 >= end);
    match (event_type, silent, peak_tile_score >= 0.45) {
        ("scroll", true, _) => Some("scroll during silence".into()),
        ("scroll", false, _) => Some("scroll".into()),
        ("scene_cut", _, _) => None,
        (_, true, _) => Some("silent span".into()),
        (_, false, true) => Some("high-delta burst".into()),
        _ => None,
    }
}

/// Merges brief <1.5s gaps between silence spans and caps output to the top 10 longest spans.
pub fn compact_silence_spans(spans: &[[f64; 2]]) -> Vec<[f64; 2]> {
    if spans.is_empty() {
        return Vec::new();
    }
    let mut merged: Vec<[f64; 2]> = Vec::with_capacity(spans.len());
    for &[s, e] in spans {
        if let Some(last) = merged.last_mut()
            && s - last[1] < 1.5
        {
            last[1] = last[1].max(e);
            continue;
        }
        merged.push([round4(s), round4(e)]);
    }
    if merged.len() <= 10 {
        return merged;
    }
    let mut ranked: Vec<(usize, f64)> = merged
        .iter()
        .enumerate()
        .map(|(i, [s, e])| (i, e - s))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(10);
    ranked.sort_by_key(|(i, _)| *i);
    ranked.into_iter().map(|(i, _)| merged[i]).collect()
}

/// Computes circular hue drift across a long-take slice's border HSV averages.
fn compute_hue_drift(slice: &[FrameDeltaSample]) -> Option<String> {
    let hues: Vec<(f64, f64)> = slice
        .iter()
        .filter_map(|s| match (s.visual.bg_hue_deg, s.visual.bg_sat) {
            (Some(h), Some(sat)) if sat >= 0.20 => Some((h, sat)),
            _ => None,
        })
        .collect();
    if hues.len() < 4 {
        return None;
    }
    let k = (hues.len() / 4).clamp(1, 3);
    let mean_hue = |pts: &[(f64, f64)]| -> f64 {
        let mut c = 0.0f64;
        let mut s = 0.0f64;
        for &(h, _) in pts {
            let rad = h.to_radians();
            c += rad.cos();
            s += rad.sin();
        }
        let mut deg = s.atan2(c).to_degrees();
        if deg < 0.0 {
            deg += 360.0;
        }
        deg
    };
    let h0 = mean_hue(&hues[..k]);
    let h1 = mean_hue(&hues[hues.len() - k..]);
    let mut delta = h1 - h0;
    if delta > 180.0 {
        delta -= 360.0;
    } else if delta < -180.0 {
        delta += 360.0;
    }
    if delta.abs() < 18.0 {
        return None;
    }
    let name = |deg: f64| -> &'static str {
        let d = ((deg % 360.0) + 360.0) % 360.0;
        if !(20.0..340.0).contains(&d) {
            "red"
        } else if d < 42.0 {
            "amber"
        } else if d < 72.0 {
            "yellow"
        } else if d < 160.0 {
            "green"
        } else if d < 200.0 {
            "teal"
        } else if d < 265.0 {
            "blue"
        } else {
            "purple"
        }
    };
    let n0 = name(h0);
    let n1 = name(h1);
    let sign = if delta >= 0.0 { "+" } else { "" };
    Some(format!("{n0}->{n1} ({sign}{:.0}°)", delta))
}

/// Computes the tight union bounding box of two normalized `[x, y, w, h]` ROIs.
pub fn merge_rois(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let x0 = a[0].min(b[0]);
    let y0 = a[1].min(b[1]);
    let x1 = (a[0] + a[2]).max(b[0] + b[2]);
    let y1 = (a[1] + a[3]).max(b[1] + b[3]);
    [
        round4(x0),
        round4(y0),
        round4((x1 - x0).clamp(0.01, 1.0 - x0)),
        round4((y1 - y0).clamp(0.01, 1.0 - y0)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::DeltaProfile;
    use crate::delta::DeltaAnalyzer;

    #[test]
    fn rollup_windowing_and_auto_downgrade_work() {
        let mut analyzer = DeltaAnalyzer::new(
            DeltaProfile::default(),
            crate::config::DetailMode::Standard,
            2.0,
        );
        // Simulate 400s (800 frames) with periodic hard cuts every 20s so chapters form.
        let dark = vec![20u8; 320 * 180];
        let bright = vec![220u8; 320 * 180];
        for i in 0..800 {
            if (i / 40) % 2 == 0 {
                analyzer.push_frame(&dark);
            } else {
                analyzer.push_frame(&bright);
            }
        }
        let delta = analyzer.finish();
        let meta = VideoMeta {
            duration_sec: 400.0,
            width: 1920,
            height: 1080,
            fps: 30.0,
            has_audio: false,
            codec: "h264".into(),
        };
        let mut cfg = IndexConfig {
            level: IndexLevel::Events,
            max_tokens: 900,
            ..Default::default()
        };

        let tools = ToolPaths {
            ffmpeg: "ffmpeg".into(),
            ffprobe: "ffprobe".into(),
        };
        let cached = build_cached_index(
            "demo.mp4",
            &meta,
            &delta,
            &AudioAnalysis::default(),
            &cfg,
            &tools,
            Path::new("demo.mp4"),
        )
        .unwrap();
        assert!(cached.chapters.len() >= 2);
        assert!(cached.scenes.len() >= 10);

        let proj = project_index(&cached, &cfg, true).unwrap();
        assert!(proj.meta.auto_downgraded);
        assert_ne!(proj.meta.level, IndexLevel::Events);
        let hint = proj.meta.drill_down_hint.unwrap();
        assert!(
            hint.contains("tokens > max_tokens 900"),
            "unexpected hint: {hint}"
        );
        // Must report pre-downgrade token estimate (> 900), never the post-downgrade count.
        let reported_num: usize = hint
            .split("~")
            .nth(1)
            .and_then(|s| s.split(' ').next())
            .and_then(|n| n.parse().ok())
            .expect("expected token number in hint");
        assert!(
            reported_num > 900,
            "expected pre-downgrade tokens > 900, got {reported_num}"
        );

        // Time windowing works cleanly.
        cfg.start_sec = Some(100.0);
        cfg.end_sec = Some(140.0);
        cfg.level = IndexLevel::Scenes;
        let windowed = project_index(&cached, &cfg, true).unwrap();
        assert!(
            windowed
                .events
                .iter()
                .all(|e| e.end >= 100.0 && e.start <= 140.0)
        );
    }

    #[test]
    fn hue_drift_and_profile_detection_behave_cleanly() {
        let mut samples = Vec::new();
        for i in 0..40 {
            let frac = i as f64 / 39.0;
            let hue = 2.0 + frac * 43.0; // red -> amber/yellow
            samples.push(FrameDeltaSample {
                timestamp: i as f64 * 0.5,
                motion_score: 0.015,
                peak_tile_score: 0.85,
                hist_distance: 0.02,
                active_tile_fraction: 0.12,
                pattern: ChangePattern::LocalEdit,
                changed_roi: Some([0.2, 0.2, 0.4, 0.4]),
                is_scene_cut: false,
                visual: crate::delta::FrameVisualDigest {
                    brightness_style: "mid/textured".into(),
                    colors: vec!["amber".into()],
                    grid: "   /   /   ".into(),
                    hist_vec: vec![1.0],
                    bg_hue_deg: Some(hue),
                    bg_sat: Some(0.7),
                },
            });
        }
        let drift = compute_hue_drift(&samples).expect("expected hue drift");
        assert!(drift.starts_with("red->"), "got {drift}");
        assert!(
            drift.contains("yellow") || drift.contains("amber"),
            "got {drift}"
        );

        let delta = DeltaAnalysis {
            samples,
            total_frames: 40,
            sample_fps: 2.0,
        };
        // High peak-tile static-majority camera with speech audio should stay "screen", not "talking".
        let prof = resolve_effective_profile(
            VideoProfilePreset::Auto,
            &delta,
            20.0,
            Some(AudioTag::Speech),
        );
        assert_eq!(prof, "screen");
    }
}
