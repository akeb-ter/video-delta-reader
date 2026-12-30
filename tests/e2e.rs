use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use video_delta_reader::config::{
    DetailMode, IndexConfig, IndexLevel, InspectConfig, InspectFormat, NormalizedRoi, RevealMode,
    TemporalProbeMode,
};
use video_delta_reader::ffmpeg::find_on_path;
use video_delta_reader::{index_video, inspect_frame};

fn create_synthetic_coding_video(out_path: &Path) -> bool {
    let Some(ffmpeg) = find_on_path("ffmpeg") else {
        return false;
    };

    // 12-second 1080p synthetic screen recording:
    //  - 0..4s: dark IDE background (#1e1e2e)
    //  - 4..8s: bright terminal panel edit in bottom-right quadrant (x>=960, y>=540)
    //  - 8..12s: full slide cut to light theme (#e6edf3)
    // Audio: 2s 440Hz tone followed by 10s silence.
    let vf = "drawbox=x=960:y=540:w=960:h=540:color=white:t=fill:enable='between(t,4,8)',\
              drawbox=x=0:y=0:w=1920:h=1080:color=#e6edf3:t=fill:enable='gte(t,8)'";
    let af = "volume=0:enable='gte(t,2)'";

    let status = Command::new(ffmpeg)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=#1e1e2e:s=1920x1080:d=12,fps=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=12",
            "-vf",
            vf,
            "-af",
            af,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
        ])
        .arg(out_path)
        .status()
        .expect("spawn ffmpeg");

    status.success()
}

#[test]
fn end_to_end_index_cache_and_inspect_synthetic_video() {
    let tmp = tempfile::tempdir().unwrap();
    let video_path = tmp.path().join("synthetic_coding.mp4");
    if !create_synthetic_coding_video(&video_path) {
        eprintln!("skipping e2e test because ffmpeg is unavailable");
        return;
    }

    let cache_dir = tmp.path().join("cache");
    let cfg = IndexConfig {
        sample_fps: 2.0,
        detail: DetailMode::Standard,
        level: IndexLevel::Events,
        cache_dir: Some(cache_dir.clone()),
        ..IndexConfig::default()
    };

    let video_str = video_path.to_str().unwrap();
    let first = index_video(video_str, &cfg).unwrap();
    assert!(!first.meta.cache_hit);
    assert_eq!(first.meta.resolution, "1920x1080");
    assert!(first.audio.has_audio);
    assert!(
        !first.audio.silence_spans.is_empty(),
        "expected trailing silence span to be detected"
    );

    // Must detect a local edit / cut around t=4s with ROI in bottom-right quadrant,
    // and a full cut around t=8s.
    let edit_event = first
        .events
        .iter()
        .find(|e| (e.start - 4.0).abs() <= 1.0 && e.changed_roi.is_some())
        .expect("expected edit event near t=4s");
    let roi = edit_event.changed_roi.unwrap();
    assert!(roi[0] >= 0.4, "expected ROI x >= 0.4, got {:?}", roi);
    assert!(roi[1] >= 0.4, "expected ROI y >= 0.4, got {:?}", roi);

    assert!(
        first
            .events
            .iter()
            .any(|e| (e.start - 8.0).abs() <= 1.0 && e.event_type == "scene_cut"),
        "expected scene_cut near t=8s in {:?}",
        first.events
    );

    // Second run must hit cache cleanly.
    let second = index_video(video_str, &cfg).unwrap();
    assert!(second.meta.cache_hit);
    assert_eq!(first.events.len(), second.events.len());

    // Inspect full frame -> capped at 1280x720.
    let full_png = tmp.path().join("full.png");
    let full_out = inspect_frame(
        video_str,
        &InspectConfig {
            time_sec: 5.0,
            out_path: Some(full_png.clone()),
            format: InspectFormat::Json,
            cache_dir: Some(cache_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(full_out.frame_width, 1280);
    assert_eq!(full_out.frame_height, 720);
    assert!(full_png.is_file());

    // Inspect bottom-right ROI -> stays native 960x540 (<= 1568).
    let roi_png = tmp.path().join("roi.png");
    let roi_out = inspect_frame(
        video_str,
        &InspectConfig {
            time_sec: 5.0,
            roi: Some(NormalizedRoi {
                x: 0.5,
                y: 0.5,
                w: 0.5,
                h: 0.5,
            }),
            out_path: Some(roi_png.clone()),
            cache_dir: Some(cache_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(roi_out.frame_width, 960);
    assert_eq!(roi_out.frame_height, 540);
    assert!(roi_png.is_file());

    // Collage inspect across 2 timestamps + per-tile ROI packs into one labeled image.
    let collage_png = tmp.path().join("collage.png");
    let collage_out = inspect_frame(
        video_str,
        &InspectConfig {
            time_sec: 1.0,
            times_sec: vec![1.0, 5.0],
            rois: vec![
                NormalizedRoi {
                    x: 0.0,
                    y: 0.0,
                    w: 0.5,
                    h: 0.5,
                },
                NormalizedRoi {
                    x: 0.5,
                    y: 0.5,
                    w: 0.5,
                    h: 0.5,
                },
            ],
            collage: true,
            out_path: Some(collage_png.clone()),
            cache_dir: Some(cache_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(collage_out.collage_items.as_ref().map(Vec::len), Some(2));
    assert!(collage_png.is_file());

    // Auto storyboard picks diverse keyframes cleanly without explicit timestamps.
    let auto_png = tmp.path().join("auto_storyboard.png");
    let auto_out = inspect_frame(
        video_str,
        &InspectConfig {
            auto_storyboard: true,
            max_tiles: 3,
            out_path: Some(auto_png.clone()),
            cache_dir: Some(cache_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        auto_out
            .collage_items
            .as_ref()
            .is_some_and(|v| !v.is_empty())
    );
    assert!(auto_png.is_file());

    // Whole-video paginated storyboard inspects non-repeat scenes using cached index cleanly.
    let whole_png = tmp.path().join("whole.png");
    let whole_out = inspect_frame(
        video_str,
        &InspectConfig {
            whole_video: true,
            out_path: Some(whole_png.clone()),
            cache_dir: Some(cache_dir),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(whole_out.total_pages.unwrap_or(0) >= 1);
    assert!(whole_png.is_file());
}

fn pseudo_noise(seed: u64) -> u8 {
    let mut x = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    if (x & 1) == 0 { 245 } else { 10 }
}

fn create_synthetic_flicker_video(out_path: &Path) -> bool {
    let Some(ffmpeg) = find_on_path("ffmpeg") else {
        return false;
    };
    let w = 256usize;
    let h = 256usize;
    let mut child = match Command::new(ffmpeg)
        .args([
            "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "256x256", "-r", "30",
            "-i", "pipe:0", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p",
        ])
        .arg(out_path)
        .stdin(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return false,
    };

    if let Some(mut stdin) = child.stdin.take() {
        let mut frame = vec![0u8; w * h];
        // 45 frames (1.5s @ 30fps): top half has hidden static block in flickering noise;
        // bottom half is dark static.
        for t in 0..45usize {
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    if (24..140).contains(&y) && (24..232).contains(&x) {
                        let in_fg = (52..112).contains(&y) && (64..192).contains(&x);
                        frame[i] = if in_fg {
                            pseudo_noise(i as u64)
                        } else {
                            pseudo_noise((i as u64) ^ ((t as u64) * 999983))
                        };
                    } else {
                        frame[i] = 16;
                    }
                }
            }
            if stdin.write_all(&frame).is_err() {
                return false;
            }
        }
    }
    child.wait().is_ok_and(|s| s.success())
}

#[test]
fn end_to_end_flicker_probe_and_reveal_diff() {
    let tmp = tempfile::tempdir().unwrap();
    let video_path = tmp.path().join("flicker_hidden.mp4");
    if !create_synthetic_flicker_video(&video_path) {
        eprintln!("skipping flicker e2e test because ffmpeg is unavailable");
        return;
    }

    let video_str = video_path.to_str().unwrap();
    let cache_dir = tmp.path().join("cache");

    // 1. Baseline off mode reports no temporal signal.
    let off_res = index_video(
        video_str,
        &IndexConfig {
            no_audio: true,
            no_subs: true,
            temporal_probe: TemporalProbeMode::Off,
            cache_dir: Some(cache_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(off_res.events.iter().all(|e| e.temporal.is_none()));

    // 2. Auto/On mode flags flicker_contrast with recommended_mode = diff.
    let on_res = index_video(
        video_str,
        &IndexConfig {
            no_audio: true,
            no_subs: true,
            temporal_probe: TemporalProbeMode::On,
            cache_dir: Some(cache_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    let sig = on_res
        .events
        .iter()
        .find_map(|e| e.temporal.as_ref())
        .expect("expected temporal flicker signal");
    assert_eq!(sig.kind, "flicker_contrast");
    assert_eq!(sig.recommended_mode, "diff");

    // 3. Explicit --reveal diff and --reveal auto produce PNGs.
    let diff_png = tmp.path().join("reveal_diff.png");
    let diff_out = inspect_frame(
        video_str,
        &InspectConfig {
            time_sec: 0.2,
            reveal: Some(RevealMode::Diff),
            out_path: Some(diff_png.clone()),
            cache_dir: Some(cache_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(diff_out.reveal_mode_used.as_deref(), Some("diff"));
    assert!(diff_png.is_file());

    let sheet_png = tmp.path().join("reveal_sheet.png");
    let sheet_out = inspect_frame(
        video_str,
        &InspectConfig {
            time_sec: 0.2,
            reveal: Some(RevealMode::Sheet),
            out_path: Some(sheet_png.clone()),
            cache_dir: Some(cache_dir),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(sheet_out.reveal_mode_used.as_deref(), Some("sheet"));
    assert!(sheet_png.is_file());
}

fn create_synthetic_kinetic_decoy_video(out_path: &Path) -> bool {
    let Some(ffmpeg) = find_on_path("ffmpeg") else {
        return false;
    };
    let w = 256usize;
    let h = 256usize;
    let mut child = match Command::new(ffmpeg)
        .args([
            "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "256x256", "-r", "30",
            "-i", "pipe:0", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
        ])
        .arg(out_path)
        .stdin(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return false,
    };

    if let Some(mut stdin) = child.stdin.take() {
        let mut tex_bg = vec![0u8; w * h];
        let mut tex_fg = vec![0u8; w * h];
        for i in 0..(w * h) {
            tex_bg[i] = pseudo_noise(i as u64 + 13);
            tex_fg[i] = pseudo_noise(i as u64 + 77777);
        }
        let mut frame = vec![0u8; w * h];
        for t in 0..30isize {
            let sy_bg = t * 4;
            let sy_fg = -t * 4;
            for y in 0..h {
                for x in 0..w {
                    let in_kinetic_fg = (96..168).contains(&y) && (56..200).contains(&x);
                    let in_decoy_bar = (24..56).contains(&y) && (40..216).contains(&x);
                    let mut val = if in_kinetic_fg {
                        let yy = (y as isize + sy_fg).rem_euclid(h as isize) as usize;
                        tex_fg[yy * w + x]
                    } else {
                        let yy = (y as isize + sy_bg).rem_euclid(h as isize) as usize;
                        tex_bg[yy * w + x]
                    };
                    if in_decoy_bar && val > 110 {
                        val = 110;
                    }
                    frame[y * w + x] = val;
                }
            }
            if stdin.write_all(&frame).is_err() {
                return false;
            }
        }
    }
    child.wait().is_ok_and(|s| s.success())
}

#[test]
fn end_to_end_kinetic_rdk_decoy_and_eof_stepback() {
    let tmp = tempfile::tempdir().unwrap();
    let video_path = tmp.path().join("kinetic_decoy.mp4");
    if !create_synthetic_kinetic_decoy_video(&video_path) {
        eprintln!("skipping kinetic e2e test because ffmpeg is unavailable");
        return;
    }

    let video_str = video_path.to_str().unwrap();
    let cache_dir = tmp.path().join("cache");

    let res = index_video(
        video_str,
        &IndexConfig {
            no_audio: true,
            no_subs: true,
            temporal_probe: TemporalProbeMode::Auto,
            cache_dir: Some(cache_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(res.schema_version, 7);

    let ev = res
        .events
        .iter()
        .find(|e| e.temporal.is_some())
        .expect("expected kinetic temporal signal");
    let sig = ev.temporal.as_ref().unwrap();
    assert!(
        sig.kind == "kinetic_scroll" || sig.kind == "multi_layer_motion",
        "unexpected kind: {}",
        sig.kind
    );
    assert!(
        sig.motion_dy.unwrap_or(0.0).abs() >= 2.5,
        "expected |dy| around 4, got {:?}",
        sig.motion_dy
    );
    assert!(!ev.signals.is_empty());

    let bg_png = tmp.path().join("bg_comp.png");
    let bg_out = inspect_frame(
        video_str,
        &InspectConfig {
            time_sec: 0.2,
            reveal: Some(RevealMode::BgComp),
            out_path: Some(bg_png.clone()),
            cache_dir: Some(cache_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(bg_out.reveal_mode_used.as_deref(), Some("bg_comp"));
    assert!(bg_png.is_file());

    // EOF step-back: requesting near t=0.98 on a 1.0s clip should still decode >= 3 frames & succeed.
    let eof_png = tmp.path().join("eof_auto.png");
    let eof_out = inspect_frame(
        video_str,
        &InspectConfig {
            time_sec: 0.98,
            reveal: Some(RevealMode::Auto),
            out_path: Some(eof_png.clone()),
            cache_dir: Some(cache_dir),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        eof_out.reveal_mode_used.as_deref(),
        Some("bg_comp") | Some("layers")
    ));
    assert!(eof_png.is_file());
}

#[test]
fn portrait_collage_caps_height_and_roi_from_event_works() {
    // 6 portrait 608x1080 tiles should pack <= 768px tall (1 Gemini vertical tile = 774 tok vs 1548).
    let port = image::DynamicImage::new_rgb8(608, 1080);
    let tiles: Vec<(f64, image::DynamicImage)> =
        (0..6).map(|i| (i as f64 * 2.0, port.clone())).collect();
    let png = video_delta_reader::ffmpeg::pack_collage_png(&tiles, 1568).unwrap();
    assert!(
        png.height <= 768 && png.width <= 1568,
        "expected portrait collage <= 1568x768, got {}x{}",
        png.width,
        png.height
    );

    // Split-screen active-quadrant cut unit test on 320x180 grayscale frames:
    // Flip 20% of top-half pixels across every top tile -> global hist L1 = 0.20 (< 0.35),
    // but top-half hist L1 = 0.40 (>= 0.35) with 100% top tiles active & 0% bottom tiles active.
    let mut analyzer = video_delta_reader::delta::DeltaAnalyzer::new(
        video_delta_reader::config::DeltaProfile::default(),
        video_delta_reader::config::DetailMode::Standard,
        2.0,
    );
    let f0 = vec![30u8; 320 * 180];
    let mut f1 = f0.clone();
    for y in 0..90 {
        for x in 0..320 {
            if (x + y) % 5 == 0 {
                f1[y * 320 + x] = 225;
            }
        }
    }
    analyzer.push_frame(&f0);
    analyzer.push_frame(&f1);
    let delta = analyzer.finish();
    assert!(
        delta.samples[1].is_scene_cut,
        "expected split-screen top half flip to trigger scene cut"
    );
    let roi = delta.samples[1].changed_roi.expect("expected ROI");
    assert!(
        roi[1] < 0.05 && roi[3] <= 0.60,
        "expected top-half ROI, got {roi:?}"
    );

    // E2E --roi-from-event: verify inspecting event 2 from a synthetic coding clip succeeds.
    let tmp = tempfile::tempdir().unwrap();
    let video_path = tmp.path().join("roi_event.mp4");
    if create_synthetic_coding_video(&video_path) {
        let video_str = video_path.to_str().unwrap();
        let cache_dir = tmp.path().join("cache");
        let idx = index_video(
            video_str,
            &IndexConfig {
                no_audio: true,
                no_subs: true,
                level: IndexLevel::Events,
                cache_dir: Some(cache_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let target_ev = idx
            .events
            .iter()
            .find(|e| (e.start - 4.0).abs() <= 1.0 && e.changed_roi.is_some())
            .expect("expected event near t=4s");
        let out_png = tmp.path().join("roi_ev.png");
        let insp = inspect_frame(
            video_str,
            &InspectConfig {
                roi_from_event: Some(target_ev.id),
                out_path: Some(out_png.clone()),
                cache_dir: Some(cache_dir),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(out_png.is_file());
        assert!(insp.roi_px.is_some());
    }
}
