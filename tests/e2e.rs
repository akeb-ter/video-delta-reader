use std::path::Path;
use std::process::Command;

use video_delta_reader::config::{
    DetailMode, IndexConfig, IndexLevel, InspectConfig, InspectFormat, NormalizedRoi,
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
            times_sec: Vec::new(),
            roi: None,
            rois: Vec::new(),
            roi_px: None,
            collage: false,
            auto_storyboard: false,
            max_tiles: 6,
            max_dim: None,
            out_path: Some(full_png.clone()),
            format: InspectFormat::Json,
            budget_warn: 5,
            cache_dir: Some(cache_dir.clone()),
            ffmpeg_path: None,
            ffprobe_path: None,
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
            times_sec: Vec::new(),
            roi: Some(NormalizedRoi {
                x: 0.5,
                y: 0.5,
                w: 0.5,
                h: 0.5,
            }),
            rois: Vec::new(),
            roi_px: None,
            collage: false,
            auto_storyboard: false,
            max_tiles: 6,
            max_dim: None,
            out_path: Some(roi_png.clone()),
            format: InspectFormat::Json,
            budget_warn: 5,
            cache_dir: Some(cache_dir.clone()),
            ffmpeg_path: None,
            ffprobe_path: None,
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
            roi: None,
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
            roi_px: None,
            collage: true,
            auto_storyboard: false,
            max_tiles: 6,
            max_dim: None,
            out_path: Some(collage_png.clone()),
            format: InspectFormat::Json,
            budget_warn: 5,
            cache_dir: Some(cache_dir.clone()),
            ffmpeg_path: None,
            ffprobe_path: None,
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
            time_sec: 0.0,
            times_sec: Vec::new(),
            roi: None,
            rois: Vec::new(),
            roi_px: None,
            collage: false,
            auto_storyboard: true,
            max_tiles: 3,
            max_dim: None,
            out_path: Some(auto_png.clone()),
            format: InspectFormat::Json,
            budget_warn: 5,
            cache_dir: Some(cache_dir),
            ffmpeg_path: None,
            ffprobe_path: None,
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
}
