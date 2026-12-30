use std::path::PathBuf;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::error::{Result, VdrError};

/// Current JSON Event Stream schema version.
pub const SCHEMA_VERSION: u32 = 7;

/// Default resolution caps for `vdr inspect`.
pub const DEFAULT_FULL_FRAME_MAX_DIM: u32 = 1280;
pub const DEFAULT_ROI_MAX_DIM: u32 = 1568;
pub const DEFAULT_BUDGET_WARN: u32 = 5;
pub const DEFAULT_MAX_TOKENS: usize = 2000;

/// Visual pre-pass mode.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum DetailMode {
    /// 320x180 grayscale 16x9 tile-grid diff + luminance histogram cuts.
    Standard,
    /// Applies a 3x3 Sobel edge filter before tile diffing for subtle UI/text highlights.
    Edge,
}

impl DetailMode {
    /// Canonical lowercase identifier for JSON & cache keys.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Edge => "edge",
        }
    }
}

/// Granularity level returned by `vdr index`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum IndexLevel {
    Chapters,
    Scenes,
    Events,
}

impl IndexLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Chapters => "chapters",
            Self::Scenes => "scenes",
            Self::Events => "events",
        }
    }
}

/// Output mode for `vdr inspect`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum InspectFormat {
    Json,
    Path,
    Base64,
}

/// High-level video type preset controlling cut/motion sensitivity.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum VideoProfilePreset {
    /// Automatically detects screen/talking/action behavior from telemetry.
    #[default]
    Auto,
    /// Tuned for coding tutorials, IDEs, terminals, and slide decks.
    Screen,
    /// Tuned for podcasts, interviews, and lectures (merges micro-cuts).
    Talking,
    /// Tuned for cinema, vlogs, trailers, sports, and camera motion.
    Action,
}

impl VideoProfilePreset {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Screen => "screen",
            Self::Talking => "talking",
            Self::Action => "action",
        }
    }
}

/// Native-resolution temporal/flicker probe mode for `vdr index`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum TemporalProbeMode {
    /// Disable native-resolution temporal probing (baseline v0.4.0 behavior).
    Off,
    /// Probe short native-resolution bursts on static, textured, or burst candidate scenes.
    #[default]
    Auto,
    /// Probe every scene with a short native-resolution burst.
    On,
}

impl TemporalProbeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::On => "on",
        }
    }
}

/// Temporal & spatial-illusion reveal transform for `vdr inspect --reveal`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum RevealMode {
    /// Automatically score candidate transforms and output the clearest reveal.
    Auto,
    /// Mean consecutive native-res frame absdiff (reveals flicker/motion-contrast text).
    Diff,
    /// Temporal mean luminance across the window.
    Mean,
    /// Temporal standard deviation (variance map) across the window.
    Std,
    /// Pixel-wise temporal maximum luminance (motion trails).
    Trails,
    /// Static-background subtraction (`|mid_frame - temporal_mean|`).
    BgSub,
    /// Spatial low-pass "squint" blur + contrast stretch.
    Squint,
    /// Horizontal shift-diff scan for Magic Eye / stereogram patterns.
    Stereogram,
    /// Percentile luminance contrast stretch.
    Contrast,
    /// Side-by-side R / G / B channel separation.
    RgbSplit,
    /// Per-pair global motion-compensated residual mask (multi-pair accumulated + cleaned).
    BgComp,
    /// Dense tiled optical-flow velocity field visualization.
    Flow,
    /// Multi-layer decomposition sheet (normal, bg_comp, distinct motion clusters, trails).
    Layers,
    /// Labeled diagnostic grid (normal, diff, bg_comp, mean, std, trails, squint, flow).
    Sheet,
}

impl RevealMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Diff => "diff",
            Self::Mean => "mean",
            Self::Std => "std",
            Self::Trails => "trails",
            Self::BgSub => "bg_sub",
            Self::Squint => "squint",
            Self::Stereogram => "stereogram",
            Self::Contrast => "contrast",
            Self::RgbSplit => "rgb_split",
            Self::BgComp => "bg_comp",
            Self::Flow => "flow",
            Self::Layers => "layers",
            Self::Sheet => "sheet",
        }
    }
}

/// Delta analysis tuning tuned across screen recordings and general videos.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeltaProfile {
    pub analysis_width: u32,
    pub analysis_height: u32,
    pub grid_cols: u32,
    pub grid_rows: u32,
    pub pixel_diff_threshold: u8,
    pub tile_active_ratio: f64,
    pub scene_cut_hist_threshold: f64,
    pub motion_spike_ratio: f64,
    pub local_edit_min_tile_delta: f64,
    pub settle_delta_threshold: f64,
}

impl DeltaProfile {
    /// Builds an aspect-preserving analysis resolution and threshold set for `width x height`.
    pub fn for_video(width: u32, height: u32, preset: VideoProfilePreset) -> Self {
        let mut p = match preset {
            VideoProfilePreset::Auto | VideoProfilePreset::Screen => Self::default(),
            VideoProfilePreset::Talking => Self {
                scene_cut_hist_threshold: 0.34,
                motion_spike_ratio: 0.45,
                settle_delta_threshold: 0.035,
                ..Self::default()
            },
            VideoProfilePreset::Action => Self {
                scene_cut_hist_threshold: 0.38,
                motion_spike_ratio: 0.48,
                settle_delta_threshold: 0.04,
                ..Self::default()
            },
        };

        let (aw, ah, cols, rows) = compute_aspect_grid(width, height);
        p.analysis_width = aw;
        p.analysis_height = ah;
        p.grid_cols = cols;
        p.grid_rows = rows;
        p
    }
}

/// Computes aspect-preserving even `(width, height)` (`<= 320` long edge) and proportional grid.
pub fn compute_aspect_grid(src_w: u32, src_h: u32) -> (u32, u32, u32, u32) {
    if src_w == 0 || src_h == 0 {
        return (320, 180, 16, 9);
    }
    let long_edge = 320.0;
    let scale = long_edge / (src_w.max(src_h) as f64);
    let make_even = |v: f64| -> u32 {
        let n = (v.round() as u32).max(64);
        n + (n % 2)
    };
    let aw = make_even(src_w as f64 * scale);
    let ah = make_even(src_h as f64 * scale);
    let cols = (aw / 20).clamp(6, 18);
    let rows = (ah / 20).clamp(6, 18);
    (aw, ah, cols, rows)
}

impl Default for DeltaProfile {
    fn default() -> Self {
        Self {
            analysis_width: 320,
            analysis_height: 180,
            grid_cols: 16,
            grid_rows: 9,
            pixel_diff_threshold: 18,
            tile_active_ratio: 0.04,
            scene_cut_hist_threshold: 0.28,
            motion_spike_ratio: 0.35,
            local_edit_min_tile_delta: 0.05,
            settle_delta_threshold: 0.025,
        }
    }
}

/// Normalized ROI (`0.0..=1.0`) in `[x, y, w, h]` format.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NormalizedRoi {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// Exact integer pixel rectangle in source image coordinates.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PixelRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl NormalizedRoi {
    /// Parses `x,y,w,h` normalized coordinates (`0.0..=1.0`).
    pub fn parse(raw: &str) -> Result<Self> {
        let parts = parse_four_numbers::<f64>(raw, "normalized ROI (x,y,w,h in 0.0..=1.0)")?;
        let roi = Self {
            x: parts[0],
            y: parts[1],
            w: parts[2],
            h: parts[3],
        };
        roi.validate()?;
        Ok(roi)
    }

    /// Validates that coordinates are finite and represent a non-empty box inside `[0, 1]`.
    pub fn validate(self) -> Result<()> {
        let vals = [self.x, self.y, self.w, self.h];
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(VdrError::InvalidRoi("coordinates must be finite".into()));
        }
        if self.x < 0.0 || self.x >= 1.0 || self.y < 0.0 || self.y >= 1.0 {
            return Err(VdrError::InvalidRoi("x and y must be in [0.0, 1.0)".into()));
        }
        if self.w <= 0.0 || self.h <= 0.0 || self.w > 1.0 || self.h > 1.0 {
            return Err(VdrError::InvalidRoi("w and h must be in (0.0, 1.0]".into()));
        }
        Ok(())
    }

    /// Converts normalized coordinates to clamped pixel bounds against `(img_w, img_h)`.
    pub fn to_pixel_rect(self, img_w: u32, img_h: u32) -> Result<PixelRect> {
        self.validate()?;
        if img_w == 0 || img_h == 0 {
            return Err(VdrError::InvalidRoi("image has zero dimension".into()));
        }
        let x = ((self.x * img_w as f64).floor() as u32).min(img_w - 1);
        let y = ((self.y * img_h as f64).floor() as u32).min(img_h - 1);
        let w = ((self.w * img_w as f64).ceil() as u32)
            .max(1)
            .min(img_w - x);
        let h = ((self.h * img_h as f64).ceil() as u32)
            .max(1)
            .min(img_h - y);
        Ok(PixelRect { x, y, w, h })
    }

    /// Serializes as `[x, y, w, h]` rounded to 4 decimals for compact JSON.
    pub fn to_array(self) -> [f64; 4] {
        [
            round4(self.x),
            round4(self.y),
            round4(self.w),
            round4(self.h),
        ]
    }
}

impl PixelRect {
    /// Parses `x,y,w,h` integer pixel coordinates.
    pub fn parse(raw: &str) -> Result<Self> {
        let parts = parse_four_numbers::<u32>(raw, "pixel ROI (x,y,w,h)")?;
        if parts[2] == 0 || parts[3] == 0 {
            return Err(VdrError::InvalidRoi("w and h must be >= 1".into()));
        }
        Ok(Self {
            x: parts[0],
            y: parts[1],
            w: parts[2],
            h: parts[3],
        })
    }

    /// Clamps a raw pixel rectangle to source dimensions.
    pub fn clamp_to(self, img_w: u32, img_h: u32) -> Result<Self> {
        if img_w == 0 || img_h == 0 || self.x >= img_w || self.y >= img_h {
            return Err(VdrError::InvalidRoi(format!(
                "pixel ROI ({},{},{},{}) starts outside {}x{} frame",
                self.x, self.y, self.w, self.h, img_w, img_h
            )));
        }
        Ok(Self {
            x: self.x,
            y: self.y,
            w: self.w.min(img_w - self.x),
            h: self.h.min(img_h - self.y),
        })
    }
}

fn parse_four_numbers<T: std::str::FromStr>(raw: &str, label: &str) -> Result<[T; 4]> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 4 {
        return Err(VdrError::InvalidRoi(format!(
            "expected 4 comma-separated values for {label}, got '{raw}'"
        )));
    }
    let a = parts[0]
        .parse::<T>()
        .map_err(|_| VdrError::InvalidRoi(format!("invalid first value in '{raw}'")))?;
    let b = parts[1]
        .parse::<T>()
        .map_err(|_| VdrError::InvalidRoi(format!("invalid second value in '{raw}'")))?;
    let c = parts[2]
        .parse::<T>()
        .map_err(|_| VdrError::InvalidRoi(format!("invalid third value in '{raw}'")))?;
    let d = parts[3]
        .parse::<T>()
        .map_err(|_| VdrError::InvalidRoi(format!("invalid fourth value in '{raw}'")))?;
    Ok([a, b, c, d])
}

/// Configuration for `vdr index`.
#[derive(Clone, Debug)]
pub struct IndexConfig {
    pub sample_fps: f64,
    pub detail: DetailMode,
    pub profile_preset: VideoProfilePreset,
    pub roi: Option<NormalizedRoi>,
    pub level: IndexLevel,
    pub start_sec: Option<f64>,
    pub end_sec: Option<f64>,
    pub max_tokens: usize,
    pub no_audio: bool,
    pub no_subs: bool,
    pub sub_lang: String,
    pub whisper_model: Option<String>,
    pub whisper_lang: Option<String>,
    pub transcript_file: Option<PathBuf>,
    pub ocr_cmd: Option<String>,
    pub temporal_probe: TemporalProbeMode,
    pub temporal_window_sec: f64,
    pub no_cache: bool,
    pub cache_dir: Option<PathBuf>,
    pub ffmpeg_path: Option<PathBuf>,
    pub ffprobe_path: Option<PathBuf>,
    pub profile: DeltaProfile,
}

impl Default for IndexConfig {
    fn default() -> Self {
        Self {
            sample_fps: 2.0,
            detail: DetailMode::Standard,
            profile_preset: VideoProfilePreset::Auto,
            roi: None,
            level: IndexLevel::Scenes,
            start_sec: None,
            end_sec: None,
            max_tokens: DEFAULT_MAX_TOKENS,
            no_audio: false,
            no_subs: false,
            sub_lang: "auto".to_string(),
            whisper_model: None,
            whisper_lang: None,
            transcript_file: None,
            ocr_cmd: None,
            temporal_probe: TemporalProbeMode::Auto,
            temporal_window_sec: 1.0,
            no_cache: false,
            cache_dir: None,
            ffmpeg_path: None,
            ffprobe_path: None,
            profile: DeltaProfile::default(),
        }
    }
}

/// Configuration for `vdr inspect`.
#[derive(Clone, Debug)]
pub struct InspectConfig {
    pub time_sec: f64,
    pub times_sec: Vec<f64>,
    pub roi: Option<NormalizedRoi>,
    pub rois: Vec<NormalizedRoi>,
    pub roi_px: Option<PixelRect>,
    pub roi_from_event: Option<usize>,
    pub collage: bool,
    pub auto_storyboard: bool,
    pub whole_video: bool,
    pub include_repeats: bool,
    pub page: Option<String>,
    pub max_pages: usize,
    pub tiles_per_page: usize,
    pub max_tiles: usize,
    pub reveal: Option<RevealMode>,
    pub window_sec: f64,
    pub reveal_invert: Option<bool>,
    pub max_dim: Option<u32>,
    pub out_path: Option<PathBuf>,
    pub format: InspectFormat,
    pub budget_warn: u32,
    pub cache_dir: Option<PathBuf>,
    pub ffmpeg_path: Option<PathBuf>,
    pub ffprobe_path: Option<PathBuf>,
}

impl Default for InspectConfig {
    fn default() -> Self {
        Self {
            time_sec: 0.0,
            times_sec: Vec::new(),
            roi: None,
            rois: Vec::new(),
            roi_px: None,
            roi_from_event: None,
            collage: false,
            auto_storyboard: false,
            whole_video: false,
            include_repeats: false,
            page: None,
            max_pages: 5,
            tiles_per_page: 9,
            max_tiles: 6,
            reveal: None,
            window_sec: 1.0,
            reveal_invert: None,
            max_dim: None,
            out_path: None,
            format: InspectFormat::Json,
            budget_warn: DEFAULT_BUDGET_WARN,
            cache_dir: None,
            ffmpeg_path: None,
            ffprobe_path: None,
        }
    }
}

/// Rounds floating-point telemetry cleanly to 4 decimal places.
pub fn round4(val: f64) -> f64 {
    (val * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_roi_parses_and_converts() {
        let roi = NormalizedRoi::parse("0.25, 0.5, 0.5, 0.25").unwrap();
        let px = roi.to_pixel_rect(1920, 1080).unwrap();
        assert_eq!(
            px,
            PixelRect {
                x: 480,
                y: 540,
                w: 960,
                h: 270
            }
        );
    }

    #[test]
    fn normalized_roi_clamps_near_edge() {
        let roi = NormalizedRoi::parse("0.9,0.9,0.5,0.5").unwrap();
        let px = roi.to_pixel_rect(100, 100).unwrap();
        assert_eq!(
            px,
            PixelRect {
                x: 90,
                y: 90,
                w: 10,
                h: 10
            }
        );
    }

    #[test]
    fn invalid_roi_rejected() {
        assert!(NormalizedRoi::parse("1.0,0.0,0.2,0.2").is_err());
        assert!(NormalizedRoi::parse("0.0,0.0,0.0,0.2").is_err());
        assert!(PixelRect::parse("10,10,0,20").is_err());
    }

    #[test]
    fn portrait_and_landscape_grids_preserve_aspect() {
        let port = DeltaProfile::for_video(1080, 1920, VideoProfilePreset::Auto);
        assert_eq!((port.analysis_width, port.analysis_height), (180, 320));
        assert_eq!((port.grid_cols, port.grid_rows), (9, 16));

        let land = DeltaProfile::for_video(1920, 1080, VideoProfilePreset::Action);
        assert_eq!((land.analysis_width, land.analysis_height), (320, 180));
        assert!(land.scene_cut_hist_threshold > 0.35);
    }
}
