use std::collections::BTreeMap;
use std::path::Path;

use image::{DynamicImage, GrayImage, ImageBuffer, Rgb, RgbImage};
use serde::{Deserialize, Serialize};

use crate::config::{PixelRect, RevealMode, TemporalProbeMode, round4};
use crate::error::{Result, VdrError};
use crate::ffmpeg::{RawFramePipeReader, ToolPaths, VideoMeta, pack_labeled_collage_png};
use crate::motion::{LayerMeta, MotionAnalysis, analyze_frame_sequence, render_layers_collage};
use crate::timeline::TimelineEvent;

const MAX_AUTO_PROBE_WINDOWS: usize = 5;
const MAX_MOTION_FRAMES: usize = 10;

/// Native-resolution temporal/illusion signal detected inside a scene (`v6` schema).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TemporalSignal {
    /// Classification such as `"kinetic_scroll"`, `"kinetic_similarity"`, `"multi_layer_motion"`, `"flicker_contrast"`, or `"localized_motion"`.
    pub kind: String,
    /// Normalized `[x, y, w, h]` ROI in `0.0..=1.0`.
    pub roi: [f64; 4],
    /// Normalized signal confidence/strength in `0.0..=1.0`.
    pub score: f64,
    /// Recommended `--reveal` mode (`bg_comp`, `layers`, `diff`, `trails`, `std`, etc.).
    pub recommended_mode: String,
    /// Mean consecutive-frame luminance absdiff (`0..255`) inside the ROI (or raw bg diff before compensation).
    pub mean_abs_diff: f64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub layer_label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub motion_dx: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub motion_dy: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub angle_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub scale: Option<f64>,
}

/// Output produced by rendering a temporal or spatial-illusion reveal transform.
#[derive(Clone, Debug)]
pub struct RevealRender {
    pub image: DynamicImage,
    pub mode_used: String,
    pub scores: Option<BTreeMap<String, f64>>,
    pub layers: Option<Vec<LayerMeta>>,
}

/// Streaming single-pass pixel accumulator over native-resolution frames in a window.
#[derive(Clone, Debug)]
pub struct WindowAccum {
    pub width: u32,
    pub height: u32,
    pub frame_count: usize,
    target_mid_idx: usize,
    has_mid: bool,
    collect_rgb: bool,
    prev_gray: Vec<u8>,
    mid_gray: Vec<u8>,
    mid_rgb: Vec<u8>,
    frames: Vec<Vec<u8>>,
    diff_sum: Vec<f64>,
    mean_sum: Vec<f64>,
    sq_sum: Vec<f64>,
    max_lum: Vec<u8>,
}

impl WindowAccum {
    /// Creates a streaming accumulator for `width x height` frames.
    pub fn new(width: u32, height: u32, expected_frames: usize, collect_rgb: bool) -> Self {
        let len = (width as usize).saturating_mul(height as usize);
        Self {
            width,
            height,
            frame_count: 0,
            target_mid_idx: (expected_frames / 2).max(1),
            has_mid: false,
            collect_rgb,
            prev_gray: Vec::with_capacity(len),
            mid_gray: Vec::with_capacity(len),
            mid_rgb: Vec::new(),
            frames: Vec::with_capacity(MAX_MOTION_FRAMES),
            diff_sum: vec![0.0; len],
            mean_sum: vec![0.0; len],
            sq_sum: vec![0.0; len],
            max_lum: vec![0; len],
        }
    }

    /// Pushes one grayscale frame (`width * height` bytes).
    pub fn push_gray(&mut self, gray: &[u8]) {
        self.push_internal(gray, None);
    }

    /// Pushes one `rgb24` frame (`width * height * 3` bytes).
    pub fn push_rgb(&mut self, rgb24: &[u8]) {
        let len = (self.width as usize) * (self.height as usize);
        debug_assert_eq!(rgb24.len(), len * 3);
        let mut gray = Vec::with_capacity(len);
        for px in rgb24.as_chunks::<3>().0 {
            let y = (54 * u32::from(px[0]) + 183 * u32::from(px[1]) + 19 * u32::from(px[2])) >> 8;
            gray.push(y.min(255) as u8);
        }
        self.push_internal(&gray, Some(rgb24));
    }

    fn push_internal(&mut self, gray: &[u8], rgb: Option<&[u8]>) {
        let len = (self.width as usize) * (self.height as usize);
        if gray.len() != len {
            return;
        }

        if self.frame_count > 0 {
            for (i, (&curr, &prev)) in gray.iter().zip(self.prev_gray.iter()).enumerate() {
                self.diff_sum[i] += f64::from(curr.abs_diff(prev));
            }
        }

        for (i, &g) in gray.iter().enumerate() {
            let gf = f64::from(g);
            self.mean_sum[i] += gf;
            self.sq_sum[i] += gf * gf;
            if self.frame_count == 0 || g > self.max_lum[i] {
                self.max_lum[i] = g;
            }
        }

        if !self.has_mid || self.frame_count == self.target_mid_idx {
            self.mid_gray.clear();
            self.mid_gray.extend_from_slice(gray);
            if self.collect_rgb
                && let Some(r) = rgb
            {
                self.mid_rgb.clear();
                self.mid_rgb.extend_from_slice(r);
            }
            if self.frame_count >= self.target_mid_idx {
                self.has_mid = true;
            }
        }

        if self.frames.len() < MAX_MOTION_FRAMES {
            self.frames.push(gray.to_vec());
        }

        self.prev_gray.clear();
        self.prev_gray.extend_from_slice(gray);
        self.frame_count += 1;
    }

    /// Runs the coarse-to-fine pure-Rust motion engine over retained consecutive frames.
    pub fn motion_analysis(&self) -> Option<MotionAnalysis> {
        let refs: Vec<&[u8]> = self.frames.iter().map(|v| v.as_slice()).collect();
        analyze_frame_sequence(&refs, self.width as usize, self.height as usize)
    }

    fn normal_dynamic_image(&self) -> DynamicImage {
        let w = self.width;
        let h = self.height;
        if self.mid_rgb.len() == (w as usize) * (h as usize) * 3 {
            RgbImage::from_raw(w, h, self.mid_rgb.clone())
                .map(DynamicImage::ImageRgb8)
                .unwrap_or_else(|| DynamicImage::ImageLuma8(luma_from_u8(w, h, &self.mid_gray)))
        } else {
            let buf = if self.mid_gray.is_empty() {
                &self.prev_gray
            } else {
                &self.mid_gray
            };
            DynamicImage::ImageLuma8(luma_from_u8(w, h, buf))
        }
    }

    /// Mean frame-to-frame absdiff (`0.0..255.0`) per pixel.
    pub fn diff_mean_map(&self) -> Vec<f64> {
        let denom = self.frame_count.saturating_sub(1).max(1) as f64;
        self.diff_sum.iter().map(|&s| s / denom).collect()
    }

    /// Temporal mean luminance (`0.0..255.0`) per pixel.
    pub fn mean_map(&self) -> Vec<f64> {
        let denom = self.frame_count.max(1) as f64;
        self.mean_sum.iter().map(|&s| s / denom).collect()
    }

    /// Temporal standard deviation (`0.0..128.0`) per pixel.
    pub fn std_map(&self) -> Vec<f64> {
        let denom = self.frame_count.max(1) as f64;
        self.mean_sum
            .iter()
            .zip(self.sq_sum.iter())
            .map(|(&sum, &sq)| {
                let mu = sum / denom;
                let var = (sq / denom - mu * mu).max(0.0);
                var.sqrt()
            })
            .collect()
    }

    /// Static-background subtraction (`|mid_gray - temporal_mean|`).
    pub fn bg_sub_map(&self) -> Vec<f64> {
        let mu = self.mean_map();
        let ref_frame = if self.mid_gray.len() == mu.len() {
            &self.mid_gray
        } else {
            &self.prev_gray
        };
        ref_frame
            .iter()
            .zip(mu.iter())
            .map(|(&y, &m)| (f64::from(y) - m).abs())
            .collect()
    }

    /// Temporal maximum luminance (`trails`).
    pub fn trails_map(&self) -> Vec<f64> {
        self.max_lum.iter().map(|&v| f64::from(v)).collect()
    }

    /// Snapshot of the middle frame in grayscale (`f64`).
    pub fn mid_gray_f64(&self) -> Vec<f64> {
        let src = if self.mid_gray.is_empty() {
            &self.prev_gray
        } else {
            &self.mid_gray
        };
        src.iter().map(|&v| f64::from(v)).collect()
    }

    /// Renders a specific [`RevealMode`] from accumulated statistics.
    pub fn render_mode(&self, mode: RevealMode, invert: Option<bool>) -> Result<RevealRender> {
        if self.frame_count == 0 {
            return Err(VdrError::InvalidInput(
                "no frames decoded inside temporal window".into(),
            ));
        }

        let w = self.width;
        let h = self.height;

        match mode {
            RevealMode::Diff => {
                let img = render_diff_image(w, h, &self.diff_mean_map(), invert);
                Ok(RevealRender {
                    image: DynamicImage::ImageLuma8(img),
                    mode_used: "diff".to_string(),
                    scores: None,
                    layers: None,
                })
            }
            RevealMode::Mean => {
                let img = stretch_map_to_luma(w, h, &self.mean_map(), 0.01, 0.99, invert);
                Ok(RevealRender {
                    image: DynamicImage::ImageLuma8(img),
                    mode_used: "mean".to_string(),
                    scores: None,
                    layers: None,
                })
            }
            RevealMode::Std => {
                let img = stretch_map_to_luma(w, h, &self.std_map(), 0.01, 0.99, invert);
                Ok(RevealRender {
                    image: DynamicImage::ImageLuma8(img),
                    mode_used: "std".to_string(),
                    scores: None,
                    layers: None,
                })
            }
            RevealMode::Trails => {
                let img = stretch_map_to_luma(w, h, &self.trails_map(), 0.005, 0.995, invert);
                Ok(RevealRender {
                    image: DynamicImage::ImageLuma8(img),
                    mode_used: "trails".to_string(),
                    scores: None,
                    layers: None,
                })
            }
            RevealMode::BgSub => {
                let smoothed = box_blur_f64(&self.bg_sub_map(), w as usize, h as usize, 1);
                let img = stretch_map_to_luma(w, h, &smoothed, 0.02, 0.995, invert);
                Ok(RevealRender {
                    image: DynamicImage::ImageLuma8(img),
                    mode_used: "bg_sub".to_string(),
                    scores: None,
                    layers: None,
                })
            }
            RevealMode::Squint => {
                let radius = (w.min(h) / 48).clamp(3, 18) as usize;
                let blurred = box_blur_f64(&self.mid_gray_f64(), w as usize, h as usize, radius);
                let img = stretch_map_to_luma(w, h, &blurred, 0.01, 0.99, invert);
                Ok(RevealRender {
                    image: DynamicImage::ImageLuma8(img),
                    mode_used: "squint".to_string(),
                    scores: None,
                    layers: None,
                })
            }
            RevealMode::Stereogram => {
                let map = stereogram_shift_map(&self.mid_gray_f64(), w as usize, h as usize);
                let smoothed = box_blur_f64(&map, w as usize, h as usize, 1);
                let img = stretch_map_to_luma(w, h, &smoothed, 0.02, 0.98, invert);
                Ok(RevealRender {
                    image: DynamicImage::ImageLuma8(img),
                    mode_used: "stereogram".to_string(),
                    scores: None,
                    layers: None,
                })
            }
            RevealMode::Contrast => {
                let img = stretch_map_to_luma(w, h, &self.mid_gray_f64(), 0.005, 0.995, invert);
                Ok(RevealRender {
                    image: DynamicImage::ImageLuma8(img),
                    mode_used: "contrast".to_string(),
                    scores: None,
                    layers: None,
                })
            }
            RevealMode::RgbSplit => {
                let img = render_rgb_split_image(w, h, &self.mid_rgb, &self.mid_gray)?;
                Ok(RevealRender {
                    image: img,
                    mode_used: "rgb_split".to_string(),
                    scores: None,
                    layers: None,
                })
            }
            RevealMode::BgComp => {
                let Some(analysis) = self.motion_analysis() else {
                    let img = render_diff_image(w, h, &self.diff_mean_map(), invert);
                    return Ok(RevealRender {
                        image: DynamicImage::ImageLuma8(img),
                        mode_used: "diff".to_string(),
                        scores: None,
                        layers: None,
                    });
                };
                let mask = apply_optional_invert(&analysis.bg_comp_clean, invert);
                let layers: Vec<LayerMeta> = analysis.layers.into_iter().map(|l| l.meta).collect();
                Ok(RevealRender {
                    image: DynamicImage::ImageLuma8(mask),
                    mode_used: "bg_comp".to_string(),
                    scores: None,
                    layers: (!layers.is_empty()).then_some(layers),
                })
            }
            RevealMode::Flow => {
                let Some(analysis) = self.motion_analysis() else {
                    return Err(VdrError::InvalidInput(
                        "need >= 2 frames for optical flow visualization".into(),
                    ));
                };
                let layers: Vec<LayerMeta> = analysis.layers.into_iter().map(|l| l.meta).collect();
                Ok(RevealRender {
                    image: DynamicImage::ImageRgb8(analysis.flow_rgb),
                    mode_used: "flow".to_string(),
                    scores: None,
                    layers: (!layers.is_empty()).then_some(layers),
                })
            }
            RevealMode::Layers => {
                let normal_img = self.normal_dynamic_image();
                let trails_img = DynamicImage::ImageLuma8(stretch_map_to_luma(
                    w,
                    h,
                    &self.trails_map(),
                    0.005,
                    0.995,
                    invert,
                ));
                let radius = (w.min(h) / 48).clamp(3, 18) as usize;
                let squint_blur =
                    box_blur_f64(&self.mid_gray_f64(), w as usize, h as usize, radius);
                let squint_img = DynamicImage::ImageLuma8(stretch_map_to_luma(
                    w,
                    h,
                    &squint_blur,
                    0.01,
                    0.99,
                    invert,
                ));
                if let Some(analysis) = self.motion_analysis() {
                    let (sheet_img, _) = render_layers_collage(
                        &normal_img,
                        Some(&trails_img),
                        Some(&squint_img),
                        &analysis,
                        1568,
                    )?;
                    let layers: Vec<LayerMeta> =
                        analysis.layers.into_iter().map(|l| l.meta).collect();
                    Ok(RevealRender {
                        image: sheet_img,
                        mode_used: "layers".to_string(),
                        scores: None,
                        layers: (!layers.is_empty()).then_some(layers),
                    })
                } else {
                    self.render_mode(RevealMode::Sheet, invert)
                }
            }
            RevealMode::Sheet => {
                let normal_img = self.normal_dynamic_image();
                let diff_img = DynamicImage::ImageLuma8(render_diff_image(
                    w,
                    h,
                    &self.diff_mean_map(),
                    invert,
                ));
                let mean_img = DynamicImage::ImageLuma8(stretch_map_to_luma(
                    w,
                    h,
                    &self.mean_map(),
                    0.01,
                    0.99,
                    invert,
                ));
                let std_img = DynamicImage::ImageLuma8(stretch_map_to_luma(
                    w,
                    h,
                    &self.std_map(),
                    0.01,
                    0.99,
                    invert,
                ));
                let trails_img = DynamicImage::ImageLuma8(stretch_map_to_luma(
                    w,
                    h,
                    &self.trails_map(),
                    0.005,
                    0.995,
                    invert,
                ));
                let radius = (w.min(h) / 48).clamp(3, 18) as usize;
                let squint_blur =
                    box_blur_f64(&self.mid_gray_f64(), w as usize, h as usize, radius);
                let squint_img = DynamicImage::ImageLuma8(stretch_map_to_luma(
                    w,
                    h,
                    &squint_blur,
                    0.01,
                    0.99,
                    invert,
                ));

                let mut labeled = vec![("normal".to_string(), normal_img)];
                let mut sheet_layers = None;
                if let Some(analysis) = self.motion_analysis() {
                    labeled.push((
                        "bg_comp".to_string(),
                        DynamicImage::ImageLuma8(analysis.bg_comp_clean.clone()),
                    ));
                    labeled.push((
                        "flow".to_string(),
                        DynamicImage::ImageRgb8(analysis.flow_rgb.clone()),
                    ));
                    let metas: Vec<LayerMeta> =
                        analysis.layers.into_iter().map(|l| l.meta).collect();
                    if !metas.is_empty() {
                        sheet_layers = Some(metas);
                    }
                }
                labeled.push(("diff".to_string(), diff_img));
                labeled.push(("mean".to_string(), mean_img));
                labeled.push(("std".to_string(), std_img));
                labeled.push(("trails".to_string(), trails_img));
                labeled.push(("squint".to_string(), squint_img));
                let png = pack_labeled_collage_png(&labeled, 1568)?;
                let sheet_img =
                    image::load_from_memory_with_format(&png.bytes, image::ImageFormat::Png)?;
                Ok(RevealRender {
                    image: sheet_img,
                    mode_used: "sheet".to_string(),
                    scores: None,
                    layers: sheet_layers,
                })
            }
            RevealMode::Auto => self.render_auto(invert),
        }
    }

    fn render_auto(&self, invert: Option<bool>) -> Result<RevealRender> {
        let w = self.width;
        let h = self.height;
        let signals = detect_temporal_signals(self);
        let motion = self.motion_analysis();

        let diff_raw = self.diff_mean_map();
        let mean_raw = self.mean_map();
        let std_raw = self.std_map();
        let trails_raw = self.trails_map();
        let bg_sub_raw = box_blur_f64(&self.bg_sub_map(), w as usize, h as usize, 1);
        let squint_r = (w.min(h) / 48).clamp(3, 18) as usize;
        let squint_raw = box_blur_f64(&self.mid_gray_f64(), w as usize, h as usize, squint_r);
        let stereo_raw = box_blur_f64(
            &stereogram_shift_map(&self.mid_gray_f64(), w as usize, h as usize),
            w as usize,
            h as usize,
            1,
        );
        let contrast_raw = self.mid_gray_f64();

        let trails_img = stretch_map_to_luma(w, h, &trails_raw, 0.005, 0.995, invert);
        let squint_img = stretch_map_to_luma(w, h, &squint_raw, 0.01, 0.99, invert);

        let mut candidates: Vec<(&str, GrayImage)> = vec![
            ("diff", render_diff_image(w, h, &diff_raw, invert)),
            (
                "mean",
                stretch_map_to_luma(w, h, &mean_raw, 0.01, 0.99, invert),
            ),
            (
                "std",
                stretch_map_to_luma(w, h, &std_raw, 0.01, 0.99, invert),
            ),
            ("trails", trails_img.clone()),
            (
                "bg_sub",
                stretch_map_to_luma(w, h, &bg_sub_raw, 0.02, 0.995, invert),
            ),
            ("squint", squint_img.clone()),
            (
                "stereogram",
                stretch_map_to_luma(w, h, &stereo_raw, 0.02, 0.98, invert),
            ),
            (
                "contrast",
                stretch_map_to_luma(w, h, &contrast_raw, 0.005, 0.995, invert),
            ),
        ];

        if let Some(m) = &motion {
            candidates.push(("bg_comp", apply_optional_invert(&m.bg_comp_clean, invert)));
        }

        let mut scores = BTreeMap::new();
        let mut best_name = "contrast".to_string();
        let mut best_score = -1.0_f64;
        let mut best_img: Option<GrayImage> = None;

        for (name, img) in &candidates {
            let mut s = score_reveal_structure(img, w as usize, h as usize);
            if *name == "bg_comp"
                && let Some(m) = &motion
                && m.kinetic_score >= 0.30
            {
                s += 0.55 + m.kinetic_score * 0.45;
            } else if let Some(sig) = signals.first()
                && sig.recommended_mode == *name
            {
                s += 0.35 + sig.score * 0.4;
            }
            if *name == "diff" && self.frame_count < 3 {
                s = 0.0;
            }
            let rounded = round4(s);
            scores.insert((*name).to_string(), rounded);
            if rounded > best_score {
                best_score = rounded;
                best_name = (*name).to_string();
                best_img = Some(img.clone());
            }
        }

        // Anti-decoy multi-layer output: if kinetic foreground AND another spatial/velocity layer
        // both carry meaningful structure, return a labeled multi-layer sheet instead of hiding either layer.
        if let Some(m) = motion
            && m.kinetic_score >= 0.30
        {
            let trails_score = scores.get("trails").copied().unwrap_or(0.0);
            let squint_score = scores.get("squint").copied().unwrap_or(0.0);
            let fg_clusters = m.layers.iter().filter(|l| !l.meta.is_background).count();
            let has_secondary = fg_clusters >= 2 || trails_score >= 0.42 || squint_score >= 0.42;
            let layer_metas: Vec<LayerMeta> = m.layers.iter().map(|l| l.meta.clone()).collect();
            if has_secondary {
                let (sheet_img, _) = render_layers_collage(
                    &self.normal_dynamic_image(),
                    Some(&DynamicImage::ImageLuma8(trails_img)),
                    Some(&DynamicImage::ImageLuma8(squint_img)),
                    &m,
                    1568,
                )?;
                return Ok(RevealRender {
                    image: sheet_img,
                    mode_used: "layers".to_string(),
                    scores: Some(scores),
                    layers: (!layer_metas.is_empty()).then_some(layer_metas),
                });
            }
            return Ok(RevealRender {
                image: DynamicImage::ImageLuma8(apply_optional_invert(&m.bg_comp_clean, invert)),
                mode_used: "bg_comp".to_string(),
                scores: Some(scores),
                layers: (!layer_metas.is_empty()).then_some(layer_metas),
            });
        }

        let img = best_img.unwrap_or_else(|| luma_from_u8(w, h, &self.mid_gray));
        Ok(RevealRender {
            image: DynamicImage::ImageLuma8(img),
            mode_used: best_name,
            scores: Some(scores),
            layers: None,
        })
    }
}

/// Decodes `[start_sec, start_sec + window_sec]` at native resolution and runs a [`RevealMode`].
#[allow(clippy::too_many_arguments)]
pub fn run_reveal_transform(
    tools: &ToolPaths,
    video_path: &Path,
    meta: &VideoMeta,
    start_sec: f64,
    window_sec: f64,
    roi_px: Option<PixelRect>,
    mode: RevealMode,
    invert: Option<bool>,
) -> Result<RevealRender> {
    let clamped_win = window_sec.clamp(0.1, 10.0);
    let max_start = (meta.duration_sec - 0.1).max(0.0);
    let eff_start = start_sec.clamp(0.0, max_start);
    let eff_win = if meta.duration_sec > 0.0 {
        clamped_win.min((meta.duration_sec - eff_start).max(0.1))
    } else {
        clamped_win
    };

    let (w, h) = match roi_px {
        Some(r) => (r.w, r.h),
        None => (meta.width, meta.height),
    };
    let collect_rgb = matches!(
        mode,
        RevealMode::RgbSplit | RevealMode::Sheet | RevealMode::Layers | RevealMode::Auto
    );
    let pix_fmt = if collect_rgb { "rgb24" } else { "gray" };
    let expected = ((meta.fps.max(1.0) * eff_win).round() as usize).max(2);

    let mut reader = RawFramePipeReader::open_native_window(
        tools, video_path, eff_start, eff_win, w, h, roi_px, pix_fmt,
    )?;
    let mut accum = WindowAccum::new(w, h, expected, collect_rgb);
    let mut buf = Vec::new();
    while reader.next_frame(&mut buf)? {
        if collect_rgb {
            accum.push_rgb(&buf);
        } else {
            accum.push_gray(&buf);
        }
    }

    // If `--time` landed too close to EOF (e.g. t=1.0 on a 1.015s video), step back so we still get a full burst.
    if accum.frame_count < 3 && eff_start > 0.05 {
        let retry_win = clamped_win.min(meta.duration_sec.max(clamped_win));
        let retry_start = if meta.duration_sec > 0.0 {
            (meta.duration_sec - retry_win).clamp(0.0, (eff_start - 0.15).max(0.0))
        } else {
            (eff_start - clamped_win).max(0.0)
        };
        let mut retry = RawFramePipeReader::open_native_window(
            tools,
            video_path,
            retry_start,
            retry_win,
            w,
            h,
            roi_px,
            pix_fmt,
        )?;
        let mut retry_accum = WindowAccum::new(w, h, expected, collect_rgb);
        while retry.next_frame(&mut buf)? {
            if collect_rgb {
                retry_accum.push_rgb(&buf);
            } else {
                retry_accum.push_gray(&buf);
            }
        }
        if retry_accum.frame_count > accum.frame_count {
            return retry_accum.render_mode(mode, invert);
        }
    }

    accum.render_mode(mode, invert)
}

/// Probes candidate scenes at native resolution and attaches [`TemporalSignal`] detections.
/// Returns the number of native-resolution windows probed.
pub fn probe_candidate_scenes(
    tools: &ToolPaths,
    video_path: &Path,
    meta: &VideoMeta,
    scenes: &mut [TimelineEvent],
    probe_mode: TemporalProbeMode,
    window_sec: f64,
) -> Result<usize> {
    if probe_mode == TemporalProbeMode::Off
        || scenes.is_empty()
        || meta.width == 0
        || meta.height == 0
    {
        return Ok(0);
    }

    let eff_win = window_sec.clamp(0.2, 5.0);
    let candidates = select_probe_candidates(scenes, probe_mode);
    let mut probed = 0usize;

    for scene_idx in candidates {
        let sc = &scenes[scene_idx];
        let span = (sc.end - sc.start).max(0.1);
        let win = eff_win.min(span.max(0.25));
        let start = if span > win + 0.2 {
            // Avoid an initial cut frame at t=start; probe inside the settled body of the scene.
            (sc.start + 0.2).min((sc.end - win).max(sc.start))
        } else {
            sc.start
        };
        let expected = ((meta.fps.max(1.0) * win).round() as usize).max(2);

        let Ok(mut reader) = RawFramePipeReader::open_native_window(
            tools,
            video_path,
            start,
            win,
            meta.width,
            meta.height,
            None,
            "gray",
        ) else {
            continue;
        };
        let mut accum = WindowAccum::new(meta.width, meta.height, expected, false);
        let mut buf = Vec::new();
        while let Ok(true) = reader.next_frame(&mut buf) {
            accum.push_gray(&buf);
        }
        probed += 1;

        let sigs: Vec<TemporalSignal> = detect_temporal_signals(&accum)
            .into_iter()
            .filter(|sig| {
                sig.kind != "localized_motion"
                    || probe_mode == TemporalProbeMode::On
                    || scenes[scene_idx].motion_score < 0.04
            })
            .collect();
        scenes[scene_idx].temporal = sigs.first().cloned();
        scenes[scene_idx].signals = sigs;
    }

    Ok(probed)
}

/// Chooses which scene indices warrant a native-res burst probe.
pub fn select_probe_candidates(scenes: &[TimelineEvent], mode: TemporalProbeMode) -> Vec<usize> {
    match mode {
        TemporalProbeMode::Off => Vec::new(),
        TemporalProbeMode::On => (0..scenes.len()).collect(),
        TemporalProbeMode::Auto => {
            let short_clip = scenes.len() <= 3;
            let mut ranked: Vec<(usize, u32)> = scenes
                .iter()
                .enumerate()
                .filter_map(|(idx, sc)| {
                    if (sc.end - sc.start) < 0.4 {
                        return None;
                    }
                    let summary = sc.visual.as_ref().map(|v| v.summary.as_str()).unwrap_or("");
                    let note = sc.note.as_deref().unwrap_or("");
                    let mut priority = 0u32;
                    if summary.contains("textured")
                        && (sc.motion_score < 0.25 || short_clip)
                        && sc.peak_tile_score >= 0.45
                    {
                        priority += 4;
                    }
                    if note.contains("high-delta") && (sc.motion_score < 0.25 || short_clip) {
                        priority += 3;
                    }
                    if sc.motion_score < 0.04 && sc.peak_tile_score < 0.15 {
                        priority += 2;
                    }
                    if summary.contains("flat") && sc.motion_score < 0.08 {
                        priority += 2;
                    }
                    if priority >= 2 {
                        Some((idx, priority))
                    } else {
                        None
                    }
                })
                .collect();

            // Sort by priority descending while keeping chronological order on ties.
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            ranked.truncate(MAX_AUTO_PROBE_WINDOWS);
            let mut chosen: Vec<usize> = ranked.into_iter().map(|(i, _)| i).collect();
            chosen.sort_unstable();
            chosen
        }
    }
}

/// Analyzes a [`WindowAccum`] and returns every distinct temporal/kinetic/decoy signal (`v6`).
pub fn detect_temporal_signals(accum: &WindowAccum) -> Vec<TemporalSignal> {
    if accum.frame_count < 3 || accum.width < 16 || accum.height < 16 {
        return Vec::new();
    }

    let mut out = Vec::new();
    let w = accum.width as usize;
    let h = accum.height as usize;

    // 1. Kinetic motion-compensation detector: require genuine background motion OR synthetic
    // high-frequency random-dot/flicker texture, plus meaningful inter-frame residual diff so
    // normal handheld/cooking/cycling footage does not trigger false multi-layer probes.
    let classic = detect_classic_flicker_or_transient(accum);
    let is_static_flicker = classic
        .as_ref()
        .is_some_and(|c| c.kind == "flicker_contrast");
    if let Some(m) = accum.motion_analysis() {
        let global_speed = m.global_dx.hypot(m.global_dy);
        let has_coherent_bg_motion =
            global_speed >= 0.5 || m.angle_deg.abs() >= 0.5 || (m.scale - 1.0).abs() >= 0.01;
        let is_synthetic_texture = is_synthetic_high_freq_texture(accum);

        let synthetic_trigger = is_synthetic_texture
            && m.bg_diff_raw >= 4.0
            && (has_coherent_bg_motion || m.kinetic_score >= 0.30);
        let strong_bg_comp_trigger = has_coherent_bg_motion
            && m.bg_diff_raw >= 12.0
            && m.bg_cancel_ratio <= 0.35
            && m.kinetic_score >= 0.45;

        if (synthetic_trigger || strong_bg_comp_trigger)
            && m.kinetic_score >= 0.30
            && (!is_static_flicker || has_coherent_bg_motion)
        {
            let fg_clusters: Vec<_> = m.layers.iter().filter(|l| !l.meta.is_background).collect();
            let trails_img = stretch_map_to_luma(
                accum.width,
                accum.height,
                &accum.trails_map(),
                0.005,
                0.995,
                None,
            );
            let trails_score = score_reveal_structure(&trails_img, w, h);
            let has_multi_or_decoy = fg_clusters.len() >= 2 || trails_score >= 0.42;

            let kind = if m.used_similarity {
                "kinetic_similarity"
            } else if fg_clusters.len() >= 2 {
                "multi_layer_motion"
            } else {
                "kinetic_scroll"
            };

            out.push(TemporalSignal {
                kind: kind.to_string(),
                roi: m.fg_roi,
                score: m.kinetic_score,
                recommended_mode: if has_multi_or_decoy {
                    "layers".to_string()
                } else {
                    "bg_comp".to_string()
                },
                mean_abs_diff: m.bg_diff_raw,
                layer_label: Some("bg_comp".to_string()),
                motion_dx: Some(m.global_dx),
                motion_dy: Some(m.global_dy),
                angle_deg: (m.angle_deg.abs() >= 0.25).then_some(m.angle_deg),
                scale: ((m.scale - 1.0).abs() >= 0.01).then_some(m.scale),
            });

            for l in fg_clusters.iter().take(3) {
                out.push(TemporalSignal {
                    kind: "velocity_layer".to_string(),
                    roi: m.fg_roi,
                    score: round4((l.meta.area_frac * 2.5).clamp(0.25, 0.95)),
                    recommended_mode: "layers".to_string(),
                    mean_abs_diff: m.bg_diff_raw,
                    layer_label: Some(l.meta.label.clone()),
                    motion_dx: Some(l.meta.vx),
                    motion_dy: Some(l.meta.vy),
                    angle_deg: None,
                    scale: None,
                });
            }

            if trails_score >= 0.42 {
                out.push(TemporalSignal {
                    kind: "static_trails_layer".to_string(),
                    roi: [0.0, 0.0, 1.0, 1.0],
                    score: round4(trails_score),
                    recommended_mode: "trails".to_string(),
                    mean_abs_diff: m.bg_diff_comp,
                    layer_label: Some("trails".to_string()),
                    motion_dx: None,
                    motion_dy: None,
                    angle_deg: None,
                    scale: None,
                });
            }

            return out;
        }
    }

    // 2. Classic stationary-bg flicker-contrast & localized transient detectors.
    if let Some(classic) = classic {
        out.push(classic);
    }
    out
}

/// Detects synthetic random-dot / high-frequency binary-like textures vs. natural camera scenes.
fn is_synthetic_high_freq_texture(accum: &WindowAccum) -> bool {
    let w = accum.width as usize;
    let h = accum.height as usize;
    let mid = &accum.mid_gray;
    if accum.width < 8 || accum.height < 8 || mid.len() < w * h {
        return false;
    }
    let mut high_adj = 0usize;
    let mut adj_total = 0usize;
    let mut extreme_or_quant = [0u32; 16];
    let mut extremes = 0usize;
    let step = ((w * h) / 8192).max(1);
    let mut sampled = 0usize;

    let mut idx = 0usize;
    while idx < w * h {
        let x = idx % w;
        let y = idx / w;
        let v = mid[idx];
        extreme_or_quant[(v >> 4) as usize] += 1;
        if v <= 36 || v >= 219 {
            extremes += 1;
        }
        if x + 1 < w {
            if v.abs_diff(mid[idx + 1]) >= 22 {
                high_adj += 1;
            }
            adj_total += 1;
        }
        if y + 1 < h {
            if v.abs_diff(mid[idx + w]) >= 22 {
                high_adj += 1;
            }
            adj_total += 1;
        }
        sampled += 1;
        idx += step;
    }

    if sampled == 0 || adj_total == 0 {
        return false;
    }
    let edge_frac = high_adj as f64 / adj_total as f64;
    let extreme_frac = extremes as f64 / sampled as f64;
    let active_bins = extreme_or_quant
        .iter()
        .filter(|&&c| (c as f64 / sampled as f64) >= 0.02)
        .count();

    edge_frac >= 0.35 && (extreme_frac >= 0.65 || active_bins <= 6)
}

/// Returns the primary temporal signal (backward-compatible wrapper around [`detect_temporal_signals`]).
pub fn detect_temporal_signal(accum: &WindowAccum) -> Option<TemporalSignal> {
    detect_temporal_signals(accum).into_iter().next()
}

fn apply_optional_invert(img: &GrayImage, invert: Option<bool>) -> GrayImage {
    if invert.unwrap_or(false) {
        let inv: Vec<u8> = img.as_raw().iter().map(|&v| 255 - v).collect();
        ImageBuffer::from_raw(img.width(), img.height(), inv).unwrap_or_else(|| img.clone())
    } else {
        img.clone()
    }
}

/// Analyzes a [`WindowAccum`] for stationary-bg flicker-contrast signals or compact transient motion.
fn detect_classic_flicker_or_transient(accum: &WindowAccum) -> Option<TemporalSignal> {
    if accum.frame_count < 4 || accum.width < 16 || accum.height < 16 {
        return None;
    }

    let w = accum.width as usize;
    let h = accum.height as usize;
    let diff_map = accum.diff_mean_map();
    let mid_f = accum.mid_gray_f64();

    // Smooth both diff_mean and mid_gray spatially so high-frequency 1px dot noise cancels in still frames
    // while coherent flicker-masked glyphs emerge cleanly in diff_smooth.
    let diff_smooth = box_blur_f64(&diff_map, w, h, 3);
    let mid_blur = box_blur_f64(&mid_f, w, h, 3);

    let cols = 16usize.min(w);
    let rows = 16usize.min(h);
    let tw = (w / cols).max(1);
    let th = (h / rows).max(1);

    let mut flicker_tiles: Vec<(usize, usize, f64)> = Vec::new();
    let mut motion_tiles: Vec<(usize, usize, f64)> = Vec::new();

    for ty in 0..rows {
        let y0 = ty * th;
        let y1 = if ty + 1 == rows { h } else { (ty + 1) * th };
        for tx in 0..cols {
            let x0 = tx * tw;
            let x1 = if tx + 1 == cols { w } else { (tx + 1) * tw };

            let mut n = 0.0;
            let mut sum_diff = 0.0;
            let mut sum_hf_noise = 0.0;
            let mut sum_mid_b = 0.0;
            let mut sq_mid_b = 0.0;
            let mut sum_ds = 0.0;
            let mut sq_ds = 0.0;

            for y in y0..y1 {
                let row_off = y * w;
                for x in x0..x1 {
                    let i = row_off + x;
                    let df = diff_map[i];
                    let hf = (mid_f[i] - mid_blur[i]).abs();
                    let mb = mid_blur[i];
                    let ds = diff_smooth[i];

                    sum_diff += df;
                    sum_hf_noise += hf;
                    sum_mid_b += mb;
                    sq_mid_b += mb * mb;
                    sum_ds += ds;
                    sq_ds += ds * ds;
                    n += 1.0;
                }
            }

            if n <= 1.0 {
                continue;
            }
            let mean_df = sum_diff / n;
            let mean_hf = sum_hf_noise / n;
            let mb_mu = sum_mid_b / n;
            let mb_std = ((sq_mid_b / n) - mb_mu * mb_mu).max(0.0).sqrt();
            let ds_mu = sum_ds / n;
            let ds_std = ((sq_ds / n) - ds_mu * ds_mu).max(0.0).sqrt();

            // Flicker/dot-noise interior tile: rapid frame-to-frame luminance swing + dense high-freq dot noise,
            // excluding high-contrast UI borders (`mb_std < 28.0`) so border transitions don't mask interior text.
            if mean_df >= 18.0
                && mean_hf >= 14.0
                && mb_std < 28.0
                && (ds_std >= 3.0 || mean_df >= 35.0)
            {
                flicker_tiles.push((tx, ty, mean_df));
            }
            if mean_df >= 12.0 && mb_std < 35.0 {
                motion_tiles.push((tx, ty, mean_df));
            }
        }
    }

    // Measure contrast inside the interior flicker ROI itself across 10x10 pixel sub-patches.
    if flicker_tiles.len() >= 2 {
        let (x0_t, y0_t, x1_t, y1_t) = tile_bounds(&flicker_tiles);
        let px0 = x0_t * tw;
        let py0 = y0_t * th;
        let px1 = if x1_t + 1 == cols { w } else { (x1_t + 1) * tw };
        let py1 = if y1_t + 1 == rows { h } else { (y1_t + 1) * th };

        let mut raw_vals = Vec::with_capacity((px1 - px0) * (py1 - py0));
        let mut ds_vals = Vec::with_capacity((px1 - px0) * (py1 - py0));
        let mut mb_vals = Vec::with_capacity((px1 - px0) * (py1 - py0));
        let mut raw_diffs = 0.0f64;
        let mut cnt = 0.0f64;
        for y in py0..py1 {
            let row_off = y * w;
            for x in px0..px1 {
                let i = row_off + x;
                raw_vals.push(diff_map[i]);
                ds_vals.push(diff_smooth[i]);
                mb_vals.push(mid_blur[i]);
                raw_diffs += diff_map[i];
                cnt += 1.0;
            }
        }

        let raw_std = slice_std(&raw_vals);
        let ds_std = slice_std(&ds_vals);
        let mb_std = slice_std(&mb_vals);
        let patch_diff_std = block_mean_std(&diff_smooth, w, px0, py0, px1, py1, 10);
        let patch_mid_std = block_mean_std(&mid_blur, w, px0, py0, px1, py1, 10);
        let mean_abs = raw_diffs / cnt.max(1.0);

        // Require emergent macro spatial contrast AND spatial coherence (smoothing preserves real glyphs
        // `ds_std / raw_std >= 0.28`, whereas spatially uncorrelated TV static collapses by ~1/sqrt(area)).
        let coherence = ds_std / raw_std.max(1.0);
        let contrast_ratio = (patch_diff_std + 0.5) / (patch_mid_std + 1.0);
        if patch_diff_std >= 5.5
            && coherence >= 0.28
            && (ds_std > mb_std * 0.65 || contrast_ratio >= 1.15)
        {
            let score = ((patch_diff_std / 24.0) * 0.6 + (mean_abs / 90.0) * 0.4).clamp(0.35, 1.0);
            return Some(TemporalSignal {
                kind: "flicker_contrast".to_string(),
                roi: [
                    round4(px0 as f64 / w as f64),
                    round4(py0 as f64 / h as f64),
                    round4((px1 - px0) as f64 / w as f64),
                    round4((py1 - py0) as f64 / h as f64),
                ],
                score: round4(score),
                recommended_mode: "diff".to_string(),
                mean_abs_diff: round4(mean_abs),
                layer_label: None,
                motion_dx: None,
                motion_dy: None,
                angle_deg: None,
                scale: None,
            });
        }
    }

    // Secondary detector: compact high-std transient inside an otherwise quiet scene.
    let std_map = accum.std_map();
    let active_std_tiles: Vec<(usize, usize, f64)> = (0..rows)
        .flat_map(|ty| (0..cols).map(move |tx| (tx, ty)))
        .filter_map(|(tx, ty)| {
            let x0 = tx * tw;
            let x1 = if tx + 1 == cols { w } else { (tx + 1) * tw };
            let y0 = ty * th;
            let y1 = if ty + 1 == rows { h } else { (ty + 1) * th };
            let mut sum = 0.0f64;
            let mut n = 0.0f64;
            for y in y0..y1 {
                for x in x0..x1 {
                    sum += std_map[y * w + x];
                    n += 1.0;
                }
            }
            let mu = sum / n.max(1.0);
            (mu >= 18.0).then_some((tx, ty, mu))
        })
        .collect();

    let total_tiles = (cols * rows) as f64;
    let active_frac = active_std_tiles.len() as f64 / total_tiles.max(1.0);
    if !active_std_tiles.is_empty() && active_frac <= 0.22 {
        let (x0_t, y0_t, x1_t, y1_t) = tile_bounds(&active_std_tiles);
        let px0 = x0_t * tw;
        let py0 = y0_t * th;
        let px1 = if x1_t + 1 == cols { w } else { (x1_t + 1) * tw };
        let py1 = if y1_t + 1 == rows { h } else { (y1_t + 1) * th };
        let mean_std = active_std_tiles.iter().map(|t| t.2).sum::<f64>()
            / active_std_tiles.len().max(1) as f64;
        if motion_tiles.len() as f64 / total_tiles.max(1.0) <= 0.25 {
            return Some(TemporalSignal {
                kind: "localized_motion".to_string(),
                roi: [
                    round4(px0 as f64 / w as f64),
                    round4(py0 as f64 / h as f64),
                    round4((px1 - px0) as f64 / w as f64),
                    round4((py1 - py0) as f64 / h as f64),
                ],
                score: round4((mean_std / 64.0).clamp(0.25, 0.95)),
                recommended_mode: "trails".to_string(),
                mean_abs_diff: round4(mean_std),
                layer_label: None,
                motion_dx: None,
                motion_dy: None,
                angle_deg: None,
                scale: None,
            });
        }
    }

    None
}

/// Renders a smoothed, normalized, and auto-polarized `diff` image for crisp text/silhouette contrast.
pub fn render_diff_image(w: u32, h: u32, diff_map: &[f64], invert: Option<bool>) -> GrayImage {
    let smoothed = box_blur_f64(diff_map, w as usize, h as usize, 2);
    let stretched = stretch_map_to_luma(w, h, &smoothed, 0.01, 0.99, Some(false));
    let auto_invert = match invert {
        Some(flag) => flag,
        None => {
            // Ensure minority strokes appear dark on a lighter background when strokes are dark,
            // or dark strokes on bright when diff troughs represent static foreground glyphs.
            let raw = stretched.as_raw();
            let sum: u64 = raw.iter().map(|&v| u64::from(v)).sum();
            let mean = sum as f64 / raw.len().max(1) as f64;
            mean < 110.0
        }
    };
    if auto_invert {
        let inverted: Vec<u8> = stretched.as_raw().iter().map(|&v| 255 - v).collect();
        ImageBuffer::from_raw(w, h, inverted).unwrap_or(stretched)
    } else {
        stretched
    }
}

/// Maps floating-point pixels via `(p_low..p_high)` percentile stretch to `0..=255`.
pub fn stretch_map_to_luma(
    w: u32,
    h: u32,
    vals: &[f64],
    low_q: f64,
    high_q: f64,
    invert: Option<bool>,
) -> GrayImage {
    if vals.is_empty() {
        return GrayImage::new(w, h);
    }
    let mut sample: Vec<f64> = vals
        .iter()
        .copied()
        .step_by((vals.len() / 8192).max(1))
        .collect();
    sample.sort_by(f64::total_cmp);
    let lo_idx = ((sample.len() as f64 * low_q) as usize).min(sample.len().saturating_sub(1));
    let hi_idx = ((sample.len() as f64 * high_q) as usize).min(sample.len().saturating_sub(1));
    let lo = sample[lo_idx];
    let hi = sample[hi_idx];
    let span = (hi - lo).max(1e-6);
    let inv = invert.unwrap_or(false);

    let out: Vec<u8> = vals
        .iter()
        .map(|&v| {
            let norm = ((v - lo) / span).clamp(0.0, 1.0);
            let px = (norm * 255.0).round() as u8;
            if inv { 255 - px } else { px }
        })
        .collect();
    ImageBuffer::from_raw(w, h, out).unwrap_or_else(|| GrayImage::new(w, h))
}

/// Separable `(2*r+1)x(2*r+1)` box blur in `O(W*H)` via sliding window.
pub fn box_blur_f64(src: &[f64], w: usize, h: usize, radius: usize) -> Vec<f64> {
    if radius == 0 || w == 0 || h == 0 || src.len() != w * h {
        return src.to_vec();
    }
    let mut horiz = vec![0.0; w * h];
    let mut out = vec![0.0; w * h];

    // Horizontal pass with prefix sums.
    let mut prefix = vec![0.0; w + 1];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        prefix[0] = 0.0;
        for (x, &v) in row.iter().enumerate() {
            prefix[x + 1] = prefix[x] + v;
        }
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(w);
            horiz[y * w + x] = (prefix[x1] - prefix[x0]) / (x1 - x0) as f64;
        }
    }

    // Vertical pass with prefix sums.
    let mut vprefix = vec![0.0; h + 1];
    for x in 0..w {
        vprefix[0] = 0.0;
        for y in 0..h {
            vprefix[y + 1] = vprefix[y] + horiz[y * w + x];
        }
        for y in 0..h {
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius + 1).min(h);
            out[y * w + x] = (vprefix[y1] - vprefix[y0]) / (y1 - y0) as f64;
        }
    }

    out
}

/// Scans horizontal shift distances (`4%..30%` of width) to reveal Magic Eye / autostereogram patterns.
pub fn stereogram_shift_map(gray: &[f64], w: usize, h: usize) -> Vec<f64> {
    if w < 32 || h == 0 || gray.len() != w * h {
        return vec![0.0; gray.len()];
    }
    let min_dx = (w / 25).max(8);
    let max_dx = (w / 3).max(min_dx + 1).min(w - 1);
    let step_y = (h / 64).max(1);
    let step_dx = if max_dx - min_dx > 96 { 2 } else { 1 };

    let mut best_dx = min_dx;
    let mut best_err = f64::MAX;
    for dx in (min_dx..=max_dx).step_by(step_dx) {
        let mut sum = 0.0f64;
        let mut cnt = 0.0f64;
        for y in (0..h).step_by(step_y) {
            let off = y * w;
            for x in 0..(w - dx) {
                sum += (gray[off + x] - gray[off + x + dx]).abs();
                cnt += 1.0;
            }
        }
        let err = sum / cnt.max(1.0);
        if err < best_err {
            best_err = err;
            best_dx = dx;
        }
    }

    let mut out = vec![0.0; w * h];
    for y in 0..h {
        let off = y * w;
        for x in 0..w {
            if x + best_dx < w {
                out[off + x] = (gray[off + x] - gray[off + x + best_dx]).abs();
            } else if x >= best_dx {
                out[off + x] = (gray[off + x] - gray[off + x - best_dx]).abs();
            }
        }
    }
    out
}

fn render_rgb_split_image(w: u32, h: u32, mid_rgb: &[u8], mid_gray: &[u8]) -> Result<DynamicImage> {
    let expected = (w as usize) * (h as usize) * 3;
    if mid_rgb.len() != expected {
        return Ok(DynamicImage::ImageLuma8(luma_from_u8(w, h, mid_gray)));
    }
    let len = (w as usize) * (h as usize);
    let mut r_buf = Vec::with_capacity(len);
    let mut g_buf = Vec::with_capacity(len);
    let mut b_buf = Vec::with_capacity(len);
    for px in mid_rgb.as_chunks::<3>().0 {
        r_buf.push(px[0]);
        g_buf.push(px[1]);
        b_buf.push(px[2]);
    }

    let make_rgb = |ch: &[u8], tint: [u8; 3]| -> DynamicImage {
        let mut out = RgbImage::new(w, h);
        for (i, &val) in ch.iter().enumerate() {
            let x = (i % w as usize) as u32;
            let y = (i / w as usize) as u32;
            let r = if tint[0] > 0 { val } else { val / 4 };
            let g = if tint[1] > 0 { val } else { val / 4 };
            let b = if tint[2] > 0 { val } else { val / 4 };
            out.put_pixel(x, y, Rgb([r, g, b]));
        }
        DynamicImage::ImageRgb8(out)
    };

    let labeled = vec![
        ("R".to_string(), make_rgb(&r_buf, [1, 0, 0])),
        ("G".to_string(), make_rgb(&g_buf, [0, 1, 0])),
        ("B".to_string(), make_rgb(&b_buf, [0, 0, 1])),
    ];
    let png = pack_labeled_collage_png(&labeled, 1568)?;
    Ok(image::load_from_memory_with_format(
        &png.bytes,
        image::ImageFormat::Png,
    )?)
}

fn score_reveal_structure(img: &GrayImage, w: usize, h: usize) -> f64 {
    if w < 16 || h < 16 {
        return 0.0;
    }
    let cols = 16usize.min(w);
    let rows = 16usize.min(h);
    let tw = (w / cols).max(1);
    let th = (h / rows).max(1);
    let raw = img.as_raw();

    let mut tile_means = Vec::with_capacity(cols * rows);
    let mut grad_sum = 0.0f64;
    let mut grad_cnt = 0.0f64;
    for ty in 0..rows {
        let y0 = ty * th;
        let y1 = (y0 + th).min(h);
        for tx in 0..cols {
            let x0 = tx * tw;
            let x1 = (x0 + tw).min(w);
            let mut sum = 0.0f64;
            let mut n = 0.0f64;
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = f64::from(raw[y * w + x]);
                    sum += p;
                    n += 1.0;
                    if x + 1 < x1 && y + 1 < y1 {
                        let gx = (f64::from(raw[y * w + x + 1]) - p).abs();
                        let gy = (f64::from(raw[(y + 1) * w + x]) - p).abs();
                        grad_sum += gx + gy;
                        grad_cnt += 1.0;
                    }
                }
            }
            tile_means.push(sum / n.max(1.0));
        }
    }

    let macro_std = (slice_std(&tile_means) / 70.0).min(1.0);
    let mean_grad = grad_sum / grad_cnt.max(1.0);
    // Sweet spot: crisp edges without raw white-noise explosion.
    let clean_edge = if mean_grad > 55.0 {
        (1.0 - (mean_grad - 55.0) / 140.0).max(0.0)
    } else {
        (mean_grad / 25.0).min(1.0)
    };
    macro_std * 0.65 + clean_edge * 0.35
}

fn tile_bounds(tiles: &[(usize, usize, f64)]) -> (usize, usize, usize, usize) {
    let mut x0 = usize::MAX;
    let mut y0 = usize::MAX;
    let mut x1 = 0usize;
    let mut y1 = 0usize;
    for &(tx, ty, _) in tiles {
        x0 = x0.min(tx);
        y0 = y0.min(ty);
        x1 = x1.max(tx);
        y1 = y1.max(ty);
    }
    (x0, y0, x1, y1)
}

fn slice_std(vals: &[f64]) -> f64 {
    if vals.len() < 2 {
        return 0.0;
    }
    let mu = vals.iter().sum::<f64>() / vals.len() as f64;
    let var = vals.iter().map(|&v| (v - mu) * (v - mu)).sum::<f64>() / vals.len() as f64;
    var.max(0.0).sqrt()
}

fn block_mean_std(
    vals: &[f64],
    stride: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    block: usize,
) -> f64 {
    let b = block.max(2);
    let mut means = Vec::new();
    for by in (y0..y1).step_by(b) {
        let ye = (by + b).min(y1);
        for bx in (x0..x1).step_by(b) {
            let xe = (bx + b).min(x1);
            let mut sum = 0.0;
            let mut n = 0.0;
            for y in by..ye {
                for x in bx..xe {
                    sum += vals[y * stride + x];
                    n += 1.0;
                }
            }
            if n > 0.0 {
                means.push(sum / n);
            }
        }
    }
    slice_std(&means)
}

fn luma_from_u8(w: u32, h: u32, buf: &[u8]) -> GrayImage {
    ImageBuffer::from_raw(w, h, buf.to_vec()).unwrap_or_else(|| GrayImage::new(w, h))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_rand_u8(seed: u64) -> u8 {
        let mut x = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51afd7ed558ccd);
        if (x & 1) == 0 { 245 } else { 10 }
    }

    #[test]
    fn flicker_contrast_detects_static_glyph_in_flickering_noise_and_rejects_uniform_noise() {
        let w = 128u32;
        let h = 128u32;
        let mut hidden = WindowAccum::new(w, h, 20, false);
        let mut uniform = WindowAccum::new(w, h, 20, false);

        for t in 0..20usize {
            let mut f_hidden = vec![0u8; (w * h) as usize];
            let mut f_uniform = vec![0u8; (w * h) as usize];
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let i = y * w as usize + x;
                    let in_letter = (36..92).contains(&y) && (28..100).contains(&x);
                    // Background pixel flips every frame; foreground letter holds frame 0 dot pattern!
                    let bg_px = pseudo_rand_u8((i as u64) ^ ((t as u64) * 999983));
                    let fg_px = pseudo_rand_u8(i as u64);
                    f_hidden[i] = if in_letter { fg_px } else { bg_px };
                    f_uniform[i] = bg_px;
                }
            }
            hidden.push_gray(&f_hidden);
            uniform.push_gray(&f_uniform);
        }

        let sig = detect_temporal_signal(&hidden)
            .expect("expected flicker_contrast signal on hidden static bar");
        assert_eq!(sig.kind, "flicker_contrast");
        assert_eq!(sig.recommended_mode, "diff");

        assert!(
            detect_temporal_signal(&uniform).is_none(),
            "uniform stationary random noise must not falsely trigger flicker_contrast"
        );

        let auto_render = hidden.render_mode(RevealMode::Auto, None).unwrap();
        assert_eq!(auto_render.mode_used, "diff");
    }

    #[test]
    fn trails_and_bg_sub_isolate_moving_object() {
        let w = 96u32;
        let h = 96u32;
        let mut accum = WindowAccum::new(w, h, 10, false);
        for t in 0..10usize {
            let mut frame = vec![20u8; (w * h) as usize];
            let cx = 12 + t * 7;
            for y in 40..54 {
                for x in cx..(cx + 10).min(w as usize) {
                    frame[y * w as usize + x] = 230;
                }
            }
            accum.push_gray(&frame);
        }

        let trails = accum.render_mode(RevealMode::Trails, None).unwrap();
        let luma = trails.image.to_luma8();
        // Trail covers multiple x positions across row 46.
        let bright_span = (12..82).filter(|&x| luma.get_pixel(x, 46)[0] > 180).count();
        assert!(
            bright_span >= 40,
            "expected bright motion trail, got {bright_span}px"
        );
    }

    #[test]
    fn stereogram_shift_map_finds_disparity_region() {
        let w = 160usize;
        let h = 80usize;
        let period = 32usize;
        let mut frame = vec![0.0; w * h];
        for y in 0..h {
            for x in 0..w {
                let in_band = (24..56).contains(&y) && (50..110).contains(&x);
                let p = if in_band { period - 6 } else { period };
                frame[y * w + x] = if x < p {
                    f64::from(pseudo_rand_u8((y * 997 + x) as u64))
                } else {
                    frame[y * w + x - p]
                };
            }
        }
        let shifted = stereogram_shift_map(&frame, w, h);
        let center_energy: f64 = (60..90).map(|x| shifted[36 * w + x]).sum::<f64>() / 30.0;
        let bg_energy: f64 = (10..40).map(|x| shifted[10 * w + x]).sum::<f64>() / 30.0;
        assert!(
            center_energy > bg_energy + 15.0,
            "stereogram center disparity ({center_energy}) should exceed background ({bg_energy})"
        );
    }

    #[test]
    fn squint_and_contrast_enhance_low_contrast_shape() {
        let w = 64u32;
        let h = 64u32;
        let mut accum = WindowAccum::new(w, h, 3, false);
        let mut f = vec![100u8; (w * h) as usize];
        for y in 16..48 {
            for x in 16..48 {
                f[y * w as usize + x] = 104;
            }
        }
        accum.push_gray(&f);
        accum.push_gray(&f);

        let stretched = accum.render_mode(RevealMode::Contrast, None).unwrap();
        let gray = stretched.image.to_luma8();
        assert!(gray.get_pixel(32, 32)[0] > 200);
        assert!(gray.get_pixel(4, 4)[0] < 30);

        let squint = accum.render_mode(RevealMode::Squint, None).unwrap();
        let sq = squint.image.to_luma8();
        assert!(sq.get_pixel(32, 32)[0] > sq.get_pixel(2, 2)[0] + 100);
    }
}
