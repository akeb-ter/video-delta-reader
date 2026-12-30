use serde::{Deserialize, Serialize};

use crate::config::{DeltaProfile, DetailMode, round4};

/// High-level visual change classification for a sampled frame or event.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangePattern {
    Static,
    Minor,
    LocalEdit,
    Scroll,
    FullCut,
}

impl ChangePattern {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Minor => "minor",
            Self::LocalEdit => "local_edit",
            Self::Scroll => "scroll",
            Self::FullCut => "full_cut",
        }
    }
}

/// Compact pure-visual frame summary computed in-memory during delta analysis.
#[derive(Clone, Debug, Default)]
pub struct FrameVisualDigest {
    pub brightness_style: String,
    pub colors: Vec<String>,
    pub grid: String,
    pub hist_vec: Vec<f64>,
    pub bg_hue_deg: Option<f64>,
    pub bg_sat: Option<f64>,
}

/// Per-sampled-frame delta telemetry.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrameDeltaSample {
    pub timestamp: f64,
    pub motion_score: f64,
    pub peak_tile_score: f64,
    pub hist_distance: f64,
    pub active_tile_fraction: f64,
    pub pattern: ChangePattern,
    pub changed_roi: Option<[f64; 4]>,
    pub is_scene_cut: bool,
    #[serde(skip)]
    pub visual: FrameVisualDigest,
}

/// Aggregate delta pass output.
#[derive(Clone, Debug)]
pub struct DeltaAnalysis {
    pub samples: Vec<FrameDeltaSample>,
    pub total_frames: usize,
    pub sample_fps: f64,
}

/// Stateful streaming delta analyzer using constant two-frame memory.
pub struct DeltaAnalyzer {
    profile: DeltaProfile,
    detail: DetailMode,
    sample_fps: f64,
    frame_idx: usize,
    prev_raw: Vec<u8>,
    prev_rgb: Vec<u8>,
    prev_proc: Vec<u8>,
    curr_proc: Vec<u8>,
    curr_edges: Vec<u8>,
    prev_hist: [f64; 64],
    prev_rgb_hist: Vec<f64>,
    samples: Vec<FrameDeltaSample>,
}

impl DeltaAnalyzer {
    /// Creates a new delta analyzer for a given profile, detail mode, and sample FPS.
    pub fn new(profile: DeltaProfile, detail: DetailMode, sample_fps: f64) -> Self {
        Self {
            profile,
            detail,
            sample_fps,
            frame_idx: 0,
            prev_raw: Vec::new(),
            prev_rgb: Vec::new(),
            prev_proc: Vec::new(),
            curr_proc: Vec::new(),
            curr_edges: Vec::new(),
            prev_hist: [0.0; 64],
            prev_rgb_hist: Vec::new(),
            samples: Vec::new(),
        }
    }

    /// Processes the next `width * height` grayscale frame.
    pub fn push_frame(&mut self, raw_gray: &[u8]) {
        self.push_internal(raw_gray, None);
    }

    /// Processes the next `width * height * 3` `rgb24` frame (enables chroma delta + color swatches).
    pub fn push_rgb_frame(&mut self, rgb24: &[u8]) {
        let pixels = (self.profile.analysis_width * self.profile.analysis_height) as usize;
        debug_assert_eq!(rgb24.len(), pixels * 3);
        let mut gray = Vec::with_capacity(pixels);
        for px in rgb24.chunks_exact(3) {
            let y = (54 * u32::from(px[0]) + 183 * u32::from(px[1]) + 19 * u32::from(px[2])) >> 8;
            gray.push(y.min(255) as u8);
        }
        self.push_internal(&gray, Some(rgb24));
    }

    fn push_internal(&mut self, raw_gray: &[u8], raw_rgb: Option<&[u8]>) {
        let w = self.profile.analysis_width as usize;
        let h = self.profile.analysis_height as usize;
        debug_assert_eq!(raw_gray.len(), w * h);

        let ts = round4(self.frame_idx as f64 / self.sample_fps.max(0.01));
        self.curr_edges.resize(w * h, 0);
        compute_sobel_edges(raw_gray, w, h, &mut self.curr_edges);
        self.curr_proc.resize(w * h, 0);
        match self.detail {
            DetailMode::Standard => self.curr_proc.copy_from_slice(raw_gray),
            DetailMode::Edge => self.curr_proc.copy_from_slice(&self.curr_edges),
        }

        let curr_hist = compute_hist64(raw_gray);
        let curr_rgb_hist = raw_rgb
            .map(compute_rgb_hist27)
            .unwrap_or_else(|| curr_hist.to_vec());
        let visual = build_frame_visual_digest(
            raw_gray,
            raw_rgb,
            &self.curr_edges,
            w,
            h,
            curr_rgb_hist.clone(),
        );

        if self.frame_idx == 0 {
            self.samples.push(FrameDeltaSample {
                timestamp: 0.0,
                motion_score: 0.0,
                peak_tile_score: 0.0,
                hist_distance: 0.0,
                active_tile_fraction: 0.0,
                pattern: ChangePattern::Static,
                changed_roi: None,
                is_scene_cut: false,
                visual,
            });
            self.prev_raw.resize(raw_gray.len(), 0);
            self.prev_raw.copy_from_slice(raw_gray);
            if let Some(rgb) = raw_rgb {
                self.prev_rgb.resize(rgb.len(), 0);
                self.prev_rgb.copy_from_slice(rgb);
            }
            self.prev_proc.resize(self.curr_proc.len(), 0);
            self.prev_proc.copy_from_slice(&self.curr_proc);
            self.prev_hist = curr_hist;
            self.prev_rgb_hist = curr_rgb_hist;
            self.frame_idx += 1;
            return;
        }

        let luma_d = hist_l1_distance(&self.prev_hist, &curr_hist);
        let chroma_d = hist_l1_slice(&self.prev_rgb_hist, &curr_rgb_hist);
        let hist_distance = luma_d.max(chroma_d * 0.9);

        let use_rgb_tiles =
            self.detail == DetailMode::Standard && raw_rgb.is_some() && !self.prev_rgb.is_empty();
        let tile_stats = if use_rgb_tiles {
            analyze_tiles_channels(
                &self.prev_rgb,
                raw_rgb.unwrap_or(&[]),
                3,
                w,
                h,
                self.profile.grid_cols as usize,
                self.profile.grid_rows as usize,
                self.profile.pixel_diff_threshold,
                self.profile.tile_active_ratio,
            )
        } else {
            analyze_tiles_channels(
                &self.prev_proc,
                &self.curr_proc,
                1,
                w,
                h,
                self.profile.grid_cols as usize,
                self.profile.grid_rows as usize,
                self.profile.pixel_diff_threshold,
                self.profile.tile_active_ratio,
            )
        };

        let mut is_scene_cut = hist_distance >= self.profile.scene_cut_hist_threshold;
        let mut split_cut_roi = None;
        if !is_scene_cut {
            if let Some(half) = tile_stats.split_cut_half {
                let half_hist_d = compute_half_hist_l1(&self.prev_raw, raw_gray, w, h, half);
                if half_hist_d >= 0.35 {
                    is_scene_cut = true;
                    split_cut_roi = Some(half.roi());
                }
            }
        }
        let pattern = if is_scene_cut {
            ChangePattern::FullCut
        } else if tile_stats.active_tile_fraction >= 0.35
            && hist_distance < 0.22
            && looks_like_vertical_scroll(&self.prev_raw, raw_gray, w, h)
        {
            ChangePattern::Scroll
        } else if tile_stats.active_tile_fraction >= self.profile.motion_spike_ratio {
            ChangePattern::FullCut
        } else if tile_stats.peak_tile_score >= self.profile.local_edit_min_tile_delta
            && tile_stats.active_tiles > 0
        {
            ChangePattern::LocalEdit
        } else if tile_stats.motion_score >= 0.005 {
            ChangePattern::Minor
        } else {
            ChangePattern::Static
        };

        let changed_roi = if let Some(roi) = split_cut_roi {
            tile_stats.changed_roi.or(Some(roi))
        } else if is_scene_cut || matches!(pattern, ChangePattern::FullCut) {
            Some([0.0, 0.0, 1.0, 1.0])
        } else {
            tile_stats.changed_roi
        };

        self.samples.push(FrameDeltaSample {
            timestamp: ts,
            motion_score: round4(tile_stats.motion_score),
            peak_tile_score: round4(tile_stats.peak_tile_score),
            hist_distance: round4(hist_distance),
            active_tile_fraction: round4(tile_stats.active_tile_fraction),
            pattern,
            changed_roi,
            is_scene_cut,
            visual,
        });

        self.prev_raw.copy_from_slice(raw_gray);
        if let Some(rgb) = raw_rgb {
            self.prev_rgb.resize(rgb.len(), 0);
            self.prev_rgb.copy_from_slice(rgb);
        }
        self.prev_proc.copy_from_slice(&self.curr_proc);
        self.prev_hist = curr_hist;
        self.prev_rgb_hist = curr_rgb_hist;
        self.frame_idx += 1;
    }

    /// Consumes the analyzer and returns all collected delta telemetry.
    pub fn finish(self) -> DeltaAnalysis {
        let total_frames = self.samples.len();
        DeltaAnalysis {
            samples: self.samples,
            total_frames,
            sample_fps: self.sample_fps,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum SplitHalf {
    Top,
    Bottom,
    Left,
    Right,
}

impl SplitHalf {
    fn roi(self) -> [f64; 4] {
        match self {
            Self::Top => [0.0, 0.0, 1.0, 0.5],
            Self::Bottom => [0.0, 0.5, 1.0, 0.5],
            Self::Left => [0.0, 0.0, 0.5, 1.0],
            Self::Right => [0.5, 0.0, 0.5, 1.0],
        }
    }
}

struct TileStats {
    motion_score: f64,
    peak_tile_score: f64,
    active_tiles: usize,
    active_tile_fraction: f64,
    changed_roi: Option<[f64; 4]>,
    split_cut_half: Option<SplitHalf>,
}

#[allow(clippy::too_many_arguments)]
fn analyze_tiles_channels(
    prev: &[u8],
    curr: &[u8],
    channels: usize,
    w: usize,
    h: usize,
    cols: usize,
    rows: usize,
    pixel_diff_threshold: u8,
    tile_active_ratio: f64,
) -> TileStats {
    let tile_w = (w / cols).max(1);
    let tile_h = (h / rows).max(1);

    let mut total_diff_sum: u64 = 0;
    let mut peak_tile_score = 0.0f64;
    let mut active_tiles = 0usize;
    let mut grid = vec![false; cols * rows];
    let mut scores = vec![0.0f64; cols * rows];

    for ty in 0..rows {
        let y0 = ty * tile_h;
        let y1 = if ty + 1 == rows { h } else { (ty + 1) * tile_h };
        for tx in 0..cols {
            let x0 = tx * tile_w;
            let x1 = if tx + 1 == cols { w } else { (tx + 1) * tile_w };

            let mut tile_changed = 0usize;
            let mut tile_diff_sum: u64 = 0;
            let mut tile_pixels = 0usize;

            for y in y0..y1 {
                let row_off = y * w;
                for x in x0..x1 {
                    let px_idx = row_off + x;
                    let d = if channels == 3 {
                        let base = px_idx * 3;
                        prev[base]
                            .abs_diff(curr[base])
                            .max(prev[base + 1].abs_diff(curr[base + 1]))
                            .max(prev[base + 2].abs_diff(curr[base + 2]))
                    } else {
                        prev[px_idx].abs_diff(curr[px_idx])
                    };
                    tile_diff_sum += u64::from(d);
                    if d >= pixel_diff_threshold {
                        tile_changed += 1;
                    }
                    tile_pixels += 1;
                }
            }

            total_diff_sum += tile_diff_sum;
            if tile_pixels == 0 {
                continue;
            }
            let changed_frac = tile_changed as f64 / tile_pixels as f64;
            let tile_mad = (tile_diff_sum as f64 / tile_pixels as f64) / 255.0;
            let tile_score = changed_frac.max(tile_mad);
            if tile_score > peak_tile_score {
                peak_tile_score = tile_score;
            }
            if changed_frac >= tile_active_ratio {
                active_tiles += 1;
                let gidx = ty * cols + tx;
                grid[gidx] = true;
                scores[gidx] = tile_score;
            }
        }
    }

    let (min_tx, min_ty, max_tx, max_ty, kept_roi) =
        compute_pruned_roi_bounds(&grid, &scores, cols, rows, active_tiles);

    let total_tiles = (cols * rows).max(1);
    let total_pixels = (w * h).max(1);
    let motion_score = (total_diff_sum as f64 / total_pixels as f64) / 255.0;
    let active_tile_fraction = active_tiles as f64 / total_tiles as f64;

    // Detect split-screen / PiP cuts where one half flips sharply while the opposite half stays static.
    // On odd grids (e.g., 16x9), skip the straddling center boundary strip so a 50% split doesn't bleed into both halves.
    let split_cut_half = if rows >= 2 && cols >= 2 {
        let top_end = rows / 2;
        let bot_start = rows.div_ceil(2);
        let left_end = cols / 2;
        let right_start = cols.div_ceil(2);
        let mut top_a = 0usize;
        let mut top_n = 0usize;
        let mut bot_a = 0usize;
        let mut bot_n = 0usize;
        let mut left_a = 0usize;
        let mut left_n = 0usize;
        let mut right_a = 0usize;
        let mut right_n = 0usize;
        for ty in 0..rows {
            for tx in 0..cols {
                let on = grid[ty * cols + tx];
                if ty < top_end {
                    top_n += 1;
                    top_a += usize::from(on);
                } else if ty >= bot_start {
                    bot_n += 1;
                    bot_a += usize::from(on);
                }
                if tx < left_end {
                    left_n += 1;
                    left_a += usize::from(on);
                } else if tx >= right_start {
                    right_n += 1;
                    right_a += usize::from(on);
                }
            }
        }
        let tf = top_a as f64 / top_n.max(1) as f64;
        let bf = bot_a as f64 / bot_n.max(1) as f64;
        let lf = left_a as f64 / left_n.max(1) as f64;
        let rf = right_a as f64 / right_n.max(1) as f64;
        if tf >= 0.72 && bf <= 0.15 {
            Some(SplitHalf::Top)
        } else if bf >= 0.72 && tf <= 0.15 {
            Some(SplitHalf::Bottom)
        } else if lf >= 0.72 && rf <= 0.15 {
            Some(SplitHalf::Left)
        } else if rf >= 0.72 && lf <= 0.15 {
            Some(SplitHalf::Right)
        } else {
            None
        }
    } else {
        None
    };

    let changed_roi = if kept_roi {
        let rx = (min_tx * tile_w) as f64 / w as f64;
        let ry = (min_ty * tile_h) as f64 / h as f64;
        let rx2 = if max_tx + 1 == cols {
            1.0
        } else {
            ((max_tx + 1) * tile_w) as f64 / w as f64
        };
        let ry2 = if max_ty + 1 == rows {
            1.0
        } else {
            ((max_ty + 1) * tile_h) as f64 / h as f64
        };
        Some([
            round4(rx),
            round4(ry),
            round4((rx2 - rx).max(0.01)),
            round4((ry2 - ry).max(0.01)),
        ])
    } else {
        None
    };

    TileStats {
        motion_score,
        peak_tile_score,
        active_tiles,
        active_tile_fraction,
        changed_roi,
        split_cut_half,
    }
}

fn compute_half_hist_l1(
    prev_gray: &[u8],
    curr_gray: &[u8],
    w: usize,
    h: usize,
    half: SplitHalf,
) -> f64 {
    if w == 0 || h == 0 || prev_gray.len() < w * h || curr_gray.len() < w * h {
        return 0.0;
    }
    let (x0, x1, y0, y1) = match half {
        SplitHalf::Top => (0, w, 0, h / 2),
        SplitHalf::Bottom => (0, w, h / 2, h),
        SplitHalf::Left => (0, w / 2, 0, h),
        SplitHalf::Right => (w / 2, w, 0, h),
    };
    let mut h0 = [0u32; 32];
    let mut h1 = [0u32; 32];
    let mut n = 0u32;
    for y in y0..y1 {
        let off = y * w;
        for x in x0..x1 {
            h0[(prev_gray[off + x] >> 3) as usize] += 1;
            h1[(curr_gray[off + x] >> 3) as usize] += 1;
            n += 1;
        }
    }
    if n == 0 {
        return 0.0;
    }
    let inv = 1.0 / f64::from(n);
    h0.iter()
        .zip(h1.iter())
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() * inv)
        .sum()
}

/// Drops isolated peripheral single-tile cursor jitter unless it is the sole active cluster
/// or carries a strong signal (`tile_score >= 0.25`).
fn compute_pruned_roi_bounds(
    grid: &[bool],
    scores: &[f64],
    cols: usize,
    rows: usize,
    active_tiles: usize,
) -> (usize, usize, usize, usize, bool) {
    if active_tiles == 0 {
        return (cols, rows, 0, 0, false);
    }
    let mut kept = vec![false; grid.len()];
    let mut kept_count = 0usize;

    for ty in 0..rows {
        for tx in 0..cols {
            let idx = ty * cols + tx;
            if !grid[idx] {
                continue;
            }
            let mut has_neighbor = false;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = tx as isize + dx;
                    let ny = ty as isize + dy;
                    if nx >= 0
                        && nx < cols as isize
                        && ny >= 0
                        && ny < rows as isize
                        && grid[ny as usize * cols + nx as usize]
                    {
                        has_neighbor = true;
                        break;
                    }
                }
                if has_neighbor {
                    break;
                }
            }
            if has_neighbor || active_tiles <= 2 || scores[idx] >= 0.25 {
                kept[idx] = true;
                kept_count += 1;
            }
        }
    }

    let source = if kept_count > 0 { &kept } else { grid };
    let mut min_tx = cols;
    let mut min_ty = rows;
    let mut max_tx = 0usize;
    let mut max_ty = 0usize;
    let mut any = false;
    for ty in 0..rows {
        for tx in 0..cols {
            if source[ty * cols + tx] {
                min_tx = min_tx.min(tx);
                min_ty = min_ty.min(ty);
                max_tx = max_tx.max(tx);
                max_ty = max_ty.max(ty);
                any = true;
            }
        }
    }
    (min_tx, min_ty, max_tx, max_ty, any)
}

/// Computes a 64-bin normalized luminance histogram.
fn compute_hist64(gray: &[u8]) -> [f64; 64] {
    let mut counts = [0u32; 64];
    for &px in gray {
        counts[(px >> 2) as usize] += 1;
    }
    let inv = 1.0 / (gray.len().max(1) as f64);
    let mut hist = [0.0f64; 64];
    for (dst, &cnt) in hist.iter_mut().zip(counts.iter()) {
        *dst = f64::from(cnt) * inv;
    }
    hist
}

fn hist_l1_distance(a: &[f64; 64], b: &[f64; 64]) -> f64 {
    let sum: f64 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum();
    (0.5 * sum).clamp(0.0, 1.0)
}

/// Computes normalized L1 distance (`0.0..=1.0`) between two histogram slices.
pub fn hist_l1_slice(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 1.0;
    }
    let sum: f64 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum();
    (0.5 * sum).clamp(0.0, 1.0)
}

fn compute_rgb_hist27(rgb: &[u8]) -> Vec<f64> {
    let mut counts = [0u32; 27];
    let n = rgb.len() / 3;
    for px in rgb.chunks_exact(3) {
        let rb = (px[0] as usize * 3 / 256).min(2);
        let gb = (px[1] as usize * 3 / 256).min(2);
        let bb = (px[2] as usize * 3 / 256).min(2);
        counts[rb * 9 + gb * 3 + bb] += 1;
    }
    let inv = 1.0 / (n.max(1) as f64);
    counts.iter().map(|&c| f64::from(c) * inv).collect()
}

fn build_frame_visual_digest(
    gray: &[u8],
    rgb: Option<&[u8]>,
    edges: &[u8],
    w: usize,
    h: usize,
    hist_vec: Vec<f64>,
) -> FrameVisualDigest {
    let n = gray.len().max(1);
    let mean_luma = gray.iter().map(|&p| u64::from(p)).sum::<u64>() as f64 / n as f64;
    let brightness = if mean_luma < 75.0 {
        "dark"
    } else if mean_luma <= 165.0 {
        "mid"
    } else {
        "bright"
    };

    let sharp_edges = edges.iter().filter(|&&e| e >= 36).count();
    let edge_density = sharp_edges as f64 / n as f64;
    let style = if edge_density <= 0.07 {
        "flat_ui"
    } else if edge_density >= 0.16 {
        "textured"
    } else {
        "mixed"
    };

    let grid = spatial_grid_3x3(gray, w, h);
    let colors = rgb.map(top_color_swatches).unwrap_or_default();
    let (bg_hue_deg, bg_sat) = rgb
        .map(|r| compute_border_hsv(r, w, h))
        .unwrap_or((None, None));

    FrameVisualDigest {
        brightness_style: format!("{brightness}/{style}"),
        colors,
        grid,
        hist_vec,
        bg_hue_deg,
        bg_sat,
    }
}

fn compute_border_hsv(rgb: &[u8], w: usize, h: usize) -> (Option<f64>, Option<f64>) {
    if w == 0 || h == 0 || rgb.len() < w * h * 3 {
        return (None, None);
    }
    let top_band = (h / 5).max(1);
    let side_band = (w / 10).max(1);
    let mut cos_sum = 0.0f64;
    let mut sin_sum = 0.0f64;
    let mut sat_sum = 0.0f64;
    let mut chroma_cnt = 0usize;
    let mut total_cnt = 0usize;

    for y in 0..h {
        for x in 0..w {
            if y >= top_band && x >= side_band && x + side_band < w {
                continue;
            }
            let off = (y * w + x) * 3;
            let r = f64::from(rgb[off]) / 255.0;
            let g = f64::from(rgb[off + 1]) / 255.0;
            let b = f64::from(rgb[off + 2]) / 255.0;
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let delta = max_c - min_c;
            let sat = if max_c > 1e-6 { delta / max_c } else { 0.0 };
            total_cnt += 1;
            if sat >= 0.18 && max_c >= 0.15 && delta > 1e-6 {
                let mut hue_h = if (max_c - r).abs() < 1e-9 {
                    (g - b) / delta + if g < b { 6.0 } else { 0.0 }
                } else if (max_c - g).abs() < 1e-9 {
                    (b - r) / delta + 2.0
                } else {
                    (r - g) / delta + 4.0
                };
                hue_h *= std::f64::consts::FRAC_PI_3;
                cos_sum += hue_h.cos();
                sin_sum += hue_h.sin();
                sat_sum += sat;
                chroma_cnt += 1;
            }
        }
    }

    if total_cnt == 0 || chroma_cnt * 4 < total_cnt {
        return (None, None);
    }
    let mut deg = sin_sum.atan2(cos_sum).to_degrees();
    if deg < 0.0 {
        deg += 360.0;
    }
    let mean_sat = sat_sum / chroma_cnt as f64;
    (Some(round4(deg)), Some(round4(mean_sat)))
}

fn spatial_grid_3x3(gray: &[u8], w: usize, h: usize) -> String {
    if w == 0 || h == 0 || gray.is_empty() {
        return "   /   /   ".to_string();
    }
    let mut rows_out = Vec::with_capacity(3);
    for gy in 0..3 {
        let y0 = gy * h / 3;
        let y1 = ((gy + 1) * h / 3).max(y0 + 1);
        let mut row_chars = String::with_capacity(3);
        for gx in 0..3 {
            let x0 = gx * w / 3;
            let x1 = ((gx + 1) * w / 3).max(x0 + 1);
            let mut sum = 0u64;
            let mut cnt = 0u64;
            for y in y0..y1 {
                let off = y * w;
                for x in x0..x1 {
                    sum += u64::from(gray[off + x]);
                    cnt += 1;
                }
            }
            let avg = (sum / cnt.max(1)) as u8;
            let ch = match avg / 32 {
                0 => ' ',
                1 => '.',
                2 => ':',
                3 => '-',
                4 => '+',
                5 => '*',
                6 => '#',
                _ => '@',
            };
            row_chars.push(ch);
        }
        rows_out.push(row_chars);
    }
    rows_out.join("/")
}

fn top_color_swatches(rgb: &[u8]) -> Vec<String> {
    let mut buckets: [(&'static str, u32); 11] = [
        ("charcoal", 0),
        ("slate", 0),
        ("silver", 0),
        ("white", 0),
        ("red", 0),
        ("amber", 0),
        ("yellow", 0),
        ("green", 0),
        ("teal", 0),
        ("blue", 0),
        ("purple", 0),
    ];
    let total = (rgb.len() / 3).max(1);
    for px in rgb.chunks_exact(3) {
        let (r, g, b) = (px[0], px[1], px[2]);
        let max_c = r.max(g).max(b);
        let min_c = r.min(g).min(b);
        let diff = max_c - min_c;
        let idx = if diff < 26 {
            if max_c < 60 {
                0
            } else if max_c < 130 {
                1
            } else if max_c < 205 {
                2
            } else {
                3
            }
        } else if max_c == r && g >= b {
            if g.saturating_sub(b) < diff / 3 {
                4
            } else if max_c - g < diff / 3 {
                6
            } else {
                5
            }
        } else if max_c == g && b < max_c {
            if b.saturating_sub(r) > diff / 2 { 8 } else { 7 }
        } else if max_c == b {
            if r > g + diff / 2 {
                10
            } else if g > r + diff / 2 {
                8
            } else {
                9
            }
        } else {
            10
        };
        buckets[idx].1 += 1;
    }

    buckets.sort_by_key(|a| std::cmp::Reverse(a.1));
    buckets
        .iter()
        .filter(|(_, c)| (*c as f64 / total as f64) >= 0.12)
        .take(2)
        .map(|(name, _)| (*name).to_string())
        .collect()
}

/// Computes a 3x3 Sobel gradient magnitude buffer for `--detail edge`.
fn compute_sobel_edges(src: &[u8], w: usize, h: usize, dst: &mut [u8]) {
    dst.fill(0);
    if w < 3 || h < 3 {
        return;
    }
    for y in 1..(h - 1) {
        let up = (y - 1) * w;
        let mid = y * w;
        let dn = (y + 1) * w;
        for x in 1..(w - 1) {
            let tl = i32::from(src[up + x - 1]);
            let tc = i32::from(src[up + x]);
            let tr = i32::from(src[up + x + 1]);
            let ml = i32::from(src[mid + x - 1]);
            let mr = i32::from(src[mid + x + 1]);
            let bl = i32::from(src[dn + x - 1]);
            let bc = i32::from(src[dn + x]);
            let br = i32::from(src[dn + x + 1]);

            let gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
            let gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
            let mag = (gx.abs() + gy.abs()) / 2;
            dst[mid + x] = mag.clamp(0, 255) as u8;
        }
    }
}

/// Checks if a broad change looks like vertical scrolling using shifted row-mean profiles.
fn looks_like_vertical_scroll(prev: &[u8], curr: &[u8], w: usize, h: usize) -> bool {
    if h < 32 || w == 0 {
        return false;
    }
    let row_means = |buf: &[u8]| -> Vec<f64> {
        (0..h)
            .map(|y| {
                let row = &buf[y * w..(y + 1) * w];
                let sum: u64 = row.iter().map(|&p| u64::from(p)).sum();
                sum as f64 / w as f64
            })
            .collect()
    };

    let p_rows = row_means(prev);
    let c_rows = row_means(curr);

    // Ignore top/bottom 12% (toolbars, window title bars, status bars).
    let y_start = h / 8;
    let y_end = h - h / 8;
    let span = y_end.saturating_sub(y_start);
    if span < 20 {
        return false;
    }

    let unshifted: f64 = (y_start..y_end)
        .map(|y| (p_rows[y] - c_rows[y]).abs())
        .sum::<f64>()
        / span as f64;
    if unshifted < 1.5 {
        return false;
    }

    let max_shift = (h / 5).min(36) as isize;
    let mut best_shifted = f64::MAX;
    for shift in -max_shift..=max_shift {
        if shift.abs() < 4 {
            continue;
        }
        let mut err = 0.0;
        let mut count = 0usize;
        for (y, &p_val) in p_rows.iter().enumerate().take(y_end).skip(y_start) {
            let sy = y as isize + shift;
            if sy >= y_start as isize && sy < y_end as isize {
                err += (p_val - c_rows[sy as usize]).abs();
                count += 1;
            }
        }
        if count >= span / 2 {
            best_shifted = best_shifted.min(err / count as f64);
        }
    }

    best_shifted < unshifted * 0.45
}

/// Picks the first settled frame timestamp inside `[start_idx, end_idx]` once motion calms.
pub fn pick_settled_timestamp(
    samples: &[FrameDeltaSample],
    start_idx: usize,
    end_idx: usize,
    settle_threshold: f64,
) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let start = start_idx.min(samples.len() - 1);
    let end = end_idx.min(samples.len() - 1).max(start);
    for s in samples.iter().take(end + 1).skip(start + 1) {
        if s.motion_score <= settle_threshold && s.peak_tile_score <= settle_threshold * 2.0 {
            return s.timestamp;
        }
    }
    // If motion stayed active throughout, pick the quietest frame after the start frame.
    samples[start..=end]
        .iter()
        .min_by(|a, b| a.motion_score.total_cmp(&b.motion_score))
        .map(|s| s.timestamp)
        .unwrap_or(samples[start].timestamp)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank_frame(val: u8) -> Vec<u8> {
        vec![val; 320 * 180]
    }

    fn paint_rect(frame: &mut [u8], x0: usize, y0: usize, rw: usize, rh: usize, val: u8) {
        for y in y0..(y0 + rh).min(180) {
            for x in x0..(x0 + rw).min(320) {
                frame[y * 320 + x] = val;
            }
        }
    }

    #[test]
    fn static_frames_produce_zero_spikes() {
        let mut analyzer = DeltaAnalyzer::new(DeltaProfile::default(), DetailMode::Standard, 2.0);
        let frame = blank_frame(30);
        for _ in 0..5 {
            analyzer.push_frame(&frame);
        }
        let out = analyzer.finish();
        assert_eq!(out.total_frames, 5);
        assert!(
            out.samples
                .iter()
                .all(|s| s.pattern == ChangePattern::Static && s.changed_roi.is_none())
        );
    }

    #[test]
    fn local_terminal_edit_pinpoints_changed_roi() {
        let mut analyzer = DeltaAnalyzer::new(DeltaProfile::default(), DetailMode::Standard, 2.0);
        let f0 = blank_frame(24);
        let mut f1 = f0.clone();
        // Edit bottom-right tile region (x: 160..240, y: 120..160)
        paint_rect(&mut f1, 160, 120, 80, 40, 220);

        analyzer.push_frame(&f0);
        analyzer.push_frame(&f1);
        let out = analyzer.finish();
        let s = &out.samples[1];
        assert_eq!(s.pattern, ChangePattern::LocalEdit);
        let roi = s.changed_roi.unwrap();
        assert!((roi[0] - 0.5).abs() < 0.05);
        assert!((roi[1] - 0.6667).abs() < 0.06);
        assert!(roi[2] >= 0.24 && roi[2] <= 0.32);
        assert!(roi[3] >= 0.21 && roi[3] <= 0.30);
    }

    #[test]
    fn hard_scene_cut_detected_by_histogram() {
        let mut analyzer = DeltaAnalyzer::new(DeltaProfile::default(), DetailMode::Standard, 2.0);
        let f0 = blank_frame(20);
        let f1 = blank_frame(230);
        analyzer.push_frame(&f0);
        analyzer.push_frame(&f1);
        let out = analyzer.finish();
        assert!(out.samples[1].is_scene_cut);
        assert_eq!(out.samples[1].pattern, ChangePattern::FullCut);
    }

    #[test]
    fn vertical_scroll_classified_as_scroll() {
        let mut analyzer = DeltaAnalyzer::new(DeltaProfile::default(), DetailMode::Standard, 2.0);
        let mut f0 = blank_frame(28);
        for band in (24..150).step_by(18) {
            paint_rect(&mut f0, 30, band, 180, 5, 190);
        }
        // Shift content up by 10 pixels inside viewport.
        let mut f1 = blank_frame(28);
        for band in (24..150).step_by(18) {
            paint_rect(&mut f1, 30, band - 10, 180, 5, 190);
        }
        analyzer.push_frame(&f0);
        analyzer.push_frame(&f1);
        let out = analyzer.finish();
        assert_eq!(out.samples[1].pattern, ChangePattern::Scroll);
    }

    #[test]
    fn edge_mode_catches_subtle_contrast_lines() {
        let mut std_analyzer =
            DeltaAnalyzer::new(DeltaProfile::default(), DetailMode::Standard, 2.0);
        let mut edge_analyzer = DeltaAnalyzer::new(DeltaProfile::default(), DetailMode::Edge, 2.0);
        let f0 = blank_frame(40);
        let mut f1 = f0.clone();
        // Subtle 10-level contrast code/border stripes (below standard 18-level pixel threshold).
        for row in (62..78).step_by(2) {
            paint_rect(&mut f1, 80, row, 20, 1, 50);
        }

        std_analyzer.push_frame(&f0);
        std_analyzer.push_frame(&f1);
        edge_analyzer.push_frame(&f0);
        edge_analyzer.push_frame(&f1);

        let std_out = std_analyzer.finish();
        let edge_out = edge_analyzer.finish();
        assert!(edge_out.samples[1].peak_tile_score > std_out.samples[1].peak_tile_score);
        assert_eq!(edge_out.samples[1].pattern, ChangePattern::LocalEdit);
    }

    #[test]
    fn settled_frame_picker_skips_active_motion() {
        let samples = vec![
            FrameDeltaSample {
                timestamp: 0.0,
                motion_score: 0.5,
                peak_tile_score: 0.8,
                hist_distance: 0.4,
                active_tile_fraction: 0.8,
                pattern: ChangePattern::FullCut,
                changed_roi: Some([0.0, 0.0, 1.0, 1.0]),
                is_scene_cut: true,
                visual: FrameVisualDigest::default(),
            },
            FrameDeltaSample {
                timestamp: 0.5,
                motion_score: 0.12,
                peak_tile_score: 0.3,
                hist_distance: 0.05,
                active_tile_fraction: 0.2,
                pattern: ChangePattern::LocalEdit,
                changed_roi: None,
                is_scene_cut: false,
                visual: FrameVisualDigest::default(),
            },
            FrameDeltaSample {
                timestamp: 1.0,
                motion_score: 0.005,
                peak_tile_score: 0.01,
                hist_distance: 0.002,
                active_tile_fraction: 0.0,
                pattern: ChangePattern::Static,
                changed_roi: None,
                is_scene_cut: false,
                visual: FrameVisualDigest::default(),
            },
        ];
        assert_eq!(pick_settled_timestamp(&samples, 0, 2, 0.025), 1.0);
    }

    #[test]
    fn equiluminant_rgb_color_shift_detected_and_visual_digest_built() {
        let w = 320usize;
        let h = 180usize;
        let mut frame_red = vec![30u8; w * h * 3];
        let mut frame_green = vec![30u8; w * h * 3];
        for y in 40..100 {
            for x in 100..220 {
                let i = (y * w + x) * 3;
                frame_red[i] = 200;
                frame_red[i + 1] = 40;
                frame_red[i + 2] = 40;
                frame_green[i] = 25;
                frame_green[i + 1] = 128;
                frame_green[i + 2] = 25;
            }
        }
        let mut analyzer = DeltaAnalyzer::new(DeltaProfile::default(), DetailMode::Standard, 2.0);
        analyzer.push_rgb_frame(&frame_red);
        analyzer.push_rgb_frame(&frame_green);
        let out = analyzer.finish();
        assert_ne!(out.samples[1].pattern, ChangePattern::Static);
        assert!(out.samples[1].changed_roi.is_some());
        assert_eq!(out.samples[1].visual.grid.len(), 11);
        assert!(!out.samples[1].visual.colors.is_empty());
    }

    #[test]
    fn cinema_pan_with_palette_shift_not_flagged_as_scroll() {
        let mut a = blank_frame(30);
        paint_rect(&mut a, 0, 40, 320, 40, 200);
        let mut b = blank_frame(90);
        paint_rect(&mut b, 0, 52, 320, 40, 210);
        let mut analyzer = DeltaAnalyzer::new(DeltaProfile::default(), DetailMode::Standard, 2.0);
        analyzer.push_frame(&a);
        analyzer.push_frame(&b);
        let out = analyzer.finish();
        assert_ne!(out.samples[1].pattern, ChangePattern::Scroll);
    }
}
