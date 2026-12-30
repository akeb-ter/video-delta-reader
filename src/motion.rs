use std::collections::BTreeMap;

use image::{DynamicImage, GrayImage, ImageBuffer, Rgb, RgbImage};
use serde::{Deserialize, Serialize};

use crate::config::round4;
use crate::ffmpeg::pack_labeled_collage_png;
use crate::temporal::box_blur_f64;

const MAX_SHIFT_1X: i32 = 16;
const MAX_ACCUM_PAIRS: usize = 8;

/// Serializable summary of one motion layer detected inside a temporal window.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerMeta {
    pub label: String,
    pub vx: f64,
    pub vy: f64,
    pub angle_deg: f64,
    pub scale: f64,
    pub area_frac: f64,
    pub is_background: bool,
}

/// Extracted layer image + metadata produced by multi-layer motion decomposition.
#[derive(Clone, Debug)]
pub struct MotionLayer {
    pub meta: LayerMeta,
    pub mask: GrayImage,
    pub raw_residual: GrayImage,
}

/// Estimated per-pair global transform from frame `t` to `t+1`.
#[derive(Clone, Debug)]
pub struct PairTransform {
    pub dx: f32,
    pub dy: f32,
    pub angle_deg: f32,
    pub scale: f32,
    pub bg_diff_raw: f32,
    pub bg_diff_comp: f32,
    pub used_similarity: bool,
}

/// Full output of the coarse-to-fine multi-layer motion analyzer.
#[derive(Clone, Debug)]
pub struct MotionAnalysis {
    pub pairs_used: usize,
    pub global_dx: f64,
    pub global_dy: f64,
    pub angle_deg: f64,
    pub scale: f64,
    pub used_similarity: bool,
    pub bg_diff_raw: f64,
    pub bg_diff_comp: f64,
    pub bg_cancel_ratio: f64,
    pub kinetic_score: f64,
    pub fg_roi: [f64; 4],
    pub bg_comp_raw: GrayImage,
    pub bg_comp_clean: GrayImage,
    pub flow_rgb: RgbImage,
    pub layers: Vec<MotionLayer>,
}

/// Analyzes a sequence of consecutive native-resolution grayscale frames.
pub fn analyze_frame_sequence(frames: &[&[u8]], w: usize, h: usize) -> Option<MotionAnalysis> {
    if frames.len() < 2 || w < 24 || h < 24 {
        return None;
    }
    let sz = w * h;
    if frames.iter().any(|f| f.len() != sz) {
        return None;
    }

    let pair_count = (frames.len() - 1).min(MAX_ACCUM_PAIRS);
    let mut transforms = Vec::with_capacity(pair_count);
    let mut resid_acc = vec![0.0f64; sz];
    let mut resid_half1 = vec![0.0f64; sz];
    let mut resid_half2 = vec![0.0f64; sz];
    let mut pair_comps: Vec<Vec<f32>> = Vec::with_capacity(pair_count);

    for p in 0..pair_count {
        let a = frames[p];
        let b = frames[p + 1];
        let (tr, residual) = compensate_frame_pair(a, b, w, h);
        for i in 0..sz {
            let v = f64::from(residual[i]);
            resid_acc[i] += v;
            if p < (pair_count / 2).max(1) {
                resid_half1[i] += v;
            } else {
                resid_half2[i] += v;
            }
        }
        transforms.push(tr);
        pair_comps.push(residual);
    }

    // Detect if the foreground mask translates substantially during the window; if so,
    // use a tight 3-pair subset centered in the sequence to avoid smearing moving silhouettes.
    let use_short_accum = pair_count >= 5
        && mask_centroid_drift(&resid_half1, &resid_half2, w, h) > (w.min(h) as f64 * 0.04);

    let mut chosen_acc = vec![0.0f64; sz];
    let used_indices: std::ops::Range<usize> = if use_short_accum {
        let mid = pair_count / 2;
        let start = mid.saturating_sub(1);
        let end = (start + 3).min(pair_count);
        start..end
    } else {
        0..pair_count
    };
    let used_len = used_indices.len().max(1) as f64;
    for idx in used_indices {
        let res = &pair_comps[idx];
        for i in 0..sz {
            chosen_acc[i] += f64::from(res[i]) / used_len;
        }
    }

    let bg_comp_raw = stretch_f64_to_luma(w, h, &chosen_acc, 0.02, 0.995, false);
    let bg_comp_clean = build_clean_mask(&chosen_acc, w, h);

    let mut sum_dx = 0.0;
    let mut sum_dy = 0.0;
    let mut sum_ang = 0.0;
    let mut sum_scale = 0.0;
    let mut sum_raw = 0.0;
    let mut sum_comp = 0.0;
    let mut any_sim = false;
    for tr in &transforms {
        sum_dx += f64::from(tr.dx);
        sum_dy += f64::from(tr.dy);
        sum_ang += f64::from(tr.angle_deg);
        sum_scale += f64::from(tr.scale);
        sum_raw += f64::from(tr.bg_diff_raw);
        sum_comp += f64::from(tr.bg_diff_comp);
        any_sim |= tr.used_similarity;
    }
    let pc = transforms.len() as f64;
    let global_dx = sum_dx / pc;
    let global_dy = sum_dy / pc;
    let angle_deg = sum_ang / pc;
    let scale = sum_scale / pc;
    let bg_diff_raw = sum_raw / pc;
    let bg_diff_comp = sum_comp / pc;
    let bg_cancel_ratio = bg_diff_comp / bg_diff_raw.max(1.0);

    // Stage C & D: Tiled block-matching optical flow + velocity clustering on representative pair(s).
    let (flow_tiles, tw, th, tcols, trows) =
        compute_tiled_flow(frames, &transforms, w, h, pair_count.min(3));
    let flow_rgb = render_flow_rgb(&flow_tiles, w, h, tw, th, tcols, trows);
    let layers = cluster_motion_layers(
        frames,
        &transforms,
        &flow_tiles,
        w,
        h,
        tw,
        th,
        tcols,
        &bg_comp_clean,
        &bg_comp_raw,
        pair_count.min(4),
    );
    let has_coherent_fg_velocity = layers.iter().any(|l| !l.meta.is_background);

    // Compute foreground bounding box & kinetic structure score.
    let (fg_roi, fg_area_frac, mask_contrast) = measure_mask_geometry(&bg_comp_clean, w, h);
    let global_speed = (global_dx * global_dx + global_dy * global_dy).sqrt()
        + angle_deg.abs() * 0.5
        + (scale - 1.0).abs() * 40.0;

    // Require genuine background cancellation or coherent velocity clusters on a quiet bg (`<= 42.0`)
    // so stationary random flicker stays `flicker_contrast` and pure TV static stays `None`.
    let mut kinetic_score = 0.0;
    if bg_diff_comp <= 42.0 {
        if global_speed >= 0.5
            && bg_diff_raw >= 10.0
            && (bg_cancel_ratio <= 0.55 || (bg_diff_raw - bg_diff_comp) >= 12.0)
        {
            let cancel_gain = (1.0 - bg_cancel_ratio).clamp(0.0, 1.0);
            let speed_factor = (global_speed / 2.0).clamp(0.2, 1.0);
            kinetic_score =
                (cancel_gain * 0.45 + mask_contrast * 0.35 + speed_factor * 0.20).clamp(0.0, 1.0);
        } else if has_coherent_fg_velocity
            && (0.005..=0.65).contains(&fg_area_frac)
            && mask_contrast >= 0.35
        {
            kinetic_score = (mask_contrast * 0.55).clamp(0.0, 0.85);
        }
    }

    Some(MotionAnalysis {
        pairs_used: pair_count,
        global_dx: round4(global_dx),
        global_dy: round4(global_dy),
        angle_deg: round4(angle_deg),
        scale: round4(scale),
        used_similarity: any_sim,
        bg_diff_raw: round4(bg_diff_raw),
        bg_diff_comp: round4(bg_diff_comp),
        bg_cancel_ratio: round4(bg_cancel_ratio),
        kinetic_score: round4(kinetic_score),
        fg_roi,
        bg_comp_raw,
        bg_comp_clean,
        flow_rgb,
        layers,
    })
}

/// Converts a grayscale residual/reveal image into high-contrast dark-on-white with quiet padding for OCR.
pub fn prepare_for_ocr(img: &GrayImage) -> DynamicImage {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let raw = img.as_raw();
    if raw.is_empty() {
        return DynamicImage::ImageLuma8(img.clone());
    }
    let mean: f64 = raw.iter().map(|&v| f64::from(v)).sum::<f64>() / raw.len() as f64;
    let invert = mean < 115.0;

    let pad = 16usize;
    let ow = w + pad * 2;
    let oh = h + pad * 2;
    let mut out = vec![255u8; ow * oh];
    for y in 0..h {
        for x in 0..w {
            let v = raw[y * w + x];
            let p = if invert { 255 - v } else { v };
            // Snap high-confidence background near white so OCR segments text lines cleanly.
            let snapped = if p > 200 {
                255
            } else if p < 70 {
                0
            } else {
                p
            };
            out[(y + pad) * ow + (x + pad)] = snapped;
        }
    }
    let luma = ImageBuffer::from_raw(ow as u32, oh as u32, out).unwrap_or_else(|| img.clone());
    DynamicImage::ImageLuma8(luma)
}

/// Packs multi-layer motion decomposition + decoy comparison into one labeled collage.
pub fn render_layers_collage(
    normal: &DynamicImage,
    trails: Option<&DynamicImage>,
    squint: Option<&DynamicImage>,
    analysis: &MotionAnalysis,
    max_dim: u32,
) -> crate::error::Result<(DynamicImage, usize)> {
    let mut labeled: Vec<(String, DynamicImage)> = Vec::new();
    labeled.push(("normal".to_string(), normal.clone()));
    labeled.push((
        format!(
            "bg_comp ({:+.0},{:+.0})",
            analysis.global_dx.round(),
            analysis.global_dy.round()
        ),
        DynamicImage::ImageLuma8(analysis.bg_comp_clean.clone()),
    ));
    for (idx, layer) in analysis.layers.iter().enumerate() {
        if layer.meta.is_background {
            continue;
        }
        if idx >= 4 {
            break;
        }
        labeled.push((
            format!(
                "{} ({:+.0},{:+.0})",
                layer.meta.label,
                layer.meta.vx.round(),
                layer.meta.vy.round()
            ),
            DynamicImage::ImageLuma8(layer.mask.clone()),
        ));
    }
    labeled.push((
        "flow".to_string(),
        DynamicImage::ImageRgb8(analysis.flow_rgb.clone()),
    ));
    if let Some(t) = trails {
        labeled.push(("trails (decoy?)".to_string(), t.clone()));
    }
    if let Some(s) = squint
        && labeled.len() < 6
    {
        labeled.push(("squint".to_string(), s.clone()));
    }

    let tile_count = labeled.len();
    let png = pack_labeled_collage_png(&labeled, max_dim)?;
    let img = image::load_from_memory_with_format(&png.bytes, image::ImageFormat::Png)?;
    Ok((img, tile_count))
}

fn downsample_2x(src: &[u8], w: usize, h: usize) -> (Vec<u8>, usize, usize) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut out = vec![0u8; nw * nh];
    for y in 0..nh {
        let sy = (y * 2).min(h - 1);
        let sy1 = (sy + 1).min(h - 1);
        for x in 0..nw {
            let sx = (x * 2).min(w - 1);
            let sx1 = (sx + 1).min(w - 1);
            let s = u32::from(src[sy * w + sx])
                + u32::from(src[sy * w + sx1])
                + u32::from(src[sy1 * w + sx])
                + u32::from(src[sy1 * w + sx1]);
            out[y * nw + x] = (s >> 2) as u8;
        }
    }
    (out, nw, nh)
}

/// Computes the 35th-percentile block SAD for shift `(dx, dy)` using sparse sampling across 16 blocks.
fn robust_shift_sad(a: &[u8], b: &[u8], w: usize, h: usize, dx: i32, dy: i32, step: usize) -> f32 {
    let margin_x = dx.unsigned_abs() as usize + 2;
    let margin_y = dy.unsigned_abs() as usize + 2;
    if w <= margin_x * 2 + 8 || h <= margin_y * 2 + 8 {
        return 255.0;
    }
    let usable_w = w - margin_x * 2;
    let usable_h = h - margin_y * 2;
    let g = 4usize;
    let bw = (usable_w / g).max(4);
    let bh = (usable_h / g).max(4);
    let mut block_scores = [255.0f32; 16];
    let mut b_idx = 0usize;

    for gy in 0..g {
        let y0 = margin_y + gy * bh;
        let y1 = (y0 + bh).min(h - margin_y);
        for gx in 0..g {
            let x0 = margin_x + gx * bw;
            let x1 = (x0 + bw).min(w - margin_x);
            let mut sum = 0u32;
            let mut cnt = 0u32;
            let mut y = y0;
            while y < y1 {
                let row_a = y * w;
                let row_b = ((y as i32 + dy) as usize) * w;
                let mut x = x0;
                while x < x1 {
                    let bx = (x as i32 + dx) as usize;
                    sum += u32::from(a[row_a + x].abs_diff(b[row_b + bx]));
                    cnt += 1;
                    x += step;
                }
                y += step;
            }
            block_scores[b_idx] = if cnt > 0 {
                sum as f32 / cnt as f32
            } else {
                255.0
            };
            b_idx += 1;
        }
    }

    block_scores.sort_by(f32::total_cmp);
    // Use the 30th-percentile block (~5th lowest of 16) so up to 65% foreground can move independently
    // without pulling the background motion estimate away from true 0.0 bg match.
    (block_scores[3] + block_scores[4] + block_scores[5]) / 3.0
}

fn compensate_frame_pair(a: &[u8], b: &[u8], w: usize, h: usize) -> (PairTransform, Vec<f32>) {
    let raw_diff = robust_shift_sad(a, b, w, h, 0, 0, 4);

    // Stage A: 0.25x -> 0.5x -> 1x pyramid coarse-to-fine global translation search.
    // Always test (0, 0) first and require strict improvement (`>= 0.5` luma) over smaller shifts
    // so flat static regions never trigger phantom tie-break motion.
    let (a2, w2, h2) = downsample_2x(a, w, h);
    let (b2, _, _) = downsample_2x(b, w, h);
    let (a4, w4, h4) = downsample_2x(&a2, w2, h2);
    let (b4, _, _) = downsample_2x(&b2, w2, h2);

    let r4 = (MAX_SHIFT_1X / 4).clamp(2, 6);
    let mut coarse4: Vec<(f32, i32, i32)> = Vec::new();
    for dy4 in -r4..=r4 {
        for dx4 in -r4..=r4 {
            let s = robust_shift_sad(&a4, &b4, w4, h4, dx4, dy4, 1);
            coarse4.push((s, dx4, dy4));
        }
    }
    coarse4.sort_by(|x, y| {
        x.0.total_cmp(&y.0)
            .then_with(|| (x.1 * x.1 + x.2 * x.2).cmp(&(y.1 * y.1 + y.2 * y.2)))
    });
    coarse4.truncate(4);

    let mut cand2: Vec<(f32, i32, i32)> = Vec::new();
    let mut seen2 = Vec::new();
    for &(_, dx4, dy4) in std::iter::once(&(0.0f32, 0i32, 0i32)).chain(coarse4.iter()) {
        let cx2 = dx4 * 2;
        let cy2 = dy4 * 2;
        for dy2 in (cy2 - 2)..=(cy2 + 2) {
            for dx2 in (cx2 - 2)..=(cx2 + 2) {
                if seen2.contains(&(dx2, dy2)) {
                    continue;
                }
                seen2.push((dx2, dy2));
                let s = robust_shift_sad(&a2, &b2, w2, h2, dx2, dy2, 1);
                cand2.push((s, dx2, dy2));
            }
        }
    }
    cand2.sort_by(|x, y| {
        x.0.total_cmp(&y.0)
            .then_with(|| (x.1 * x.1 + x.2 * x.2).cmp(&(y.1 * y.1 + y.2 * y.2)))
    });
    let best2 = cand2.first().copied().unwrap_or((raw_diff, 0, 0));
    cand2.truncate(3);

    let s_zero_1x = robust_shift_sad(a, b, w, h, 0, 0, 2);
    let mut best1 = (s_zero_1x, 0i32, 0i32);
    let mut seen1 = vec![(0i32, 0i32)];
    for &(_, dx2, dy2) in &cand2 {
        let cx1 = (dx2 * 2).clamp(-MAX_SHIFT_1X, MAX_SHIFT_1X);
        let cy1 = (dy2 * 2).clamp(-MAX_SHIFT_1X, MAX_SHIFT_1X);
        for dy1 in (cy1 - 2)..=(cy1 + 2) {
            for dx1 in (cx1 - 2)..=(cx1 + 2) {
                if seen1.contains(&(dx1, dy1)) {
                    continue;
                }
                seen1.push((dx1, dy1));
                let s = robust_shift_sad(a, b, w, h, dx1, dy1, 3);
                if s + 0.5 < best1.0 {
                    best1 = (s, dx1, dy1);
                }
            }
        }
    }

    // Refine with finer 1x check on best candidate.
    let best_trans_diff = if best1.1 == 0 && best1.2 == 0 {
        s_zero_1x
    } else {
        let refined = robust_shift_sad(a, b, w, h, best1.1, best1.2, 2);
        if refined + 0.5 < s_zero_1x {
            refined
        } else {
            best1 = (s_zero_1x, 0, 0);
            s_zero_1x
        }
    };

    // Stage B: If pure translation still leaves high background residual, fit 4-DOF similarity (rot/zoom).
    // Compare `sim_diff2` against `best2.0` at the same 0.5x scale and require genuine rot/zoom.
    if best_trans_diff > 10.0
        && raw_diff > 10.0
        && let Some((tx, ty, a_cos, b_sin, sim_diff2)) =
            estimate_similarity_ransac(&a2, &b2, w2, h2, best2.1, best2.2)
    {
        let angle_deg = b_sin.atan2(a_cos).to_degrees();
        let scale = (a_cos * a_cos + b_sin * b_sin).sqrt();
        let nontrivial_sim = angle_deg.abs() >= 0.75 || (scale - 1.0).abs() >= 0.015;
        if nontrivial_sim && sim_diff2 < best2.0 * 0.72 {
            let residual = warp_similarity_absdiff(a, b, w, h, tx * 2.0, ty * 2.0, a_cos, b_sin);
            return (
                PairTransform {
                    dx: tx * 2.0,
                    dy: ty * 2.0,
                    angle_deg,
                    scale,
                    bg_diff_raw: raw_diff,
                    bg_diff_comp: sim_diff2,
                    used_similarity: true,
                },
                residual,
            );
        }
    }

    let dx = best1.1;
    let dy = best1.2;
    let residual = shifted_absdiff(a, b, w, h, dx, dy);
    (
        PairTransform {
            dx: dx as f32,
            dy: dy as f32,
            angle_deg: 0.0,
            scale: 1.0,
            bg_diff_raw: raw_diff,
            bg_diff_comp: best_trans_diff,
            used_similarity: false,
        },
        residual,
    )
}

fn shifted_absdiff(a: &[u8], b: &[u8], w: usize, h: usize, dx: i32, dy: i32) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let by = y as i32 + dy;
        if by < 0 || by >= h as i32 {
            continue;
        }
        let ra = y * w;
        let rb = (by as usize) * w;
        for x in 0..w {
            let bx = x as i32 + dx;
            if bx >= 0 && bx < w as i32 {
                out[ra + x] = f32::from(a[ra + x].abs_diff(b[rb + bx as usize]));
            }
        }
    }
    out
}

/// Estimates 4-DOF similarity `(tx, ty, a=s*cosθ, b=s*sinθ)` mapping `p_a` -> `p_b` relative to frame center.
fn estimate_similarity_ransac(
    a2: &[u8],
    b2: &[u8],
    w2: usize,
    h2: usize,
    init_dx2: i32,
    init_dy2: i32,
) -> Option<(f32, f32, f32, f32, f32)> {
    if w2 < 64 || h2 < 48 {
        return None;
    }
    let patch_r = (w2.min(h2) / 16).clamp(3, 6);
    let search_r = (w2.min(h2) / 8).clamp(6, 12) as i32;
    let cx = w2 as f32 * 0.5;
    let cy = h2 as f32 * 0.5;

    // Collect 6x5 grid of anchor blocks with sufficient local contrast.
    let mut anchors: Vec<(f32, f32, f32, f32)> = Vec::new();
    for gy in 1..=5 {
        let ay = (h2 * gy) / 6;
        for gx in 1..=6 {
            let ax = (w2 * gx) / 7;
            if ax < patch_r + 2
                || ax + patch_r + 2 >= w2
                || ay < patch_r + 2
                || ay + patch_r + 2 >= h2
            {
                continue;
            }
            // Skip flat patches.
            let mut min_v = 255u8;
            let mut max_v = 0u8;
            for py in (ay - patch_r)..=(ay + patch_r) {
                for px in (ax - patch_r)..=(ax + patch_r) {
                    let v = a2[py * w2 + px];
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                }
            }
            if max_v - min_v < 25 {
                continue;
            }

            let mut best_sad = f32::MAX;
            let mut best_mx = 0i32;
            let mut best_my = 0i32;
            for dy in (init_dy2 - search_r)..=(init_dy2 + search_r) {
                for dx in (init_dx2 - search_r)..=(init_dx2 + search_r) {
                    let bx0 = ax as i32 + dx;
                    let by0 = ay as i32 + dy;
                    if bx0 < patch_r as i32
                        || bx0 + patch_r as i32 >= w2 as i32
                        || by0 < patch_r as i32
                        || by0 + patch_r as i32 >= h2 as i32
                    {
                        continue;
                    }
                    let mut sad = 0u32;
                    let mut cnt = 0u32;
                    for oy in -(patch_r as i32)..=(patch_r as i32) {
                        let ra = ((ay as i32 + oy) as usize) * w2;
                        let rb = ((by0 + oy) as usize) * w2;
                        for ox in -(patch_r as i32)..=(patch_r as i32) {
                            let axp = (ax as i32 + ox) as usize;
                            let bxp = (bx0 + ox) as usize;
                            sad += u32::from(a2[ra + axp].abs_diff(b2[rb + bxp]));
                            cnt += 1;
                        }
                    }
                    let m = sad as f32 / cnt.max(1) as f32;
                    if m < best_sad {
                        best_sad = m;
                        best_mx = dx;
                        best_my = dy;
                    }
                }
            }
            if best_sad < 22.0 {
                anchors.push((
                    ax as f32 - cx,
                    ay as f32 - cy,
                    (ax as i32 + best_mx) as f32 - cx,
                    (ay as i32 + best_my) as f32 - cy,
                ));
            }
        }
    }

    if anchors.len() < 4 {
        return None;
    }

    let mut best_inliers = 0usize;
    let mut best_model = (0.0f32, 0.0f32, 1.0f32, 0.0f32);
    for i in 0..anchors.len() {
        for j in (i + 1)..anchors.len() {
            let (x1, y1, u1, v1) = anchors[i];
            let (x2, y2, u2, v2) = anchors[j];
            let dx = x2 - x1;
            let dy = y2 - y1;
            let d2 = dx * dx + dy * dy;
            if d2 < 80.0 {
                continue;
            }
            let du = u2 - u1;
            let dv = v2 - v1;
            let a_cos = (dx * du + dy * dv) / d2;
            let b_sin = (dx * dv - dy * du) / d2;
            let sc = (a_cos * a_cos + b_sin * b_sin).sqrt();
            if !(0.85..=1.18).contains(&sc) {
                continue;
            }
            let tx = u1 - (a_cos * x1 - b_sin * y1);
            let ty = v1 - (b_sin * x1 + a_cos * y1);

            let mut inliers = 0usize;
            for &(ax, ay, ux, uy) in &anchors {
                let px = a_cos * ax - b_sin * ay + tx;
                let py = b_sin * ax + a_cos * ay + ty;
                if (px - ux).hypot(py - uy) <= 2.2 {
                    inliers += 1;
                }
            }
            if inliers > best_inliers {
                best_inliers = inliers;
                best_model = (tx, ty, a_cos, b_sin);
            }
        }
    }

    if best_inliers < 4 {
        return None;
    }

    // Check similarity residual median across distributed grid on a2/b2.
    let (tx, ty, a_cos, b_sin) = best_model;
    let warped_res = warp_similarity_absdiff(a2, b2, w2, h2, tx, ty, a_cos, b_sin);
    let mut tile_means = Vec::new();
    let gw = (w2 / 4).max(4);
    let gh = (h2 / 4).max(4);
    for gy in 0..4 {
        for gx in 0..4 {
            let mut s = 0.0f32;
            let mut c = 0.0f32;
            for y in (gy * gh)..((gy + 1) * gh).min(h2) {
                for x in (gx * gw)..((gx + 1) * gw).min(w2) {
                    s += warped_res[y * w2 + x];
                    c += 1.0;
                }
            }
            tile_means.push(s / c.max(1.0));
        }
    }
    tile_means.sort_by(f32::total_cmp);
    let bg_sim = (tile_means[3] + tile_means[4] + tile_means[5]) / 3.0;
    Some((tx, ty, a_cos, b_sin, bg_sim))
}

#[allow(clippy::too_many_arguments)]
fn warp_similarity_absdiff(
    a: &[u8],
    b: &[u8],
    w: usize,
    h: usize,
    tx: f32,
    ty: f32,
    a_cos: f32,
    b_sin: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let wf = (w - 2) as f32;
    let hf = (h - 2) as f32;

    for y in 0..h {
        let dy_c = y as f32 - cy;
        let base_x = -b_sin * dy_c + tx + cx;
        let base_y = a_cos * dy_c + ty + cy;
        let row_a = y * w;
        for x in 0..w {
            let dx_c = x as f32 - cx;
            let fx = a_cos * dx_c + base_x;
            let fy = b_sin * dx_c + base_y;
            if fx >= 0.0 && fx < wf && fy >= 0.0 && fy < hf {
                let x0 = fx as usize;
                let y0 = fy as usize;
                let wx = fx - x0 as f32;
                let wy = fy - y0 as f32;
                let r0 = y0 * w + x0;
                let r1 = r0 + w;
                let v = f32::from(b[r0]) * (1.0 - wx) * (1.0 - wy)
                    + f32::from(b[r0 + 1]) * wx * (1.0 - wy)
                    + f32::from(b[r1]) * (1.0 - wx) * wy
                    + f32::from(b[r1 + 1]) * wx * wy;
                out[row_a + x] = (f32::from(a[row_a + x]) - v).abs();
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug)]
struct FlowTile {
    vx: f32,
    vy: f32,
    energy: f32,
    active: bool,
}

fn compute_tiled_flow(
    frames: &[&[u8]],
    transforms: &[PairTransform],
    w: usize,
    h: usize,
    pairs_to_use: usize,
) -> (Vec<FlowTile>, usize, usize, usize, usize) {
    let tw = 16usize.min(w);
    let th = 16usize.min(h);
    let tcols = (w / tw).max(1);
    let trows = (h / th).max(1);
    let n_tiles = tcols * trows;
    let mut sum_vx = vec![0.0f32; n_tiles];
    let mut sum_vy = vec![0.0f32; n_tiles];
    let mut sum_energy = vec![0.0f32; n_tiles];
    let mut active_cnt = vec![0usize; n_tiles];

    // Search relative velocity around global motion at 0.5x pyramid for speed (~10ms on 720p).
    let pairs = pairs_to_use.clamp(1, transforms.len());
    let search_r2 = 6i32;

    for p in 0..pairs {
        let a = frames[p];
        let b = frames[p + 1];
        let tr = &transforms[p];
        let gdx = tr.dx.round() as i32;
        let gdy = tr.dy.round() as i32;

        let (a2, w2, h2) = downsample_2x(a, w, h);
        let (b2, _, _) = downsample_2x(b, w, h);
        let gdx2 = (tr.dx * 0.5).round() as i32;
        let gdy2 = (tr.dy * 0.5).round() as i32;

        for ty in 0..trows {
            let y0 = ty * th;
            let y1 = (y0 + th).min(h);
            for tx in 0..tcols {
                let x0 = tx * tw;
                let x1 = (x0 + tw).min(w);

                // Compute global-compensated energy inside this tile at stride 2.
                let mut e_sum = 0u32;
                let mut e_cnt = 0u32;
                let mut min_l = 255u8;
                let mut max_l = 0u8;
                for y in (y0..y1).step_by(2) {
                    let by = y as i32 + gdy;
                    for x in (x0..x1).step_by(2) {
                        let va = a[y * w + x];
                        min_l = min_l.min(va);
                        max_l = max_l.max(va);
                        let bx = x as i32 + gdx;
                        if bx >= 0 && bx < w as i32 && by >= 0 && by < h as i32 {
                            e_sum += u32::from(va.abs_diff(b[by as usize * w + bx as usize]));
                            e_cnt += 1;
                        }
                    }
                }
                let mean_e = if e_cnt > 0 {
                    e_sum as f32 / e_cnt as f32
                } else {
                    0.0
                };
                let tidx = ty * tcols + tx;
                sum_energy[tidx] += mean_e;

                // Only run block matching on active foreground tiles with texture.
                if mean_e < 11.0 || (max_l - min_l) < 18 {
                    continue;
                }

                let ax0 = x0 / 2;
                let ax1 = (x1 / 2).max(ax0 + 2).min(w2);
                let ay0 = y0 / 2;
                let ay1 = (y1 / 2).max(ay0 + 2).min(h2);

                let mut best_sad = f32::MAX;
                let mut best_vx2 = 0i32;
                let mut best_vy2 = 0i32;
                for rvy in -search_r2..=search_r2 {
                    for rvx in -search_r2..=search_r2 {
                        let mut sad = 0u32;
                        let mut cnt = 0u32;
                        for y in ay0..ay1 {
                            let by = y as i32 + gdy2 + rvy;
                            if by < 0 || by >= h2 as i32 {
                                continue;
                            }
                            let ra = y * w2;
                            let rb = by as usize * w2;
                            for x in ax0..ax1 {
                                let bx = x as i32 + gdx2 + rvx;
                                if bx >= 0 && bx < w2 as i32 {
                                    sad += u32::from(a2[ra + x].abs_diff(b2[rb + bx as usize]));
                                    cnt += 1;
                                }
                            }
                        }
                        if cnt >= 16 {
                            let m = sad as f32 / cnt as f32;
                            if m < best_sad {
                                best_sad = m;
                                best_vx2 = rvx;
                                best_vy2 = rvy;
                            }
                        }
                    }
                }

                // Refine relative velocity at 1x around (2*best_vx2, 2*best_vy2).
                let mut best1_sad = f32::MAX;
                let mut best_rvx = best_vx2 * 2;
                let mut best_rvy = best_vy2 * 2;
                for rvy in (best_vy2 * 2 - 1)..=(best_vy2 * 2 + 1) {
                    for rvx in (best_vx2 * 2 - 1)..=(best_vx2 * 2 + 1) {
                        let mut sad = 0u32;
                        let mut cnt = 0u32;
                        for y in (y0..y1).step_by(2) {
                            let by = y as i32 + gdy + rvy;
                            if by < 0 || by >= h as i32 {
                                continue;
                            }
                            let ra = y * w;
                            let rb = by as usize * w;
                            for x in (x0..x1).step_by(2) {
                                let bx = x as i32 + gdx + rvx;
                                if bx >= 0 && bx < w as i32 {
                                    sad += u32::from(a[ra + x].abs_diff(b[rb + bx as usize]));
                                    cnt += 1;
                                }
                            }
                        }
                        if cnt >= 12 {
                            let m = sad as f32 / cnt as f32;
                            if m < best1_sad {
                                best1_sad = m;
                                best_rvx = rvx;
                                best_rvy = rvy;
                            }
                        }
                    }
                }

                if best1_sad < mean_e * 0.45 && best1_sad <= 22.0 {
                    sum_vx[tidx] += best_rvx as f32;
                    sum_vy[tidx] += best_rvy as f32;
                    active_cnt[tidx] += 1;
                }
            }
        }
    }

    let min_consistent = (pairs / 2).max(1);
    let mut tiles = Vec::with_capacity(n_tiles);
    for i in 0..n_tiles {
        let e = sum_energy[i] / pairs as f32;
        if active_cnt[i] >= min_consistent {
            let c = active_cnt[i] as f32;
            tiles.push(FlowTile {
                vx: sum_vx[i] / c,
                vy: sum_vy[i] / c,
                energy: e,
                active: true,
            });
        } else {
            tiles.push(FlowTile {
                vx: 0.0,
                vy: 0.0,
                energy: e,
                active: false,
            });
        }
    }
    (tiles, tw, th, tcols, trows)
}

#[allow(clippy::too_many_arguments)]
fn cluster_motion_layers(
    frames: &[&[u8]],
    transforms: &[PairTransform],
    tiles: &[FlowTile],
    w: usize,
    h: usize,
    tw: usize,
    th: usize,
    tcols: usize,
    bg_clean: &GrayImage,
    bg_raw: &GrayImage,
    pairs_to_use: usize,
) -> Vec<MotionLayer> {
    let total_tiles = tiles.len().max(1);
    let active: Vec<(usize, FlowTile)> = tiles
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, t)| t.active && (t.vx.abs() >= 1.5 || t.vy.abs() >= 1.5))
        .collect();

    if active.is_empty() {
        return Vec::new();
    }

    // Histogram quantization (bucket size 3px) to discover distinct relative velocity clusters.
    let mut buckets: BTreeMap<(i32, i32), Vec<(f32, f32)>> = BTreeMap::new();
    for &(_, t) in &active {
        let bx = (t.vx / 3.0).round() as i32;
        let by = (t.vy / 3.0).round() as i32;
        buckets.entry((bx, by)).or_default().push((t.vx, t.vy));
    }

    let mut ranked: Vec<(usize, f32, f32)> = buckets
        .into_values()
        .map(|pts| {
            let n = pts.len();
            let mx = pts.iter().map(|p| p.0).sum::<f32>() / n as f32;
            let my = pts.iter().map(|p| p.1).sum::<f32>() / n as f32;
            (n, mx, my)
        })
        .collect();
    ranked.sort_by_key(|a| std::cmp::Reverse(a.0));

    let min_cluster_tiles = if total_tiles >= 64 { 3 } else { 2 };
    let mut centers: Vec<(f32, f32, usize)> = Vec::new();
    for (cnt, mx, my) in ranked {
        if cnt < min_cluster_tiles {
            continue;
        }
        let distinct = centers
            .iter()
            .all(|&(cx, cy, _)| (cx - mx).hypot(cy - my) >= 3.0);
        if distinct {
            centers.push((mx, my, cnt));
        }
        if centers.len() >= 3 {
            break;
        }
    }

    // Background layer summary + up to 3 clustered foreground layers.
    let gdx =
        transforms.iter().map(|t| f64::from(t.dx)).sum::<f64>() / transforms.len().max(1) as f64;
    let gdy =
        transforms.iter().map(|t| f64::from(t.dy)).sum::<f64>() / transforms.len().max(1) as f64;
    let gang = transforms
        .iter()
        .map(|t| f64::from(t.angle_deg))
        .sum::<f64>()
        / transforms.len().max(1) as f64;
    let gsc =
        transforms.iter().map(|t| f64::from(t.scale)).sum::<f64>() / transforms.len().max(1) as f64;
    let fg_area: f64 = active.len() as f64 / total_tiles as f64;

    let mut layers = vec![MotionLayer {
        meta: LayerMeta {
            label: "background".to_string(),
            vx: round4(gdx),
            vy: round4(gdy),
            angle_deg: round4(gang),
            scale: round4(gsc),
            area_frac: round4((1.0 - fg_area).clamp(0.0, 1.0)),
            is_background: true,
        },
        mask: bg_clean.clone(),
        raw_residual: bg_raw.clone(),
    }];

    // Isolate each velocity cluster at 1px sharpness by contrasting bg residual vs cluster-velocity residual.
    let sz = w * h;
    let pairs = pairs_to_use.clamp(1, transforms.len());
    for (c_idx, &(rvx, rvy, cnt)) in centers.iter().enumerate() {
        let mut vote_map = vec![0.0f64; sz];
        for p in 0..pairs {
            let a = frames[p];
            let b = frames[p + 1];
            let tr = &transforms[p];
            let bg_dx = tr.dx.round() as i32;
            let bg_dy = tr.dy.round() as i32;
            let cl_dx = (tr.dx + rvx).round() as i32;
            let cl_dy = (tr.dy + rvy).round() as i32;
            for y in 0..h {
                let by_bg = y as i32 + bg_dy;
                let by_cl = y as i32 + cl_dy;
                if by_bg < 0 || by_bg >= h as i32 || by_cl < 0 || by_cl >= h as i32 {
                    continue;
                }
                let ra = y * w;
                let r_bg = by_bg as usize * w;
                let r_cl = by_cl as usize * w;
                for x in 0..w {
                    let bx_bg = x as i32 + bg_dx;
                    let bx_cl = x as i32 + cl_dx;
                    if bx_bg < 0 || bx_bg >= w as i32 || bx_cl < 0 || bx_cl >= w as i32 {
                        continue;
                    }
                    let va = a[ra + x];
                    let e_bg = f64::from(va.abs_diff(b[r_bg + bx_bg as usize]));
                    let e_cl = f64::from(va.abs_diff(b[r_cl + bx_cl as usize]));
                    // Pixel belongs to this cluster if its velocity matches far better than background velocity.
                    let gain = (e_bg - e_cl).max(0.0);
                    vote_map[ra + x] += gain / pairs as f64;
                }
            }
        }

        let clean = build_clean_mask(&vote_map, w, h);
        let raw_img = stretch_f64_to_luma(w, h, &vote_map, 0.02, 0.995, false);

        // Constrain area metadata from tile assignment + smooth mask coverage.
        let tile_cnt = tiles
            .iter()
            .filter(|t| t.active && (t.vx - rvx).hypot(t.vy - rvy) < 3.5)
            .count()
            .max(cnt);
        let area_frac = tile_cnt as f64 / total_tiles as f64;
        if area_frac < 0.005 {
            continue;
        }
        let _ = (tw, th, tcols);

        layers.push(MotionLayer {
            meta: LayerMeta {
                label: format!("layer-{}", c_idx + 1),
                vx: round4(f64::from(rvx)),
                vy: round4(f64::from(rvy)),
                angle_deg: 0.0,
                scale: 1.0,
                area_frac: round4(area_frac),
                is_background: false,
            },
            mask: clean,
            raw_residual: raw_img,
        });
    }

    layers
}

fn render_flow_rgb(
    tiles: &[FlowTile],
    w: usize,
    h: usize,
    tw: usize,
    th: usize,
    tcols: usize,
    trows: usize,
) -> RgbImage {
    let mut img = RgbImage::from_pixel(w as u32, h as u32, Rgb([10, 14, 22]));
    for ty in 0..trows {
        let y0 = ty * th;
        let y1 = (y0 + th).min(h);
        for tx in 0..tcols {
            let t = tiles[ty * tcols + tx];
            let x0 = tx * tw;
            let x1 = (x0 + tw).min(w);
            let rgb = if t.active {
                let ang = t.vy.atan2(t.vx);
                let hue = ((ang + std::f32::consts::PI) / (2.0 * std::f32::consts::PI)) * 6.0;
                let mag = (t.vx.hypot(t.vy) / 8.0).clamp(0.25, 1.0);
                hsv_sector_to_rgb(hue, 0.9, mag)
            } else {
                let e = (t.energy * 1.4).clamp(8.0, 90.0) as u8;
                Rgb([e / 3, e / 2, e])
            };
            for y in y0..y1 {
                for x in x0..x1 {
                    img.put_pixel(x as u32, y as u32, rgb);
                }
            }
        }
    }
    img
}

fn hsv_sector_to_rgb(h6: f32, s: f32, v: f32) -> Rgb<u8> {
    let h_mod = h6.rem_euclid(6.0);
    let c = v * s;
    let x = c * (1.0 - (h_mod.rem_euclid(2.0) - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match h_mod as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    Rgb([
        ((r + m) * 255.0).round() as u8,
        ((g + m) * 255.0).round() as u8,
        ((b + m) * 255.0).round() as u8,
    ])
}

/// Fills single-pixel noise holes via gentle spatial smooth + morphological close (`3x3` max -> min).
pub fn build_clean_mask(vals: &[f64], w: usize, h: usize) -> GrayImage {
    if vals.len() != w * h || w < 4 || h < 4 {
        return GrayImage::new(w as u32, h as u32);
    }
    // 3x3 smoothing turns sparse dot edges inside text masks into uniform glowing glyphs.
    let blurred = box_blur_f64(vals, w, h, 1);
    let stretched = stretch_f64_to_luma(w, h, &blurred, 0.02, 0.992, false);
    let closed = morph_close_3x3(stretched.as_raw(), w, h);
    ImageBuffer::from_raw(w as u32, h as u32, closed).unwrap_or(stretched)
}

fn morph_close_3x3(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut dil = vec![0u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut m = 0u8;
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    m = m.max(src[yy * w + xx]);
                }
            }
            dil[y * w + x] = m;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut m = 255u8;
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    m = m.min(dil[yy * w + xx]);
                }
            }
            out[y * w + x] = m;
        }
    }
    out
}

fn mask_centroid_drift(a: &[f64], b: &[f64], w: usize, h: usize) -> f64 {
    let centroid = |buf: &[f64]| -> Option<(f64, f64)> {
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sw = 0.0;
        for y in 0..h {
            for x in 0..w {
                let v = buf[y * w + x];
                if v > 25.0 {
                    sx += x as f64 * v;
                    sy += y as f64 * v;
                    sw += v;
                }
            }
        }
        (sw > 100.0).then_some((sx / sw, sy / sw))
    };
    match (centroid(a), centroid(b)) {
        (Some((x1, y1)), Some((x2, y2))) => (x1 - x2).hypot(y1 - y2),
        _ => 0.0,
    }
}

fn measure_mask_geometry(mask: &GrayImage, w: usize, h: usize) -> ([f64; 4], f64, f64) {
    let raw = mask.as_raw();
    if raw.is_empty() {
        return ([0.0, 0.0, 1.0, 1.0], 0.0, 0.0);
    }
    let cols = 16usize.min(w).max(1);
    let rows = 16usize.min(h).max(1);
    let tw = (w / cols).max(1);
    let th = (h / rows).max(1);
    let mut tile_means = Vec::with_capacity(cols * rows);
    let mut x0 = w;
    let mut y0 = h;
    let mut x1 = 0usize;
    let mut y1 = 0usize;
    let mut bright_px = 0usize;

    for ty in 0..rows {
        let py0 = ty * th;
        let py1 = (py0 + th).min(h);
        for tx in 0..cols {
            let px0 = tx * tw;
            let px1 = (px0 + tw).min(w);
            let mut sum = 0.0f64;
            let mut cnt = 0.0f64;
            let mut hits = 0usize;
            for y in py0..py1 {
                for x in px0..px1 {
                    let v = raw[y * w + x];
                    sum += f64::from(v);
                    cnt += 1.0;
                    if v >= 95 {
                        hits += 1;
                        bright_px += 1;
                    }
                }
            }
            let mu = sum / cnt.max(1.0);
            tile_means.push(mu);
            if mu >= 45.0 && hits as f64 / cnt.max(1.0) >= 0.08 {
                x0 = x0.min(px0);
                y0 = y0.min(py0);
                x1 = x1.max(px1);
                y1 = y1.max(py1);
            }
        }
    }

    let mu_all = tile_means.iter().sum::<f64>() / tile_means.len().max(1) as f64;
    let std_all = (tile_means
        .iter()
        .map(|&v| (v - mu_all) * (v - mu_all))
        .sum::<f64>()
        / tile_means.len().max(1) as f64)
        .sqrt();
    let contrast = (std_all / 65.0).clamp(0.0, 1.0);
    let area_frac = bright_px as f64 / (w * h).max(1) as f64;

    let roi = if x1 > x0 && y1 > y0 {
        [
            round4(x0 as f64 / w as f64),
            round4(y0 as f64 / h as f64),
            round4((x1 - x0) as f64 / w as f64),
            round4((y1 - y0) as f64 / h as f64),
        ]
    } else {
        [0.0, 0.0, 1.0, 1.0]
    };

    (roi, area_frac, contrast)
}

fn stretch_f64_to_luma(
    w: usize,
    h: usize,
    vals: &[f64],
    low_q: f64,
    high_q: f64,
    invert: bool,
) -> GrayImage {
    crate::temporal::stretch_map_to_luma(w as u32, h as u32, vals, low_q, high_q, Some(invert))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_dot(seed: u64) -> u8 {
        let mut x = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51afd7ed558ccd);
        if (x & 1) == 0 { 245 } else { 15 }
    }

    #[test]
    fn cancels_vertical_and_variable_scroll_and_isolates_kinetic_foreground() {
        let w = 160usize;
        let h = 160usize;
        let mut tex_bg = vec![0u8; w * h];
        let mut tex_fg = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                tex_bg[y * w + x] = rand_dot((y * w + x) as u64 + 17);
                tex_fg[y * w + x] = rand_dot((y * w + x) as u64 + 99991);
            }
        }

        // Variable cadence (`f[t+1][y - step] == f[t][y]`, so mean `dy = -2.8`).
        let bg_shifts = [0isize, 3, 5, 9, 11, 14];
        let mut bufs: Vec<Vec<u8>> = Vec::new();
        for &sy in &bg_shifts {
            let fy = -sy;
            let mut f = vec![0u8; w * h];
            for y in 0..h {
                for x in 0..w {
                    let in_fg = (48..112).contains(&y) && (36..124).contains(&x);
                    if in_fg {
                        let yy = (y as isize + fy).rem_euclid(h as isize) as usize;
                        f[y * w + x] = tex_fg[yy * w + x];
                    } else {
                        let yy = (y as isize + sy).rem_euclid(h as isize) as usize;
                        f[y * w + x] = tex_bg[yy * w + x];
                    }
                }
            }
            bufs.push(f);
        }

        let refs: Vec<&[u8]> = bufs.iter().map(|v| v.as_slice()).collect();
        let res = analyze_frame_sequence(&refs, w, h).expect("motion analysis");
        assert!(
            (res.global_dy + 2.8).abs() <= 0.6,
            "got global_dy={}",
            res.global_dy
        );
        assert!(
            res.bg_diff_comp < 6.0,
            "expected bg diff near 0, got {}",
            res.bg_diff_comp
        );
        assert!(
            res.kinetic_score > 0.35,
            "expected kinetic_score > 0.35, got {}",
            res.kinetic_score
        );
        // Center mask should be bright while outer background corner stays near black.
        assert!(res.bg_comp_clean.get_pixel(80, 80)[0] > 160);
        assert!(res.bg_comp_clean.get_pixel(12, 12)[0] < 30);
    }

    #[test]
    fn clusters_two_distinct_foreground_speeds() {
        let w = 160usize;
        let h = 160usize;
        let mut tex = vec![0u8; w * h];
        for (i, px) in tex.iter_mut().enumerate() {
            *px = rand_dot(i as u64 + 77);
        }
        // Background static; Layer A moves +5 horizontally; Layer B moves -5 vertically.
        let mut bufs: Vec<Vec<u8>> = Vec::new();
        for t in 0..5isize {
            let mut f = tex.clone();
            for y in 24..64 {
                for x in 24..72 {
                    let sx = (x as isize + t * 5).rem_euclid(w as isize) as usize;
                    f[y * w + x] = tex[y * w + sx];
                }
            }
            for y in 96..136 {
                for x in 80..128 {
                    let sy = (y as isize - t * 5).rem_euclid(h as isize) as usize;
                    f[y * w + x] = tex[sy * w + x];
                }
            }
            bufs.push(f);
        }
        let refs: Vec<&[u8]> = bufs.iter().map(|v| v.as_slice()).collect();
        let res = analyze_frame_sequence(&refs, w, h).expect("multi-speed analysis");
        assert!(
            res.layers.iter().filter(|l| !l.meta.is_background).count() >= 2,
            "expected >= 2 foreground velocity layers, got {:?}",
            res.layers.iter().map(|l| &l.meta).collect::<Vec<_>>()
        );
    }

    #[test]
    fn handles_rotation_similarity_compensation() {
        let w = 160usize;
        let h = 160usize;
        // Structured wave/ring background rotated by 5.0 deg/frame with flickering center box.
        let sample_bg = |x: f32, y: f32| -> u8 {
            let gx = (x * 0.22).sin() + (y * 0.17).cos();
            let gy = (x * 0.11 - y * 0.19).sin() * 0.8;
            let r = (x - 80.0).hypot(y - 80.0);
            let ring = (r * 0.35).cos();
            let v = (gx + gy + ring) * 0.33;
            (128.0 + v * 115.0).clamp(15.0, 240.0) as u8
        };
        let mut bufs: Vec<Vec<u8>> = Vec::new();
        let cx = w as f32 * 0.5;
        let cy = h as f32 * 0.5;
        for t in 0..4usize {
            let theta = (t as f32) * 5.0_f32.to_radians();
            let ct = theta.cos();
            let st = theta.sin();
            let mut f = vec![0u8; w * h];
            for y in 0..h {
                for x in 0..w {
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    let in_box = (60..100).contains(&y) && (60..100).contains(&x);
                    if in_box {
                        f[y * w + x] = rand_dot((y * w + x) as u64 ^ (t as u64 * 991));
                    } else {
                        let rx = ct * dx - st * dy + cx;
                        let ry = st * dx + ct * dy + cy;
                        f[y * w + x] = sample_bg(rx, ry);
                    }
                }
            }
            bufs.push(f);
        }
        let refs: Vec<&[u8]> = bufs.iter().map(|v| v.as_slice()).collect();
        let res = analyze_frame_sequence(&refs, w, h).expect("similarity analysis");
        assert!(
            res.used_similarity,
            "expected similarity solver to activate on rotation"
        );
        assert!(
            res.angle_deg.abs() >= 3.0,
            "expected ~5.0 deg rotation, got {}",
            res.angle_deg
        );
        assert!(res.bg_comp_clean.get_pixel(80, 80)[0] > 140);
    }
}
