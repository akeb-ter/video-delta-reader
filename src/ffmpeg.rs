use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};

use image::imageops::FilterType;
use image::{DynamicImage, ImageFormat};
use serde::{Deserialize, Serialize};

use crate::config::PixelRect;
use crate::error::{Result, VdrError, install_hint_for};

/// Discovered `ffmpeg` and `ffprobe` executable paths.
#[derive(Clone, Debug)]
pub struct ToolPaths {
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
}

/// Basic container and stream metadata extracted via `ffprobe`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VideoMeta {
    pub duration_sec: f64,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub has_audio: bool,
    pub codec: String,
}

/// Result of `vdr doctor` environment diagnostics.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DoctorReport {
    pub ffmpeg_found: bool,
    pub ffmpeg_version: Option<String>,
    pub ffprobe_found: bool,
    pub ffprobe_version: Option<String>,
    pub yt_dlp_found: bool,
    pub yt_dlp_version: Option<String>,
    pub ocr_backend: Option<String>,
    pub whisper_compiled: bool,
    pub cache_dir: String,
}

/// Encoded PNG output alongside final pixel dimensions.
pub struct EncodedPng {
    pub bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

impl ToolPaths {
    /// Resolves `ffmpeg` and `ffprobe` paths from explicit overrides or `PATH`.
    pub fn discover(
        ffmpeg_override: Option<&Path>,
        ffprobe_override: Option<&Path>,
    ) -> Result<Self> {
        let ffmpeg = resolve_binary("ffmpeg", ffmpeg_override)?;
        let ffprobe = match ffprobe_override {
            Some(p) => verify_override("ffprobe", p)?,
            None => {
                // If an explicit ffmpeg path was given, check for sibling ffprobe first.
                let sibling = ffmpeg.parent().map(|dir| {
                    let name = if cfg!(windows) {
                        "ffprobe.exe"
                    } else {
                        "ffprobe"
                    };
                    dir.join(name)
                });
                if let Some(sib) = sibling.filter(|p| p.is_file()) {
                    sib
                } else {
                    resolve_binary("ffprobe", None)?
                }
            }
        };
        Ok(Self { ffmpeg, ffprobe })
    }
}

fn verify_override(tool: &str, path: &Path) -> Result<PathBuf> {
    if path.is_file() {
        Ok(path.to_path_buf())
    } else {
        Err(VdrError::MissingTool {
            tool: tool.to_string(),
            install_hint: format!("path '{}' does not exist", path.display()),
        })
    }
}

/// Maps a subprocess spawn `io::Error` into an OS-aware `MissingTool` error on `NotFound`.
fn map_spawn_error(tool: &str, err: std::io::Error) -> VdrError {
    if err.kind() == std::io::ErrorKind::NotFound {
        VdrError::MissingTool {
            tool: tool.to_string(),
            install_hint: install_hint_for(tool),
        }
    } else {
        VdrError::Io(err)
    }
}

/// Checks whether a binary exists via `override_path` or on `PATH`.
pub fn resolve_binary(name: &str, override_path: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = override_path {
        return verify_override(name, p);
    }
    if let Some(found) = find_on_path(name) {
        return Ok(found);
    }
    Err(VdrError::MissingTool {
        tool: name.to_string(),
        install_hint: install_hint_for(name),
    })
}

/// Searches `PATH` for `name` (appending `.exe` on Windows when missing).
pub fn find_on_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    let candidates: Vec<String> = if cfg!(windows) && !name.to_ascii_lowercase().ends_with(".exe") {
        vec![format!("{name}.exe"), name.to_string()]
    } else {
        vec![name.to_string()]
    };
    for dir in std::env::split_paths(&path_var) {
        for cand in &candidates {
            let full = dir.join(cand);
            if full.is_file() {
                return Some(full);
            }
        }
    }
    None
}

/// Runs `<tool> -version` and returns the first line if executable.
pub fn probe_version(exe: &Path) -> Option<String> {
    let out = Command::new(exe).arg("-version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines().next().map(|s| s.trim().to_string())
}

/// Checks installed media tools and returns a structured [`DoctorReport`].
pub fn run_doctor(
    ffmpeg_override: Option<&Path>,
    ffprobe_override: Option<&Path>,
    cache_dir: &Path,
) -> DoctorReport {
    let ffmpeg_exe = ffmpeg_override
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| find_on_path("ffmpeg"));
    let ffprobe_exe = ffprobe_override
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| find_on_path("ffprobe"));
    let yt_dlp_exe = find_on_path("yt-dlp");

    let ffmpeg_version = ffmpeg_exe.as_deref().and_then(probe_version);
    let ffprobe_version = ffprobe_exe.as_deref().and_then(probe_version);
    let yt_dlp_version = yt_dlp_exe.as_deref().and_then(|exe| {
        let out = Command::new(exe).arg("--version").output().ok()?;
        if out.status.success() {
            Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
        } else {
            None
        }
    });

    DoctorReport {
        ffmpeg_found: ffmpeg_version.is_some(),
        ffmpeg_version,
        ffprobe_found: ffprobe_version.is_some(),
        ffprobe_version,
        yt_dlp_found: yt_dlp_version.is_some(),
        yt_dlp_version,
        ocr_backend: crate::ocr::detect_ocr_backend().map(str::to_string),
        whisper_compiled: cfg!(feature = "whisper"),
        cache_dir: cache_dir.display().to_string(),
    }
}

#[derive(Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    format: Option<FfprobeFormat>,
}

#[derive(Deserialize)]
struct FfprobeSideData {
    rotation: Option<f64>,
}

#[derive(Deserialize)]
struct FfprobeTags {
    rotate: Option<String>,
}

#[derive(Deserialize)]
struct FfprobeStream {
    codec_type: Option<String>,
    codec_name: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    r_frame_rate: Option<String>,
    avg_frame_rate: Option<String>,
    duration: Option<String>,
    #[serde(default)]
    side_data_list: Vec<FfprobeSideData>,
    tags: Option<FfprobeTags>,
}

#[derive(Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
}

/// Computes effective display `(width, height)` swapping dimensions on `±90°` / `±270°` rotation.
pub fn effective_display_dimensions(
    width: u32,
    height: u32,
    rotation_deg: Option<i32>,
) -> (u32, u32) {
    match rotation_deg {
        Some(deg) if deg.abs() % 180 == 90 => (height, width),
        _ => (width, height),
    }
}

/// Probes container duration, video resolution (display-rotated), FPS, codec, and audio presence via `ffprobe`.
pub fn probe_video(tools: &ToolPaths, input: &Path) -> Result<VideoMeta> {
    let out = Command::new(&tools.ffprobe)
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(input)
        .output()
        .map_err(|e| map_spawn_error("ffprobe", e))?;

    if !out.status.success() {
        return Err(VdrError::ToolFailed {
            tool: "ffprobe".into(),
            code: out.status.code(),
            stderr: String::from_utf8_lossy(&out.stderr).trim().to_string(),
        });
    }

    let parsed: FfprobeOutput = serde_json::from_slice(&out.stdout)?;
    let video_stream = parsed
        .streams
        .iter()
        .find(|s| s.codec_type.as_deref() == Some("video"))
        .ok_or_else(|| VdrError::InvalidInput("no video stream found in file".into()))?;

    let has_audio = parsed
        .streams
        .iter()
        .any(|s| s.codec_type.as_deref() == Some("audio"));

    let duration_sec = parsed
        .format
        .as_ref()
        .and_then(|f| f.duration.as_deref())
        .or(video_stream.duration.as_deref())
        .and_then(|d| d.parse::<f64>().ok())
        .filter(|d| d.is_finite() && *d > 0.0)
        .unwrap_or(0.0);

    let fps = video_stream
        .avg_frame_rate
        .as_deref()
        .and_then(parse_fraction)
        .filter(|f| *f > 0.0)
        .or_else(|| {
            video_stream
                .r_frame_rate
                .as_deref()
                .and_then(parse_fraction)
                .filter(|f| *f > 0.0)
        })
        .unwrap_or(30.0);

    let rotation = video_stream
        .side_data_list
        .iter()
        .find_map(|sd| sd.rotation.map(|r| r.round() as i32))
        .or_else(|| {
            video_stream
                .tags
                .as_ref()
                .and_then(|t| t.rotate.as_deref())
                .and_then(|r| r.trim().parse::<f64>().ok())
                .map(|r| r.round() as i32)
        });
    let (width, height) = effective_display_dimensions(
        video_stream.width.unwrap_or(0),
        video_stream.height.unwrap_or(0),
        rotation,
    );

    Ok(VideoMeta {
        duration_sec,
        width,
        height,
        fps,
        has_audio,
        codec: video_stream
            .codec_name
            .clone()
            .unwrap_or_else(|| "unknown".into()),
    })
}

/// Parses FFmpeg fraction strings like `"30000/1001"` or `"30"`.
pub fn parse_fraction(raw: &str) -> Option<f64> {
    if let Some((num, den)) = raw.split_once('/') {
        let n: f64 = num.trim().parse().ok()?;
        let d: f64 = den.trim().parse().ok()?;
        if d > 0.0 { Some(n / d) } else { None }
    } else {
        raw.trim().parse::<f64>().ok()
    }
}

/// Streaming reader yielding fixed-size 8-bit grayscale (`gray`) or 24-bit RGB (`rgb24`) frames from FFmpeg.
pub struct RawFramePipeReader {
    child: Child,
    stdout: BufReader<ChildStdout>,
    frame_bytes: usize,
    finished: bool,
}

pub type GrayFrameReader = RawFramePipeReader;
pub type RgbFrameReader = RawFramePipeReader;

impl RawFramePipeReader {
    /// Spawns FFmpeg to emit downscaled grayscale rawvideo frames at `sample_fps`.
    pub fn open(
        tools: &ToolPaths,
        input: &Path,
        sample_fps: f64,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        Self::open_pix_fmt(tools, input, sample_fps, width, height, "gray", 1, None)
    }

    /// Spawns FFmpeg to emit downscaled `rgb24` rawvideo frames at `sample_fps` (optionally cropped to `roi_px`).
    pub fn open_rgb24_with_roi(
        tools: &ToolPaths,
        input: &Path,
        sample_fps: f64,
        width: u32,
        height: u32,
        roi_px: Option<crate::config::PixelRect>,
    ) -> Result<Self> {
        Self::open_pix_fmt(tools, input, sample_fps, width, height, "rgb24", 3, roi_px)
    }

    /// Spawns FFmpeg to emit downscaled `rgb24` rawvideo frames at `sample_fps`.
    pub fn open_rgb24(
        tools: &ToolPaths,
        input: &Path,
        sample_fps: f64,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        Self::open_pix_fmt(tools, input, sample_fps, width, height, "rgb24", 3, None)
    }

    /// Spawns FFmpeg to emit native-resolution, native-FPS rawvideo frames for a `[start_sec, start_sec + window_sec]` window.
    #[allow(clippy::too_many_arguments)]
    pub fn open_native_window(
        tools: &ToolPaths,
        input: &Path,
        start_sec: f64,
        window_sec: f64,
        width: u32,
        height: u32,
        roi_px: Option<crate::config::PixelRect>,
        pix_fmt: &str,
    ) -> Result<Self> {
        let channels = match pix_fmt {
            "rgb24" => 3usize,
            _ => 1usize,
        };
        let frame_bytes = (width as usize) * (height as usize) * channels;
        let vf = match roi_px {
            Some(r) => format!("crop={}:{}:{}:{},format={pix_fmt}", r.w, r.h, r.x, r.y),
            None => format!("format={pix_fmt}"),
        };
        let start_str = format!("{start_sec:.3}");
        let win_str = format!("{window_sec:.3}");

        let mut child = Command::new(&tools.ffmpeg)
            .args([
                "-v", "error", "-nostdin", "-ss", &start_str, "-t", &win_str, "-i",
            ])
            .arg(input)
            .args(["-vf", &vf, "-f", "rawvideo", "-pix_fmt", pix_fmt, "pipe:1"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| VdrError::InvalidInput("failed to attach ffmpeg stdout".into()))?;

        Ok(Self {
            child,
            stdout: BufReader::with_capacity(frame_bytes.max(4096) * 2, stdout),
            frame_bytes,
            finished: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn open_pix_fmt(
        tools: &ToolPaths,
        input: &Path,
        sample_fps: f64,
        width: u32,
        height: u32,
        pix_fmt: &str,
        channels: usize,
        roi_px: Option<crate::config::PixelRect>,
    ) -> Result<Self> {
        let vf = match roi_px {
            Some(r) => format!(
                "fps={sample_fps},crop={}:{}:{}:{},scale={width}:{height}:flags=area,format={pix_fmt}",
                r.w, r.h, r.x, r.y
            ),
            None => format!("fps={sample_fps},scale={width}:{height}:flags=area,format={pix_fmt}"),
        };
        let frame_bytes = (width as usize) * (height as usize) * channels;
        let mut child = Command::new(&tools.ffmpeg)
            .args(["-v", "error", "-nostdin", "-i"])
            .arg(input)
            .args(["-vf", &vf, "-f", "rawvideo", "-pix_fmt", pix_fmt, "pipe:1"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| VdrError::InvalidInput("failed to attach ffmpeg stdout".into()))?;

        Ok(Self {
            child,
            stdout: BufReader::with_capacity(frame_bytes * 2, stdout),
            frame_bytes,
            finished: false,
        })
    }

    /// Reads the next frame into `buf` (resizing `buf` to `frame_bytes`). Returns `Ok(false)` on clean EOF.
    pub fn next_frame(&mut self, buf: &mut Vec<u8>) -> Result<bool> {
        if self.finished {
            return Ok(false);
        }
        buf.resize(self.frame_bytes, 0);
        let mut filled = 0;
        while filled < self.frame_bytes {
            let n = self.stdout.read(&mut buf[filled..])?;
            if n == 0 {
                self.finished = true;
                if filled == 0 {
                    self.wait_checked()?;
                    return Ok(false);
                }
                // Partial trailing frame -> stop cleanly after checking status.
                self.wait_checked()?;
                return Ok(false);
            }
            filled += n;
        }
        Ok(true)
    }

    fn wait_checked(&mut self) -> Result<()> {
        let status = self.child.wait()?;
        if !status.success() {
            let mut stderr = String::new();
            if let Some(mut err) = self.child.stderr.take() {
                let _ = err.read_to_string(&mut stderr);
            }
            return Err(VdrError::ToolFailed {
                tool: "ffmpeg".into(),
                code: status.code(),
                stderr: stderr.trim().to_string(),
            });
        }
        Ok(())
    }
}

impl Drop for RawFramePipeReader {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// Streaming reader yielding 16 kHz mono signed 16-bit PCM samples from FFmpeg.
pub struct PcmReader {
    child: Child,
    stdout: BufReader<ChildStdout>,
    raw_buf: Vec<u8>,
    finished: bool,
}

impl PcmReader {
    /// Spawns FFmpeg to decode the audio track as 16 kHz mono `s16le` PCM.
    pub fn open(tools: &ToolPaths, input: &Path) -> Result<Self> {
        let mut child = Command::new(&tools.ffmpeg)
            .args(["-v", "error", "-nostdin", "-i"])
            .arg(input)
            .args([
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "s16le",
                "-acodec",
                "pcm_s16le",
                "pipe:1",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| VdrError::InvalidInput("failed to attach ffmpeg pcm stdout".into()))?;

        Ok(Self {
            child,
            stdout: BufReader::with_capacity(32_768, stdout),
            raw_buf: Vec::new(),
            finished: false,
        })
    }

    /// Reads up to `max_samples` `i16` samples into `out`. Returns `Ok(false)` on EOF.
    pub fn read_chunk(&mut self, max_samples: usize, out: &mut Vec<i16>) -> Result<bool> {
        out.clear();
        if self.finished {
            return Ok(false);
        }
        self.raw_buf.resize(max_samples * 2, 0);
        let mut total = 0;
        while total < self.raw_buf.len() {
            let n = self.stdout.read(&mut self.raw_buf[total..])?;
            if n == 0 {
                self.finished = true;
                break;
            }
            total += n;
        }
        let sample_count = total / 2;
        if sample_count == 0 {
            self.wait_checked()?;
            return Ok(false);
        }
        out.reserve(sample_count);
        for pair in self.raw_buf[..sample_count * 2].as_chunks::<2>().0 {
            out.push(i16::from_le_bytes([pair[0], pair[1]]));
        }
        if self.finished {
            self.wait_checked()?;
        }
        Ok(true)
    }

    fn wait_checked(&mut self) -> Result<()> {
        let status = self.child.wait()?;
        if !status.success() {
            let mut stderr = String::new();
            if let Some(mut err) = self.child.stderr.take() {
                let _ = err.read_to_string(&mut stderr);
            }
            return Err(VdrError::ToolFailed {
                tool: "ffmpeg".into(),
                code: status.code(),
                stderr: stderr.trim().to_string(),
            });
        }
        Ok(())
    }
}

impl Drop for PcmReader {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// Decodes a single frame at `ts_sec` and optionally crops `roi_px`.
pub fn decode_single_frame_image(
    tools: &ToolPaths,
    input: &Path,
    ts_sec: f64,
    roi_px: Option<PixelRect>,
) -> Result<DynamicImage> {
    let raw_png = run_single_frame_ffmpeg(tools, input, ts_sec, true)?;
    let raw_png = if raw_png.is_empty() && ts_sec > 0.05 {
        // Near exact EOF, fast-seek before -i can overshoot; fallback to a tiny step-back.
        run_single_frame_ffmpeg(tools, input, (ts_sec - 0.1).max(0.0), false)?
    } else {
        raw_png
    };

    if raw_png.is_empty() {
        return Err(VdrError::InvalidInput(format!(
            "no frame decoded at timestamp {ts_sec:.3}s"
        )));
    }

    let mut img = image::load_from_memory_with_format(&raw_png, ImageFormat::Png)?;
    if let Some(rect) = roi_px {
        let clamped = rect.clamp_to(img.width(), img.height())?;
        img = img.crop_imm(clamped.x, clamped.y, clamped.w, clamped.h);
    }
    Ok(img)
}

/// Fast-seeks to `ts_sec`, optionally crops `roi_px`, enforces `max_dim`, and encodes PNG bytes.
pub fn extract_single_frame_png(
    tools: &ToolPaths,
    input: &Path,
    ts_sec: f64,
    roi_px: Option<PixelRect>,
    max_dim: u32,
) -> Result<EncodedPng> {
    let img = decode_single_frame_image(tools, input, ts_sec, roi_px)?;
    encode_capped_png(img, max_dim)
}

/// Packs 1–9 `(timestamp_sec, cropped_image)` tiles into a 1×N, 2×N, or 3×3 collage PNG capped at `max_dim`.
pub fn pack_collage_png(tiles: &[(f64, DynamicImage)], max_dim: u32) -> Result<EncodedPng> {
    let labeled: Vec<(String, DynamicImage)> = tiles
        .iter()
        .map(|(ts, im)| (format!("t={ts:.2}s"), im.clone()))
        .collect();
    pack_labeled_collage_png(&labeled, max_dim)
}

/// Packs 1–9 `(label, image)` tiles into a 1×N, 2×N, or 3×3 collage PNG capped at `max_dim`.
pub fn pack_labeled_collage_png(
    tiles: &[(String, DynamicImage)],
    max_dim: u32,
) -> Result<EncodedPng> {
    if tiles.is_empty() {
        return Err(VdrError::InvalidInput(
            "collage requires at least one frame".into(),
        ));
    }

    const GUTTER: u32 = 8;
    const HEADER_H: u32 = 22;
    const PORTRAIT_MAX_HEIGHT: u32 = 768;

    let n = tiles.len() as u32;
    let width_cap = if max_dim > 0 { max_dim } else { 1568 };
    let max_tile_w = tiles.iter().map(|(_, im)| im.width()).max().unwrap_or(512);
    let max_aspect = tiles
        .iter()
        .map(|(_, im)| im.height() as f64 / im.width().max(1) as f64)
        .fold(0.5f64, f64::max);
    let is_portrait_majority = {
        let portrait_cnt = tiles
            .iter()
            .filter(|(_, im)| (im.height() as f64) > (im.width() as f64) * 1.15)
            .count();
        portrait_cnt * 2 > tiles.len()
    };

    // Choose (cols, cell_w) adaptively: keep portrait collages <= 768px tall (1 Gemini tile row)
    // while maximizing per-tile rendered area, and fall back to classic 1/2/3-col grid otherwise.
    let (cols, rows, cell_w) = if is_portrait_majority && n > 1 {
        let mut best: Option<(u32, u32, u32, f64)> = None;
        for c in 1..=n {
            let r = n.div_ceil(c);
            let max_w_for_canvas = width_cap.saturating_sub((c + 1) * GUTTER) / c.max(1);
            let h_overhead = r * HEADER_H + (r + 1) * GUTTER;
            let h_avail = PORTRAIT_MAX_HEIGHT.saturating_sub(h_overhead) / r.max(1);
            let max_w_for_height = ((h_avail as f64 / max_aspect).floor() as u32).max(1);
            let cw = max_tile_w.min(max_w_for_canvas).min(max_w_for_height);
            if cw < 96 {
                continue;
            }
            let est_h = (cw as f64 * max_aspect).round();
            let area = cw as f64 * est_h;
            if best.is_none_or(|b| area > b.3) {
                best = Some((c, r, cw, area));
            }
        }
        if let Some((c, r, cw, _)) = best {
            (c, r, cw)
        } else {
            let c = n;
            let cw = (width_cap.saturating_sub((c + 1) * GUTTER) / c.max(1))
                .min(max_tile_w)
                .max(64);
            (c, 1, cw)
        }
    } else {
        let c = if n <= 2 {
            n
        } else if n <= 4 {
            2
        } else {
            3
        };
        let r = n.div_ceil(c);
        let target_cap = if c >= 3 { 512 } else { 780 };
        (c, r, max_tile_w.min(target_cap))
    };

    let resized: Vec<(&str, image::RgbaImage)> = tiles
        .iter()
        .map(|(label, im)| {
            let rgba = if im.width() > cell_w {
                let new_h = ((im.height() as f64 * cell_w as f64 / im.width() as f64).round()
                    as u32)
                    .max(1);
                image::imageops::resize(im, cell_w, new_h, FilterType::Lanczos3)
            } else {
                im.to_rgba8()
            };
            (label.as_str(), rgba)
        })
        .collect();

    let mut row_heights = vec![0u32; rows as usize];
    for (idx, (_, tile)) in resized.iter().enumerate() {
        let r = idx / cols as usize;
        row_heights[r] = row_heights[r].max(tile.height() + HEADER_H);
    }

    let canvas_w = cols * cell_w + (cols + 1) * GUTTER;
    let canvas_h: u32 = row_heights.iter().sum::<u32>() + (rows + 1) * GUTTER;
    let mut canvas =
        image::RgbaImage::from_pixel(canvas_w, canvas_h, image::Rgba([18, 20, 26, 255]));

    let mut y_cursor = GUTTER;
    for (r, &row_h) in row_heights.iter().enumerate() {
        for c in 0..cols as usize {
            let idx = r * cols as usize + c;
            let Some((label, tile)) = resized.get(idx) else {
                continue;
            };
            let x0 = GUTTER + c as u32 * (cell_w + GUTTER);
            // Draw header bar and badge.
            fill_rect(
                &mut canvas,
                x0,
                y_cursor,
                cell_w,
                HEADER_H,
                [30, 41, 59, 255],
            );
            draw_bitmap_label(
                &mut canvas,
                x0 + 6,
                y_cursor + 4,
                label,
                [248, 250, 252, 255],
            );
            image::imageops::overlay(
                &mut canvas,
                tile,
                i64::from(x0),
                i64::from(y_cursor + HEADER_H),
            );
        }
        y_cursor += row_h + GUTTER;
    }

    encode_capped_png(DynamicImage::ImageRgba8(canvas), max_dim)
}

/// Resizes `img` if its longest edge exceeds `max_dim` (when `> 0`) and encodes PNG bytes.
pub fn encode_capped_png(mut img: DynamicImage, max_dim: u32) -> Result<EncodedPng> {
    if max_dim > 0 {
        let longest = img.width().max(img.height());
        if longest > max_dim {
            let scale = max_dim as f64 / longest as f64;
            let new_w = ((img.width() as f64 * scale).round() as u32).max(1);
            let new_h = ((img.height() as f64 * scale).round() as u32).max(1);
            img = DynamicImage::ImageRgba8(image::imageops::resize(
                &img,
                new_w,
                new_h,
                FilterType::Lanczos3,
            ));
        }
    }

    let width = img.width();
    let height = img.height();
    let mut out = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut out);
    img.write_to(&mut cursor, ImageFormat::Png)?;

    Ok(EncodedPng {
        bytes: out,
        width,
        height,
    })
}

fn fill_rect(img: &mut image::RgbaImage, x0: u32, y0: u32, w: u32, h: u32, color: [u8; 4]) {
    let px = image::Rgba(color);
    let max_x = (x0 + w).min(img.width());
    let max_y = (y0 + h).min(img.height());
    for y in y0..max_y {
        for x in x0..max_x {
            img.put_pixel(x, y, px);
        }
    }
}

fn draw_bitmap_label(img: &mut image::RgbaImage, x0: u32, y0: u32, text: &str, color: [u8; 4]) {
    const SCALE: u32 = 2;
    let px = image::Rgba(color);
    let mut cursor_x = x0;
    for ch in text.chars() {
        let rows = glyph_5x7(ch);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5u32 {
                if (bits >> (4 - rx)) & 1 == 1 {
                    for sy in 0..SCALE {
                        for sx in 0..SCALE {
                            let gx = cursor_x + rx * SCALE + sx;
                            let gy = y0 + ry as u32 * SCALE + sy;
                            if gx < img.width() && gy < img.height() {
                                img.put_pixel(gx, gy, px);
                            }
                        }
                    }
                }
            }
        }
        cursor_x += 6 * SCALE;
    }
}

const fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_lowercase() {
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
        'a' => [
            0b00100, 0b01010, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'b' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'c' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'd' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        'e' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'f' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'g' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110,
        ],
        'h' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'i' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        'j' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100,
        ],
        'k' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'l' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'm' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'n' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        'o' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'p' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'r' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        's' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        't' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'u' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'v' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'w' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001,
        ],
        'x' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        '.' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
        ],
        '=' => [
            0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000,
        ],
        '_' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111,
        ],
        '-' => [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
        '[' => [
            0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110,
        ],
        ']' => [
            0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110,
        ],
        ':' => [
            0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000,
        ],
        _ => [0; 7],
    }
}

fn run_single_frame_ffmpeg(
    tools: &ToolPaths,
    input: &Path,
    ts_sec: f64,
    fast_seek: bool,
) -> Result<Vec<u8>> {
    let ts_str = format!("{ts_sec:.3}");
    let mut cmd = Command::new(&tools.ffmpeg);
    cmd.args(["-v", "error", "-nostdin"]);
    if fast_seek {
        cmd.args(["-ss", &ts_str, "-i"]).arg(input);
    } else {
        cmd.arg("-i").arg(input).args(["-ss", &ts_str]);
    }
    cmd.args([
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "pipe:1",
    ]);

    let out = cmd.output()?;
    if !out.status.success() {
        return Err(VdrError::ToolFailed {
            tool: "ffmpeg".into(),
            code: out.status.code(),
            stderr: String::from_utf8_lossy(&out.stderr).trim().to_string(),
        });
    }
    Ok(out.stdout)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_fractional_fps() {
        let ntsc = parse_fraction("30000/1001").unwrap();
        assert!((ntsc - 29.97002997).abs() < 1e-4);
        assert_eq!(parse_fraction("60"), Some(60.0));
        assert_eq!(parse_fraction("0/0"), None);
    }

    #[test]
    fn rotated_phone_stream_swaps_dimensions() {
        assert_eq!(
            effective_display_dimensions(1920, 1080, Some(-90)),
            (1080, 1920)
        );
        assert_eq!(
            effective_display_dimensions(1920, 1080, Some(270)),
            (1080, 1920)
        );
        assert_eq!(
            effective_display_dimensions(1920, 1080, Some(180)),
            (1920, 1080)
        );
    }
}
