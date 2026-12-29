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
struct FfprobeStream {
    codec_type: Option<String>,
    codec_name: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    r_frame_rate: Option<String>,
    avg_frame_rate: Option<String>,
    duration: Option<String>,
}

#[derive(Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
}

/// Probes container duration, video resolution, FPS, codec, and audio presence via `ffprobe`.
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
        .output()?;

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

    Ok(VideoMeta {
        duration_sec,
        width: video_stream.width.unwrap_or(0),
        height: video_stream.height.unwrap_or(0),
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

/// Streaming reader yielding fixed-size `width * height` 8-bit grayscale frames from FFmpeg.
pub struct GrayFrameReader {
    child: Child,
    stdout: BufReader<ChildStdout>,
    frame_bytes: usize,
    finished: bool,
}

impl GrayFrameReader {
    /// Spawns FFmpeg to emit downscaled grayscale rawvideo frames at `sample_fps`.
    pub fn open(
        tools: &ToolPaths,
        input: &Path,
        sample_fps: f64,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let vf = format!("fps={sample_fps},scale={width}:{height}:flags=area,format=gray");
        let mut child = Command::new(&tools.ffmpeg)
            .args(["-v", "error", "-nostdin", "-i"])
            .arg(input)
            .args(["-vf", &vf, "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| VdrError::InvalidInput("failed to attach ffmpeg stdout".into()))?;

        Ok(Self {
            child,
            stdout: BufReader::with_capacity((width * height * 2) as usize, stdout),
            frame_bytes: (width * height) as usize,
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

impl Drop for GrayFrameReader {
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
        for pair in self.raw_buf[..sample_count * 2].chunks_exact(2) {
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

/// Fast-seeks to `ts_sec`, optionally crops `roi_px`, enforces `max_dim`, and encodes PNG bytes.
pub fn extract_single_frame_png(
    tools: &ToolPaths,
    input: &Path,
    ts_sec: f64,
    roi_px: Option<PixelRect>,
    max_dim: u32,
) -> Result<EncodedPng> {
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
}
