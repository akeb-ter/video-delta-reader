use std::path::Path;
use std::process::Command;

use crate::config::PixelRect;
use crate::error::{Result, VdrError};
use crate::ffmpeg::{ToolPaths, extract_single_frame_png};

const MAX_OCR_SNIPPET_CHARS: usize = 200;

/// Optionally runs an external OCR command (`<ocr_cmd> <frame.png>`) on a settled keyframe.
pub fn extract_ocr_snippet(
    tools: &ToolPaths,
    video_path: &Path,
    ts_sec: f64,
    roi_px: Option<PixelRect>,
    ocr_cmd: &str,
) -> Result<Option<String>> {
    let png = extract_single_frame_png(tools, video_path, ts_sec, roi_px, 1568)?;
    let tmp_dir = std::env::temp_dir();
    let tmp_path = tmp_dir.join(format!("vdr_ocr_{}_{:.3}.png", std::process::id(), ts_sec));
    std::fs::write(&tmp_path, &png.bytes)?;

    let out = Command::new(ocr_cmd).arg(&tmp_path).output();
    let _ = std::fs::remove_file(&tmp_path);

    let out = out.map_err(|e| VdrError::Ocr(format!("failed to launch '{ocr_cmd}': {e}")))?;
    if !out.status.success() {
        return Err(VdrError::Ocr(format!(
            "'{ocr_cmd}' exited with {:?}: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }

    let collapsed = String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if collapsed.is_empty() {
        return Ok(None);
    }

    let truncated: String = collapsed.chars().take(MAX_OCR_SNIPPET_CHARS).collect();
    Ok(Some(truncated))
}
