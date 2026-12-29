use thiserror::Error;

/// Crate-wide result type for `vdr`.
pub type Result<T> = std::result::Result<T, VdrError>;

/// Structured errors returned by the `vdr` core engine and CLI.
#[derive(Debug, Error)]
pub enum VdrError {
    #[error("required tool '{tool}' was not found.\nInstall hint: {install_hint}")]
    MissingTool { tool: String, install_hint: String },

    #[error("'{tool}' failed (exit {code:?}): {stderr}")]
    ToolFailed {
        tool: String,
        code: Option<i32>,
        stderr: String,
    },

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("invalid ROI specification: {0}")]
    InvalidRoi(String),

    #[error("cache error: {0}")]
    Cache(String),

    #[error("whisper transcription error: {0}")]
    Whisper(String),

    #[error("OCR hook error: {0}")]
    Ocr(String),

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error(transparent)]
    Json(#[from] serde_json::Error),

    #[error(transparent)]
    Image(#[from] image::ImageError),
}

/// Returns an OS-appropriate installation hint for a missing external tool.
pub fn install_hint_for(tool: &str) -> String {
    match tool {
        "ffmpeg" | "ffprobe" => {
            if cfg!(target_os = "windows") {
                "winget install Gyan.FFmpeg (or pass --ffmpeg-path <exe>)".to_string()
            } else if cfg!(target_os = "macos") {
                "brew install ffmpeg (or pass --ffmpeg-path <bin>)".to_string()
            } else {
                "sudo apt install ffmpeg (or your distro's package manager / --ffmpeg-path)"
                    .to_string()
            }
        }
        "yt-dlp" => {
            if cfg!(target_os = "windows") {
                "winget install yt-dlp.yt-dlp".to_string()
            } else if cfg!(target_os = "macos") {
                "brew install yt-dlp".to_string()
            } else {
                "pipx install yt-dlp (or install yt-dlp via package manager)".to_string()
            }
        }
        _ => format!("install '{tool}' and ensure it is on PATH"),
    }
}
