use std::path::{Path, PathBuf};
use std::process::Command;

use crate::error::{Result, VdrError};
use crate::ffmpeg::resolve_binary;

/// Resolved local media source (either direct file or cached `yt-dlp` download).
#[derive(Clone, Debug)]
pub struct ResolvedSource {
    pub local_path: PathBuf,
    pub subtitle_path: Option<PathBuf>,
    pub display_name: String,
    pub is_remote: bool,
    pub source_id: String,
}

/// Validates and resolves a local path or `http(s)://` URL into a local media file.
pub fn resolve_source(input: &str, cache_dir: &Path) -> Result<ResolvedSource> {
    resolve_source_with_options(input, cache_dir, true)
}

/// Validates and resolves a media source, optionally fetching subtitles for remote URLs.
pub fn resolve_source_with_options(
    input: &str,
    cache_dir: &Path,
    fetch_subs: bool,
) -> Result<ResolvedSource> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(VdrError::InvalidInput(
            "input path/URL cannot be empty".into(),
        ));
    }

    if is_http_url(trimmed) {
        return resolve_remote_url(trimmed, cache_dir, fetch_subs);
    }

    if trimmed.contains("://") {
        return Err(VdrError::InvalidInput(format!(
            "unsupported URI scheme in '{trimmed}'; pass a local file path or an http(s):// URL"
        )));
    }

    let path = PathBuf::from(trimmed);
    if !path.is_file() {
        return Err(VdrError::InvalidInput(format!(
            "video file not found: '{}'",
            path.display()
        )));
    }
    let canonical = path.canonicalize().unwrap_or(path);
    let display_name = canonical
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| trimmed.to_string());
    let source_id = blake3::hash(canonical.to_string_lossy().as_bytes())
        .to_hex()
        .to_string();

    Ok(ResolvedSource {
        local_path: canonical,
        subtitle_path: None,
        display_name,
        is_remote: false,
        source_id,
    })
}

/// Checks whether `input` begins with `http://` or `https://` (case-insensitive).
pub fn is_http_url(input: &str) -> bool {
    let lower = input.to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

fn resolve_remote_url(url: &str, cache_dir: &Path, fetch_subs: bool) -> Result<ResolvedSource> {
    validate_remote_url(url)?;
    let url_hash = blake3::hash(url.as_bytes()).to_hex().to_string();
    let media_dir = cache_dir.join("media");
    std::fs::create_dir_all(&media_dir)?;

    if let Some(existing) = find_cached_media(&media_dir, &url_hash)? {
        let mut subtitle_path = if fetch_subs {
            find_cached_subtitle(&media_dir, &url_hash)?
        } else {
            None
        };
        if fetch_subs && subtitle_path.is_none() {
            subtitle_path = try_fetch_remote_subtitles(&media_dir, &url_hash, url);
        }
        return Ok(ResolvedSource {
            local_path: existing,
            subtitle_path,
            display_name: url.to_string(),
            is_remote: true,
            source_id: url_hash,
        });
    }

    let yt_dlp = resolve_binary("yt-dlp", None)?;
    let output_template = media_dir.join(format!("{url_hash}.%(ext)s"));
    let args = build_yt_dlp_args(&output_template, url, fetch_subs);
    let out = Command::new(&yt_dlp).args(&args).output()?;

    if !out.status.success() {
        return Err(VdrError::ToolFailed {
            tool: "yt-dlp".into(),
            code: out.status.code(),
            stderr: String::from_utf8_lossy(&out.stderr).trim().to_string(),
        });
    }

    let downloaded = find_cached_media(&media_dir, &url_hash)?.ok_or_else(|| {
        VdrError::InvalidInput(format!(
            "yt-dlp completed but no cached media file matched prefix '{url_hash}'"
        ))
    })?;
    let subtitle_path = if fetch_subs {
        find_cached_subtitle(&media_dir, &url_hash)?
    } else {
        None
    };

    Ok(ResolvedSource {
        local_path: downloaded,
        subtitle_path,
        display_name: url.to_string(),
        is_remote: true,
        source_id: url_hash,
    })
}

fn try_fetch_remote_subtitles(media_dir: &Path, url_hash: &str, url: &str) -> Option<PathBuf> {
    let yt_dlp = resolve_binary("yt-dlp", None).ok()?;
    let output_template = media_dir.join(format!("{url_hash}.%(ext)s"));
    let args = vec![
        "--no-playlist".to_string(),
        "--no-exec".to_string(),
        "--no-warnings".to_string(),
        "--socket-timeout".to_string(),
        "20".to_string(),
        "--skip-download".to_string(),
        "--write-auto-sub".to_string(),
        "--write-sub".to_string(),
        "--sub-lang".to_string(),
        "en".to_string(),
        "--sub-format".to_string(),
        "vtt".to_string(),
        "-o".to_string(),
        output_template.to_string_lossy().to_string(),
        "--".to_string(),
        url.to_string(),
    ];
    let _ = Command::new(yt_dlp).args(&args).output();
    find_cached_subtitle(media_dir, url_hash).ok().flatten()
}

/// Validates URL safety before invoking `yt-dlp`.
pub fn validate_remote_url(url: &str) -> Result<()> {
    if !is_http_url(url) {
        return Err(VdrError::InvalidInput(format!(
            "remote URL must start with http:// or https://, got '{url}'"
        )));
    }
    if url.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(VdrError::InvalidInput(
            "remote URL contains whitespace or control characters".into(),
        ));
    }
    Ok(())
}

/// Builds hardened `yt-dlp` CLI arguments (`--no-playlist`, `--no-exec`, `--` before URL)
/// preferring non-HLS streams first to avoid fragmented `.m3u8` stalls.
pub fn build_yt_dlp_args(output_template: &Path, url: &str, fetch_subs: bool) -> Vec<String> {
    let mut args = vec![
        "--no-playlist".to_string(),
        "--no-exec".to_string(),
        "--no-warnings".to_string(),
        "--socket-timeout".to_string(),
        "30".to_string(),
        "--retries".to_string(),
        "3".to_string(),
        "-f".to_string(),
        "bv*[height<=1080][protocol!*=m3u8]+ba[protocol!*=m3u8]/bv*[height<=1080]+ba/b[height<=1080]/b".to_string(),
        "--merge-output-format".to_string(),
        "mp4".to_string(),
    ];
    if fetch_subs {
        args.extend([
            "--write-auto-sub".to_string(),
            "--write-sub".to_string(),
            "--sub-lang".to_string(),
            "en".to_string(),
            "--sub-format".to_string(),
            "vtt".to_string(),
        ]);
    }
    args.extend([
        "-o".to_string(),
        output_template.to_string_lossy().to_string(),
        "--".to_string(),
        url.to_string(),
    ]);
    args
}

fn find_cached_media(media_dir: &Path, prefix: &str) -> Result<Option<PathBuf>> {
    if !media_dir.is_dir() {
        return Ok(None);
    }
    for entry in std::fs::read_dir(media_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with(prefix)
            && !name.ends_with(".part")
            && !name.ends_with(".ytdl")
            && !name.ends_with(".tmp")
            && !name.ends_with(".vtt")
            && !name.ends_with(".srt")
        {
            return Ok(Some(path));
        }
    }
    Ok(None)
}

fn find_cached_subtitle(media_dir: &Path, prefix: &str) -> Result<Option<PathBuf>> {
    if !media_dir.is_dir() {
        return Ok(None);
    }
    for entry in std::fs::read_dir(media_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with(prefix) && (name.ends_with(".vtt") || name.ends_with(".srt")) {
            return Ok(Some(path));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unsupported_schemes_and_flag_injection() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(resolve_source("file:///etc/passwd", tmp.path()).is_err());
        assert!(resolve_source("--exec=calc.exe", tmp.path()).is_err());
        assert!(validate_remote_url("https://example.com/watch?v=1\n--exec").is_err());
    }

    #[test]
    fn builds_safe_yt_dlp_args() {
        let args = build_yt_dlp_args(
            Path::new("/tmp/abc.%(ext)s"),
            "https://youtu.be/dQw4w9WgXcQ",
            true,
        );
        assert!(args.contains(&"--no-playlist".to_string()));
        assert!(args.contains(&"--no-exec".to_string()));
        assert!(args.contains(&"--write-auto-sub".to_string()));
        assert!(args.iter().any(|a| a.contains("protocol!*=m3u8")));
        let sep_idx = args.iter().position(|a| a == "--").unwrap();
        assert_eq!(args[sep_idx + 1], "https://youtu.be/dQw4w9WgXcQ");
    }
}
