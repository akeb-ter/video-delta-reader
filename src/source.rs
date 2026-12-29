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
    resolve_source_full(input, cache_dir, true, "auto")
}

/// Validates and resolves a media source, optionally fetching subtitles for remote URLs.
pub fn resolve_source_with_options(
    input: &str,
    cache_dir: &Path,
    fetch_subs: bool,
) -> Result<ResolvedSource> {
    resolve_source_full(input, cache_dir, fetch_subs, "auto")
}

/// Validates and resolves a media source with explicit subtitle language (`auto` or codes).
pub fn resolve_source_full(
    input: &str,
    cache_dir: &Path,
    fetch_subs: bool,
    sub_lang: &str,
) -> Result<ResolvedSource> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(VdrError::InvalidInput(
            "input path/URL cannot be empty".into(),
        ));
    }

    if is_http_url(trimmed) {
        return resolve_remote_url(trimmed, cache_dir, fetch_subs, sub_lang);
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

fn resolve_remote_url(
    url: &str,
    cache_dir: &Path,
    fetch_subs: bool,
    sub_lang: &str,
) -> Result<ResolvedSource> {
    validate_remote_url(url)?;
    let url_hash = blake3::hash(url.as_bytes()).to_hex().to_string();
    let media_dir = cache_dir.join("media");
    std::fs::create_dir_all(&media_dir)?;

    let lang_spec = normalize_sub_lang_spec(sub_lang);

    if let Some(existing) = find_cached_media(&media_dir, &url_hash)? {
        let mut subtitle_path = if fetch_subs {
            find_cached_subtitle(&media_dir, &url_hash, sub_lang)?
        } else {
            None
        };
        if fetch_subs && subtitle_path.is_none() {
            subtitle_path = try_fetch_remote_subtitles(&media_dir, &url_hash, url, sub_lang);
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
    // Always download media independently so subtitle rate-limits (e.g. HTTP 429) never abort indexing.
    let args = build_yt_dlp_args_with_lang(&output_template, url, false, &lang_spec);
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
    let mut subtitle_path = if fetch_subs {
        find_cached_subtitle(&media_dir, &url_hash, sub_lang)?
    } else {
        None
    };
    if fetch_subs && subtitle_path.is_none() {
        subtitle_path = try_fetch_remote_subtitles(&media_dir, &url_hash, url, sub_lang);
    }

    Ok(ResolvedSource {
        local_path: downloaded,
        subtitle_path,
        display_name: url.to_string(),
        is_remote: true,
        source_id: url_hash,
    })
}

fn normalize_sub_lang_spec(sub_lang: &str) -> String {
    let trimmed = sub_lang.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        // Keep wildcard requests minimal to avoid YouTube timedtext HTTP 429 rate-limits.
        "en".to_string()
    } else {
        trimmed
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(",")
    }
}

fn probe_remote_native_language(yt_dlp: &Path, url: &str) -> Option<String> {
    let out = Command::new(yt_dlp)
        .args([
            "--no-playlist",
            "--no-warnings",
            "--print",
            "%(language)s",
            "--",
            url,
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let lang = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if lang.is_empty() || lang.eq_ignore_ascii_case("none") || lang.eq_ignore_ascii_case("na") {
        None
    } else {
        Some(lang)
    }
}

fn try_fetch_remote_subtitles(
    media_dir: &Path,
    url_hash: &str,
    url: &str,
    sub_lang: &str,
) -> Option<PathBuf> {
    let yt_dlp = resolve_binary("yt-dlp", None).ok()?;
    let output_template = media_dir.join(format!("{url_hash}.%(ext)s"));
    let lang_spec = normalize_sub_lang_spec(sub_lang);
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
        lang_spec,
        "--sub-format".to_string(),
        "vtt".to_string(),
        "-o".to_string(),
        output_template.to_string_lossy().to_string(),
        "--".to_string(),
        url.to_string(),
    ];
    let sub_out = Command::new(&yt_dlp).args(&args).output();
    if let Ok(o) = &sub_out
        && !o.status.success()
    {
        let msg = String::from_utf8_lossy(&o.stderr);
        if !msg.trim().is_empty() {
            eprintln!("[vdr] subtitle fetch non-fatal warning: {}", msg.trim());
        }
    }
    let found = find_cached_subtitle(media_dir, url_hash, sub_lang)
        .ok()
        .flatten();
    if found.is_some() {
        return found;
    }
    if sub_lang.eq_ignore_ascii_case("auto")
        && let Some(native_lang) = probe_remote_native_language(&yt_dlp, url)
        && !native_lang.to_ascii_lowercase().starts_with("en")
    {
        let native_prefix = native_lang.split('-').next().unwrap_or(&native_lang);
        return try_fetch_remote_subtitles(media_dir, url_hash, url, native_prefix);
    }
    None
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

/// Builds hardened `yt-dlp` CLI arguments using English/`en.*` subtitles by default.
pub fn build_yt_dlp_args(output_template: &Path, url: &str, fetch_subs: bool) -> Vec<String> {
    build_yt_dlp_args_with_lang(output_template, url, fetch_subs, "en.*,en,en-orig")
}

/// Builds hardened `yt-dlp` CLI arguments (`--no-playlist`, `--no-exec`, `--` before URL)
/// preferring non-HLS streams first to avoid fragmented `.m3u8` stalls.
pub fn build_yt_dlp_args_with_lang(
    output_template: &Path,
    url: &str,
    fetch_subs: bool,
    sub_lang_spec: &str,
) -> Vec<String> {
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
            sub_lang_spec.to_string(),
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
        let lower = entry.file_name().to_string_lossy().to_ascii_lowercase();
        let is_sidecar = [
            ".part",
            ".ytdl",
            ".tmp",
            ".vtt",
            ".srt",
            ".jpg",
            ".jpeg",
            ".png",
            ".webp",
            ".json",
            ".description",
        ]
        .iter()
        .any(|ext| lower.ends_with(ext));
        if lower.starts_with(&prefix.to_ascii_lowercase()) && !is_sidecar {
            return Ok(Some(path));
        }
    }
    Ok(None)
}

fn find_cached_subtitle(media_dir: &Path, prefix: &str, sub_lang: &str) -> Result<Option<PathBuf>> {
    if !media_dir.is_dir() {
        return Ok(None);
    }
    let requested_codes: Vec<String> = sub_lang
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty() && s != "auto")
        .collect();
    let mut fallback = None;
    for entry in std::fs::read_dir(media_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with(prefix) && (name.ends_with(".vtt") || name.ends_with(".srt")) {
            let lower = name.to_ascii_lowercase();
            if requested_codes
                .iter()
                .any(|c| lower.contains(&format!(".{c}.")) || lower.contains(&format!(".{c}-")))
            {
                return Ok(Some(path));
            }
            if requested_codes.is_empty() {
                if lower.contains(".en.") || lower.contains(".en-") {
                    return Ok(Some(path));
                }
                if fallback.is_none() {
                    fallback = Some(path);
                }
            }
        }
    }
    Ok(fallback)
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
