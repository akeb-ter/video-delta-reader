use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use directories::ProjectDirs;
use serde::{Deserialize, Serialize};

use crate::config::{IndexConfig, SCHEMA_VERSION};
use crate::error::{Result, VdrError};

const PARTIAL_HASH_CHUNK: usize = 64 * 1024;

/// Tracks per-video `vdr inspect` state and latest index cache key for instant reuse.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct InspectState {
    pub inspect_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_index_key: Option<String>,
}

/// Summary returned by `vdr cache list`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CacheStats {
    pub cache_dir: String,
    pub index_files: usize,
    pub media_files: usize,
    pub frame_files: usize,
    pub total_bytes: u64,
}

/// Resolves the OS cache directory (`--cache-dir` override or platform default).
pub fn resolve_cache_dir(override_dir: Option<&Path>) -> Result<PathBuf> {
    if let Some(dir) = override_dir {
        std::fs::create_dir_all(dir)?;
        return Ok(dir.to_path_buf());
    }
    let proj = ProjectDirs::from("", "", "vdr")
        .ok_or_else(|| VdrError::Cache("unable to locate OS user cache directory".into()))?;
    let dir = proj.cache_dir().to_path_buf();
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Computes a fast content fingerprint (`BLAKE3` over size, mtime, first 64 KB, last 64 KB).
pub fn fast_file_fingerprint(path: &Path) -> Result<String> {
    let meta = std::fs::metadata(path)?;
    let size = meta.len();
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);

    let mut hasher = blake3::Hasher::new();
    hasher.update(&size.to_le_bytes());
    hasher.update(&mtime_ns.to_le_bytes());

    let mut file = File::open(path)?;
    let mut buf = vec![0u8; PARTIAL_HASH_CHUNK];
    if size <= (PARTIAL_HASH_CHUNK as u64) * 2 {
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
    } else {
        let head = file.read(&mut buf)?;
        hasher.update(&buf[..head]);
        file.seek(SeekFrom::End(-(PARTIAL_HASH_CHUNK as i64)))?;
        let tail = file.read(&mut buf)?;
        hasher.update(&buf[..tail]);
    }

    Ok(hasher.finalize().to_hex().to_string())
}

/// Computes a cache key incorporating file fingerprint, schema version, and indexer parameters.
pub fn compute_index_cache_key(file_fp: &str, cfg: &IndexConfig) -> Result<String> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(file_fp.as_bytes());
    hasher.update(&SCHEMA_VERSION.to_le_bytes());
    hasher.update(&cfg.sample_fps.to_bits().to_le_bytes());
    hasher.update(cfg.detail.as_str().as_bytes());
    hasher.update(cfg.profile_preset.as_str().as_bytes());
    hasher.update(&[u8::from(cfg.no_audio), u8::from(cfg.no_subs)]);
    hasher.update(b"sub_lang:");
    hasher.update(cfg.sub_lang.as_bytes());
    if let Some(model) = &cfg.whisper_model {
        hasher.update(b"whisper:");
        hasher.update(model.as_bytes());
    }
    if let Some(wlang) = &cfg.whisper_lang {
        hasher.update(b"wlang:");
        hasher.update(wlang.as_bytes());
    }
    if let Some(tfile) = &cfg.transcript_file {
        hasher.update(b"tfile:");
        if tfile.is_file() {
            hasher.update(fast_file_fingerprint(tfile)?.as_bytes());
        } else {
            hasher.update(tfile.to_string_lossy().as_bytes());
        }
    }
    if let Some(ocr) = &cfg.ocr_cmd {
        hasher.update(b"ocr:");
        hasher.update(ocr.as_bytes());
    }
    hasher.update(b"tprobe:");
    hasher.update(cfg.temporal_probe.as_str().as_bytes());
    hasher.update(&cfg.temporal_window_sec.to_bits().to_le_bytes());
    if let Some(roi) = cfg.roi {
        hasher.update(b"roi:");
        for v in [roi.x, roi.y, roi.w, roi.h] {
            hasher.update(&v.to_bits().to_le_bytes());
        }
    }
    let profile_bytes = serde_json::to_vec(&cfg.profile)?;
    hasher.update(&profile_bytes);
    Ok(hasher.finalize().to_hex().to_string())
}

/// Reads a cached JSON payload if present.
pub fn read_cached_json<T: for<'de> Deserialize<'de>>(
    cache_dir: &Path,
    key: &str,
) -> Result<Option<T>> {
    let path = cache_dir.join("indexes").join(format!("{key}.json"));
    if !path.is_file() {
        return Ok(None);
    }
    let bytes = std::fs::read(&path)?;
    match serde_json::from_slice(&bytes) {
        Ok(val) => Ok(Some(val)),
        // Corrupt or outdated cache entry -> treat as cache miss cleanly.
        Err(_) => Ok(None),
    }
}

/// Atomically writes a JSON payload into `<cache_dir>/indexes/<key>.json`.
pub fn write_cached_json<T: Serialize>(cache_dir: &Path, key: &str, value: &T) -> Result<()> {
    let dir = cache_dir.join("indexes");
    std::fs::create_dir_all(&dir)?;
    let final_path = dir.join(format!("{key}.json"));
    let tmp_path = dir.join(format!("{key}.{}.tmp", std::process::id()));
    let bytes = serde_json::to_vec(value)?;
    std::fs::write(&tmp_path, bytes)?;
    if let Err(err) = std::fs::rename(&tmp_path, &final_path) {
        if final_path.exists() {
            let _ = std::fs::remove_file(&final_path);
            std::fs::rename(&tmp_path, &final_path)?;
        } else {
            return Err(err.into());
        }
    }
    Ok(())
}

/// Records the latest index cache key associated with `file_fp` so `inspect --auto/--whole`
/// can reuse existing cached analysis regardless of flags used when indexing.
pub fn write_last_index_key(cache_dir: &Path, file_fp: &str, key: &str) -> Result<()> {
    let dir = cache_dir.join("state");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{file_fp}.json"));
    let mut state = read_inspect_state(&path);
    state.last_index_key = Some(key.to_string());
    write_inspect_state(&dir, &path, file_fp, &state)
}

/// Reads the most recently cached index for `file_fp`, if still present on disk.
pub fn read_latest_cached_index<T: for<'de> Deserialize<'de>>(
    cache_dir: &Path,
    file_fp: &str,
) -> Result<Option<T>> {
    let path = cache_dir.join("state").join(format!("{file_fp}.json"));
    let state = read_inspect_state(&path);
    if let Some(key) = state.last_index_key
        && let Some(val) = read_cached_json::<T>(cache_dir, &key)?
    {
        return Ok(Some(val));
    }
    Ok(None)
}

fn read_inspect_state(path: &Path) -> InspectState {
    if path.is_file() {
        std::fs::read(path)
            .ok()
            .and_then(|b| serde_json::from_slice::<InspectState>(&b).ok())
            .unwrap_or_default()
    } else {
        InspectState::default()
    }
}

fn write_inspect_state(dir: &Path, path: &Path, file_fp: &str, state: &InspectState) -> Result<()> {
    let tmp = dir.join(format!("{file_fp}.{}.tmp", std::process::id()));
    std::fs::write(&tmp, serde_json::to_vec(state)?)?;
    if let Err(err) = std::fs::rename(&tmp, path) {
        if path.exists() {
            let _ = std::fs::remove_file(path);
            std::fs::rename(&tmp, path)?;
        } else {
            return Err(err.into());
        }
    }
    Ok(())
}

/// Increments and persists the inspect-frame counter for a given video fingerprint.
pub fn bump_inspect_count(cache_dir: &Path, file_fp: &str) -> Result<u32> {
    let dir = cache_dir.join("state");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{file_fp}.json"));
    let mut state = read_inspect_state(&path);
    state.inspect_count = state.inspect_count.saturating_add(1);
    write_inspect_state(&dir, &path, file_fp, &state)?;
    Ok(state.inspect_count)
}

/// Summarizes cache contents under `cache_dir`.
pub fn cache_stats(cache_dir: &Path) -> Result<CacheStats> {
    let (idx_c, idx_b) = dir_usage(&cache_dir.join("indexes"))?;
    let (med_c, med_b) = dir_usage(&cache_dir.join("media"))?;
    let (frm_c, frm_b) = dir_usage(&cache_dir.join("frames"))?;
    let (_, st_b) = dir_usage(&cache_dir.join("state"))?;
    let (_, mod_b) = dir_usage(&cache_dir.join("models"))?;
    Ok(CacheStats {
        cache_dir: cache_dir.display().to_string(),
        index_files: idx_c,
        media_files: med_c,
        frame_files: frm_c,
        total_bytes: idx_b + med_b + frm_b + st_b + mod_b,
    })
}

/// Clears cached indexes, frames, state, and optionally downloaded media/models.
pub fn clear_cache(cache_dir: &Path, include_media: bool) -> Result<()> {
    for sub in ["indexes", "frames", "state"] {
        let p = cache_dir.join(sub);
        if p.exists() {
            std::fs::remove_dir_all(p)?;
        }
    }
    if include_media {
        for sub in ["media", "models"] {
            let p = cache_dir.join(sub);
            if p.exists() {
                std::fs::remove_dir_all(p)?;
            }
        }
    }
    Ok(())
}

fn dir_usage(dir: &Path) -> Result<(usize, u64)> {
    if !dir.is_dir() {
        return Ok((0, 0));
    }
    let mut count = 0usize;
    let mut bytes = 0u64;
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let meta = entry.metadata()?;
        if meta.is_file() {
            count += 1;
            bytes += meta.len();
        }
    }
    Ok((count, bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_and_key_detect_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let file_a = tmp.path().join("video.bin");
        std::fs::write(&file_a, vec![1u8; 200_000]).unwrap();
        let fp1 = fast_file_fingerprint(&file_a).unwrap();

        let cfg1 = IndexConfig::default();
        let cfg2 = IndexConfig {
            sample_fps: 1.0,
            ..Default::default()
        };

        let k1 = compute_index_cache_key(&fp1, &cfg1).unwrap();
        let k2 = compute_index_cache_key(&fp1, &cfg2).unwrap();
        assert_ne!(k1, k2);

        // Changing middle/tail alters fingerprint when near tail.
        let mut bytes = vec![1u8; 200_000];
        bytes[199_999] = 99;
        std::fs::write(&file_a, bytes).unwrap();
        let fp2 = fast_file_fingerprint(&file_a).unwrap();
        assert_ne!(fp1, fp2);
    }

    #[test]
    fn cache_roundtrip_and_budget_counter() {
        let tmp = tempfile::tempdir().unwrap();
        write_cached_json(tmp.path(), "abc", &vec![1u32, 2, 3]).unwrap();
        let got: Option<Vec<u32>> = read_cached_json(tmp.path(), "abc").unwrap();
        assert_eq!(got, Some(vec![1, 2, 3]));

        assert_eq!(bump_inspect_count(tmp.path(), "vid1").unwrap(), 1);
        assert_eq!(bump_inspect_count(tmp.path(), "vid1").unwrap(), 2);
    }
}
