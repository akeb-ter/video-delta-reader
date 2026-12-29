use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use crate::audio::TranscriptSegment;
use crate::config::round4;
use crate::error::{Result, VdrError};

struct ModelSpec {
    name: &'static str,
    filename: &'static str,
    url: &'static str,
}

const MODELS: &[ModelSpec] = &[
    ModelSpec {
        name: "tiny.en",
        filename: "ggml-tiny.en.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en.bin",
    },
    ModelSpec {
        name: "tiny",
        filename: "ggml-tiny.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
    },
    ModelSpec {
        name: "base.en",
        filename: "ggml-base.en.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin",
    },
    ModelSpec {
        name: "base",
        filename: "ggml-base.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
    },
];

/// Ensures the requested Whisper GGML model is cached locally, downloading on demand.
pub fn ensure_model(model_name: &str, cache_dir: &Path) -> Result<PathBuf> {
    let spec = MODELS
        .iter()
        .find(|m| m.name == model_name)
        .ok_or_else(|| {
            VdrError::Whisper(format!(
                "unsupported whisper model '{model_name}'; supported: tiny.en, tiny, base.en, base"
            ))
        })?;

    let models_dir = cache_dir.join("models");
    std::fs::create_dir_all(&models_dir)?;
    let target = models_dir.join(spec.filename);
    if target.is_file() {
        return Ok(target);
    }

    eprintln!(
        "[vdr] downloading whisper model '{}' to {}...",
        spec.name,
        target.display()
    );
    let resp = ureq::get(spec.url)
        .call()
        .map_err(|e| VdrError::Whisper(format!("download failed: {e}")))?;

    let tmp = models_dir.join(format!("{}.{}.tmp", spec.filename, std::process::id()));
    let mut body = resp.into_body();
    let mut reader = body.as_reader();
    let mut file = std::fs::File::create(&tmp)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0usize;

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        total += n;
    }
    file.flush()?;
    drop(file);

    if total < 1024 * 1024 {
        let _ = std::fs::remove_file(&tmp);
        return Err(VdrError::Whisper(format!(
            "downloaded model '{}' looks truncated ({total} bytes)",
            spec.name
        )));
    }

    let digest = bytes_to_hex(hasher.finalize().as_ref());
    eprintln!(
        "[vdr] downloaded {} MB (sha256: {digest})",
        total / (1024 * 1024)
    );
    std::fs::rename(&tmp, &target)?;
    Ok(target)
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Transcribes 16 kHz mono f32 PCM samples using `whisper-rs` (`lang = None` auto-detects on multilingual models).
pub fn transcribe_pcm(
    model_name: &str,
    lang: Option<&str>,
    pcm: &[f32],
    cache_dir: &Path,
) -> Result<Vec<TranscriptSegment>> {
    if pcm.is_empty() {
        return Ok(Vec::new());
    }
    let model_path = ensure_model(model_name, cache_dir)?;
    let model_str = model_path
        .to_str()
        .ok_or_else(|| VdrError::Whisper("non-UTF8 model path".into()))?;

    let ctx = WhisperContext::new_with_params(model_str, WhisperContextParameters::default())
        .map_err(|e| VdrError::Whisper(format!("failed to load model: {e}")))?;
    let mut state = ctx
        .create_state()
        .map_err(|e| VdrError::Whisper(format!("failed to create whisper state: {e}")))?;

    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get().min(8)) as i32;
    params.set_n_threads(threads);
    if let Some(code) = lang {
        params.set_language(Some(code));
    } else if model_name.ends_with(".en") {
        params.set_language(Some("en"));
    } else {
        params.set_language(None);
    }

    state
        .full(params, pcm)
        .map_err(|e| VdrError::Whisper(format!("inference failed: {e}")))?;

    let mut segments = Vec::with_capacity(state.full_n_segments().max(0) as usize);
    for segment in state.as_iter() {
        let text = segment
            .to_str_lossy()
            .map_err(|e| VdrError::Whisper(format!("segment text failed: {e}")))?;
        let trimmed = text.trim().to_string();
        if !trimmed.is_empty() {
            segments.push(TranscriptSegment {
                // whisper.cpp timestamps are in centiseconds (10ms units)
                start: round4(segment.start_timestamp() as f64 / 100.0),
                end: round4(segment.end_timestamp() as f64 / 100.0),
                text: trimmed,
            });
        }
    }
    Ok(segments)
}
