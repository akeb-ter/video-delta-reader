use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::config::{IndexConfig, round4};
use crate::error::{Result, VdrError};
use crate::ffmpeg::{PcmReader, ToolPaths};

const SAMPLE_RATE: usize = 16_000;
const WINDOW_SAMPLES: usize = 8_000; // 0.5s RMS windows
const SILENCE_DB_THRESHOLD: f64 = -40.0;
const MIN_SILENCE_SEC: f64 = 1.5;

/// High-level audio classification for a scene or whole track.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioTag {
    Silent,
    Speech,
    Music,
    Sfx,
}

impl AudioTag {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Silent => "silent",
            Self::Speech => "speech",
            Self::Music => "music",
            Self::Sfx => "sfx",
        }
    }
}

/// One 0.5-second audio energy and spectral-proxy measurement.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AudioWindow {
    pub start: f64,
    pub end: f64,
    pub rms_db: f64,
    pub peak_db: f64,
    #[serde(default)]
    pub zcr_hz: f64,
    #[serde(default)]
    pub crest_db: f64,
}

/// Time-aligned transcript segment.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// Combined audio RMS + optional transcript result.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AudioAnalysis {
    pub has_audio: bool,
    pub peak_db: Option<f64>,
    pub silence_spans: Vec<[f64; 2]>,
    pub windows: Vec<AudioWindow>,
    pub transcript_source: String,
    pub segments: Vec<TranscriptSegment>,
}

/// Runs streaming RMS energy analysis and optional transcript extraction.
pub fn analyze_audio(
    tools: &ToolPaths,
    input: &Path,
    has_audio: bool,
    cfg: &IndexConfig,
    cache_dir: &Path,
    auto_sub_path: Option<&Path>,
) -> Result<AudioAnalysis> {
    let mut file_segments: Option<(String, Vec<TranscriptSegment>)> = None;
    if let Some(tpath) = &cfg.transcript_file {
        let raw = std::fs::read_to_string(tpath)?;
        file_segments = Some(("transcript_file".into(), parse_srt_or_vtt(&raw)));
    } else if !cfg.no_subs
        && let Some(sub_path) = auto_sub_path
        && let Ok(raw) = std::fs::read_to_string(sub_path)
    {
        let segs = parse_srt_or_vtt(&raw);
        if !segs.is_empty() {
            file_segments = Some(("auto_subs".into(), segs));
        }
    }

    if cfg.no_audio || !has_audio {
        let (transcript_source, segments) =
            file_segments.unwrap_or_else(|| ("none".into(), Vec::new()));
        return Ok(AudioAnalysis {
            has_audio: false,
            peak_db: None,
            silence_spans: Vec::new(),
            windows: Vec::new(),
            transcript_source,
            segments,
        });
    }

    let collect_whisper_pcm =
        cfg!(feature = "whisper") && cfg.whisper_model.is_some() && file_segments.is_none();
    let mut reader = PcmReader::open(tools, input)?;
    let mut chunk = Vec::with_capacity(WINDOW_SAMPLES);
    let mut windows = Vec::new();
    let mut whisper_pcm: Vec<f32> = Vec::new();
    let mut global_peak_db: Option<f64> = None;
    let mut sample_cursor = 0usize;

    while reader.read_chunk(WINDOW_SAMPLES, &mut chunk)? {
        let start = round4(sample_cursor as f64 / SAMPLE_RATE as f64);
        sample_cursor += chunk.len();
        let end = round4(sample_cursor as f64 / SAMPLE_RATE as f64);

        let (rms_db, peak_db, zcr_hz, crest_db) = compute_window_metrics(&chunk);
        global_peak_db = Some(global_peak_db.map_or(peak_db, |g| g.max(peak_db)));
        windows.push(AudioWindow {
            start,
            end,
            rms_db,
            peak_db,
            zcr_hz,
            crest_db,
        });

        if collect_whisper_pcm {
            whisper_pcm.extend(chunk.iter().map(|&s| f32::from(s) / 32768.0));
        }
    }

    let silence_spans = detect_silence_spans(&windows, SILENCE_DB_THRESHOLD, MIN_SILENCE_SEC);

    let (transcript_source, segments) = if let Some((src, segs)) = file_segments {
        (src, segs)
    } else if let Some(model_name) = &cfg.whisper_model {
        transcribe_with_whisper(
            model_name,
            &whisper_pcm,
            cache_dir,
            cfg.whisper_lang.as_deref(),
        )?
    } else {
        ("none".into(), Vec::new())
    };

    Ok(AudioAnalysis {
        has_audio: true,
        peak_db: global_peak_db,
        silence_spans,
        windows,
        transcript_source,
        segments,
    })
}

#[cfg(feature = "whisper")]
fn transcribe_with_whisper(
    model_name: &str,
    pcm: &[f32],
    cache_dir: &Path,
    whisper_lang: Option<&str>,
) -> Result<(String, Vec<TranscriptSegment>)> {
    let segs = crate::whisper::transcribe_pcm(model_name, whisper_lang, pcm, cache_dir)?;
    Ok((format!("whisper:{model_name}"), segs))
}

#[cfg(not(feature = "whisper"))]
fn transcribe_with_whisper(
    model_name: &str,
    _pcm: &[f32],
    _cache_dir: &Path,
    _whisper_lang: Option<&str>,
) -> Result<(String, Vec<TranscriptSegment>)> {
    Err(VdrError::Whisper(format!(
        "--whisper-model '{model_name}' requested, but vdr was built without `--features whisper`.\nRebuild with `cargo build --release --features whisper` or pass `--transcript-file <subtitles.srt|vtt>`."
    )))
}

/// Computes `(rms_db, peak_db)` for a slice of signed 16-bit PCM samples.
pub fn compute_window_db(samples: &[i16]) -> (f64, f64) {
    let (rms, peak, _, _) = compute_window_metrics(samples);
    (rms, peak)
}

/// Computes `(rms_db, peak_db, zcr_hz, crest_db)` in a single pass over 16 kHz PCM samples.
pub fn compute_window_metrics(samples: &[i16]) -> (f64, f64, f64, f64) {
    if samples.is_empty() {
        return (-96.0, -96.0, 0.0, 0.0);
    }
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f64;
    let mut crossings = 0usize;
    let mut prev_pos = samples[0] >= 0;
    for &s in samples {
        let norm = f64::from(s) / 32768.0;
        sum_sq += norm * norm;
        peak = peak.max(norm.abs());
        let pos = s >= 0;
        if pos != prev_pos {
            crossings += 1;
            prev_pos = pos;
        }
    }
    let rms = (sum_sq / samples.len() as f64).sqrt();
    let rms_db = round4(linear_to_db(rms));
    let peak_db = round4(linear_to_db(peak));
    let duration = samples.len() as f64 / SAMPLE_RATE as f64;
    let zcr_hz = round4(if duration > 0.0 {
        crossings as f64 / (2.0 * duration)
    } else {
        0.0
    });
    let crest_db = round4((peak_db - rms_db).max(0.0));
    (rms_db, peak_db, zcr_hz, crest_db)
}

/// Classifies audio activity across windows overlapping `[start, end]`.
pub fn classify_audio_span(windows: &[AudioWindow], start: f64, end: f64) -> Option<AudioTag> {
    let span: Vec<&AudioWindow> = windows
        .iter()
        .filter(|w| {
            if end > start {
                w.end > start && w.start < end
            } else {
                w.end >= start && w.start <= end
            }
        })
        .collect();
    if span.is_empty() {
        return None;
    }
    let active: Vec<&&AudioWindow> = span
        .iter()
        .filter(|w| w.rms_db > SILENCE_DB_THRESHOLD)
        .collect();
    if active.is_empty() {
        return Some(AudioTag::Silent);
    }
    let active_frac = active.len() as f64 / span.len() as f64;
    let max_crest = active
        .iter()
        .map(|w| w.crest_db)
        .max_by(f64::total_cmp)
        .unwrap_or(0.0);
    let max_peak = active
        .iter()
        .map(|w| w.peak_db)
        .max_by(f64::total_cmp)
        .unwrap_or(-96.0);

    if max_crest >= 18.0 && max_peak >= -12.0 && active_frac < 0.45 {
        return Some(AudioTag::Sfx);
    }

    let mean_rms = active.iter().map(|w| w.rms_db).sum::<f64>() / active.len() as f64;
    let rms_var = active
        .iter()
        .map(|w| {
            let d = w.rms_db - mean_rms;
            d * d
        })
        .sum::<f64>()
        / active.len() as f64;
    let rms_std = rms_var.sqrt();

    if (rms_std >= 3.5 || active_frac < 0.85) && active.iter().any(|w| w.zcr_hz <= 3500.0) {
        Some(AudioTag::Speech)
    } else {
        Some(AudioTag::Music)
    }
}

/// Returns the dominant audio classification for the full recording.
pub fn dominant_audio_class(windows: &[AudioWindow]) -> Option<AudioTag> {
    let start = windows.first().map_or(0.0, |w| w.start);
    let end = windows.last().map_or(0.0, |w| w.end);
    classify_audio_span(windows, start, end)
}

fn linear_to_db(amp: f64) -> f64 {
    if amp <= 1e-5 {
        -96.0
    } else {
        (20.0 * amp.log10()).clamp(-96.0, 0.0)
    }
}

/// Groups consecutive quiet windows into `[start, end]` silence spans of at least `min_sec`.
pub fn detect_silence_spans(
    windows: &[AudioWindow],
    threshold_db: f64,
    min_sec: f64,
) -> Vec<[f64; 2]> {
    let mut spans = Vec::new();
    let mut run_start: Option<f64> = None;
    let mut run_end = 0.0;

    for w in windows {
        if w.rms_db <= threshold_db {
            if run_start.is_none() {
                run_start = Some(w.start);
            }
            run_end = w.end;
        } else if let Some(s) = run_start.take()
            && run_end - s >= min_sec
        {
            spans.push([round4(s), round4(run_end)]);
        }
    }
    if let Some(s) = run_start
        && run_end - s >= min_sec
    {
        spans.push([round4(s), round4(run_end)]);
    }
    spans
}

/// Returns the peak audio dBFS overlapping `[start, end]`.
pub fn audio_peak_in_span(windows: &[AudioWindow], start: f64, end: f64) -> Option<f64> {
    windows
        .iter()
        .filter(|w| w.end >= start && w.start <= end)
        .map(|w| w.peak_db)
        .max_by(f64::total_cmp)
}

/// Assigns transcript segments cleanly by cue midpoint inside `[start, end)` so
/// phrases straddling scene cuts are not repeated across adjacent scenes.
pub fn transcript_in_span(
    segments: &[TranscriptSegment],
    start: f64,
    end: f64,
    is_final_span: bool,
) -> Option<String> {
    let joined: Vec<&str> = segments
        .iter()
        .filter(|s| {
            let mid = 0.5 * (s.start + s.end);
            mid >= start && (mid < end || (is_final_span && mid <= end + 0.5))
        })
        .map(|s| s.text.trim())
        .filter(|t| !t.is_empty())
        .collect();
    if joined.is_empty() {
        None
    } else {
        Some(joined.join(" "))
    }
}

/// Parses `.srt` or `.vtt` subtitle text into [`TranscriptSegment`] items.
pub fn parse_srt_or_vtt(raw: &str) -> Vec<TranscriptSegment> {
    let mut segments = Vec::new();
    let normalized = raw.replace("\r\n", "\n");
    for block in normalized.split("\n\n") {
        let lines: Vec<&str> = block
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }
        let Some(ts_idx) = lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let Some((start, end)) = parse_timestamp_range(lines[ts_idx]) else {
            continue;
        };
        let body = lines[(ts_idx + 1)..].join(" ");
        let clean = strip_simple_tags(&body);
        if !clean.is_empty() {
            segments.push(TranscriptSegment {
                start: round4(start),
                end: round4(end),
                text: clean,
            });
        }
    }
    dedup_rolling_segments(segments)
}

/// Removes overlapping rolling-line duplicates common in YouTube auto-`.vtt` captions.
pub fn dedup_rolling_segments(segments: Vec<TranscriptSegment>) -> Vec<TranscriptSegment> {
    let mut out: Vec<TranscriptSegment> = Vec::with_capacity(segments.len());
    let mut tail_words: Vec<String> = Vec::new();

    for seg in segments {
        let words: Vec<&str> = seg.text.split_whitespace().collect();
        if words.is_empty() {
            continue;
        }
        let duration = seg.end - seg.start;
        // Skip instantaneous VTT flush cues (e.g. 10ms snapshots) that echo prior text.
        if duration < 0.05
            && words.len() <= tail_words.len()
            && tail_words[tail_words.len() - words.len()..]
                .iter()
                .zip(words.iter())
                .all(|(a, b)| a.eq_ignore_ascii_case(b))
        {
            continue;
        }

        let max_k = tail_words.len().min(words.len());
        let mut overlap = 0usize;
        for k in (1..=max_k).rev() {
            if tail_words[tail_words.len() - k..]
                .iter()
                .zip(words[..k].iter())
                .all(|(a, b)| a.eq_ignore_ascii_case(b))
            {
                overlap = k;
                break;
            }
        }

        let novel = &words[overlap..];
        if novel.is_empty() {
            continue;
        }

        let joined = novel.join(" ");
        for w in novel {
            tail_words.push((*w).to_string());
        }
        if tail_words.len() > 64 {
            let excess = tail_words.len() - 64;
            tail_words.drain(..excess);
        }

        out.push(TranscriptSegment {
            start: seg.start,
            end: seg.end,
            text: joined,
        });
    }

    out
}

fn parse_timestamp_range(line: &str) -> Option<(f64, f64)> {
    let (lhs, rhs) = line.split_once("-->")?;
    let start = parse_cue_time(lhs.trim())?;
    let end_token = rhs.split_whitespace().next()?.trim();
    let end = parse_cue_time(end_token)?;
    Some((start, end))
}

fn parse_cue_time(token: &str) -> Option<f64> {
    let normalized = token.replace(',', ".");
    let parts: Vec<&str> = normalized.split(':').collect();
    match parts.len() {
        2 => {
            let m: f64 = parts[0].parse().ok()?;
            let s: f64 = parts[1].parse().ok()?;
            Some(m * 60.0 + s)
        }
        3 => {
            let h: f64 = parts[0].parse().ok()?;
            let m: f64 = parts[1].parse().ok()?;
            let s: f64 = parts[2].parse().ok()?;
            Some(h * 3600.0 + m * 60.0 + s)
        }
        _ => None,
    }
}

fn strip_simple_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    let stripped: String = out.split_whitespace().collect::<Vec<_>>().join(" ");
    stripped
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedups_youtube_rolling_vtt_cues() {
        let vtt = "WEBVTT\n\n\
            00:00.000 --> 00:02.000\nrust a memory safe compiled programming\n\n\
            00:02.000 --> 00:02.010\nrust a memory safe compiled programming\n\n\
            00:02.010 --> 00:04.500\nrust a memory safe compiled programming language that delivers\n";
        let segs = parse_srt_or_vtt(vtt);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].text, "rust a memory safe compiled programming");
        assert_eq!(segs[1].text, "language that delivers");
    }

    #[test]
    fn rms_and_silence_detection() {
        let quiet = vec![0i16; 8000];
        let (rms, peak) = compute_window_db(&quiet);
        assert_eq!(rms, -96.0);
        assert_eq!(peak, -96.0);

        let loud = vec![16384i16; 8000];
        let (l_rms, _) = compute_window_db(&loud);
        assert!((l_rms - (-6.0206)).abs() < 0.05);

        let windows = vec![
            AudioWindow {
                start: 0.0,
                end: 0.5,
                rms_db: -12.0,
                peak_db: -8.0,
                zcr_hz: 600.0,
                crest_db: 4.0,
            },
            AudioWindow {
                start: 0.5,
                end: 1.0,
                rms_db: -50.0,
                peak_db: -48.0,
                zcr_hz: 0.0,
                crest_db: 2.0,
            },
            AudioWindow {
                start: 1.0,
                end: 1.5,
                rms_db: -52.0,
                peak_db: -49.0,
                zcr_hz: 0.0,
                crest_db: 3.0,
            },
            AudioWindow {
                start: 1.5,
                end: 2.0,
                rms_db: -55.0,
                peak_db: -50.0,
                zcr_hz: 0.0,
                crest_db: 5.0,
            },
        ];
        let spans = detect_silence_spans(&windows, -40.0, 1.5);
        assert_eq!(spans, vec![[0.5, 2.0]]);
        assert_eq!(
            classify_audio_span(&windows, 0.5, 2.0),
            Some(AudioTag::Silent)
        );

        let segs = vec![TranscriptSegment {
            start: 1.8,
            end: 2.4,
            text: "Boundary phrase".into(),
        }];
        assert_eq!(transcript_in_span(&segs, 0.0, 2.0, false), None);
        assert_eq!(
            transcript_in_span(&segs, 2.0, 4.0, true).as_deref(),
            Some("Boundary phrase")
        );
    }

    #[test]
    fn parses_srt_and_vtt() {
        let vtt = "WEBVTT\n\n00:01.500 --> 00:04.250\n<c>cargo build</c> works\n\n1\n00:00:05,000 --> 00:00:08,000\nNext step\n";
        let segs = parse_srt_or_vtt(vtt);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].text, "cargo build works");
        assert!((segs[0].start - 1.5).abs() < 1e-4);
        assert!((segs[1].end - 8.0).abs() < 1e-4);
    }
}
