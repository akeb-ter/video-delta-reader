use std::path::{Path, PathBuf};
use std::process::Command;

use image::DynamicImage;

use crate::config::PixelRect;
use crate::error::{Result, VdrError};
use crate::ffmpeg::{ToolPaths, encode_capped_png, extract_single_frame_png, find_on_path};

const MAX_OCR_SNIPPET_CHARS: usize = 200;
const TESSERACT_TIMEOUT_SECS: u64 = 15;

/// Returns a non-fatal OS-appropriate note when OCR was requested but no backend is available.
pub fn missing_ocr_note() -> String {
    if cfg!(target_os = "macos") {
        "no OCR backend found in PATH; install via `brew install tesseract` for local OCR"
            .to_string()
    } else if cfg!(target_os = "windows") {
        "no OCR backend found in PATH; install tesseract or ensure PowerShell WinRT OCR is available"
            .to_string()
    } else {
        "tesseract not found in PATH; install via `sudo apt install tesseract-ocr` for local OCR"
            .to_string()
    }
}

/// Detects the best available built-in / zero-config OCR backend on this system.
pub fn detect_ocr_backend() -> Option<&'static str> {
    if find_on_path("tesseract").is_some() {
        return Some("tesseract");
    }
    #[cfg(target_os = "windows")]
    if find_on_path("powershell").is_some() {
        return Some("windows-ocr");
    }
    #[cfg(target_os = "macos")]
    if find_on_path("swift").is_some() {
        return Some("macos-vision");
    }
    None
}

/// Runs OCR (`auto` system backend or explicit `<cmd> <png>`) on a single keyframe.
pub fn extract_ocr_snippet(
    tools: &ToolPaths,
    video_path: &Path,
    ts_sec: f64,
    roi_px: Option<PixelRect>,
    ocr_cmd: &str,
) -> Result<Option<String>> {
    let mut batch = extract_ocr_batch(tools, video_path, &[(0, ts_sec, roi_px)], ocr_cmd)?;
    Ok(batch.pop().and_then(|(_, text)| text))
}

/// Runs OCR across multiple `(id, timestamp, optional ROI)` keyframes, batching OS engines
/// in one session (e.g., loading WinRT `OcrEngine` once instead of per frame).
pub fn extract_ocr_batch(
    tools: &ToolPaths,
    video_path: &Path,
    targets: &[(usize, f64, Option<PixelRect>)],
    ocr_cmd: &str,
) -> Result<Vec<(usize, Option<String>)>> {
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    let is_auto = ocr_cmd.eq_ignore_ascii_case("auto");
    let backend = if is_auto {
        detect_ocr_backend()
    } else {
        Some("custom")
    };
    if is_auto && backend.is_none() {
        return Ok(targets.iter().map(|&(id, _, _)| (id, None)).collect());
    }

    let tmp_dir = std::env::temp_dir().join(format!("vdr_ocr_batch_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir)?;

    let mut staged: Vec<(usize, PathBuf)> = Vec::with_capacity(targets.len());
    for &(id, ts_sec, roi_px) in targets {
        if let Ok(png) = extract_single_frame_png(tools, video_path, ts_sec, roi_px, 1568) {
            let path = tmp_dir.join(format!("scene_{id}.png"));
            std::fs::write(&path, &png.bytes)?;
            staged.push((id, path));
        }
    }

    let out = run_staged_ocr_batch(&staged, backend, ocr_cmd);
    let _ = std::fs::remove_dir_all(&tmp_dir);
    out
}

/// Runs OCR directly on in-memory `(id, image)` pairs (used for temporal-reveal outputs).
pub fn extract_ocr_on_images(
    images: &[(usize, DynamicImage)],
    ocr_cmd: &str,
) -> Result<Vec<(usize, Option<String>)>> {
    if images.is_empty() {
        return Ok(Vec::new());
    }
    let is_auto = ocr_cmd.eq_ignore_ascii_case("auto");
    let backend = if is_auto {
        detect_ocr_backend()
    } else {
        Some("custom")
    };
    if is_auto && backend.is_none() {
        return Ok(images.iter().map(|(id, _)| (*id, None)).collect());
    }

    let tmp_dir = std::env::temp_dir().join(format!("vdr_ocr_mem_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir)?;

    let mut staged: Vec<(usize, PathBuf)> = Vec::with_capacity(images.len());
    for (id, img) in images {
        if let Ok(png) = encode_capped_png(img.clone(), 1568) {
            let path = tmp_dir.join(format!("reveal_{id}.png"));
            std::fs::write(&path, &png.bytes)?;
            staged.push((*id, path));
        }
    }

    let out = run_staged_ocr_batch(&staged, backend, ocr_cmd);
    let _ = std::fs::remove_dir_all(&tmp_dir);
    out
}

fn run_staged_ocr_batch(
    staged: &[(usize, PathBuf)],
    backend: Option<&'static str>,
    ocr_cmd: &str,
) -> Result<Vec<(usize, Option<String>)>> {
    match backend {
        #[cfg(target_os = "windows")]
        Some("windows-ocr") => run_windows_ocr_batch(staged),
        _ => {
            let mut results = Vec::with_capacity(staged.len());
            for (id, path) in staged {
                let txt = match backend {
                    Some("tesseract") => run_tesseract(path)?,
                    #[cfg(target_os = "macos")]
                    Some("macos-vision") => run_macos_vision(path)?,
                    Some("custom") => run_custom_ocr(ocr_cmd, path)?,
                    _ => None,
                };
                results.push((*id, txt.map(normalize_and_truncate)));
            }
            Ok(results)
        }
    }
}

fn run_custom_ocr(ocr_cmd: &str, img_path: &Path) -> Result<Option<String>> {
    let out = Command::new(ocr_cmd)
        .arg(img_path)
        .output()
        .map_err(|e| VdrError::Ocr(format!("failed to launch '{ocr_cmd}': {e}")))?;
    if !out.status.success() {
        return Err(VdrError::Ocr(format!(
            "'{ocr_cmd}' exited with {:?}: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    Ok((!text.trim().is_empty()).then_some(text))
}

fn run_tesseract(img_path: &Path) -> Result<Option<String>> {
    use std::io::Read as _;
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let mut child = Command::new("tesseract")
        .arg(img_path)
        .args(["stdout", "--psm", "6", "-l", "eng", "--loglevel", "quiet"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| VdrError::Ocr(format!("failed to launch tesseract: {e}")))?;

    let deadline = Instant::now() + Duration::from_secs(TESSERACT_TIMEOUT_SECS);
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    eprintln!(
                        "warning: tesseract timed out after {TESSERACT_TIMEOUT_SECS}s on {}",
                        img_path.display()
                    );
                    return Ok(None);
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => {
                let _ = child.kill();
                return Err(VdrError::Ocr(format!("failed waiting on tesseract: {e}")));
            }
        }
    };
    if !status.success() {
        return Ok(None);
    }
    let mut text = String::new();
    if let Some(mut stdout) = child.stdout.take() {
        let _ = stdout.read_to_string(&mut text);
    }
    Ok((!text.trim().is_empty()).then_some(text))
}

#[cfg(target_os = "windows")]
fn run_windows_ocr_batch(staged: &[(usize, PathBuf)]) -> Result<Vec<(usize, Option<String>)>> {
    if staged.is_empty() {
        return Ok(Vec::new());
    }
    let items_ps = staged
        .iter()
        .map(|(id, path)| {
            let escaped = path.to_string_lossy().replace('\'', "''");
            format!("@{{id={id};p='{escaped}'}}")
        })
        .collect::<Vec<_>>()
        .join(",");

    let script = format!(
        "Add-Type -AssemblyName System.Runtime.WindowsRuntime; \
         $null = [Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]; \
         $null = [Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics,ContentType=WindowsRuntime]; \
         $null = [Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]; \
         function Await($Op, $Type) {{ \
           $m = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{ $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.IsGenericMethodDefinition }} | Select-Object -First 1; \
           $t = $m.MakeGenericMethod($Type).Invoke($null, @($Op)); $t.Wait(); return $t.Result \
         }}; \
         $e = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages(); \
         if ($e) {{ \
           $items = @({items_ps}); \
           foreach ($it in $items) {{ \
             $f = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($it.p)) ([Windows.Storage.StorageFile]); \
             $s = Await ($f.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream]); \
             $d = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($s)) ([Windows.Graphics.Imaging.BitmapDecoder]); \
             $b = Await ($d.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap]); \
             $r = Await ($e.RecognizeAsync($b)) ([Windows.Media.Ocr.OcrResult]); \
             $s.Dispose(); \
             $txt = ($r.Text -replace '\\s+', ' ').Trim(); \
             if ($txt) {{ Write-Output \"$($it.id)`t$txt\" }} \
           }} \
         }}"
    );

    let out = Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .output();

    let mut map: std::collections::HashMap<usize, String> = std::collections::HashMap::new();
    if let Ok(o) = out
        && o.status.success()
    {
        for line in String::from_utf8_lossy(&o.stdout).lines() {
            if let Some((id_str, text)) = line.split_once('\t')
                && let Ok(id) = id_str.trim().parse::<usize>()
            {
                let norm = normalize_and_truncate(text.to_string());
                if !norm.is_empty() {
                    map.insert(id, norm);
                }
            }
        }
    }

    Ok(staged.iter().map(|(id, _)| (*id, map.remove(id))).collect())
}

#[cfg(target_os = "macos")]
fn run_macos_vision(img_path: &Path) -> Result<Option<String>> {
    let swift_code = r#"import Vision, AppKit
let url = URL(fileURLWithPath: CommandLine.arguments[1])
guard let img = NSImage(contentsOf: url),
      let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { exit(0) }
let req = VNRecognizeTextRequest()
req.recognitionLevel = .accurate
let handler = VNImageRequestHandler(cgImage: cg, options: [:])
try? handler.perform([req])
let lines = (req.results ?? []).compactMap { $0.topCandidates(1).first?.string }
print(lines.joined(separator: " "))"#;
    let out = Command::new("swift")
        .arg("-e")
        .arg(swift_code)
        .arg(img_path)
        .output();
    match out {
        Ok(o) if o.status.success() => {
            let txt = String::from_utf8_lossy(&o.stdout).to_string();
            Ok((!txt.trim().is_empty()).then_some(txt))
        }
        _ => Ok(None),
    }
}

fn normalize_and_truncate(raw: String) -> String {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed.chars().take(MAX_OCR_SNIPPET_CHARS).collect()
}
