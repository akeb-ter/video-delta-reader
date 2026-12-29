use std::path::Path;
use std::process::Command;

use crate::config::PixelRect;
use crate::error::{Result, VdrError};
use crate::ffmpeg::{ToolPaths, extract_single_frame_png, find_on_path};

const MAX_OCR_SNIPPET_CHARS: usize = 200;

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

/// Runs OCR (`auto` system backend or explicit `<cmd> <png>`) on a settled keyframe.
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

    let result = if ocr_cmd.eq_ignore_ascii_case("auto") {
        run_auto_ocr(&tmp_path)
    } else {
        run_custom_ocr(ocr_cmd, &tmp_path)
    };
    let _ = std::fs::remove_file(&tmp_path);
    result.map(|opt| opt.map(normalize_and_truncate))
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

fn run_auto_ocr(img_path: &Path) -> Result<Option<String>> {
    match detect_ocr_backend() {
        Some("tesseract") => run_tesseract(img_path),
        #[cfg(target_os = "windows")]
        Some("windows-ocr") => run_windows_ocr(img_path),
        #[cfg(target_os = "macos")]
        Some("macos-vision") => run_macos_vision(img_path),
        _ => Ok(None),
    }
}

fn run_tesseract(img_path: &Path) -> Result<Option<String>> {
    let out = Command::new("tesseract")
        .arg(img_path)
        .args(["stdout", "--psm", "6", "-l", "eng", "--loglevel", "quiet"])
        .output()
        .map_err(|e| VdrError::Ocr(format!("failed to launch tesseract: {e}")))?;
    if !out.status.success() {
        return Ok(None);
    }
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    Ok((!text.trim().is_empty()).then_some(text))
}

#[cfg(target_os = "windows")]
fn run_windows_ocr(img_path: &Path) -> Result<Option<String>> {
    let escaped = img_path.to_string_lossy().replace('\'', "''");
    let script = format!(
        "Add-Type -AssemblyName System.Runtime.WindowsRuntime; \
         $null = [Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]; \
         $null = [Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics,ContentType=WindowsRuntime]; \
         $null = [Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]; \
         function Await($Op, $Type) {{ \
           $m = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{ $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.IsGenericMethodDefinition }} | Select-Object -First 1; \
           $t = $m.MakeGenericMethod($Type).Invoke($null, @($Op)); $t.Wait(); return $t.Result \
         }}; \
         $f = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('{escaped}')) ([Windows.Storage.StorageFile]); \
         $s = Await ($f.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream]); \
         $d = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($s)) ([Windows.Graphics.Imaging.BitmapDecoder]); \
         $b = Await ($d.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap]); \
         $e = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages(); \
         if ($e) {{ $r = Await ($e.RecognizeAsync($b)) ([Windows.Media.Ocr.OcrResult]); Write-Output $r.Text }}; \
         $s.Dispose()"
    );
    let out = Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .output();
    match out {
        Ok(o) if o.status.success() => {
            let txt = String::from_utf8_lossy(&o.stdout).to_string();
            Ok((!txt.trim().is_empty()).then_some(txt))
        }
        _ => Ok(None),
    }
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
