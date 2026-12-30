use std::path::Path;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{
    CallToolResult, ContentBlock as Content, ErrorData as McpError, Implementation,
    ServerCapabilities, ServerConfig,
};
use rmcp::transport::stdio;
use rmcp::{ServerHandler, ServiceExt, tool, tool_handler, tool_router};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::config::{
    DEFAULT_MAX_TOKENS, DetailMode, IndexConfig, IndexLevel, InspectConfig, InspectFormat,
    NormalizedRoi, RevealMode,
};
use crate::inspect::InspectOutput;
use crate::{index_video, inspect_frame};

/// Arguments for the `video_index` MCP tool.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct VideoIndexArgs {
    /// Local video file path (e.g., `/path/to/video.mp4`). Remote URLs are rejected in OSS MCP mode.
    pub path: String,
    /// Granularity level: `"chapters"`, `"scenes"`, or `"events"` (default: `"scenes"`).
    #[serde(default)]
    pub level: Option<String>,
    /// Optional window start timestamp in seconds.
    #[serde(default)]
    pub start: Option<f64>,
    /// Optional window end timestamp in seconds.
    #[serde(default)]
    pub end: Option<f64>,
    /// Soft token ceiling triggering automatic hierarchy downgrade (default: 2000).
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Visual delta detail mode: `"standard"` or `"edge"` (default: `"standard"`).
    #[serde(default)]
    pub detail: Option<String>,
    /// Local OCR mode: `"off"`, `"auto"`, or `"on"` (default: `"off"`).
    #[serde(default)]
    pub ocr: Option<String>,
    /// Optional normalized ROI crop `"x,y,w,h"` in `0.0..=1.0` to restrict delta analysis.
    #[serde(default)]
    pub roi: Option<String>,
}

/// Arguments for the `video_inspect` MCP tool.
#[derive(Clone, Debug, Deserialize, JsonSchema)]
pub struct VideoInspectArgs {
    /// Local video file path (e.g., `/path/to/video.mp4`). Remote URLs are rejected in OSS MCP mode.
    pub path: String,
    /// Inspection mode: `"frames"` (default), `"auto"` (6-tile storyboard), or `"whole"` (paginated 3x3).
    #[serde(default)]
    pub mode: Option<String>,
    /// 1-based page number when `mode` is `"whole"` (default: `1`).
    #[serde(default)]
    pub page: Option<usize>,
    /// Single timestamp in seconds (use `times` for multiple).
    #[serde(default)]
    pub time: Option<f64>,
    /// Multiple timestamps in seconds to inspect or pack into a labeled collage.
    #[serde(default)]
    pub times: Option<Vec<f64>>,
    /// Optional normalized ROI crops (`"x,y,w,h"`) matching `times` (or a single crop for `time`).
    #[serde(default)]
    pub rois: Option<Vec<String>>,
    /// Optional event ID from `video_index` to reuse its `changed_roi` (and timestamp if omitted).
    #[serde(default)]
    pub roi_from_event: Option<usize>,
    /// Pack multiple timestamps into one labeled collage PNG (default: `true` when multiple times given).
    #[serde(default)]
    pub collage: Option<bool>,
    /// Optional temporal/illusion reveal transform: `"off"`, `"auto"`, `"diff"`, `"trails"`, `"bg-comp"`, `"flow"`, `"layers"`, `"squint"`, `"stereogram"`, etc.
    #[serde(default)]
    pub reveal: Option<String>,
    /// Return format: `"image"` (default inline base64 PNG) or `"path"` (local PNG file path JSON).
    #[serde(default)]
    pub return_mode: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
struct InspectImageMeta {
    source: String,
    timestamp_sec: f64,
    source_resolution: String,
    frame_width: u32,
    frame_height: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    roi_px: Option<crate::config::PixelRect>,
    #[serde(skip_serializing_if = "Option::is_none")]
    collage_items: Option<Vec<crate::inspect::CollageItemMeta>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pages: Option<Vec<crate::inspect::InspectPageMeta>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_pages: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    skipped_repeats: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reveal_mode_used: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    layers: Option<Vec<crate::motion::LayerMeta>>,
}

/// Native MCP (`stdio`) server exposing `video_index` and `video_inspect`.
#[derive(Clone)]
pub struct VdrMcpServer {
    tool_router: ToolRouter<Self>,
}

impl Default for VdrMcpServer {
    fn default() -> Self {
        Self::new()
    }
}

#[tool_router]
impl VdrMcpServer {
    pub fn new() -> Self {
        Self {
            tool_router: Self::tool_router(),
        }
    }

    #[tool(
        name = "video_index",
        description = "Stage 1: Run zero-token temporal delta analysis on a local video file and return a compact JSON timeline with scene cuts, motion scores, visual layout summaries, hue_drift, optional OCR, and audio energy. Call this before video_inspect."
    )]
    pub async fn video_index(
        &self,
        Parameters(args): Parameters<VideoIndexArgs>,
    ) -> std::result::Result<CallToolResult, McpError> {
        if let Some(msg) = check_local_only_url(&args.path) {
            return Ok(tool_error(msg));
        }
        let cfg = match build_index_config(&args) {
            Ok(c) => c,
            Err(msg) => return Ok(tool_error(msg)),
        };
        let path = args.path.clone();
        let outcome = tokio::task::spawn_blocking(move || index_video(&path, &cfg)).await;
        match outcome {
            Ok(Ok(resp)) => match serde_json::to_string(&resp) {
                Ok(json) => Ok(CallToolResult::success(vec![Content::text(json)])),
                Err(e) => Ok(tool_error(format!("failed to serialize index JSON: {e}"))),
            },
            Ok(Err(e)) => Ok(tool_error(e.to_string())),
            Err(e) => Ok(tool_error(format!("index task panicked: {e}"))),
        }
    }

    #[tool(
        name = "video_inspect",
        description = "Stage 2: Extract targeted full frames, native-resolution ROI crops, labeled multi-timestamp collages, auto/whole visual storyboards, or temporal reveal transforms from a local video file. Defaults to inline base64 PNG (return_mode='image'); pass return_mode='path' for terminal agents."
    )]
    pub async fn video_inspect(
        &self,
        Parameters(args): Parameters<VideoInspectArgs>,
    ) -> std::result::Result<CallToolResult, McpError> {
        if let Some(msg) = check_local_only_url(&args.path) {
            return Ok(tool_error(msg));
        }
        let return_mode = match args
            .return_mode
            .as_deref()
            .unwrap_or("image")
            .to_ascii_lowercase()
            .as_str()
        {
            "image" => "image",
            "path" => "path",
            other => {
                return Ok(tool_error(format!(
                    "invalid return_mode '{other}': expected 'image' or 'path'"
                )));
            }
        };
        let cfg = match build_inspect_config(&args) {
            Ok(c) => c,
            Err(msg) => return Ok(tool_error(msg)),
        };
        let path = args.path.clone();
        let outcome = tokio::task::spawn_blocking(move || inspect_frame(&path, &cfg)).await;
        match outcome {
            Ok(Ok(out)) => Ok(format_inspect_result(&out, return_mode)),
            Ok(Err(e)) => Ok(tool_error(e.to_string())),
            Err(e) => Ok(tool_error(format!("inspect task panicked: {e}"))),
        }
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for VdrMcpServer {
    fn get_info(&self) -> ServerConfig {
        let info = Implementation::new("video-delta-reader", env!("CARGO_PKG_VERSION"))
            .with_title("Video Delta Reader (vdr)")
            .with_description(
                "Temporal Delta Compression + Zoom-On-Demand video reader for LLM agents.",
            )
            .with_website_url("https://github.com/akeb-ter/video-delta-reader");
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(info)
            .with_instructions(
                "Always call video_index first to map the video timeline as compact JSON, \
                 then call video_inspect sparingly on specific timestamps/ROIs (or mode='auto'/'whole' \
                 for silent visual-only videos). Local files only.",
            )
    }
}

/// Runs the `vdr mcp` server over `stdin`/`stdout`.
/// Never write diagnostics to `stdout`; all logs go to `stderr`.
pub async fn run_stdio_server() -> crate::error::Result<()> {
    let service = VdrMcpServer::new().serve(stdio()).await.map_err(|e| {
        crate::error::VdrError::InvalidInput(format!("MCP server init failed: {e}"))
    })?;
    service
        .waiting()
        .await
        .map_err(|e| crate::error::VdrError::InvalidInput(format!("MCP server error: {e}")))?;
    Ok(())
}

fn tool_error(message: String) -> CallToolResult {
    CallToolResult::error(vec![Content::text(message)])
}

/// Rejects remote URLs in OSS MCP mode with a clear pointer to local files / Hosted Cloud MCP.
pub fn check_local_only_url(path: &str) -> Option<String> {
    let lower = path.trim().to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return Some(
            "vdr mcp accepts local video files only (remote URLs are disabled in OSS MCP mode). \
             Download the video locally first (or use the `vdr` CLI with `yt-dlp`), or join the \
             Hosted Cloud MCP waitlist for YouTube/Drive/S3 URL support."
                .to_string(),
        );
    }
    None
}

fn build_index_config(args: &VideoIndexArgs) -> std::result::Result<IndexConfig, String> {
    let mut cfg = IndexConfig {
        start_sec: args.start,
        end_sec: args.end,
        max_tokens: args.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
        ..IndexConfig::default()
    };
    if let Some(level) = args.level.as_deref() {
        cfg.level = match level.to_ascii_lowercase().as_str() {
            "chapters" => IndexLevel::Chapters,
            "scenes" => IndexLevel::Scenes,
            "events" => IndexLevel::Events,
            other => {
                return Err(format!(
                    "invalid level '{other}': expected 'chapters', 'scenes', or 'events'"
                ));
            }
        };
    }
    if let Some(detail) = args.detail.as_deref() {
        cfg.detail = match detail.to_ascii_lowercase().as_str() {
            "standard" => DetailMode::Standard,
            "edge" => DetailMode::Edge,
            other => {
                return Err(format!(
                    "invalid detail '{other}': expected 'standard' or 'edge'"
                ));
            }
        };
    }
    if let Some(ocr) = args.ocr.as_deref() {
        cfg.ocr_cmd = match ocr.to_ascii_lowercase().as_str() {
            "off" | "none" | "false" => None,
            "auto" | "on" | "true" => Some("auto".to_string()),
            other => Some(other.to_string()),
        };
    }
    if let Some(roi_str) = args.roi.as_deref() {
        cfg.roi = Some(NormalizedRoi::parse(roi_str).map_err(|e| e.to_string())?);
    }
    Ok(cfg)
}

fn build_inspect_config(args: &VideoInspectArgs) -> std::result::Result<InspectConfig, String> {
    let mode = args
        .mode
        .as_deref()
        .unwrap_or("frames")
        .to_ascii_lowercase();
    let (auto_storyboard, whole_video) = match mode.as_str() {
        "frames" => (false, false),
        "auto" => (true, false),
        "whole" => (false, true),
        other => {
            return Err(format!(
                "invalid mode '{other}': expected 'frames', 'auto', or 'whole'"
            ));
        }
    };

    let times_sec = args.times.clone().unwrap_or_default();
    let time_sec = args
        .time
        .unwrap_or_else(|| times_sec.first().copied().unwrap_or(0.0));
    if !auto_storyboard
        && !whole_video
        && args.time.is_none()
        && times_sec.is_empty()
        && args.roi_from_event.is_none()
    {
        return Err(
            "provide `time`, `times`, `roi_from_event`, or set `mode` to 'auto'/'whole'"
                .to_string(),
        );
    }

    let rois = match &args.rois {
        Some(list) => list
            .iter()
            .map(|r| NormalizedRoi::parse(r).map_err(|e| e.to_string()))
            .collect::<std::result::Result<Vec<_>, String>>()?,
        None => Vec::new(),
    };
    let roi = if times_sec.is_empty() && rois.len() == 1 {
        Some(rois[0])
    } else {
        None
    };

    let reveal = match args.reveal.as_deref() {
        None => None,
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "off" | "none" => None,
            "auto" => Some(RevealMode::Auto),
            "diff" => Some(RevealMode::Diff),
            "mean" => Some(RevealMode::Mean),
            "std" => Some(RevealMode::Std),
            "trails" => Some(RevealMode::Trails),
            "bg-sub" | "bg_sub" => Some(RevealMode::BgSub),
            "squint" => Some(RevealMode::Squint),
            "stereogram" => Some(RevealMode::Stereogram),
            "contrast" => Some(RevealMode::Contrast),
            "rgb-split" | "rgb_split" => Some(RevealMode::RgbSplit),
            "bg-comp" | "bg_comp" => Some(RevealMode::BgComp),
            "flow" => Some(RevealMode::Flow),
            "layers" => Some(RevealMode::Layers),
            "sheet" => Some(RevealMode::Sheet),
            other => {
                return Err(format!("invalid reveal mode '{other}'"));
            }
        },
    };

    let collage = args
        .collage
        .unwrap_or(!auto_storyboard && !whole_video && times_sec.len() > 1);
    let page = if whole_video {
        Some(args.page.unwrap_or(1).to_string())
    } else {
        None
    };

    Ok(InspectConfig {
        time_sec,
        times_sec,
        roi,
        rois,
        roi_from_event: args.roi_from_event,
        collage,
        auto_storyboard,
        whole_video,
        page,
        reveal,
        format: InspectFormat::Json,
        ..InspectConfig::default()
    })
}

fn format_inspect_result(out: &InspectOutput, return_mode: &str) -> CallToolResult {
    let meta = InspectImageMeta {
        source: out.source.clone(),
        timestamp_sec: out.timestamp_sec,
        source_resolution: out.source_resolution.clone(),
        frame_width: out.frame_width,
        frame_height: out.frame_height,
        output_path: (return_mode == "path").then(|| out.output_path.clone()),
        roi_px: out.roi_px,
        collage_items: out.collage_items.clone(),
        pages: out.pages.clone(),
        total_pages: out.total_pages,
        skipped_repeats: out.skipped_repeats,
        reveal_mode_used: out.reveal_mode_used.clone(),
        layers: out.layers.clone(),
    };
    let meta_json = match serde_json::to_string(&meta) {
        Ok(j) => j,
        Err(e) => return tool_error(format!("failed to serialize inspect metadata: {e}")),
    };

    if return_mode == "path" {
        return CallToolResult::success(vec![Content::text(meta_json)]);
    }

    let mut content = Vec::new();
    let paths: Vec<&str> = if let Some(pages) = &out.pages {
        pages.iter().map(|p| p.output_path.as_str()).collect()
    } else {
        vec![out.output_path.as_str()]
    };

    for p in paths {
        match std::fs::read(Path::new(p)) {
            Ok(bytes) => {
                content.push(Content::image(BASE64.encode(bytes), "image/png"));
            }
            Err(e) => {
                return tool_error(format!("failed to read rendered PNG '{p}': {e}"));
            }
        }
    }
    content.push(Content::text(meta_json));
    CallToolResult::success(content)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_remote_urls_in_mcp() {
        assert!(check_local_only_url("https://www.youtube.com/watch?v=abc").is_some());
        assert!(check_local_only_url("http://example.com/clip.mp4").is_some());
        assert!(check_local_only_url("C:/videos/demo.mp4").is_none());
        assert!(check_local_only_url("/tmp/demo.mp4").is_none());
    }

    #[test]
    fn parses_video_index_and_inspect_args() {
        let idx_args: VideoIndexArgs = serde_json::from_str(
            r#"{"path":"demo.mp4","level":"events","start":1.0,"end":5.0,"detail":"edge","ocr":"auto","roi":"0,0,0.5,0.5"}"#,
        )
        .unwrap();
        let idx_cfg = build_index_config(&idx_args).unwrap();
        assert_eq!(idx_cfg.level, IndexLevel::Events);
        assert_eq!(idx_cfg.detail, DetailMode::Edge);
        assert_eq!(idx_cfg.ocr_cmd.as_deref(), Some("auto"));
        assert!(idx_cfg.roi.is_some());

        let insp_args: VideoInspectArgs = serde_json::from_str(
            r#"{"path":"demo.mp4","times":[1.0,2.5],"rois":["0,0,0.5,0.5","0.5,0.5,0.5,0.5"],"reveal":"bg-comp","return_mode":"path"}"#,
        )
        .unwrap();
        let insp_cfg = build_inspect_config(&insp_args).unwrap();
        assert!(insp_cfg.collage);
        assert_eq!(insp_cfg.reveal, Some(RevealMode::BgComp));
        assert_eq!(insp_cfg.rois.len(), 2);

        let whole_args: VideoInspectArgs =
            serde_json::from_str(r#"{"path":"demo.mp4","mode":"whole","page":2}"#).unwrap();
        let whole_cfg = build_inspect_config(&whole_args).unwrap();
        assert!(whole_cfg.whole_video);
        assert_eq!(whole_cfg.page.as_deref(), Some("2"));
    }
}
