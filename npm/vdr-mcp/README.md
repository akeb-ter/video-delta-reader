# `vdr-mcp`

Thin zero-dependency npm launcher for the **Video Delta Reader (`vdr`)** MCP server.

On first run, `vdr-mcp` downloads the matching prebuilt Rust binary from GitHub Releases into your OS cache directory and spawns `vdr mcp` over `stdio`.

## Quickstart

```json
{
  "mcpServers": {
    "vdr": {
      "command": "npx",
      "args": ["-y", "vdr-mcp"]
    }
  }
}
```

## Prerequisites

`ffmpeg` and `ffprobe` on `PATH`:
- Windows: `winget install Gyan.FFmpeg`
- macOS: `brew install ffmpeg`
- Ubuntu/Debian: `sudo apt install ffmpeg`

See the full repository at [github.com/akeb-ter/video-delta-reader](https://github.com/akeb-ter/video-delta-reader).
