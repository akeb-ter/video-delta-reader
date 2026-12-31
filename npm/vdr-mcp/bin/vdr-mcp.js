#!/usr/bin/env node
"use strict";

const fs = require("fs");
const path = require("path");
const os = require("os");
const https = require("https");
const { spawn, execFileSync } = require("child_process");

const pkg = require("../package.json");
const VERSION = `v${pkg.version}`;
const REPO = "akeb-ter/video-delta-reader";

function resolveTarget() {
  const platform = process.platform;
  const arch = process.arch;
  if (platform === "win32" && arch === "x64") {
    return { target: "x86_64-pc-windows-msvc", ext: "zip", bin: "vdr.exe" };
  }
  if (platform === "darwin" && arch === "arm64") {
    return { target: "aarch64-apple-darwin", ext: "tar.gz", bin: "vdr" };
  }
  if (platform === "darwin" && arch === "x64") {
    return { target: "x86_64-apple-darwin", ext: "tar.gz", bin: "vdr" };
  }
  if (platform === "linux" && arch === "x64") {
    return { target: "x86_64-unknown-linux-gnu", ext: "tar.gz", bin: "vdr" };
  }
  throw new Error(
    `Unsupported platform/arch: ${platform}/${arch}. Build from source via: cargo install video-delta-reader`
  );
}

function getCacheDir() {
  if (process.platform === "win32") {
    const base = process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local");
    return path.join(base, "vdr-mcp", VERSION);
  }
  const base = process.env.XDG_CACHE_HOME || path.join(os.homedir(), ".cache");
  return path.join(base, "vdr-mcp", VERSION);
}

function downloadFile(url, destPath, redirects = 0) {
  if (redirects > 5) {
    return Promise.reject(new Error(`Too many redirects downloading ${url}`));
  }
  return new Promise((resolve, reject) => {
    const req = https.get(
      url,
      { headers: { "User-Agent": `vdr-mcp/${pkg.version}` } },
      (res) => {
        if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
          res.resume();
          resolve(downloadFile(res.headers.location, destPath, redirects + 1));
          return;
        }
        if (res.statusCode !== 200) {
          res.resume();
          reject(new Error(`Failed to download ${url} (HTTP ${res.statusCode})`));
          return;
        }
        const file = fs.createWriteStream(destPath);
        res.pipe(file);
        file.on("finish", () => file.close(resolve));
        file.on("error", (err) => {
          fs.unlink(destPath, () => {});
          reject(err);
        });
      }
    );
    req.on("error", reject);
  });
}

async function ensureBinary() {
  if (process.env.VDR_BIN) {
    return process.env.VDR_BIN;
  }
  const { target, ext, bin } = resolveTarget();
  const cacheDir = getCacheDir();
  const archiveName = `vdr-${VERSION}-${target}`;
  const binPath = path.join(cacheDir, archiveName, bin);
  const rootBinPath = path.join(cacheDir, bin);
  if (fs.existsSync(binPath)) {
    return binPath;
  }
  if (fs.existsSync(rootBinPath)) {
    return rootBinPath;
  }

  fs.mkdirSync(cacheDir, { recursive: true });
  const archiveFile = path.join(cacheDir, `${archiveName}.${ext}`);
  const url = `https://github.com/${REPO}/releases/download/${VERSION}/${archiveName}.${ext}`;
  console.error(`[vdr-mcp] Downloading ${url} ...`);
  await downloadFile(url, archiveFile);

  if (ext === "zip") {
    execFileSync(
      "powershell",
      [
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        `Expand-Archive -Path '${archiveFile.replace(/'/g, "''")}' -DestinationPath '${cacheDir.replace(/'/g, "''")}' -Force`,
      ],
      { stdio: ["ignore", "ignore", "inherit"] }
    );
  } else {
    execFileSync("tar", ["-xzf", archiveFile, "-C", cacheDir], {
      stdio: ["ignore", "ignore", "inherit"],
    });
    fs.chmodSync(binPath, 0o755);
  }
  fs.unlinkSync(archiveFile);

  if (fs.existsSync(binPath)) {
    return binPath;
  }
  if (fs.existsSync(rootBinPath)) {
    return rootBinPath;
  }
  throw new Error(`Extracted archive did not contain expected binary: ${binPath}`);
}

async function main() {
  const binPath = await ensureBinary();
  const child = spawn(binPath, ["mcp"], { stdio: "inherit" });
  child.on("error", (err) => {
    console.error(`[vdr-mcp] Failed to start ${binPath}: ${err.message}`);
    process.exit(1);
  });
  child.on("exit", (code, signal) => {
    if (signal) {
      process.kill(process.pid, signal);
    }
    process.exit(code === null ? 1 : code);
  });
}

main().catch((err) => {
  console.error(`[vdr-mcp] Error: ${err.message}`);
  process.exit(1);
});
