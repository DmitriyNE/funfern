#!/usr/bin/env node
// Records the GPU pipelines a built bundle's app makes as it starts, and
// ships them with the bundle: <dist>/pipelines-<hash>.json, and a
// `funfern-pipelines` meta in <dist>/index.html naming it, with a preload.
// A page that carries the meta compiles every pipeline of the manifest
// asynchronously before the app takes its GPU device, so that Chrome does
// not compile them one by one on the thread that draws the window
// (index.html, "Startup progress, and the GPU programs compiled ahead").
//
// The records are the page's own (`funfernRecordPipelines`), as the app's
// calls made them: each module's WGSL as wgpu wrote it, the bind group and
// pipeline layouts, each pipeline's entry points, constants and states, its
// GPU objects as indices. Run again on a bundle that has a manifest, it
// records afresh and replaces it.
//
//   node scripts/record-pipelines.mjs <dist> [--prefix /funfern/]
//
// The bundle is served as the tests serve it (browser-tests/server.py, with
// the isolation headers); FUNFERN_WEBGPU=swiftshader on a machine without a
// GPU, PLAYWRIGHT_CHANNEL=chrome for the installed Chrome.
import { chromium } from "@playwright/test";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { webGpuArgs } from "../browser-tests/webgpu.mjs";

const usage = "usage: node scripts/record-pipelines.mjs <dist> [--prefix /funfern/]";
const args = process.argv.slice(2);
const dist = args[0];
const prefixAt = args.indexOf("--prefix");
const prefix = prefixAt >= 0 ? args[prefixAt + 1] : "/";
if (!dist || !fs.existsSync(path.join(dist, "index.html")) || !prefix?.startsWith("/")) {
  console.error(usage);
  process.exit(2);
}
const repo = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const pagePath = path.join(dist, "index.html");
const port = Number(process.env.FUNFERN_RECORD_PORT ?? 4176);
// The app makes its pipelines in a burst as its renderer starts; the record
// is taken once it has stood still this long. A pipeline it makes later, as
// the field's three render pipelines once a field is first drawn, is not in
// it, and compiles as the app makes it: 70 to 100 ms on a cold M1 Max. On
// SwiftShader nothing later comes within the record: its synchronous
// compiles hold the app for minutes after the burst.
const STILL_MS = 10_000;
const DEADLINE_MS = Number(process.env.FUNFERN_RECORD_DEADLINE ?? 300) * 1000;

// A manifest left by an earlier record goes, so the page records afresh.
const MANIFEST_TAGS = /\n?[ \t]*<meta name="funfern-pipelines"[^>]*>\n?[ \t]*<link rel="preload" href="pipelines-[0-9a-f]+\.json"[^>]*>/;
let page = fs.readFileSync(pagePath, "utf8").replace(MANIFEST_TAGS, "");
fs.writeFileSync(pagePath, page);
for (const name of fs.readdirSync(dist)) {
  if (/^pipelines-[0-9a-f]+\.json$/.test(name)) fs.rmSync(path.join(dist, name));
}

const server = spawn(
  "python3",
  [
    path.join(repo, "browser-tests/server.py"),
    "--port",
    String(port),
    "--directory",
    dist,
    "--isolated",
    ...(prefix === "/" ? [] : ["--prefix", prefix]),
  ],
  // The server logs every request; kept, and shown only if the record fails.
  { stdio: ["ignore", "ignore", "pipe"] },
);
let serverLog = "";
server.stderr.on("data", (chunk) => {
  serverLog = (serverLog + chunk).slice(-20000);
});
const base = `http://127.0.0.1:${port}${prefix}`;
let browser;
try {
  for (let tries = 0; ; tries++) {
    try {
      if ((await fetch(base)).ok) break;
    } catch {}
    if (tries > 100) throw new Error(`the server at ${base} did not answer`);
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  browser = await chromium.launch({
    channel: process.env.PLAYWRIGHT_CHANNEL ?? "chromium",
    headless: true,
    args: webGpuArgs(),
  });
  const context = await browser.newContext();
  await context.addInitScript(() => {
    window.funfernRecordPipelines = true;
  });
  const tab = await context.newPage();
  tab.on("pageerror", (error) => console.error(`page error: ${error.message}`));
  await tab.goto(base);
  const started = Date.now();
  let seen = "";
  let stillSince = Date.now();
  for (;;) {
    const now = await tab.evaluate(() => {
      const record = window.funfernPipelineRecord;
      return record ? `${record.compute.length}/${record.render.length}` : "";
    });
    if (now !== seen) {
      seen = now;
      stillSince = Date.now();
    } else if (seen && !seen.startsWith("0/") && Date.now() - stillSince > STILL_MS) {
      break;
    }
    if (Date.now() - started > DEADLINE_MS) {
      throw new Error(`the app made no compute pipeline that stood still within ${DEADLINE_MS / 1000} s (${seen || "nothing recorded"})`);
    }
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
  const record = await tab.evaluate(() => ({
    ...window.funfernPipelineRecord,
    build: document.documentElement.getAttribute("data-funfern-build") ?? "",
  }));
  const manifest = JSON.stringify({ version: 1, ...record });
  const name = `pipelines-${createHash("sha256").update(manifest).digest("hex").slice(0, 16)}.json`;
  fs.writeFileSync(path.join(dist, name), manifest);
  // Ahead of every script: the page's startup script reads the meta as it runs.
  const viewport = /(<meta name="viewport"[^>]*>)/;
  if (!viewport.test(page)) throw new Error(`${pagePath} has no viewport meta to follow`);
  page = page.replace(
    viewport,
    `$1\n  <meta name="funfern-pipelines" content="${name}">\n  <link rel="preload" href="${name}" as="fetch" crossorigin="anonymous">`,
  );
  fs.writeFileSync(pagePath, page);
  console.log(
    `${name}: ${record.compute.length} compute and ${record.render.length} render pipelines, ` +
      `${record.modules.length} modules, ${(manifest.length / 1024).toFixed(0)} KiB, build ${record.build}, ` +
      `canvas ${record.canvasFormat}, recorded in ${((Date.now() - started) / 1000).toFixed(1)} s`,
  );
} catch (error) {
  console.error(serverLog);
  throw error;
} finally {
  await browser?.close();
  server.kill();
}
