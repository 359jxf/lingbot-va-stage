#!/usr/bin/env python3
"""HTML client for the RoboTwin rollout visualization API."""

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse


DEFAULT_SERVER_URL = "http://127.0.0.1:18775"


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Rollout trajectory viewer</title>
  <style>
    :root {
      --bg: #f6f4ef;
      --panel: #ffffff;
      --ink: #202124;
      --muted: #6f767d;
      --line: #d6dbe0;
      --accent: #1f6f63;
      --accent-2: #7a4f9a;
      --video: #dfeee9;
      --policy: #eef0db;
      --idm: #e7e5f1;
      --ok: #16784a;
      --bad: #b3261e;
      --warn: #9d5b00;
      --shadow: 0 16px 40px rgba(32, 33, 36, 0.10);
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      min-height: 100vh;
      color: var(--ink);
      font-family: "Avenir Next", "Gill Sans", "Trebuchet MS", Arial, sans-serif;
      background: var(--bg);
    }

    .app {
      display: grid;
      grid-template-columns: 360px minmax(0, 1fr);
      min-height: 100vh;
    }

    .panel {
      display: grid;
      align-content: start;
      gap: 16px;
      height: 100vh;
      padding: 20px;
      overflow: auto;
      border-right: 1px solid var(--line);
      background: #fbfaf7;
    }

    h1 {
      margin: 0 0 4px;
      font-size: 28px;
      line-height: 1.08;
      letter-spacing: 0;
    }

    h2 {
      margin: 0 0 10px;
      font-size: 12px;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: var(--muted);
    }

    .stat-card,
    .search-card {
      padding: 16px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      box-shadow: var(--shadow);
    }

    .metric {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      padding: 8px 0;
      border-bottom: 1px solid var(--line);
      font-size: 14px;
    }

    .metric:last-child {
      border-bottom: 0;
    }

    .metric strong {
      font-size: 20px;
    }

    .indices {
      margin: 6px 0 10px;
      color: var(--muted);
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 12px;
      line-height: 1.5;
      word-break: break-word;
    }

    .search-row {
      display: grid;
      grid-template-columns: 1fr 74px 74px;
      gap: 8px;
    }

    input,
    select,
    button {
      min-width: 0;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px 12px;
      font: inherit;
      color: var(--ink);
      background: white;
    }

    select {
      width: 100%;
    }

    button {
      cursor: pointer;
      color: white;
      border-color: transparent;
      background: var(--accent);
    }

    button.secondary {
      background: #60676f;
    }

    .details {
      min-width: 0;
      overflow: hidden;
      background: #ffffff;
    }

    .episode-title {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      min-height: 76px;
      padding: 18px 22px;
      border-bottom: 1px solid var(--line);
      background: #ffffff;
    }

    .episode-title h3 {
      margin: 0;
      font-size: 22px;
      letter-spacing: 0;
    }

    .title-meta {
      margin-top: 4px;
      color: var(--muted);
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 12px;
    }

    .badge {
      display: inline-flex;
      align-items: center;
      min-width: 88px;
      justify-content: center;
      border-radius: 999px;
      padding: 8px 12px;
      color: white;
      font-weight: 700;
      background: var(--bad);
      white-space: nowrap;
    }

    .badge.ok {
      background: var(--ok);
    }

    .viewer {
      height: calc(100vh - 76px);
      padding: 18px 22px 28px;
      overflow: auto;
    }

    .pager-row {
      display: grid;
      grid-template-columns: 74px 1fr 74px;
      gap: 8px;
      align-items: center;
    }

    .page-info {
      padding: 10px 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #f4f5f6;
      color: var(--ink);
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 13px;
      text-align: center;
    }

    .filter-row {
      display: grid;
      gap: 6px;
      margin-bottom: 12px;
    }

    .filter-label {
      color: var(--muted);
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }

    .sample-list {
      display: grid;
      gap: 14px;
    }

    .sample-card {
      display: grid;
      gap: 10px;
      padding: 14px;
      border: 1px solid var(--line);
      border-radius: 10px;
      background: #fbfaf7;
      box-shadow: var(--shadow);
    }

    .sample-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }

    .sample-title {
      display: flex;
      align-items: baseline;
      gap: 10px;
      min-width: 0;
    }

    .sample-title strong {
      font-size: 17px;
    }

    .sample-id {
      overflow: hidden;
      color: var(--muted);
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 12px;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .source-pill {
      display: inline-flex;
      align-items: center;
      border-radius: 999px;
      padding: 6px 10px;
      color: white;
      background: var(--accent);
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 12px;
      white-space: nowrap;
    }

    .sample-body {
      display: grid;
      gap: 8px;
    }

    .sample-line {
      display: grid;
      gap: 6px;
      padding: 10px 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: white;
    }

    .sample-line-label {
      color: var(--muted);
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }

    .sample-line-value {
      overflow-x: auto;
      color: var(--ink);
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 13px;
      line-height: 1.5;
      white-space: nowrap;
    }

    .obs-frames {
      display: flex;
      gap: 8px;
      overflow-x: auto;
      padding-bottom: 2px;
    }

    .obs-frame-card {
      display: grid;
      flex: 0 0 172px;
      gap: 6px;
      align-content: start;
      padding: 6px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #f8faf9;
    }

    .obs-frame-card img {
      display: block;
      width: 158px;
      height: auto;
      border-radius: 6px;
      background: #eef0f2;
    }

    .obs-frame-caption {
      text-align: center;
      color: var(--muted);
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 12px;
    }

    .empty,
    .error {
      padding: 24px;
      color: var(--muted);
      font-size: 16px;
    }

    .error {
      color: var(--bad);
    }

    @media (max-width: 860px) {
      .app {
        grid-template-columns: 1fr;
      }

      .panel {
        height: auto;
        border-right: 0;
        border-bottom: 1px solid var(--line);
      }

      .viewer {
        height: auto;
      }
    }
  </style>
</head>
<body>
  <main class="app">
    <section class="panel">
      <h1>Rollout trajectory viewer</h1>

    <section class="stat-card">
      <h2>Stats</h2>
      <div id="stats">Loading stats...</div>
    </section>

      <section class="search-card">
        <h2>Search</h2>
        <div class="filter-row">
          <label class="filter-label" for="sourceFilter">Source</label>
          <select id="sourceFilter">
            <option value="">All sources</option>
          </select>
        </div>
        <div class="pager-row">
          <button class="secondary" id="prevButton" type="button">Prev</button>
          <div id="pageInfo" class="page-info">-</div>
          <button id="nextButton" type="button">Next</button>
        </div>
      </section>
    </section>

    <section class="details">
      <div class="episode-title">
        <div>
          <h3 id="episodeTitle">Samples -</h3>
          <div id="episodeMeta" class="title-meta">-</div>
        </div>
        <span id="successBadge" class="badge">5/page</span>
      </div>
      <div id="viewer" class="viewer">
        <div class="empty">Select a page to inspect dataset samples.</div>
      </div>
    </section>
  </main>

  <script>
    const API_BASE = "__SERVER_URL__";
    let stats = null;
    let currentPage = 0;
    let pageCount = 0;
    let currentSource = "";
    const PAGE_SIZE = 5;

    const statsEl = document.getElementById("stats");
    const viewerEl = document.getElementById("viewer");
    const pageInfoEl = document.getElementById("pageInfo");
    const titleEl = document.getElementById("episodeTitle");
    const metaEl = document.getElementById("episodeMeta");
    const badgeEl = document.getElementById("successBadge");
    const sourceFilterEl = document.getElementById("sourceFilter");

    function apiUrl(path, params) {
      const url = new URL(path, API_BASE);
      Object.entries(params || {}).forEach(([key, value]) => url.searchParams.set(key, value));
      return url.toString();
    }

    function escapeHtml(value) {
      return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }

    function formatSourceCounts(sourceCounts) {
      const order = [
        "policy_video_to_policy_executed_steps",
        "idm_recovery_success",
        "full_real_rollout_legacy",
      ];
      return order.map(key => {
        const value = sourceCounts && Number(sourceCounts[key] || 0);
        return `<div class="metric"><span>${escapeHtml(key)}</span><strong>${value}</strong></div>`;
      }).join("");
    }

    function sourceCount(source) {
      if (!stats) return 0;
      if (!source) return Number(stats.samples_total || 0);
      return Number((stats.source_counts || {})[source] || 0);
    }

    function pageCountForSource(source) {
      const count = sourceCount(source);
      return count > 0 ? Math.ceil(count / PAGE_SIZE) : 0;
    }

    function populateSourceFilter(sourceCounts) {
      const order = [
        "policy_video_to_policy_executed_steps",
        "idm_recovery_success",
        "full_real_rollout_legacy",
      ];
      const known = new Set(order);
      const extra = Object.keys(sourceCounts || {}).filter(key => !known.has(key)).sort();
      const sources = order.concat(extra).filter(key => Number((sourceCounts || {})[key] || 0) > 0);
      sourceFilterEl.innerHTML = `
        <option value="">All sources (${Number(stats.samples_total || 0)})</option>
        ${sources.map(source => `
          <option value="${escapeHtml(source)}">${escapeHtml(source)} (${Number(sourceCounts[source] || 0)})</option>
        `).join("")}
      `;
      sourceFilterEl.value = currentSource;
    }

    function setError(message) {
      viewerEl.innerHTML = `<div class="error">${escapeHtml(message)}</div>`;
    }

    function formatPadInfo(pad) {
      if (!pad || typeof pad !== "object") return "-";
      const obsValid = Number(pad.target_obs_valid_frames || 0);
      const obsTotal = Number(pad.target_obs_total_frames || 0);
      const actionValid = Number(pad.target_action_valid_steps || 0);
      const actionTotal = Number(pad.target_action_total_steps || 0);
      const frameChunk = Number(pad.target_action_frame_chunk_size || 0);
      const actionPerFrame = Number(pad.target_action_per_frame || 0);
      const actionShape = frameChunk && actionPerFrame ? ` (${frameChunk}x${actionPerFrame})` : "";
      return [
        `target_obs valid frames: [0, ${obsValid}) / ${obsTotal}`,
        `target_action valid steps: [0, ${actionValid}) / ${actionTotal}${actionShape}`,
      ].join(" | ");
    }

    async function fetchJson(url) {
      const response = await fetch(url);
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.error || `HTTP ${response.status}`);
      }
      return payload;
    }

    async function loadStats() {
      stats = await fetchJson(apiUrl("/api/stats"));
      pageCount = pageCountForSource(currentSource);
      statsEl.innerHTML = `
        <div class="metric"><span>Samples total</span><strong>${stats.samples_total}</strong></div>
        <div class="metric"><span>Page size</span><strong>${stats.page_size}</strong></div>
        <div class="metric"><span>Page count</span><strong>${pageCount}</strong></div>
        ${formatSourceCounts(stats.source_counts || {})}
      `;
      populateSourceFilter(stats.source_counts || {});
      pageInfoEl.textContent = pageCount > 0 ? `1 / ${pageCount}` : "-";
      document.getElementById("prevButton").disabled = true;
      document.getElementById("nextButton").disabled = pageCount <= 1;
      if (sourceCount(currentSource) > 0) {
        await loadPage(0);
      } else {
        viewerEl.innerHTML = `<div class="empty">No samples found.</div>`;
      }
    }

    function sampleView(sample) {
      const obsFrames = sample.target_obs_frames || [];
      const obsBody = obsFrames.length
        ? `<div class="obs-frames">${obsFrames.map(ref => {
            const src = apiUrl(ref.url, { max_width: 240 });
            return `
              <div class="obs-frame-card">
                <img loading="lazy" src="${src}" alt="sample ${sample.index} target_obs frame ${ref.frame}" />
                <div class="obs-frame-caption">#${escapeHtml(ref.frame)}</div>
              </div>
            `;
          }).join("")}</div>`
        : `<div class="empty">No cam_high frames</div>`;
      return `
        <article class="sample-card">
          <div class="sample-head">
            <div class="sample-title">
              <strong>Sample ${escapeHtml(sample.index)}</strong>
              <span class="sample-id">${escapeHtml(sample.sample_id || "")}</span>
            </div>
            <span class="source-pill">${escapeHtml(sample.source || "")}</span>
          </div>
          <div class="sample-body">
            <div class="sample-line">
              <div class="sample-line-label">valid window</div>
              <div class="sample-line-value">${escapeHtml(formatPadInfo(sample.pad))}</div>
            </div>
            <div class="sample-line">
              <div class="sample-line-label">target_obs</div>
              ${obsBody}
            </div>
            <div class="sample-line">
              <div class="sample-line-label">target_action</div>
              <div class="sample-line-value">${escapeHtml(sample.target_action || "-")}</div>
            </div>
          </div>
        </article>
      `;
    }

    async function loadPage(page) {
      pageCount = pageCountForSource(currentSource);
      if (pageCount > 0) {
        page = Math.max(0, Math.min(pageCount - 1, page));
      } else {
        page = 0;
      }
      currentPage = page;
      titleEl.textContent = currentSource ? `Samples: ${currentSource}` : "Samples";
      metaEl.textContent = "Loading";
      badgeEl.textContent = `${PAGE_SIZE}/page`;
      badgeEl.className = "badge ok";
      pageInfoEl.textContent = pageCount > 0 ? `${page + 1} / ${pageCount}` : "-";
      viewerEl.innerHTML = `<div class="empty">Loading page ${page + 1}...</div>`;

      try {
        const params = { page, page_size: PAGE_SIZE };
        if (currentSource) params.source = currentSource;
        const payload = await fetchJson(apiUrl("/api/page", params));
        titleEl.textContent = currentSource ? `Samples: ${currentSource}` : "Samples";
        metaEl.textContent = `${payload.samples.length} samples on page ${payload.page + 1}, ${payload.samples_total} matching samples`;
        badgeEl.textContent = `${payload.page_size}/page`;
        badgeEl.className = "badge ok";
        pageCount = Number(payload.page_count || pageCount || 0);
        pageInfoEl.textContent = pageCount > 0 ? `${payload.page + 1} / ${pageCount}` : "-";
        if (!payload.samples.length) {
          viewerEl.innerHTML = `<div class="empty">This page has no samples.</div>`;
          return;
        }
        viewerEl.innerHTML = `
          <div class="sample-list">
            ${payload.samples.map(sampleView).join("")}
          </div>
        `;
        document.getElementById("prevButton").disabled = payload.page <= 0;
        document.getElementById("nextButton").disabled = payload.page_count <= 0 || payload.page >= payload.page_count - 1;
      } catch (error) {
        badgeEl.textContent = "Error";
        badgeEl.className = "badge";
        metaEl.textContent = "-";
        document.getElementById("prevButton").disabled = true;
        document.getElementById("nextButton").disabled = true;
        setError(error.message);
      }
    }

    document.getElementById("prevButton").addEventListener("click", () => {
      if (currentPage > 0) loadPage(currentPage - 1);
    });
    document.getElementById("nextButton").addEventListener("click", () => {
      if (pageCount <= 0 || currentPage < pageCount - 1) loadPage(currentPage + 1);
    });
    sourceFilterEl.addEventListener("change", () => {
      currentSource = sourceFilterEl.value;
      pageCount = pageCountForSource(currentSource);
      loadPage(0);
    });

    loadStats().catch(error => {
      statsEl.innerHTML = `<div class="error">${escapeHtml(error.message)}</div>`;
      setError("Could not load dataset stats. Check that dataset_server.py is running.");
    });
  </script>
</body>
</html>
"""


class ClientHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_url = DEFAULT_SERVER_URL

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path not in {"/", "/index.html"}:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        html = HTML_TEMPLATE.replace("__SERVER_URL__", self.server_url.rstrip("/") + "/").encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)

    def log_message(self, fmt: str, *args) -> None:
        print(f"{self.address_string()} - {fmt % args}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the RoboTwin rollout visualization HTML client.")
    parser.add_argument("--server-url", default=DEFAULT_SERVER_URL, help="URL of rollout_server.py.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18776)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ClientHandler.server_url = args.server_url
    server = ThreadingHTTPServer((args.host, args.port), ClientHandler)
    print(f"Rollout HTML client listening on http://{args.host}:{args.port}")
    print(f"API server: {args.server_url}")
    server.serve_forever()


if __name__ == "__main__":
    main()
