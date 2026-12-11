#!/usr/bin/env python3
"""HTML client for the RoboTwin rollout visualization API."""

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse


DEFAULT_SERVER_URL = "http://127.0.0.1:18777"


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>JEV recovery rollout viewer</title>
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
      --recovery: #f7dfc4;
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
    button {
      min-width: 0;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px 12px;
      font: inherit;
      color: var(--ink);
      background: white;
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

    .chunk {
      display: grid;
      gap: 12px;
      margin-bottom: 18px;
      padding: 14px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fbfaf7;
    }

    .chunk-head {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      align-items: center;
      gap: 12px;
    }

    .chunk-title {
      display: flex;
      grid-column: 1 / -1;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
      min-width: 0;
    }

    .chunk-title strong {
      font-size: 17px;
    }

    .sample-id {
      color: var(--muted);
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 12px;
      overflow-wrap: anywhere;
    }

    .jev-cost {
      flex: 0 0 auto;
      color: #075985;
      background: #e0f2fe;
      border: 1px solid #bae6fd;
      border-radius: 999px;
      padding: 2px 8px;
      white-space: nowrap;
    }

    .chunk-prompt {
      min-width: 0;
    }

    .mismatch {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      justify-content: flex-end;
    }

    .chunk-badges {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      justify-content: flex-end;
      align-items: center;
    }

    .pill {
      border-radius: 999px;
      padding: 6px 10px;
      color: white;
      background: var(--ok);
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 12px;
      white-space: nowrap;
    }

    .pill.bad {
      background: var(--bad);
    }

    .pill.unknown {
      background: var(--warn);
    }

    .pill.valid {
      background: var(--ok);
    }

    .pill.invalid {
      background: var(--bad);
    }

    .media-stack {
      display: grid;
      gap: 12px;
    }

    .media-title,
    .sequence-title {
      display: flex;
      justify-content: space-between;
      gap: 10px;
      padding: 10px 12px;
      border-bottom: 1px solid var(--line);
      font-size: 13px;
      font-weight: 700;
    }

    .media-row {
      min-width: 0;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: white;
    }

    .media-row.video .media-title {
      background: var(--video);
    }

    .sequence-title {
      background: #f4f5f6;
    }

    .source-group {
      display: grid;
      align-content: start;
      min-width: 0;      /* 新增 */
      width: 100%;       /* 新增 */
      border-radius: 8px;
    }

    .action-variance {
      display: grid;
      gap: 8px;
      margin-top: 12px;
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fdfdfb;
    }

    .action-variance-label {
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }

    .action-variance-value {
      overflow-x: auto;
      padding: 10px 12px;
      border-radius: 8px;
      background: #f4f5f6;
      color: var(--ink);
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 13px;
      line-height: 1.5;
      white-space: nowrap;
    }

    .source-label {
      position: sticky;
      left: 0;
      z-index: 2;
      width: fit-content;
      margin: 8px 8px 0;
      border-radius: 999px;
      padding: 5px 9px;
      color: var(--ink);
      background: rgba(255, 255, 255, 0.78);
      border: 1px solid var(--line);
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 12px;
      font-weight: 700;
    }

    .source-group.video {
      background: var(--video);
    }

    .source-group.policy {
      background: var(--policy);
    }

    .source-group.idm {
      background: var(--idm);
    }

    .source-group.recovery {
      background: var(--recovery);
    }

    .recovery-summary {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 8px;
      padding: 10px 12px;
      border: 1px solid #d99a54;
      border-radius: 8px;
      background: #fff7ed;
      color: #6f3c08;
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 12px;
    }

    .frames {
      display: flex;
      gap: 8px;
      padding: 10px;
      overflow-x: auto;
    }

    .frame-card {
      display: grid;
      flex: 0 0 164px;
      gap: 6px;
      align-content: start;
      padding: 6px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #ffffff;
    }

    .frame-card img {
      display: block;
      width: 150px;
      height: auto;
      border-radius: 6px;
      background: #eef0f2;
    }

    .frame-card.policy {
      background: var(--policy);
    }

    .frame-card.idm {
      background: var(--idm);
    }

    .caption {
      text-align: center;
      color: var(--muted);
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 12px;
    }

    .comparator {
      display: grid;
      gap: 6px;
      min-height: 88px;
      padding: 7px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: rgba(255, 255, 255, 0.72);
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: 11px;
      line-height: 1.35;
    }

    .compare-block {
      display: grid;
      gap: 3px;
    }

    .compare-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      color: var(--ink);
      font-weight: 700;
    }

    .compare-status {
      width: 8px;
      height: 8px;
      flex: 0 0 8px;
      border-radius: 999px;
      background: var(--ok);
    }

    .compare-status.bad {
      background: var(--bad);
    }

    .compare-status.unknown {
      background: var(--warn);
    }

    .compare-metric {
      display: flex;
      justify-content: space-between;
      gap: 6px;
      color: var(--muted);
    }

    .compare-metric span:first-child {
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .compare-metric span:last-child {
      color: var(--ink);
      font-variant-numeric: tabular-nums;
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
      <h1>JEV recovery rollout viewer</h1>

      <section class="stat-card">
        <h2>Stats</h2>
        <div id="stats">Loading stats...</div>
      </section>

      <section class="search-card">
        <h2>Search</h2>
        <div class="search-row">
          <input id="episodeInput" type="number" min="0" step="1" placeholder="Episode" />
          <button class="secondary" id="prevButton" type="button">Prev</button>
          <button id="nextButton" type="button">Next</button>
        </div>
      </section>
    </section>

    <section class="details">
      <div class="episode-title">
        <div>
          <h3 id="episodeTitle">Episode -</h3>
          <div id="episodeMeta" class="title-meta">-</div>
        </div>
        <span id="successBadge" class="badge">Unknown</span>
      </div>
      <div id="viewer" class="viewer">
        <div class="empty">Select an episode to inspect rollout chunks.</div>
      </div>
    </section>
  </main>

  <script>
    const API_BASE = "__SERVER_URL__";
    let stats = null;
    let currentEpisode = null;

    const statsEl = document.getElementById("stats");
    const viewerEl = document.getElementById("viewer");
    const inputEl = document.getElementById("episodeInput");
    const titleEl = document.getElementById("episodeTitle");
    const metaEl = document.getElementById("episodeMeta");
    const badgeEl = document.getElementById("successBadge");

    function apiUrl(path, params) {
      const url = new URL(path, API_BASE);
      Object.entries(params || {}).forEach(([key, value]) => url.searchParams.set(key, value));
      return url.toString();
    }

    function compactList(values) {
      if (!values || values.length === 0) return "-";
      if (values.length <= 80) return values.join(", ");
      return `${values.slice(0, 80).join(", ")} ... (${values.length} total)`;
    }

    function escapeHtml(value) {
      return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }

    function setError(message) {
      viewerEl.innerHTML = `<div class="error">${escapeHtml(message)}</div>`;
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
      statsEl.innerHTML = `
        <div class="metric"><span>Files</span><strong>${stats.file_count}</strong></div>
        <div class="metric"><span>Episodes total</span><strong>${stats.episodes_total}</strong></div>
        <div class="metric"><span>Successful episodes</span><strong>${stats.success_total}</strong></div>
        <div class="indices">${escapeHtml(compactList(stats.success_indices))}</div>
        <div class="metric"><span>Failed episodes</span><strong>${stats.failed_total}</strong></div>
        <div class="indices">${escapeHtml(compactList(stats.failed_indices))}</div>
        ${stats.jev_total_cost_usd !== null && stats.jev_total_cost_usd !== undefined
          ? `<div class="metric"><span>Jev cost (evaluation)</span><strong>${escapeHtml(formatUsd(stats.jev_total_cost_usd))}</strong></div>`
          : ""}
      `;
      if (stats.episode_indices.length > 0) {
        await loadEpisode(stats.episode_indices[0]);
      } else {
        viewerEl.innerHTML = `<div class="empty">No rollout episodes found.</div>`;
      }
    }

    function frameCard(ref, source) {
      const src = apiUrl(ref.url, { max_width: 240 });
      return `
        <div class="frame-card">
          <img loading="lazy" src="${src}" alt="${source} frame ${ref.frame}" />
          <div class="caption">#${ref.frame}</div>
        </div>
      `;
    }

    function sourceGroup(kind, title, frames) {
      const body = frames.length
        ? frames.map(ref => frameCard(ref, title)).join("")
        : `<div class="empty">No frames</div>`;
      return `
        <div class="source-group ${kind}">
          <div class="source-label">${escapeHtml(title)} (${frames.length})</div>
          <div class="frames">${body}</div>
        </div>
      `;
    }

    function formatComparatorNumber(value) {
      if (value === null || value === undefined || value === "") return "-";
      const num = Number(value);
      if (!Number.isFinite(num)) return "-";
      if (Math.abs(num) >= 100) return num.toFixed(1);
      if (Math.abs(num) >= 10) return num.toFixed(2);
      return num.toFixed(3);
    }

    function compareStatusClass(value) {
      if (value === true) return "";
      if (value === false) return "bad";
      return "unknown";
    }

    function detectorStatusClass(value) {
      if (value === true) return "bad";
      if (value === false) return "";
      return "unknown";
    }

    function compareMetric(label, value) {
      return `
        <div class="compare-metric">
          <span>${escapeHtml(label)}</span>
          <span>${escapeHtml(formatComparatorNumber(value))}</span>
        </div>
      `;
    }

    function compareText(label, value) {
      const text = value === null || value === undefined || value === "" ? "-" : String(value);
      return `
        <div class="compare-metric">
          <span>${escapeHtml(label)}</span>
          <span>${escapeHtml(text)}</span>
        </div>
      `;
    }

    function classProbabilityMetrics(probabilities) {
      if (!probabilities || typeof probabilities !== "object") return "";
      if (probabilities.current_recoverable !== undefined) {
        return [
          compareMetric("current recoverable", probabilities.current_recoverable),
          compareMetric("current escalating", probabilities.current_escalating),
          compareMetric("current terminal", probabilities.current_terminal),
          compareMetric("future any risk", probabilities.future_any_risk),
        ].join("");
      }
      if (
        probabilities.interaction_failure !== undefined ||
        probabilities.task_state_disruption !== undefined
      ) {
        return [
          compareMetric("interaction failure", probabilities.interaction_failure),
          compareMetric("task disruption", probabilities.task_state_disruption),
        ].join("");
      }
      return [
        compareMetric("P(normal)", probabilities.normal),
        compareMetric("P(deviation)", probabilities.deviation),
        compareMetric("P(unrecoverable)", probabilities.unrecoverable),
      ].join("");
    }

    function comparatorView(comparator, detectorHistory) {
      if ((!comparator || (!comparator.dino && !comparator.flow)) && !detectorHistory) {
        return "";
      }

      const dino = comparator && comparator.dino
        ? `
          <div class="compare-block">
            <div class="compare-head">
              <span>DINO</span>
              <span class="compare-status ${compareStatusClass(comparator.dino.match_ok)}"></span>
            </div>
            ${compareMetric("consistent prob", comparator.dino.consistent_prob)}
          </div>
        `
        : "";

      const flow = comparator && comparator.flow
        ? `
          <div class="compare-block">
            <div class="compare-head">
              <span>FLOW</span>
              <span class="compare-status ${compareStatusClass(comparator.flow.match_ok)}"></span>
            </div>
            ${compareMetric("angle_wasserstein", comparator.flow.angle_wasserstein)}
            ${compareMetric("pca_mode1_cos", comparator.flow.pca_mode1_cos)}
            ${compareMetric("pca_mode2_cos", comparator.flow.pca_mode2_cos)}
          </div>
        `
        : "";

      const detector = detectorHistory
        ? `
          <div class="compare-block">
            <div class="compare-head">
              <span>SAFE${detectorHistory.model_version === "jev" ? " Jev plan monitor" : detectorHistory.model_version === "v25" ? " V25 onset" : detectorHistory.model_version === "v26" ? " V26 intervention" : detectorHistory.model_version === "v20" ? " v20" : ""}</span>
              <span class="compare-status ${detectorStatusClass(
                detectorHistory.model_version === "jev"
                  ? Boolean(detectorHistory.deviation_latched)
                  : detectorHistory.replan !== undefined
                  ? detectorHistory.replan
                  : detectorHistory.mismatch
              )}"></span>
            </div>
            ${detectorHistory.model_version === "jev"
              ? [
                  compareMetric("P(plan deviation)", detectorHistory.deviation_probability),
                  compareMetric("deviation threshold", detectorHistory.deviation_threshold),
                  compareMetric("P(stable retry state)", detectorHistory.stable_retry_state_visible),
                  compareMetric("stability threshold", detectorHistory.stability_threshold),
                  compareText("deviation latched", detectorHistory.deviation_latched),
                  compareText("recovery actionable", detectorHistory.recovery_actionable),
                  detectorHistory.recovery_cancelled_at_chunk_end
                    ? compareText("chunk-end recovery", "cancelled → replan")
                    : "",
                ].join("")
              : detectorHistory.model_version === "v25" || detectorHistory.model_version === "v26"
              ? [
                  compareMetric(`p${detectorHistory.onset_horizon ?? "?"}`, detectorHistory.onset_probability),
                  compareMetric("threshold", detectorHistory.threshold),
                  compareText("trigger", `${detectorHistory.comparison || ">"} threshold`),
                ].join("")
              : detectorHistory.model_version === "v20"
              ? compareMetric("delta progress", detectorHistory.delta_progress)
              : compareMetric(
                  detectorHistory.model_version === "v23" ? "progress velocity" : "progress_rate",
                  detectorHistory.model_version === "v23"
                    ? detectorHistory.progress_velocity_ratio
                    : detectorHistory.progress_rate
                )}
            ${!(["v25", "v26", "jev"].includes(detectorHistory.model_version)) && detectorHistory.interaction_failure !== undefined
              ? compareMetric("interaction failure", detectorHistory.interaction_failure)
              : ""}
            ${!(["v25", "v26", "jev"].includes(detectorHistory.model_version)) && detectorHistory.task_state_disruption !== undefined
              ? compareMetric("task disruption", detectorHistory.task_state_disruption)
              : ""}
            ${detectorHistory.model_version !== "v20" && !(["v25", "v26", "jev"].includes(detectorHistory.model_version))
              ? compareMetric("risk_rate", detectorHistory.risk_rate)
              : ""}
            ${detectorHistory.replan_reason
              ? compareText("replan reason", detectorHistory.replan_reason)
              : ""}
            ${!(["v25", "v26", "jev"].includes(detectorHistory.model_version)) ? compareMetric("dtw_match_pred_idx", detectorHistory.dtw_match_pred_idx) : ""}
            ${compareMetric("history_len", detectorHistory.history_len)}
            ${detectorHistory.global_update !== undefined ? compareMetric("global_update", detectorHistory.global_update) : ""}
            ${detectorHistory.model_version !== "v20" && !(["v25", "v26", "jev"].includes(detectorHistory.model_version))
              ? classProbabilityMetrics(detectorHistory.class_probabilities)
              : ""}
          </div>
        `
        : "";

      return `<div class="comparator">${dino}${flow}${detector}</div>`;
    }

    function observationFrames(policyFrames, idmFrames) {
      const frames = [
        ...(policyFrames || []).map(x => ({...x, source: "policy"})),
        ...(idmFrames || []).map(x => ({...x, source: "idm"})),
      ];

      if (frames.length === 0) {
        return `<div class="empty">No observations</div>`;
      }

      return frames.map(ref => {
        const src = apiUrl(ref.url, { max_width: 240 });

        return `
          <div class="frame-card ${ref.source}">
            <img loading="lazy"
                src="${src}"
                alt="${ref.source} frame ${ref.frame}" />
            <div class="caption">
              ${ref.source} #${ref.frame}
            </div>
            ${comparatorView(ref.comparator, ref.detector_history)}
          </div>
        `;
      }).join("");
    }

    function mismatchPill(label, value) {
      const text = `${label}: ${value}`;
      const cls = value === true ? "bad" : value === false ? "" : "unknown";
      return `<span class="pill ${cls}">${escapeHtml(text)}</span>`;
    }

    function validPill(label, value) {
      const text = `${label}: ${value}`;
      const cls = value === true ? "valid" : value === false ? "invalid" : "unknown";
      return `<span class="pill ${cls}">${escapeHtml(text)}</span>`;
    }

    function formatVarianceVector(values) {
      if (!Array.isArray(values) || values.length === 0) {
        return "[]";
      }
      return `[${values.map(value => {
        const num = Number(value);
        if (!Number.isFinite(num)) return "NaN";
        return num.toFixed(4);
      }).join(", ")}]`;
    }

    function jevChunkCost(cost) {
      const value = formatUsd(cost);
      return value ? `Jev cost: ${value}` : "";
    }

    function formatUsd(cost) {
      const value = Number(cost);
      return Number.isFinite(value) ? `$${value.toFixed(6)}` : "";
    }

    function chunkView(chunk) {
      const recovery = chunk.recovery || {};
      const recoverySummary = recovery.triggered
        ? `
          <div class="recovery-summary">
            <span>Recovery #${escapeHtml(recovery.index ?? "?")}</span>
            <span>trigger chunk ${escapeHtml(chunk.chunk)} → anchor ${escapeHtml(recovery.anchor_chunk ?? "?")}</span>
            <span>anchor reason: ${escapeHtml(recovery.anchor_reason ?? "?")}</span>
            <span>reverse actions: ${escapeHtml(recovery.reversed_actions ?? "?")}</span>
            <span>cache rebuilt: ${escapeHtml(recovery.cache_rebuilt)}</span>
            <span>cache rebased: ${escapeHtml(recovery.cache_rebased_to_current_observation)}</span>
            <span>retry: ${escapeHtml(recovery.session_retry_index ?? "?")} · total: ${escapeHtml(recovery.total_retry_count ?? "?")}</span>
            <span>TraceFlow: ${escapeHtml(recovery.traceflow_enabled)} · failures: ${escapeHtml(recovery.failure_trajectory_count ?? 0)}</span>
          </div>
        `
        : "";
      const recoveryLimit = recovery.limit_exceeded
        ? `<span class="pill bad">recovery limit: ${escapeHtml(recovery.limit_reason || "reached")}</span>`
        : "";
      return `
        <article class="chunk">
          <div class="chunk-head">
            <div class="chunk-title">
              <strong>Chunk ${escapeHtml(chunk.chunk)}</strong>
              <span class="sample-id">${escapeHtml(chunk.sample_id || "")}</span>
              ${chunk.jev_chunk_cost_usd !== null && chunk.jev_chunk_cost_usd !== undefined
                ? `<span class="sample-id jev-cost">${escapeHtml(jevChunkCost(chunk.jev_chunk_cost_usd))}</span>`
                : ""}
            </div>
            <div class="chunk-prompt">${escapeHtml(chunk.prompt || "")}</div>
            <div class="chunk-badges">
              ${recovery.is_anchor ? '<span class="pill unknown">recovery anchor</span>' : ""}
              ${recovery.triggered ? '<span class="pill bad">recovery trigger</span>' : ""}
              ${recoveryLimit}
              <div class="mismatch">
                ${mismatchPill("policy_mismatch", chunk.policy_mismatch)}
              </div>
            </div>
          </div>
          <div class="media-stack">
            ${recoverySummary}
            <section class="media-row video">
              <div class="media-title">
                <span>policy_video prediction</span>
                <span>${(chunk.policy_video || []).length}</span>
              </div>
              ${sourceGroup("video", "policy_video", chunk.policy_video || [])}
            </section>
            <section class="media-row execution">
              <div class="sequence-title">
                <span>executed observations</span>
                <span>${(chunk.policy_observations || []).length + (chunk.idm_observations || []).length}</span>
              </div>
              <div class="frames">
                ${observationFrames(
                  chunk.policy_observations || [], []
                )}
              </div>
            </section>
            ${recovery.triggered ? `
              <section class="media-row execution">
                <div class="sequence-title">
                  <span>physical reverse-to-anchor observations</span>
                  <span>${(chunk.recovery_observations || []).length}</span>
                </div>
                ${sourceGroup(
                  "recovery",
                  "recovery reverse path",
                  chunk.recovery_observations || []
                )}
              </section>
            ` : ""}
          </div>
        </article>
      `;
    }

    async function loadEpisode(episode) {
      currentEpisode = episode;
      inputEl.value = episode;
      titleEl.textContent = `Episode ${episode}`;
      metaEl.textContent = "Loading";
      badgeEl.textContent = "Loading";
      badgeEl.className = "badge";
      viewerEl.innerHTML = `<div class="empty">Loading episode ${escapeHtml(episode)}...</div>`;

      try {
        const payload = await fetchJson(apiUrl("/api/episode", { episode }));
        titleEl.textContent = `Episode ${payload.episode}`;
        const episodeCost = formatUsd(payload.jev_episode_cost_usd);
        metaEl.textContent = `${payload.chunks.length} chunks · ${payload.recovery_count || 0} recoveries${episodeCost ? ` · Jev cost: ${episodeCost}` : ""}`;
        badgeEl.textContent = payload.success ? "Success" : "Failed";
        badgeEl.className = `badge ${payload.success ? "ok" : ""}`;
        if (!payload.chunks.length) {
          viewerEl.innerHTML = `<div class="empty">This episode has no chunks.</div>`;
          return;
        }
        viewerEl.innerHTML = payload.chunks.map(chunkView).join("");
      } catch (error) {
        badgeEl.textContent = "Error";
        badgeEl.className = "badge";
        metaEl.textContent = "-";
        setError(error.message);
      }
    }

    function nearestEpisode(delta) {
      if (!stats || !stats.episode_indices.length) return null;
      const target = Number(inputEl.value);
      const indices = stats.episode_indices.map(Number).filter(Number.isFinite).sort((a, b) => a - b);
      if (!indices.length) return stats.episode_indices[0];
      let pos = indices.findIndex(value => value >= target);
      if (pos === -1) pos = indices.length - 1;
      if (indices[pos] !== target && delta < 0) pos -= 1;
      pos = Math.max(0, Math.min(indices.length - 1, pos + delta));
      return indices[pos];
    }

    inputEl.addEventListener("change", () => {
      if (inputEl.value !== "") loadEpisode(inputEl.value);
    });
    inputEl.addEventListener("keydown", event => {
      if (event.key === "Enter" && inputEl.value !== "") loadEpisode(inputEl.value);
    });
    document.getElementById("prevButton").addEventListener("click", () => {
      const episode = nearestEpisode(-1);
      if (episode !== null) loadEpisode(episode);
    });
    document.getElementById("nextButton").addEventListener("click", () => {
      const episode = nearestEpisode(1);
      if (episode !== null) loadEpisode(episode);
    });

    loadStats().catch(error => {
      statsEl.innerHTML = `<div class="error">${escapeHtml(error.message)}</div>`;
      setError("Could not load rollout stats. Check that rollout_server.py is running.");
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
    parser = argparse.ArgumentParser(description="Serve the RoboTwin JEV-recovery rollout visualization HTML client.")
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
