"""Secure localhost SafeVision 2.0 Streaming Service & Companion Web Player.

Security & safety guarantees:
- Binds strictly to 127.0.0.1 by default (never exposed publicly without explicit opt-in).
- Requires session bearer token authentication on API & stream routes.
- Enforces strict allowlisted movie root directories (blocks directory traversal).
- Opens original movies read-only and SQLite metadata caches read-only (mode=ro).
- Stores temporary HLS segments only inside an isolated session directory and
  cleans them up on session close.
- Never modifies, renames, moves, or deletes original movies.
- Includes optional read-only Plex Media Server REST API library lookup
  (official PMS API on localhost:32400 with user-provided X-Plex-Token).
"""

from __future__ import annotations

import argparse
import os
import secrets
import subprocess
import tempfile
import threading
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse

from .cache import SafeVisionMetadataCache
from .gpu_compositor import cleanup_temp_session_dir, render_streaming_hls_window
from .media_library import (
    DEFAULT_LIBRARY_CONFIG_PATH,
    DEFAULT_MOVIE_LIBRARY_PATH,
    DEFAULT_TV_LIBRARY_PATH,
    LibraryConfig,
    LibraryFolder,
    MediaCatalog,
    query_plex_libraries_readonly,
)


@dataclass
class StreamingServiceConfig:
    cache_db_path: Path
    allowed_movie_roots: list[Path]
    temp_root: Path = field(default_factory=lambda: Path(tempfile.gettempdir()) / "safevision_v2_streams")
    host: str = "127.0.0.1"
    port: int = 8765
    auth_token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    default_buffer_seconds: int = 15
    plex_base_url: str | None = "http://127.0.0.1:32400"
    plex_token: str | None = None
    tv_roots: list[Path] = field(default_factory=list)
    library_config_path: Path | None = None
    library_config: LibraryConfig | None = None
    queue_db_path: Path | None = None
    extra_cache_dbs: list[Path] = field(default_factory=list)


validate_allowed_media_path = None  # bound below to validate_allowed_movie_path


def validate_allowed_movie_path(candidate_path: str | Path, allowed_roots: Sequence[Path]) -> Path:
    """Canonicalize and verify that a movie path lies strictly inside an allowlisted root."""
    if not allowed_roots:
        raise PermissionError("No allowlisted movie roots configured")
    raw = str(candidate_path)
    if "\x00" in raw:
        raise PermissionError("Null byte in path")
    resolved = Path(raw).resolve()
    for root in allowed_roots:
        resolved_root = Path(root).resolve()
        if resolved == resolved_root or resolved_root in resolved.parents:
            if not resolved.is_file():
                raise FileNotFoundError(f"Movie file not found: {resolved}")
            return resolved
    raise PermissionError(f"Path outside allowlisted media directories: {resolved}")


validate_allowed_media_path = validate_allowed_movie_path


def probe_plex_identity_readonly(plex_base_url: str, timeout_sec: float = 3.0) -> dict[str, Any]:
    """Read-only probe of Plex Media Server's official /identity endpoint."""
    base = plex_base_url.rstrip("/")
    req = urllib.request.Request(f"{base}/identity", headers={"Accept": "application/xml"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = resp.read()
            root = ET.fromstring(body)
            return {
                "reachable": True,
                "http_status": resp.status,
                "version": root.attrib.get("version"),
                "machine_identifier": root.attrib.get("machineIdentifier"),
                "claimed": root.attrib.get("claimed"),
                "base_url": base,
            }
    except Exception as exc:
        return {
            "reachable": False,
            "base_url": base,
            "error": f"{type(exc).__name__}: {exc}",
        }


def query_plex_movies_readonly(plex_base_url: str, plex_token: str, timeout_sec: float = 5.0) -> list[dict[str, Any]]:
    """Read-only query against official Plex Media Server REST API (/library/sections)."""
    base = plex_base_url.rstrip("/")
    req = urllib.request.Request(
        f"{base}/library/sections",
        headers={"X-Plex-Token": plex_token, "Accept": "application/xml"},
    )
    movies: list[dict[str, Any]] = []
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        root = ET.fromstring(resp.read())
    for directory in root.findall(".//Directory"):
        if directory.attrib.get("type") != "movie":
            continue
        sec_key = directory.attrib.get("key")
        if not sec_key:
            continue
        sec_req = urllib.request.Request(
            f"{base}/library/sections/{sec_key}/all",
            headers={"X-Plex-Token": plex_token, "Accept": "application/xml"},
        )
        with urllib.request.urlopen(sec_req, timeout=timeout_sec) as sresp:
            sroot = ET.fromstring(sresp.read())
        for video in sroot.findall(".//Video"):
            part = video.find(".//Part")
            movies.append(
                {
                    "rating_key": video.attrib.get("ratingKey"),
                    "title": video.attrib.get("title"),
                    "year": video.attrib.get("year"),
                    "content_rating": video.attrib.get("contentRating"),
                    "file_path": part.attrib.get("file") if part is not None else None,
                }
            )
    return movies


_COMPANION_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>SafeVision 2.0 — Movies &amp; TV Shows Companion Player</title>
<style>
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, sans-serif; background: #0b1220; color: #e2e8f0; margin: 20px auto; max-width: 1240px; padding: 0 16px; }
  h1 { color: #38bdf8; margin: 0 0 4px 0; font-size: 24px; }
  h2 { color: #f1f5f9; margin: 0 0 10px 0; font-size: 18px; }
  .sub { color: #94a3b8; margin: 0 0 16px 0; font-size: 13px; }
  .card { background: #162033; border-radius: 10px; padding: 16px; margin-bottom: 16px; border: 1px solid #293852; }
  button { padding: 8px 13px; border: 0; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 13px; }
  .btn-orig { background: #475569; color: #fff; }
  .btn-orig:hover { background: #64748b; }
  .btn-edit { background: #0284c7; color: #fff; }
  .btn-edit:hover { background: #0ea5e9; }
  .btn-edit:disabled { background: #1e293b; color: #64748b; cursor: not-allowed; border: 1px solid #334155; }
  .btn-ctl { background: #26344d; color: #e2e8f0; }
  .btn-ctl:hover { background: #36496b; }
  .btn-jump { background: #1e3a5f; color: #7dd3fc; font-size: 12px; padding: 5px 9px; }
  .btn-jump:hover { background: #0369a1; color: #fff; }
  .tab { background: #1e293b; color: #94a3b8; padding: 9px 16px; border-radius: 8px; }
  .tab.active { background: #0284c7; color: #fff; }
  .badge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 700; }
  .badge-orig { background: #475569; color: #fff; }
  .badge-edit { background: #059669; color: #fff; }
  .badge-warn { background: #92400e; color: #fde68a; }
  .badge-info { background: #1e3a5f; color: #7dd3fc; }
  input, select { background: #0b1220; color: #e2e8f0; border: 1px solid #334155; padding: 7px 10px; border-radius: 6px; font-size: 13px; }
  video { width: 100%; max-width: 1160px; background: #000; border-radius: 8px; margin-top: 10px; }
  pre { background: #0b1220; padding: 10px; border-radius: 6px; overflow-x: auto; font-size: 12px; max-height: 220px; }
  .row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 10px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(235px, 1fr)); gap: 14px; }
  .poster-card { background: #0f172a; border: 1px solid #26344d; border-radius: 9px; overflow: hidden; display: flex; flex-direction: column; }
  .poster-art { height: 150px; background: linear-gradient(135deg, #1e3a5f, #0f172a); display: flex; align-items: center; justify-content: center; position: relative; overflow: hidden; }
  .poster-art img { width: 100%; height: 100%; object-fit: cover; }
  .poster-fallback { padding: 12px; text-align: center; font-weight: 700; color: #bae6fd; font-size: 15px; }
  .poster-body { padding: 10px 12px; display: flex; flex-direction: column; gap: 6px; flex: 1; }
  .poster-title { font-weight: 700; font-size: 14px; color: #f8fafc; }
  .poster-meta { font-size: 12px; color: #94a3b8; }
  .ep-row { background: #0f172a; border: 1px solid #26344d; border-radius: 8px; padding: 10px 12px; margin-bottom: 8px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; }
  .hidden { display: none; }
</style>
</head>
<body>
  <div class="row" style="justify-content:space-between;">
    <div>
      <h1>SafeVision 2.0 Companion Player</h1>
      <p class="sub">Movies (<code>D:\Movies</code>) &amp; TV Shows (<code>E:\TV SHOWS</code>) &middot; Localhost-only (127.0.0.1) &middot; Read-only original media</p>
    </div>
    <div id="safetyBadges" class="row">
      <span class="badge badge-warn" id="unattendedBadge">Unattended Queue: DISABLED</span>
      <span class="badge badge-info" id="plexBadge">Plex: Checking...</span>
    </div>
  </div>

  <div class="card">
    <div class="row">
      <label>Session Token: <input id="token" type="password" placeholder="Bearer token" size="30" /></label>
      <input id="searchBox" type="text" placeholder="Search Movies, TV Series, or Episodes (e.g. American Pie, Bluey, S01E02)..." style="flex:1;min-width:260px;" onkeydown="if(event.key==='Enter') runSearch();" />
      <button class="btn-edit" onclick="runSearch()">Search Both</button>
      <button class="btn-ctl" onclick="refreshAll()">Refresh Libraries</button>
    </div>
    <div class="row" style="margin-bottom:0;">
      <button id="tabMovies" class="tab active" onclick="switchTab('movies')">Movies (<span id="cntMovies">0</span>)</button>
      <button id="tabTV" class="tab" onclick="switchTab('tv')">TV Shows (<span id="cntTV">0</span>)</button>
      <button id="tabSearch" class="tab" onclick="switchTab('search')">Search Results</button>
      <button id="tabSettings" class="tab" onclick="switchTab('settings')">Libraries &amp; Queue</button>
      <span id="modeBadge"></span>
    </div>
  </div>

  <div class="card" id="playerCard">
    <div class="row" style="justify-content:space-between;">
      <strong id="nowPlayingTitle" style="color:#7dd3fc;">Select a Movie or TV Episode below to play ORIGINAL or SAFEVISION EDITED</strong>
      <div class="row" style="margin:0;">
        <label>Jump To (<code>MM:SS</code> / <code>H:MM:SS</code>): <input id="seekSec" type="text" value="00:00" placeholder="e.g. 47:25 or 1:06:20" style="width:130px;" onkeydown="if(event.key==='Enter') seekCurrent();" /></label>
        <input id="winSec" type="hidden" value="30" />
        <label>Buf (s): <input id="bufSec" type="number" value="15" min="5" max="60" style="width:58px;" /></label>
        <button class="btn-edit" onclick="seekCurrent()">Jump To Time</button>
        <button class="btn-ctl" onclick="skipBy(30)">+30s</button>
        <button class="btn-ctl" onclick="skipBy(-15)">-15s</button>
        <button class="btn-ctl" onclick="sessionAction('pause')">Pause</button>
        <button class="btn-ctl" onclick="sessionAction('resume')">Resume</button>
        <button class="btn-ctl" onclick="stopSession()">Stop</button>
      </div>
    </div>
    <div class="row" id="quickJumpsRow">
      <span style="color:#94a3b8;font-size:12px;">Quick Jumps (American Pie 2):</span>
      <button class="btn-jump" onclick="quickJump(0)">0:00 Start</button>
      <button class="btn-jump" onclick="quickJump(215)">3:35 Profanity</button>
      <button class="btn-jump" onclick="quickJump(3910)">65:10 W4 Male</button>
      <button class="btn-jump" onclick="quickJump(3948)">65:48 Bed/TV #1</button>
      <button class="btn-jump" onclick="quickJump(3980)">66:20 Bed/TV #2</button>
      <button class="btn-jump" onclick="quickJump(4070)">67:50 Nudity #3</button>
      <button class="btn-jump" onclick="quickJump(5908)">98:28 W5 Breasts</button>
    </div>
    <div id="timelineWrap" style="margin:6px 0;">
      <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px;">
        <span id="movieTimeLabel" style="font-size:18px;font-weight:700;color:#38bdf8;font-variant-numeric:tabular-nums;">Movie Time: 00:00:00 / 00:00:00</span>
        <span id="prefetchLabel" style="font-size:12px;color:#94a3b8;">Ready</span>
      </div>
      <input id="movieSlider" type="range" min="0" max="6640" value="0" step="1" style="width:100%;cursor:pointer;" onchange="onSliderSeek(this.value)" />
    </div>
    <video id="player" controls playsinline></video>
  </div>

  <div class="card" id="panelMovies">
    <div class="row" style="justify-content:space-between;">
      <h2>Movies Library</h2>
      <div class="row" style="margin:0;">
        <label style="font-size:13px;"><input type="checkbox" id="moviesAnalyzedOnly" onchange="loadMoviesGrid(0)" /> Analyzed Only</label>
        <button class="btn-ctl" onclick="loadMoviesGrid(Math.max(0, moviesOffset - 40))">&laquo; Prev</button>
        <span id="moviesPageLabel" style="font-size:12px;color:#94a3b8;">Page 1</span>
        <button class="btn-ctl" onclick="loadMoviesGrid(moviesOffset + 40)">Next &raquo;</button>
      </div>
    </div>
    <div id="moviesGrid" class="grid"></div>
  </div>

  <div class="card hidden" id="panelTV">
    <div id="tvSeriesListView">
      <div class="row" style="justify-content:space-between;">
        <h2>TV Shows Library (Series &rarr; Season &rarr; Episode)</h2>
        <span id="tvStatsLabel" style="font-size:12px;color:#94a3b8;"></span>
      </div>
      <div id="tvSeriesGrid" class="grid"></div>
    </div>
    <div id="tvSeriesDetailView" class="hidden">
      <div class="row" style="justify-content:space-between;">
        <div>
          <button class="btn-ctl" onclick="closeSeriesDetail()">&larr; Back to TV Shows</button>
          <strong id="seriesDetailTitle" style="margin-left:10px;font-size:18px;"></strong>
          <span id="seriesDetailMeta" style="color:#94a3b8;margin-left:8px;font-size:13px;"></span>
        </div>
      </div>
      <div id="seasonTabs" class="row" style="margin-top:8px;"></div>
      <div id="episodeList"></div>
    </div>
  </div>

  <div class="card hidden" id="panelSearch">
    <h2>Unified Search Results (Movies &amp; TV Shows)</h2>
    <div id="searchResultsBox">Enter a search query above.</div>
  </div>

  <div class="card hidden" id="panelSettings">
    <h2>Configured Library Locations</h2>
    <div id="foldersList" style="margin-bottom:12px;"></div>
    <div class="row">
      <input id="newFolderName" type="text" placeholder="Library Name (e.g. 4K Movies or Kids TV)" size="26" />
      <select id="newFolderType"><option value="movie">Movies</option><option value="tv">TV Shows</option></select>
      <input id="newFolderPath" type="text" placeholder="Full folder path (e.g. F:\MoreTV)" size="34" />
      <button class="btn-edit" onclick="addLibraryFolder()">Add Library Folder</button>
    </div>
    <h2 style="margin-top:18px;">Background Analysis Queue (Movies &amp; TV Episodes)</h2>
    <p class="sub">Unattended auto-processing remains <strong>DISABLED</strong> until you explicitly approve it.</p>
    <div id="queueBox"></div>
  </div>

  <div class="card">
    <pre id="status">Ready (127.0.0.1 localhost only)</pre>
  </div>

<script>
let currentSession = null;
let currentRunId = null;
let currentMediaId = null;
let currentMode = null;
let movieDurationSec = 6640;
let chunkStartSec = 0;
let chunkDurationSec = 30;
let prefetchedChunk = null;
let prefetchPromise = null;
let moviesOffset = 0;
let activeSeriesData = null;

// Continuous MediaSource (MSE) streaming state (no 1-minute limit!)
let streamGen = 0;
let activeMediaSource = null;
let activeSourceBuffer = null;
let activeObjectUrl = null;
let mseEnabled = false;
let mseNextChunkSec = 0;
let msePumping = false;
const MSE_CHUNK_SEC = 30;
const MSE_BUFFER_AHEAD_SEC = 180;

function tok() { return document.getElementById('token').value.trim(); }
function hdrs() { return { 'Authorization': 'Bearer ' + tok() }; }
function log(obj) { document.getElementById('status').textContent = typeof obj === 'string' ? obj : JSON.stringify(obj, null, 2); }
function esc(s) { return String(s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function fmtHMS(sec) {
  sec = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  return String(h).padStart(2,'0') + ':' + String(m).padStart(2,'0') + ':' + String(s).padStart(2,'0');
}
function parseTimeInput(raw) {
  const txt = String(raw ?? '').trim();
  if (!txt) return 0;
  if (txt.includes(':')) {
    const parts = txt.split(':').map(x => parseFloat(x.trim()));
    if (parts.some(n => Number.isNaN(n) || n < 0)) return 0;
    if (parts.length === 2) return parts[0] * 60 + parts[1];
    if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  }
  const n = parseFloat(txt);
  return (Number.isNaN(n) || n < 0) ? 0 : n;
}
function artworkHtml(thumbPath, fallbackTitle) {
  if (thumbPath) {
    const src = `/api/plex/artwork?path=${encodeURIComponent(thumbPath)}&token=${encodeURIComponent(tok())}`;
    return `<img src="${src}" alt="${esc(fallbackTitle)}" onerror="this.parentElement.innerHTML='<div class=poster-fallback>${esc(fallbackTitle)}</div>'" />`;
  }
  return `<div class="poster-fallback">${esc(fallbackTitle)}</div>`;
}
function setBadge(mode, sec) {
  const el = document.getElementById('modeBadge');
  if (!mode) { el.innerHTML = ''; return; }
  const cls = mode === 'SAFEVISION_EDITED' ? 'badge badge-edit' : 'badge badge-orig';
  el.innerHTML = `<span class="${cls}">${mode.replace('_',' ')} @ ${fmtHMS(sec)}</span>`;
}
function setPrefetchStatus(msg) { document.getElementById('prefetchLabel').textContent = msg; }

function switchTab(tab) {
  ['movies','tv','search','settings'].forEach(t => {
    document.getElementById('panel' + (t==='tv'?'TV':t.charAt(0).toUpperCase()+t.slice(1))).classList.toggle('hidden', t !== tab);
    document.getElementById('tab' + (t==='tv'?'TV':t.charAt(0).toUpperCase()+t.slice(1))).classList.toggle('active', t === tab);
  });
  if (tab === 'tv') loadTVSeries();
  if (tab === 'settings') { loadFolders(); loadQueue(); }
}

async function loadSummary() {
  const r = await fetch('/api/library/summary', { headers: hdrs() });
  if (!r.ok) return;
  const s = await r.json();
  document.getElementById('cntMovies').textContent = s.movies_count;
  document.getElementById('cntTV').textContent = `${s.tv_series_count} shows / ${s.tv_episodes_count} eps`;
  document.getElementById('tvStatsLabel').textContent = `${s.tv_series_count} series · ${s.tv_episodes_count} episodes · ${s.analyzed_tv_episodes_count} analyzed`;
  document.getElementById('unattendedBadge').textContent = s.unattended_auto_processing_enabled ? 'Unattended Queue: ENABLED' : 'Unattended Queue: DISABLED';
  const pb = document.getElementById('plexBadge');
  pb.textContent = s.plex_connected ? `Plex: Connected (${(s.plex_sections||[]).length} libraries)` : 'Plex: Local Files Mode (Token Optional)';
}

async function loadMoviesGrid(offset = 0) {
  moviesOffset = offset;
  const onlyA = document.getElementById('moviesAnalyzedOnly').checked;
  const r = await fetch(`/api/library/movies?offset=${offset}&limit=40&analyzed_only=${onlyA}`, { headers: hdrs() });
  if (!r.ok) { log('Error loading movies: HTTP ' + r.status); return; }
  const data = await r.json();
  document.getElementById('moviesPageLabel').textContent = `${offset + 1}-${Math.min(data.total, offset + data.items.length)} of ${data.total}`;
  const grid = document.getElementById('moviesGrid');
  grid.innerHTML = '';
  data.items.forEach(m => {
    if (m.analyzed && !currentMediaId) {
      currentMediaId = m.media_id;
      currentRunId = m.run_id;
      if (m.duration_seconds) {
        movieDurationSec = m.duration_seconds;
        document.getElementById('movieSlider').max = Math.floor(movieDurationSec);
      }
    }
    const card = document.createElement('div');
    card.className = 'poster-card';
    const badge = m.analyzed ? '<span class="badge badge-edit">SAFEVISION READY</span>' : '<span class="badge badge-orig">NOT ANALYZED</span>';
    card.innerHTML =
      `<div class="poster-art">${artworkHtml(m.poster_thumb_path, m.title)}</div>` +
      `<div class="poster-body">` +
        `<div class="poster-title">${esc(m.title)} ${m.year ? '('+esc(m.year)+')' : ''}</div>` +
        `<div class="poster-meta">${badge} &middot; ${esc(m.content_rating)}</div>` +
        `<div class="row" style="margin:4px 0 0 0;">` +
          `<button class="btn-orig" onclick="playMedia('${m.media_id}','ORIGINAL','${esc(m.title)}',${m.duration_seconds||0})">ORIGINAL</button>` +
          `<button class="btn-edit" ${m.analyzed?'':'disabled'} onclick="playMedia('${m.media_id}','SAFEVISION_EDITED','${esc(m.title)}',${m.duration_seconds||0})">SAFEVISION</button>` +
          `<button class="btn-ctl" onclick="enqueueMedia('${m.media_id}')">Queue</button>` +
        `</div>` +
      `</div>`;
    grid.appendChild(card);
  });
}

async function loadTVSeries() {
  const r = await fetch('/api/library/tv/series?limit=200', { headers: hdrs() });
  if (!r.ok) return;
  const data = await r.json();
  const grid = document.getElementById('tvSeriesGrid');
  grid.innerHTML = '';
  data.items.forEach(s => {
    const card = document.createElement('div');
    card.className = 'poster-card';
    card.style.cursor = 'pointer';
    card.onclick = () => openSeriesDetail(s.series_id);
    card.innerHTML =
      `<div class="poster-art">${artworkHtml(s.poster_thumb_path, s.title)}</div>` +
      `<div class="poster-body">` +
        `<div class="poster-title">${esc(s.title)} ${s.year ? '('+esc(s.year)+')' : ''}</div>` +
        `<div class="poster-meta">${s.season_count} season(s) &middot; ${s.episode_count} episodes &middot; ${s.analyzed_episode_count} analyzed</div>` +
        `<div class="poster-meta">Rating: ${esc(s.content_rating)}</div>` +
      `</div>`;
    grid.appendChild(card);
  });
}

async function openSeriesDetail(seriesId) {
  const r = await fetch(`/api/library/tv/series/${encodeURIComponent(seriesId)}`, { headers: hdrs() });
  if (!r.ok) return;
  activeSeriesData = await r.json();
  document.getElementById('tvSeriesListView').classList.add('hidden');
  document.getElementById('tvSeriesDetailView').classList.remove('hidden');
  document.getElementById('seriesDetailTitle').textContent = activeSeriesData.title + (activeSeriesData.year ? ` (${activeSeriesData.year})` : '');
  document.getElementById('seriesDetailMeta').textContent = `Rating: ${activeSeriesData.content_rating} · ${(activeSeriesData.seasons||[]).length} seasons`;
  const tabs = document.getElementById('seasonTabs');
  tabs.innerHTML = '';
  (activeSeriesData.seasons || []).forEach((season, idx) => {
    const btn = document.createElement('button');
    btn.className = 'tab' + (idx === 0 ? ' active' : '');
    btn.textContent = `${season.title} (${season.episodes.length})`;
    btn.onclick = () => renderSeasonEpisodes(idx);
    tabs.appendChild(btn);
  });
  if ((activeSeriesData.seasons || []).length > 0) renderSeasonEpisodes(0);
}

function closeSeriesDetail() {
  document.getElementById('tvSeriesDetailView').classList.add('hidden');
  document.getElementById('tvSeriesListView').classList.remove('hidden');
}

function renderSeasonEpisodes(seasonIdx) {
  Array.from(document.getElementById('seasonTabs').children).forEach((b, i) => b.classList.toggle('active', i === seasonIdx));
  const season = activeSeriesData.seasons[seasonIdx];
  const box = document.getElementById('episodeList');
  box.innerHTML = '';
  season.episodes.forEach(ep => {
    const label = `${ep.series_title} ${ep.episode_code} - ${ep.title}`;
    const badge = ep.analyzed ? '<span class="badge badge-edit">SAFEVISION READY</span>' : '<span class="badge badge-orig">NOT ANALYZED</span>';
    const row = document.createElement('div');
    row.className = 'ep-row';
    row.innerHTML =
      `<div><strong>${esc(ep.episode_code)}</strong> &middot; ${esc(ep.title)} ${badge}<div class="poster-meta">${esc(ep.file_path)}</div></div>` +
      `<div class="row" style="margin:0;">` +
        `<button class="btn-orig" onclick="playMedia('${ep.media_id}','ORIGINAL','${esc(label)}',${ep.duration_seconds||0})">Play ORIGINAL</button>` +
        `<button class="btn-edit" ${ep.analyzed?'':'disabled'} onclick="playMedia('${ep.media_id}','SAFEVISION_EDITED','${esc(label)}',${ep.duration_seconds||0})">Play SAFEVISION</button>` +
        `<button class="btn-ctl" onclick="enqueueMedia('${ep.media_id}')">Queue Episode</button>` +
      `</div>`;
    box.appendChild(row);
  });
}

async function runSearch() {
  const q = document.getElementById('searchBox').value.trim();
  switchTab('search');
  const r = await fetch(`/api/library/search?q=${encodeURIComponent(q)}`, { headers: hdrs() });
  if (!r.ok) return;
  const d = await r.json();
  const box = document.getElementById('searchResultsBox');
  let html = `<h3>Movies (${d.movies.length})</h3>`;
  d.movies.forEach(m => {
    html += `<div class="ep-row"><div><strong>${esc(m.title)}</strong> ${m.year?'('+esc(m.year)+')':''}</div><div class="row" style="margin:0;"><button class="btn-orig" onclick="playMedia('${m.media_id}','ORIGINAL','${esc(m.title)}',${m.duration_seconds||0})">ORIGINAL</button><button class="btn-edit" ${m.analyzed?'':'disabled'} onclick="playMedia('${m.media_id}','SAFEVISION_EDITED','${esc(m.title)}',${m.duration_seconds||0})">SAFEVISION</button></div></div>`;
  });
  html += `<h3>TV Series (${d.tv_series.length})</h3>`;
  d.tv_series.forEach(s => {
    html += `<div class="ep-row"><div><strong>${esc(s.title)}</strong> (${s.season_count} seasons, ${s.episode_count} episodes)</div><button class="btn-ctl" onclick="switchTab('tv');openSeriesDetail('${s.series_id}')">Open Series</button></div>`;
  });
  if (d.tv_episodes.length) {
    html += `<h3>Matching TV Episodes (${d.tv_episodes.length})</h3>`;
    d.tv_episodes.forEach(ep => {
      const label = `${ep.series_title} ${ep.episode_code} - ${ep.title}`;
      html += `<div class="ep-row"><div><strong>${esc(ep.series_title)} ${esc(ep.episode_code)}</strong> &middot; ${esc(ep.title)}</div><div class="row" style="margin:0;"><button class="btn-orig" onclick="playMedia('${ep.media_id}','ORIGINAL','${esc(label)}',${ep.duration_seconds||0})">ORIGINAL</button><button class="btn-edit" ${ep.analyzed?'':'disabled'} onclick="playMedia('${ep.media_id}','SAFEVISION_EDITED','${esc(label)}',${ep.duration_seconds||0})">SAFEVISION</button></div></div>`;
    });
  }
  box.innerHTML = html;
}

async function loadFolders() {
  const r = await fetch('/api/library/folders', { headers: hdrs() });
  if (!r.ok) return;
  const d = await r.json();
  const box = document.getElementById('foldersList');
  box.innerHTML = (d.folders || []).map(f =>
    `<div class="ep-row"><div><span class="badge badge-info">${esc(f.media_type.toUpperCase())}</span> <strong>${esc(f.name)}</strong> &middot; <code>${esc(f.path)}</code></div><span style="color:#94a3b8;font-size:12px;">${f.exists ? 'Reachable (Read-Only)' : 'Not Found'}</span></div>`
  ).join('');
}

async function addLibraryFolder() {
  const name = document.getElementById('newFolderName').value.trim();
  const mtype = document.getElementById('newFolderType').value;
  const fpath = document.getElementById('newFolderPath').value.trim();
  if (!fpath) return;
  const r = await fetch(`/api/library/folders?name=${encodeURIComponent(name)}&media_type=${encodeURIComponent(mtype)}&path=${encodeURIComponent(fpath)}`, { method: 'POST', headers: hdrs() });
  log(await r.json());
  await refreshAll();
  await loadFolders();
}

async function enqueueMedia(mediaId) {
  const r = await fetch(`/api/auto-analysis/enqueue?media_id=${encodeURIComponent(mediaId)}`, { method: 'POST', headers: hdrs() });
  const d = await r.json();
  log(d);
  loadQueue();
}

async function loadQueue() {
  const r = await fetch('/api/auto-analysis/queue', { headers: hdrs() });
  if (!r.ok) return;
  const d = await r.json();
  const jobs = d.jobs || [];
  document.getElementById('queueBox').innerHTML = jobs.length
    ? jobs.map(j => `<div class="ep-row"><div><span class="badge badge-info">${esc((j.media_type||'movie').toUpperCase())}</span> <strong>${esc(j.title)}</strong> (${esc(j.status)})<div class="poster-meta">${esc(j.reason)} &middot; Cache: ${esc(j.cache_db_path||'')}</div></div></div>`).join('')
    : '<p class="sub">No queued items yet.</p>';
}

async function refreshAll() {
  await fetch('/api/library/refresh', { method: 'POST', headers: hdrs() });
  await loadSummary();
  await loadMoviesGrid(0);
}

function resetMse() {
  streamGen++;
  msePumping = false;
  mseEnabled = false;
  activeSourceBuffer = null;
  if (activeMediaSource) {
    try { if (activeMediaSource.readyState === 'open') activeMediaSource.endOfStream(); } catch (e) {}
    activeMediaSource = null;
  }
  if (activeObjectUrl) {
    try { URL.revokeObjectURL(activeObjectUrl); } catch (e) {}
    activeObjectUrl = null;
  }
}

function getSupportedMseMime() {
  if (!window.MediaSource) return null;
  const candidates = [
    'video/mp4; codecs="avc1.640028, mp4a.40.2"',
    'video/mp4; codecs="avc1.64001f, mp4a.40.2"',
    'video/mp4; codecs="avc1.42E01E, mp4a.40.2"',
  ];
  for (const m of candidates) {
    if (MediaSource.isTypeSupported(m)) return m;
  }
  return null;
}

function waitSourceBufferReady(sb) {
  return new Promise((resolve, reject) => {
    if (!sb.updating) { resolve(); return; }
    const onEnd = () => { sb.removeEventListener('updateend', onEnd); sb.removeEventListener('error', onErr); resolve(); };
    const onErr = (e) => { sb.removeEventListener('updateend', onEnd); sb.removeEventListener('error', onErr); reject(e); };
    sb.addEventListener('updateend', onEnd);
    sb.addEventListener('error', onErr);
  });
}

async function appendMseBuffer(sb, arrayBuf) {
  await waitSourceBufferReady(sb);
  sb.appendBuffer(arrayBuf);
  await waitSourceBufferReady(sb);
}

async function pumpMseChunks(genId) {
  if (msePumping || genId !== streamGen || !mseEnabled || !currentSession || currentMode !== 'SAFEVISION_EDITED') return;
  msePumping = true;
  const v = document.getElementById('player');
  try {
    while (genId === streamGen && mseEnabled && currentSession && activeSourceBuffer && activeMediaSource && activeMediaSource.readyState === 'open') {
      if (mseNextChunkSec >= movieDurationSec - 0.5) {
        await waitSourceBufferReady(activeSourceBuffer);
        if (genId === streamGen && activeMediaSource.readyState === 'open') {
          try { activeMediaSource.endOfStream(); } catch (e) {}
        }
        setPrefetchStatus('Buffered continuously to end of movie');
        break;
      }
      // Check how much continuous video is already buffered ahead of current playhead
      let bufferedAhead = 0;
      if (v.buffered && v.buffered.length > 0) {
        const bufEnd = v.buffered.end(v.buffered.length - 1);
        bufferedAhead = Math.max(0, bufEnd - (v.currentTime || 0));
      }
      if (bufferedAhead >= MSE_BUFFER_AHEAD_SEC) {
        setPrefetchStatus(`Continuous stream active (${Math.round(bufferedAhead)}s buffered ahead · no 1-min limit)`);
        break;
      }
      // Evict watched video > 60s behind playhead so browser memory stays low across full movie
      if (v.buffered && v.buffered.length > 0 && v.currentTime > 75) {
        const bufStart = v.buffered.start(0);
        const evictTo = v.currentTime - 45;
        if (evictTo > bufStart + 15) {
          try {
            await waitSourceBufferReady(activeSourceBuffer);
            activeSourceBuffer.remove(bufStart, evictTo);
            await waitSourceBufferReady(activeSourceBuffer);
          } catch (e) {}
        }
      }
      const reqStart = mseNextChunkSec;
      const reqDur = Math.min(MSE_CHUNK_SEC, Math.max(1, movieDurationSec - reqStart));
      setPrefetchStatus(`Streaming continuously... buffering ${fmtHMS(reqStart)} - ${fmtHMS(reqStart + reqDur)}`);
      const r = await fetch(
        `/api/sessions/${currentSession}/fmp4_chunk?start_sec=${reqStart.toFixed(3)}&window_sec=${reqDur.toFixed(3)}`,
        { method: 'POST', headers: hdrs() }
      );
      if (genId !== streamGen) break;
      if (!r.ok) { log('Stream chunk error: HTTP ' + r.status); break; }
      const ch = await r.json();
      if (genId !== streamGen) break;
      const binResp = await fetch(ch.fmp4_url + '?token=' + encodeURIComponent(tok()));
      if (genId !== streamGen || !binResp.ok) break;
      const ab = await binResp.arrayBuffer();
      if (genId !== streamGen || !activeSourceBuffer) break;
      await appendMseBuffer(activeSourceBuffer, ab);
      mseNextChunkSec = reqStart + reqDur;
      const endTimeStr = fmtHMS(Math.min(movieDurationSec, mseNextChunkSec));
      setPrefetchStatus(`Continuous stream ready through ${endTimeStr} (${ch.metrics.sustained_fps} FPS · no 1-min limit)`);
      if (v.paused && reqStart === chunkStartSec) {
        v.muted = false;
        v.play().catch(() => {});
      }
    }
  } catch (err) {
    if (genId === streamGen) {
      log('Continuous MSE error: ' + (err && err.message ? err.message : String(err)));
      setPrefetchStatus('MSE error — see status log below');
    }
  } finally {
    if (genId === streamGen) msePumping = false;
  }
}

async function startContinuousMseFrom(seekSec) {
  resetMse();
  const mime = getSupportedMseMime();
  if (!mime) return false;
  const genId = streamGen;
  chunkStartSec = seekSec;
  mseNextChunkSec = seekSec;
  mseEnabled = true;
  document.getElementById('movieTimeLabel').textContent = `Movie Time: ${fmtHMS(seekSec)} / ${fmtHMS(movieDurationSec)}`;

  const v = document.getElementById('player');
  const ms = new MediaSource();
  activeMediaSource = ms;
  activeObjectUrl = URL.createObjectURL(ms);
  v.src = activeObjectUrl;
  v.muted = false;

  await new Promise((resolve) => {
    ms.addEventListener('sourceopen', () => resolve(), { once: true });
  });
  if (genId !== streamGen) return true;

  const sb = ms.addSourceBuffer(mime);
  sb.mode = 'sequence';
  activeSourceBuffer = sb;
  setBadge('SAFEVISION_EDITED', seekSec);
  pumpMseChunks(genId);
  return true;
}

async function playMedia(mediaId, mode, title, durSec) {
  resetMse();
  prefetchedChunk = null; prefetchPromise = null;
  if (currentSession) {
    try { await fetch(`/api/sessions/${currentSession}`, { method: 'DELETE', headers: hdrs() }); } catch (e) {}
    currentSession = null;
  }
  currentMediaId = mediaId; currentMode = mode;
  if (durSec > 0) { movieDurationSec = durSec; document.getElementById('movieSlider').max = Math.floor(durSec); }
  document.getElementById('nowPlayingTitle').textContent = `${title} [${mode.replace('_',' ')}]`;
  const seek = Math.max(0, Math.min(movieDurationSec - 1, parseTimeInput(document.getElementById('seekSec').value)));
  const buf = parseInt(document.getElementById('bufSec').value || 15, 10);
  const useMse = (mode === 'SAFEVISION_EDITED' && !!getSupportedMseMime());
  const initWin = useMse ? 10 : Math.min(60, Math.max(1, movieDurationSec - seek));
  const r = await fetch(`/api/sessions?media_id=${encodeURIComponent(mediaId)}&mode=${mode}&start_sec=${seek}&window_sec=${initWin}&buffer_seconds=${buf}&defer_render=${useMse}`, { method: 'POST', headers: hdrs() });
  if (!r.ok) { log('Failed to start session: HTTP ' + r.status + ' ' + await r.text()); return; }
  const sess = await r.json();
  currentSession = sess.session_id; currentRunId = sess.run_id || null;
  chunkStartSec = seek; chunkDurationSec = initWin;
  setBadge(mode, seek); log(sess);
  if (mode === 'ORIGINAL') {
    const v = document.getElementById('player');
    v.src = (sess.browser_stream_url || sess.stream_url) + '?token=' + encodeURIComponent(tok());
    v.muted = false;
    v.onloadedmetadata = () => {
      if (v.duration && isFinite(v.duration)) { movieDurationSec = v.duration; document.getElementById('movieSlider').max = Math.floor(v.duration); }
      if (seek > 0) v.currentTime = seek;
      v.play().catch(() => {}); v.onloadedmetadata = null;
    };
    setPrefetchStatus('Playing untouched read-only original media');
  } else if (useMse) {
    await startContinuousMseFrom(seek);
  } else {
    const v = document.getElementById('player');
    v.src = (sess.browser_stream_url || sess.stream_url) + '?token=' + encodeURIComponent(tok());
    v.muted = false; v.play().catch(() => {});
  }
}

async function seekCurrent() {
  const seek = Math.max(0, Math.min(movieDurationSec - 1, parseTimeInput(document.getElementById('seekSec').value)));
  document.getElementById('movieSlider').value = Math.floor(seek);
  if (!currentSession || currentMode === 'ORIGINAL') {
    if (currentMode === 'ORIGINAL' && currentSession) {
      const v = document.getElementById('player');
      v.currentTime = seek;
      setBadge('ORIGINAL', seek);
      return;
    }
    if (currentMediaId) return playMedia(currentMediaId, currentMode || 'SAFEVISION_EDITED', document.getElementById('nowPlayingTitle').textContent, movieDurationSec);
    return;
  }
  if (getSupportedMseMime()) {
    await startContinuousMseFrom(seek);
    return;
  }
  setPrefetchStatus(`Rendering segment at ${fmtHMS(seek)}...`);
  const win = Math.min(60, Math.max(1, movieDurationSec - seek));
  const r = await fetch(`/api/sessions/${currentSession}/seek?position_sec=${seek}&window_sec=${win}`, { method: 'POST', headers: hdrs() });
  if (!r.ok) { log('Seek error: HTTP ' + r.status); return; }
  const data = await r.json();
  chunkStartSec = seek; chunkDurationSec = win;
  setBadge(currentMode, seek); log(data);
  const v = document.getElementById('player');
  v.src = (data.browser_stream_url || data.stream_url) + '?token=' + encodeURIComponent(tok()) + '&t=' + Date.now();
  v.muted = false; v.play().catch(() => {});
}

function onSliderSeek(val) {
  document.getElementById('seekSec').value = fmtHMS(parseFloat(val));
  if (!currentMode) currentMode = 'SAFEVISION_EDITED';
  seekCurrent();
}
function quickJump(sec) {
  document.getElementById('seekSec').value = fmtHMS(sec);
  document.getElementById('movieSlider').value = sec;
  if (!currentMode) currentMode = 'SAFEVISION_EDITED';
  if (currentSession) { seekCurrent(); } else if (currentMediaId) { playMedia(currentMediaId, currentMode, 'American Pie 2', movieDurationSec); }
}
function skipBy(deltaSec) {
  const v = document.getElementById('player');
  const absSec = currentMode === 'ORIGINAL' ? (v.currentTime || 0) : (chunkStartSec + (v.currentTime || 0));
  const target = Math.max(0, Math.min(movieDurationSec - 1, Math.round(absSec + deltaSec)));
  document.getElementById('seekSec').value = fmtHMS(target);
  seekCurrent();
}
async function sessionAction(action) {
  const v = document.getElementById('player');
  if (action === 'pause') v.pause();
  if (action === 'resume') { v.muted = false; v.play().catch(() => {}); }
  if (!currentSession) return;
  const r = await fetch(`/api/sessions/${currentSession}/${action}`, { method: 'POST', headers: hdrs() });
  log(await r.json());
}
async function stopSession() {
  resetMse();
  prefetchedChunk = null; prefetchPromise = null;
  const v = document.getElementById('player'); v.pause(); v.removeAttribute('src'); v.load();
  setBadge(null, 0); setPrefetchStatus('Stopped & temp cleaned');
  if (!currentSession) return;
  const r = await fetch(`/api/sessions/${currentSession}`, { method: 'DELETE', headers: hdrs() });
  currentSession = null; log(await r.json());
}

window.addEventListener('DOMContentLoaded', () => {
  const v = document.getElementById('player');
  v.addEventListener('timeupdate', () => {
    const absSec = currentMode === 'ORIGINAL' ? v.currentTime : (chunkStartSec + v.currentTime);
    document.getElementById('movieSlider').value = Math.floor(absSec);
    document.getElementById('movieTimeLabel').textContent = `Movie Time: ${fmtHMS(absSec)} / ${fmtHMS(movieDurationSec)}`;
    if (mseEnabled && !msePumping && currentSession) {
      pumpMseChunks(streamGen);
    }
  });
  const params = new URLSearchParams(window.location.search);
  const urlToken = params.get('token');
  if (urlToken) {
    document.getElementById('token').value = urlToken;
    loadSummary().then(() => loadMoviesGrid(0));
  }
});
</script>
</body>
</html>
"""


def _remux_hls_to_browser_mp4(playlist_path: Path, output_mp4: Path, ffmpeg_bin: str = "ffmpeg") -> Path:
    """Losslessly remux temporary HLS segments into a faststart MP4 for native Edge/Chrome HTML5 playback."""
    subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(playlist_path),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ],
        check=True,
    )
    return output_mp4


def _remux_hls_to_fmp4(playlist_path: Path, output_fmp4: Path, ffmpeg_bin: str = "ffmpeg") -> Path:
    """Remux temporary HLS segments into spec-compliant MSE fragmented MP4 (H.264 High + AAC-LC)."""
    subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(playlist_path),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-profile:a",
            "aac_low",
            "-b:a",
            "192k",
            "-movflags",
            "frag_keyframe+empty_moov+default_base_moof",
            str(output_fmp4),
        ],
        check=True,
    )
    return output_fmp4


def create_streaming_app(config: StreamingServiceConfig) -> FastAPI:
    app = FastAPI(title="SafeVision 2.0 Local Streaming Service", version="2.1.0-movies-tv")
    config.temp_root.mkdir(parents=True, exist_ok=True)
    sessions: dict[str, dict[str, Any]] = {}
    render_lock = threading.Lock()
    catalog_lock = threading.Lock()

    # Build/load multi-library config (Movies + TV Shows + future folders)
    if config.library_config is not None:
        lib_cfg = config.library_config
    elif config.library_config_path and Path(config.library_config_path).is_file():
        lib_cfg = LibraryConfig.load(config.library_config_path)
    else:
        folders: list[LibraryFolder] = []
        for idx, r in enumerate(config.allowed_movie_roots):
            folders.append(
                LibraryFolder(
                    id=f"movie-root-{idx}",
                    name="Movies" if idx == 0 else Path(r).name,
                    media_type="movie",
                    path=str(Path(r)),
                    enabled=True,
                )
            )
        for idx, r in enumerate(config.tv_roots):
            folders.append(
                LibraryFolder(
                    id=f"tv-root-{idx}",
                    name="TV Shows" if idx == 0 else Path(r).name,
                    media_type="tv",
                    path=str(Path(r)),
                    enabled=True,
                )
            )
        lib_cfg = LibraryConfig(
            folders=folders,
            plex_base_url=config.plex_base_url or "http://127.0.0.1:32400",
        )

    extra_dbs = [config.cache_db_path, *config.extra_cache_dbs]
    catalog = MediaCatalog(lib_cfg, extra_cache_dbs=extra_dbs, plex_token=config.plex_token)
    catalog_loaded = {"ready": False}

    def _ensure_catalog(force: bool = False) -> None:
        with catalog_lock:
            if force or not catalog_loaded["ready"]:
                catalog.refresh(query_plex=bool(config.plex_token))
                catalog_loaded["ready"] = True

    def _effective_allowed_roots() -> list[Path]:
        roots = list(config.allowed_movie_roots) + list(config.tv_roots) + lib_cfg.all_allowed_roots()
        seen: set[str] = set()
        out: list[Path] = []
        for r in roots:
            k = os.path.normcase(str(Path(r)))
            if k not in seen:
                seen.add(k)
                out.append(Path(r))
        return out

    def _prune_old_mp4s(session_dir: Path, keep_names: set[str]) -> None:
        mp4s = sorted(session_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
        for stale in mp4s[:-2]:
            if stale.name in keep_names:
                continue
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass

    def verify_auth(
        authorization: str | None = Header(default=None),
        token: str | None = Query(default=None),
    ) -> str:
        supplied = None
        if authorization and authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        elif token:
            supplied = token.strip()
        if not supplied or not secrets.compare_digest(supplied, config.auth_token):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing session token")
        return supplied

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(_COMPANION_HTML)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "host": config.host, "active_sessions": len(sessions)}

    @app.get("/api/movies")
    def list_movies(_: str = Depends(verify_auth)) -> dict[str, Any]:
        with SafeVisionMetadataCache.open_readonly(config.cache_db_path) as cache:
            entries = cache.list_completed_runs()
        items = []
        for run, movie in entries:
            items.append(
                {
                    "run_id": run.run_id,
                    "source_fingerprint": movie.source_fingerprint,
                    "source_path": movie.source_path,
                    "duration_seconds": movie.duration_seconds,
                    "width": movie.width,
                    "height": movie.height,
                    "modes_available": ["ORIGINAL", "SAFEVISION_EDITED"],
                    "completed_utc": run.completed_utc,
                }
            )
        return {"movies": items}

    @app.get("/api/library/summary")
    def library_summary(_: str = Depends(verify_auth)) -> dict[str, Any]:
        _ensure_catalog()
        return {
            **catalog.summary(),
            "folders": [
                {**asdict(f), "exists": Path(f.path).is_dir()}
                for f in lib_cfg.folders
            ],
        }

    @app.post("/api/library/refresh")
    def library_refresh(_: str = Depends(verify_auth)) -> dict[str, Any]:
        _ensure_catalog(force=True)
        return catalog.summary()

    @app.get("/api/library/movies")
    def library_movies(
        q: str = Query(""),
        offset: int = Query(0, ge=0),
        limit: int = Query(40, ge=1, le=200),
        analyzed_only: bool = Query(False),
        _: str = Depends(verify_auth),
    ) -> dict[str, Any]:
        _ensure_catalog()
        pool = catalog.movies
        if analyzed_only:
            pool = [m for m in pool if m.analyzed]
        if q.strip():
            ql = q.strip().lower()
            pool = [m for m in pool if ql in f"{m.title} {m.year} {m.content_rating} {' '.join(m.kometa_labels)}".lower()]
        sliced = pool[offset : offset + limit]
        return {"total": len(pool), "offset": offset, "limit": limit, "items": [asdict(m) for m in sliced]}

    @app.get("/api/library/tv/series")
    def library_tv_series(
        q: str = Query(""),
        offset: int = Query(0, ge=0),
        limit: int = Query(100, ge=1, le=300),
        _: str = Depends(verify_auth),
    ) -> dict[str, Any]:
        _ensure_catalog()
        pool = catalog.series
        if q.strip():
            ql = q.strip().lower()
            pool = [s for s in pool if ql in f"{s.title} {s.year} {s.content_rating} {' '.join(s.kometa_labels)}".lower()]
        sliced = pool[offset : offset + limit]
        items = [
            {
                "series_id": s.series_id,
                "library_id": s.library_id,
                "title": s.title,
                "year": s.year,
                "content_rating": s.content_rating,
                "kometa_labels": s.kometa_labels,
                "plex_rating_key": s.plex_rating_key,
                "poster_thumb_path": s.poster_thumb_path,
                "art_path": s.art_path,
                "season_count": len(s.seasons),
                "episode_count": s.episode_count,
                "analyzed_episode_count": s.analyzed_episode_count,
            }
            for s in sliced
        ]
        return {"total": len(pool), "offset": offset, "limit": limit, "items": items}

    @app.get("/api/library/tv/series/{series_id}")
    def library_tv_series_detail(series_id: str, _: str = Depends(verify_auth)) -> dict[str, Any]:
        _ensure_catalog()
        ser = catalog.get_series(series_id)
        if ser is None:
            raise HTTPException(status_code=404, detail="TV series not found")
        return {
            "series_id": ser.series_id,
            "library_id": ser.library_id,
            "title": ser.title,
            "year": ser.year,
            "content_rating": ser.content_rating,
            "kometa_labels": ser.kometa_labels,
            "plex_rating_key": ser.plex_rating_key,
            "poster_thumb_path": ser.poster_thumb_path,
            "art_path": ser.art_path,
            "seasons": [
                {
                    "season_number": season.season_number,
                    "title": season.title,
                    "poster_thumb_path": season.poster_thumb_path,
                    "episodes": [asdict(ep) for ep in season.episodes],
                }
                for season in ser.seasons
            ],
        }

    @app.get("/api/library/search")
    def library_search(
        q: str = Query(""),
        media_type: str = Query("all"),
        limit: int = Query(50, ge=1, le=200),
        _: str = Depends(verify_auth),
    ) -> dict[str, Any]:
        _ensure_catalog()
        return catalog.search(q, media_type=media_type, limit=limit)

    @app.get("/api/library/folders")
    def get_library_folders(_: str = Depends(verify_auth)) -> dict[str, Any]:
        return {
            "cache_root": lib_cfg.cache_root,
            "unattended_auto_processing_enabled": lib_cfg.unattended_auto_processing_enabled,
            "folders": [{**asdict(f), "exists": Path(f.path).is_dir()} for f in lib_cfg.folders],
        }

    @app.post("/api/library/folders")
    def add_library_folder(
        path: str = Query(...),
        media_type: str = Query(...),
        name: str = Query(""),
        _: str = Depends(verify_auth),
    ) -> dict[str, Any]:
        try:
            folder = lib_cfg.add_folder(name=name, media_type=media_type, path=path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if config.library_config_path:
            lib_cfg.save(config.library_config_path)
        _ensure_catalog(force=True)
        return {"added": asdict(folder), "summary": catalog.summary()}

    @app.get("/api/plex/artwork")
    def proxy_plex_artwork(
        path: str = Query(...),
        _: str = Depends(verify_auth),
    ) -> Response:
        """Read-only localhost proxy for Plex movie posters and TV artwork (never exposes X-Plex-Token)."""
        if not config.plex_base_url or not config.plex_token:
            raise HTTPException(status_code=404, detail="Plex artwork proxy not configured")
        if not path.startswith("/library/metadata/"):
            raise HTTPException(status_code=400, detail="Invalid Plex artwork path")
        url = f"{config.plex_base_url.rstrip('/')}{path}"
        req = urllib.request.Request(url, headers={"X-Plex-Token": config.plex_token})
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                ctype = resp.headers.get("Content-Type", "image/jpeg")
                return Response(content=resp.read(), media_type=ctype)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Plex artwork fetch failed: {exc}") from exc

    @app.post("/api/sessions")
    def create_session(
        run_id: str | None = Query(default=None),
        media_id: str | None = Query(default=None),
        mode: str = Query("SAFEVISION_EDITED"),
        start_sec: float = Query(0.0, ge=0.0),
        window_sec: float = Query(30.0, gt=0.0, le=300.0),
        buffer_seconds: int = Query(15, ge=5, le=60),
        defer_render: bool = Query(False),
        _: str = Depends(verify_auth),
    ) -> JSONResponse:
        normalized_mode = mode.strip().upper()
        if normalized_mode not in {"ORIGINAL", "SAFEVISION_EDITED"}:
            raise HTTPException(status_code=400, detail="mode must be ORIGINAL or SAFEVISION_EDITED")
        if not run_id and not media_id:
            raise HTTPException(status_code=400, detail="Either run_id or media_id is required")

        target_source_path: str
        target_cache_db: Path = config.cache_db_path
        resolved_run_id: str | None = run_id
        media_type = "movie"
        display_title = ""

        if media_id:
            _ensure_catalog()
            item = catalog.get_item(media_id)
            if item is None:
                raise HTTPException(status_code=404, detail="Media item not found")
            target_source_path = item.file_path
            target_cache_db = Path(item.cache_db_path)
            resolved_run_id = item.run_id
            media_type = item.media_type
            display_title = (
                f"{item.series_title} {item.episode_code} - {item.title}"
                if item.media_type == "tv"
                else item.title
            )
            if normalized_mode == "SAFEVISION_EDITED" and (not item.analyzed or not resolved_run_id or not target_cache_db.is_file()):
                raise HTTPException(
                    status_code=409,
                    detail=f"No validated SafeVision SQLite cache exists yet for {display_title}. Play ORIGINAL or analyze this item first.",
                )
        else:
            with SafeVisionMetadataCache.open_readonly(config.cache_db_path) as cache:
                run = cache.get_run(str(run_id))
                if run is None or run.status != "COMPLETE":
                    raise HTTPException(status_code=404, detail="Validated metadata run not found")
                movie = cache.get_movie(run.source_fingerprint)
                if movie is None:
                    raise HTTPException(status_code=404, detail="Movie record missing")
                target_source_path = movie.source_path
                display_title = Path(movie.source_path).stem

        try:
            validated_media = validate_allowed_movie_path(target_source_path, _effective_allowed_roots())
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        session_id = uuid.uuid4().hex
        session_dir = config.temp_root / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "session_id": session_id,
            "run_id": resolved_run_id,
            "media_id": media_id,
            "media_type": media_type,
            "title": display_title,
            "cache_db_path": str(target_cache_db),
            "mode": normalized_mode,
            "state": "PLAYING",
            "movie_path": str(validated_media),
            "session_dir": str(session_dir),
            "start_sec": start_sec,
            "window_sec": window_sec,
            "buffer_seconds": buffer_seconds,
        }
        if normalized_mode == "SAFEVISION_EDITED" and not defer_render:
            metrics = render_streaming_hls_window(
                movie_path=validated_media,
                cache_db_path=target_cache_db,
                run_id=str(resolved_run_id),
                seek_start_sec=start_sec,
                duration_sec=window_sec,
                output_dir=session_dir,
                buffer_seconds=buffer_seconds,
            )
            browser_mp4 = _remux_hls_to_browser_mp4(Path(metrics.output_playlist), session_dir / "stream.mp4")
            record["metrics"] = asdict(metrics)
            record["stream_url"] = f"/api/sessions/{session_id}/stream.m3u8"
            record["browser_stream_url"] = f"/api/sessions/{session_id}/{browser_mp4.name}"
        elif normalized_mode == "SAFEVISION_EDITED":
            record["stream_url"] = f"/api/sessions/{session_id}/fmp4_chunk"
            record["browser_stream_url"] = f"/api/sessions/{session_id}/fmp4_chunk"
        else:
            record["stream_url"] = f"/api/sessions/{session_id}/original"
            record["browser_stream_url"] = f"/api/sessions/{session_id}/original"
        sessions[session_id] = record
        return JSONResponse(record)

    @app.post("/api/sessions/{session_id}/pause")
    def pause_session(session_id: str, _: str = Depends(verify_auth)) -> dict[str, Any]:
        sess = sessions.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        sess["state"] = "PAUSED"
        return {"session_id": session_id, "state": sess["state"]}

    @app.post("/api/sessions/{session_id}/resume")
    def resume_session(session_id: str, _: str = Depends(verify_auth)) -> dict[str, Any]:
        sess = sessions.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        sess["state"] = "PLAYING"
        return {"session_id": session_id, "state": sess["state"], "stream_url": sess["stream_url"]}

    @app.post("/api/sessions/{session_id}/seek")
    def seek_session(
        session_id: str,
        position_sec: float = Query(..., ge=0.0),
        window_sec: float = Query(15.0, gt=0.0, le=300.0),
        _: str = Depends(verify_auth),
    ) -> dict[str, Any]:
        sess = sessions.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        sess["start_sec"] = position_sec
        sess["window_sec"] = window_sec
        if sess["mode"] == "SAFEVISION_EDITED":
            session_dir = Path(sess["session_dir"])
            session_dir.mkdir(parents=True, exist_ok=True)
            tag = f"seek_{int(round(position_sec * 1000.0))}_{uuid.uuid4().hex[:6]}"
            hls_sub = session_dir / f"_hls_{tag}"
            hls_sub.mkdir(parents=True, exist_ok=True)
            with render_lock:
                metrics = render_streaming_hls_window(
                    movie_path=Path(sess["movie_path"]),
                    cache_db_path=Path(sess.get("cache_db_path", config.cache_db_path)),
                    run_id=sess["run_id"],
                    seek_start_sec=position_sec,
                    duration_sec=window_sec,
                    output_dir=hls_sub,
                    buffer_seconds=int(sess.get("buffer_seconds", config.default_buffer_seconds)),
                )
                browser_mp4 = _remux_hls_to_browser_mp4(Path(metrics.output_playlist), session_dir / f"{tag}.mp4")
                try:
                    cleanup_temp_session_dir(hls_sub, config.temp_root)
                except OSError:
                    pass
                _prune_old_mp4s(session_dir, {browser_mp4.name})
            sess["metrics"] = asdict(metrics)
            sess["browser_stream_url"] = f"/api/sessions/{session_id}/{browser_mp4.name}"
        return {
            "session_id": session_id,
            "state": sess["state"],
            "position_sec": position_sec,
            "stream_url": sess["stream_url"],
            "browser_stream_url": sess.get("browser_stream_url", sess["stream_url"]),
            "metrics": sess.get("metrics"),
        }

    @app.post("/api/sessions/{session_id}/chunk")
    def render_next_chunk(
        session_id: str,
        start_sec: float = Query(..., ge=0.0),
        window_sec: float = Query(60.0, gt=0.0, le=300.0),
        _: str = Depends(verify_auth),
    ) -> dict[str, Any]:
        """Pre-render the next continuous movie chunk into the temp session dir and prune older chunks."""
        sess = sessions.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        if sess["mode"] != "SAFEVISION_EDITED":
            raise HTTPException(status_code=400, detail="Chunk pre-buffering is only for SAFEVISION_EDITED mode")
        session_dir = Path(sess["session_dir"])
        chunk_tag = f"chunk_{int(round(start_sec * 1000.0))}_{uuid.uuid4().hex[:6]}"
        hls_sub = session_dir / f"_hls_{chunk_tag}"
        hls_sub.mkdir(parents=True, exist_ok=True)
        with render_lock:
            metrics = render_streaming_hls_window(
                movie_path=Path(sess["movie_path"]),
                cache_db_path=Path(sess.get("cache_db_path", config.cache_db_path)),
                run_id=sess["run_id"],
                seek_start_sec=start_sec,
                duration_sec=window_sec,
                output_dir=hls_sub,
                buffer_seconds=int(sess.get("buffer_seconds", config.default_buffer_seconds)),
            )
            chunk_mp4 = _remux_hls_to_browser_mp4(Path(metrics.output_playlist), session_dir / f"{chunk_tag}.mp4")
            try:
                cleanup_temp_session_dir(hls_sub, config.temp_root)
            except OSError:
                pass
            _prune_old_mp4s(session_dir, {chunk_mp4.name})
        return {
            "session_id": session_id,
            "start_sec": start_sec,
            "duration_sec": window_sec,
            "chunk_url": f"/api/sessions/{session_id}/{chunk_mp4.name}",
            "metrics": asdict(metrics),
        }

    @app.post("/api/sessions/{session_id}/fmp4_chunk")
    def render_fmp4_chunk(
        session_id: str,
        start_sec: float = Query(..., ge=0.0),
        window_sec: float = Query(30.0, gt=0.0, le=300.0),
        _: str = Depends(verify_auth),
    ) -> dict[str, Any]:
        """Render a continuous MSE fragmented-MP4 chunk (zero 1-minute limit, seamless Edge streaming)."""
        sess = sessions.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        if sess["mode"] != "SAFEVISION_EDITED":
            raise HTTPException(status_code=400, detail="fMP4 streaming is only for SAFEVISION_EDITED mode")
        session_dir = Path(sess["session_dir"])
        session_dir.mkdir(parents=True, exist_ok=True)
        chunk_tag = f"fmp4_{int(round(start_sec * 1000.0))}_{uuid.uuid4().hex[:6]}"
        hls_sub = session_dir / f"_hls_{chunk_tag}"
        hls_sub.mkdir(parents=True, exist_ok=True)
        with render_lock:
            metrics = render_streaming_hls_window(
                movie_path=Path(sess["movie_path"]),
                cache_db_path=Path(sess.get("cache_db_path", config.cache_db_path)),
                run_id=sess["run_id"],
                seek_start_sec=start_sec,
                duration_sec=window_sec,
                output_dir=hls_sub,
                buffer_seconds=int(sess.get("buffer_seconds", config.default_buffer_seconds)),
            )
            fmp4_path = _remux_hls_to_fmp4(Path(metrics.output_playlist), session_dir / f"{chunk_tag}.mp4")
            try:
                cleanup_temp_session_dir(hls_sub, config.temp_root)
            except OSError:
                pass
            _prune_old_mp4s(session_dir, {fmp4_path.name})
        return {
            "session_id": session_id,
            "start_sec": start_sec,
            "duration_sec": window_sec,
            "fmp4_url": f"/api/sessions/{session_id}/{fmp4_path.name}",
            "metrics": asdict(metrics),
        }

    @app.get("/api/sessions/{session_id}/{asset_name}")
    def serve_session_asset(
        session_id: str,
        asset_name: str,
        auth_tok: str = Depends(verify_auth),
    ):
        sess = sessions.get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        if asset_name == "original" and sess["mode"] == "ORIGINAL":
            return FileResponse(sess["movie_path"], media_type="video/mp4")
        if "/" in asset_name or "\\" in asset_name or ".." in asset_name:
            raise HTTPException(status_code=403, detail="Invalid asset name")
        session_dir = Path(sess["session_dir"]).resolve()
        target = (session_dir / asset_name).resolve()
        if session_dir not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="Segment or playlist not found")
        if target.suffix == ".m3u8":
            lines = target.read_text(encoding="utf-8").splitlines()
            rewritten = [
                f"{ln}?token={auth_tok}" if ln.endswith(".ts") else ln
                for ln in lines
            ]
            return PlainTextResponse("\n".join(rewritten) + "\n", media_type="application/vnd.apple.mpegurl")
        media_type = "video/mp4" if target.suffix == ".mp4" else "video/mp2t"
        return FileResponse(str(target), media_type=media_type)

    @app.delete("/api/sessions/{session_id}")
    def delete_session(session_id: str, _: str = Depends(verify_auth)) -> dict[str, Any]:
        sess = sessions.pop(session_id, None)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        try:
            cleaned = cleanup_temp_session_dir(sess["session_dir"], config.temp_root)
        except OSError:
            import shutil

            target = Path(sess["session_dir"]).resolve()
            root = Path(config.temp_root).resolve()
            if root in target.parents:
                shutil.rmtree(target, ignore_errors=True)
            cleaned = not target.exists()
        return {"session_id": session_id, "cleaned": cleaned}

    @app.get("/api/plex/identity")
    def plex_identity(_: str = Depends(verify_auth)) -> dict[str, Any]:
        if not config.plex_base_url:
            return {"reachable": False, "error": "plex_base_url not configured"}
        return probe_plex_identity_readonly(config.plex_base_url)

    @app.get("/api/plex/library")
    def plex_library(_: str = Depends(verify_auth)) -> dict[str, Any]:
        if not config.plex_base_url or not config.plex_token:
            return {
                "configured": False,
                "integration_mode": "SUPPORTED_COMPANION_REST_BRIDGE",
                "movies": [],
                "tv_series": [],
            }
        data = query_plex_libraries_readonly(config.plex_base_url, config.plex_token)
        return {
            "configured": True,
            "integration_mode": "SUPPORTED_COMPANION_REST_BRIDGE",
            "sections": data["sections"],
            "movies": list(data["movies_by_path"].values()),
            "tv_series": list(data["series_by_norm_title"].values()),
            "tv_episodes_count": len(data["episodes_by_path"]),
        }

    @app.get("/api/auto-analysis/queue")
    def auto_analysis_queue(_: str = Depends(verify_auth)) -> dict[str, Any]:
        from .auto_analyzer import AutoAnalysisScheduler

        qdb = config.queue_db_path or config.cache_db_path
        with AutoAnalysisScheduler(qdb) as sched:
            return {
                "summary": sched.queue_summary(),
                "jobs": [asdict(j) for j in sched.list_jobs()],
            }

    @app.post("/api/auto-analysis/enqueue")
    def auto_analysis_enqueue(
        media_id: str = Query(...),
        _: str = Depends(verify_auth),
    ) -> dict[str, Any]:
        from .auto_analyzer import AutoAnalysisScheduler, MediaClassification

        _ensure_catalog()
        item = catalog.get_item(media_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Media item not found")
        qdb = config.queue_db_path or config.cache_db_path
        cls_obj = MediaClassification(
            movie_path=item.file_path,
            content_rating=item.content_rating,
            nudity_level=item.nudity_level,
            kometa_labels=tuple(item.kometa_labels),
            title=(f"{item.series_title} {item.episode_code} - {item.title}" if item.media_type == "tv" else item.title),
            plex_rating_key=item.plex_rating_key,
            media_type=item.media_type,
            series_title=item.series_title if item.media_type == "tv" else "",
            season_number=item.season_number if item.media_type == "tv" else None,
            episode_number=item.episode_number if item.media_type == "tv" else None,
            cache_db_path=item.cache_db_path,
        )
        with AutoAnalysisScheduler(qdb) as sched:
            job = sched.evaluate_and_enqueue(cls_obj)
            return {
                "job": asdict(job),
                "unattended_processing_enabled": sched.policy.unattended_processing_enabled,
            }

    @app.post("/api/auto-analysis/run-unattended")
    def auto_analysis_run_unattended(_: str = Depends(verify_auth)) -> dict[str, Any]:
        if not lib_cfg.unattended_auto_processing_enabled:
            raise HTTPException(
                status_code=403,
                detail="Unattended background analysis is DISABLED until explicitly approved by the user.",
            )
        return {"status": "ENABLED"}

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="SafeVision 2.0 Localhost Companion Web Player (Movies + TV Shows)")
    parser.add_argument("--cache-db", type=Path, required=True)
    parser.add_argument("--movie-root", type=Path, action="append", default=None)
    parser.add_argument("--tv-root", type=Path, action="append", default=None)
    parser.add_argument("--library-config", type=Path, default=None)
    parser.add_argument("--queue-db", type=Path, default=None)
    parser.add_argument("--plex-url", default="http://127.0.0.1:32400")
    parser.add_argument("--plex-token", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--token", default=None)
    parser.add_argument("--buffer-seconds", type=int, default=15)
    args = parser.parse_args()

    if args.host not in ("127.0.0.1", "localhost"):
        raise SystemExit("Refusing to bind outside localhost (127.0.0.1)")

    movie_roots = [r.resolve() for r in (args.movie_root or [DEFAULT_MOVIE_LIBRARY_PATH])]
    tv_roots = [r.resolve() for r in (args.tv_root or [DEFAULT_TV_LIBRARY_PATH])]
    plex_tok = args.plex_token or os.environ.get("SAFEVISION_PLEX_TOKEN") or os.environ.get("PLEX_TOKEN")
    token = args.token or secrets.token_urlsafe(24)

    cfg = StreamingServiceConfig(
        cache_db_path=args.cache_db.resolve(),
        allowed_movie_roots=movie_roots,
        tv_roots=tv_roots,
        library_config_path=args.library_config,
        queue_db_path=args.queue_db.resolve() if args.queue_db else None,
        plex_base_url=args.plex_url,
        plex_token=plex_tok,
        host="127.0.0.1",
        port=args.port,
        auth_token=token,
        default_buffer_seconds=args.buffer_seconds,
    )
    print(f"SafeVision 2.0 Companion Player listening on http://127.0.0.1:{args.port}/", flush=True)
    print(f"Direct authenticated URL: http://127.0.0.1:{args.port}/?token={token}", flush=True)
    print(f"Movies root(s) (read-only): {[str(r) for r in movie_roots]}", flush=True)
    print(f"TV Shows root(s) (read-only): {[str(r) for r in tv_roots]}", flush=True)
    print(f"SQLite cache (read-only): {cfg.cache_db_path}", flush=True)
    app = create_streaming_app(cfg)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="info")


if __name__ == "__main__":
    main()
