"""Generate a 100% offline, self-contained interactive TV HTML screen for SD Huesca ON vs. OFF analysis.

Requires ZERO internet, ZERO Python, and ZERO installation to run — just open the generated
HTML file in Chrome/Edge on any TV studio computer. Includes interactive clickable match
deep-dive with pure-SVG Momentum curve + exact [ENTRÓ / SALIÓ] stint highlight + goals/red cards.

Output:
    outputs/SD_Huesca_OnOff_TV_Interactivo.html
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.config import DB_PATH, HUESCA_TEAM_ID, PROJECT_ROOT

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

OUTPUT_HTML = PROJECT_ROOT / "outputs" / "SD_Huesca_OnOff_TV_Interactivo.html"

ROLE_ES_MAP = {
    "GK": "Portero",
    "CB": "Central",
    "FB": "Lateral / Carrilero",
    "DM_CM": "Mediocentro",
    "AM_W": "Mediapunta / Extremo",
    "ST": "Delantero",
}


def _clean_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.to_json(orient="records", force_ascii=False))


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SD Huesca — Impacto Real en el Campo (Pantalla Interactiva TV)</title>
<style>
  :root {
    --bg: #0B1220;
    --panel: #131E33;
    --panel-alt: #0F1829;
    --border: #263858;
    --blue: #004D98;
    --blue-bright: #2B7DE9;
    --garnet: #A50044;
    --garnet-bright: #E0316C;
    --gold: #F5B700;
    --green: #2ECC71;
    --red: #E74C3C;
    --text: #F3F6FC;
    --sub: #A3B4CF;
    --muted: #6E81A1;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Segoe UI", system-ui, -apple-system, Roboto, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
    padding: 18px 26px 40px;
  }
  .top-banner {
    background: linear-gradient(135deg, #0F1D36 0%, #172744 58%, #2C1026 100%);
    border: 1px solid var(--border);
    border-left: 6px solid var(--garnet);
    border-radius: 14px;
    padding: 16px 22px;
    margin-bottom: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
  }
  .top-banner h1 { font-size: 1.52rem; font-weight: 800; letter-spacing: -0.3px; }
  .top-banner p { color: var(--sub); font-size: 0.90rem; margin-top: 3px; }
  .badge-offline {
    background: rgba(46, 204, 113, 0.14);
    border: 1px solid var(--green);
    color: var(--green);
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
  }
  .mode-tabs { display: flex; gap: 10px; margin-bottom: 14px; }
  .mode-btn {
    background: var(--panel);
    color: var(--sub);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 18px;
    font-size: 0.96rem;
    font-weight: 700;
    cursor: pointer;
  }
  .mode-btn.active {
    background: linear-gradient(90deg, var(--blue), var(--garnet));
    color: #fff;
    border-color: transparent;
  }
  .controls-bar {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 13px 16px;
    margin-bottom: 14px;
    display: flex;
    flex-wrap: wrap;
    gap: 18px;
    align-items: center;
  }
  .ctrl-group { display: flex; flex-direction: column; gap: 5px; }
  .ctrl-label { font-size: 0.76rem; font-weight: 700; color: var(--gold); text-transform: uppercase; letter-spacing: 0.4px; }
  .pill-group { display: flex; gap: 6px; flex-wrap: wrap; }
  .pill {
    background: var(--panel-alt);
    color: var(--sub);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 0.84rem;
    font-weight: 600;
    cursor: pointer;
  }
  .pill.active { background: var(--blue-bright); color: #fff; border-color: var(--blue-bright); }
  .toggle-check {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.86rem;
    color: var(--text);
    cursor: pointer;
    margin-top: 12px;
  }
  .toggle-check input { width: 17px; height: 17px; accent-color: var(--garnet-bright); }
  .help-box {
    background: rgba(43, 125, 233, 0.09);
    border: 1px solid rgba(43, 125, 233, 0.35);
    border-left: 4px solid var(--blue-bright);
    border-radius: 10px;
    padding: 10px 15px;
    margin-bottom: 16px;
    font-size: 0.87rem;
    color: #D2E0F7;
  }
  .grid-main {
    display: grid;
    grid-template-columns: 0.95fr 1.35fr;
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 1120px) { .grid-main { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 15px 17px;
  }
  .card h2 { font-size: 1.10rem; font-weight: 800; margin-bottom: 4px; color: var(--text); }
  .card-sub { font-size: 0.82rem; color: var(--sub); margin-bottom: 12px; }
  .bar-row {
    display: grid;
    grid-template-columns: 180px 1fr 64px;
    align-items: center;
    gap: 10px;
    padding: 7px 9px;
    border-radius: 8px;
    cursor: pointer;
    border: 1px solid transparent;
  }
  .bar-row:hover { background: rgba(255,255,255,0.05); }
  .bar-row.selected { background: rgba(165, 0, 68, 0.24); border-color: var(--garnet-bright); }
  .bar-name { font-size: 0.88rem; font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .bar-role { font-size: 0.73rem; color: var(--sub); }
  .bar-track { position: relative; height: 20px; background: #0C1524; border-radius: 5px; overflow: hidden; }
  .bar-zero { position: absolute; left: 50%; top: 0; bottom: 0; width: 1.5px; background: #64748B; }
  .bar-fill { position: absolute; top: 3px; bottom: 3px; border-radius: 3px; }
  .bar-val { font-size: 0.86rem; font-weight: 800; text-align: right; }
  .pos-val { color: var(--green); }
  .neg-val { color: var(--red); }
  .verdict-box {
    background: linear-gradient(90deg, rgba(0,77,152,0.22), rgba(165,0,68,0.18));
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 14px;
    margin-bottom: 12px;
    font-size: 0.92rem;
  }
  .alerts-wrap { display: flex; flex-direction: column; gap: 6px; margin-bottom: 12px; }
  .alert-pill {
    background: rgba(245, 183, 0, 0.12);
    border: 1px solid rgba(245, 183, 0, 0.45);
    color: #FCE28B;
    border-radius: 8px;
    padding: 7px 11px;
    font-size: 0.83rem;
  }
  .kpi-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 9px; margin-bottom: 14px; }
  .kpi {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 11px;
  }
  .kpi-lbl { font-size: 0.72rem; color: var(--sub); text-transform: uppercase; font-weight: 700; }
  .kpi-num { font-size: 1.25rem; font-weight: 800; margin-top: 2px; }
  .kpi-sub { font-size: 0.76rem; color: var(--sub); margin-top: 2px; }
  .style-strip { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 14px; }
  .style-mini {
    background: #0D1626;
    border: 1px solid #20314E;
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 0.76rem;
    color: var(--sub);
  }
  .style-mini strong { display: block; font-size: 0.92rem; color: var(--text); margin-top: 2px; }
  .match-filters { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 9px; }
  .table-wrap { overflow-x: auto; max-height: 310px; overflow-y: auto; border: 1px solid var(--border); border-radius: 10px; margin-bottom: 14px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.80rem; }
  th {
    position: sticky; top: 0; z-index: 2;
    background: #0D1729;
    color: var(--gold);
    text-align: left;
    padding: 8px 9px;
    border-bottom: 1px solid var(--border);
    font-weight: 700;
    white-space: nowrap;
  }
  td { padding: 7px 9px; border-bottom: 1px solid #1C2B45; white-space: nowrap; }
  tbody tr { cursor: pointer; }
  tbody tr:hover td { background: rgba(43, 125, 233, 0.12); }
  tbody tr.selected-match td { background: rgba(165, 0, 68, 0.28); }
  .tag { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.71rem; font-weight: 700; }
  .tag-home { background: rgba(43,125,233,0.22); color: #7CC0FF; }
  .tag-away { background: rgba(224,49,108,0.22); color: #FF8BB2; }
  .tag-hard { background: rgba(231,76,60,0.22); color: #FF8A7A; }
  .tag-mid  { background: rgba(245,183,0,0.18); color: #FAD66B; }
  .tag-easy { background: rgba(46,204,113,0.18); color: #7DE8A8; }
  .tag-dnp  { background: rgba(148,163,184,0.16); color: #94A3B8; }
  .mom-box {
    background: #0C1526;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }
  .mom-header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
  .mom-title { font-size: 0.94rem; font-weight: 800; color: var(--text); }
  .mom-legend { font-size: 0.76rem; color: var(--sub); display: flex; gap: 12px; flex-wrap: wrap; }
  .mom-svg { width: 100%; height: 220px; display: block; }
</style>
</head>
<body>

<div class="top-banner">
  <div>
    <h1>⚽ SD Huesca — ¿Cómo cambia el equipo CON cada jugador y pareja?</h1>
    <p>Primera Federación Grupo 2 (__ROUND_RANGE__) · Pincha en cualquier jugador/pareja y luego en cualquier partido para ver su curva de Momentum exacta</p>
  </div>
  <div class="badge-offline">● MODO TV 100% OFFLINE</div>
</div>

<div class="mode-tabs">
  <button class="mode-btn active" id="tabPlayers" onclick="setViewMode('players')">👤 Jugadores (CON él vs. SIN él)</button>
  <button class="mode-btn" id="tabDuos" onclick="setViewMode('duos')">🤝 Parejas de Centrales y Doble Pivote (JUNTOS)</button>
</div>

<div class="controls-bar">
  <div class="ctrl-group">
    <div class="ctrl-label">1. Igualdad numérica</div>
    <div class="pill-group" id="manpowerPills">
      <button class="pill active" data-val="11v11" onclick="setFilter('manpower','11v11')">Solo 11 contra 11 (sin expulsiones)</button>
      <button class="pill" data-val="ALL" onclick="setFilter('manpower','ALL')">Todos los minutos</button>
    </div>
  </div>
  <div class="ctrl-group" id="scoreScopeGroup">
    <div class="ctrl-label">2. Situación del marcador</div>
    <div class="pill-group" id="scorePills">
      <button class="pill active" data-val="ALL" onclick="setFilter('score','ALL')">Todo el partido</button>
      <button class="pill" data-val="NEUTRAL_CLOSE" onclick="setFilter('score','NEUTRAL_CLOSE')">Partido vivo (±1 gol)</button>
      <button class="pill" data-val="TIED" onclick="setFilter('score','TIED')">Solo con empate</button>
    </div>
  </div>
  <label class="toggle-check" id="reliableWrap">
    <input type="checkbox" id="onlyReliable" checked onchange="renderAll()" />
    <span>Solo jugadores con suficientes minutos</span>
  </label>
</div>

<div class="help-box">
  <strong>¿Cómo se lee esto sin saber de estadística?</strong> Medimos las ocasiones de gol (sin penaltis) que <strong>crea</strong> y <strong>concede</strong> la SD Huesca cada 90 minutos cuando un jugador está sobre el césped frente a cuando no está.
  <strong style="color:#2ECC71">Barra verde a la derecha</strong> = el equipo es mejor con él. <strong style="color:#E74C3C">Barra roja a la izquierda</strong> = el equipo sufre más con él. <strong>Haz clic en cualquier partido de la tabla</strong> para abrir su gráfica de dominio minuto a minuto (Momentum) con el momento exacto en que entró/salió.
</div>

<div class="grid-main">
  <div class="card">
    <h2 id="rankingTitle">Ranking de Impacto: Mejora del Huesca por 90 minutos</h2>
    <div class="card-sub">Haz clic en cualquier fila para abrir su radiografía completa</div>
    <div id="rankingList"></div>
  </div>

  <div class="card">
    <h2 id="detailName">Cargando...</h2>
    <div class="card-sub" id="detailSubtitle"></div>
    <div class="verdict-box" id="detailVerdict"></div>
    <div class="alerts-wrap" id="detailAlerts"></div>
    <div class="kpi-grid" id="detailKpis"></div>
    <div id="styleSection">
      <div class="ctrl-label" style="margin-bottom:7px;">Cómo cambia el estilo del equipo cuando juega ≥60 min vs. &lt;30 min</div>
      <div class="style-strip" id="detailStyle"></div>
    </div>
    <div class="ctrl-label" style="margin: 10px 0 7px;">Desglose de los __N_MATCHES__ partidos (haz clic en una fila para ver el Momentum abajo)</div>
    <div class="match-filters" id="matchFilterPills">
      <button class="pill active" data-mf="ALL" onclick="setMatchFilter('ALL')">Todos (__N_MATCHES__)</button>
      <button class="pill" data-mf="PLAYED" onclick="setMatchFilter('PLAYED')">Donde jugó</button>
      <button class="pill" data-mf="DNP" onclick="setMatchFilter('DNP')">Donde NO jugó</button>
      <button class="pill" data-mf="HOME" onclick="setMatchFilter('HOME')">Solo Casa</button>
      <button class="pill" data-mf="AWAY" onclick="setMatchFilter('AWAY')">Solo Fuera</button>
      <button class="pill" data-mf="TOP6" onclick="setMatchFilter('TOP6')">Rivales Top-6</button>
    </div>
    <div class="table-wrap">
      <table id="matchTable"></table>
    </div>
    <div class="mom-box" id="momentumBox">
      <div class="mom-header">
        <div class="mom-title" id="momTitle">Curva de Momentum del partido seleccionado</div>
        <div class="mom-legend">
          <span style="color:#2B7DE9">■ Dominio Huesca (+)</span>
          <span style="color:#E0316C">■ Dominio Rival (−)</span>
          <span style="color:#F5B700">■ Franja dorada = En el campo</span>
        </div>
      </div>
      <svg id="momSvg" class="mom-svg" viewBox="0 0 920 220" preserveAspectRatio="none"></svg>
      <div id="momSummary" style="margin-top:8px;font-size:0.82rem;color:var(--sub);"></div>
    </div>
  </div>
</div>

<script>
const DATA = __DATA_JSON__;

const state = {
  viewMode: "players",
  manpower: "11v11",
  score: "ALL",
  selectedPlayer: "Ander Gorostidi",
  selectedDuo: null,
  matchFilter: "ALL",
  selectedMatchId: null
};

function fmt(v, dec, signed) {
  dec = (dec === undefined) ? 2 : dec;
  signed = Boolean(signed);
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  const s = Number(v).toFixed(dec).replace(".", ",");
  return (signed && Number(v) > 0) ? "+" + s : s;
}

function setViewMode(mode) {
  state.viewMode = mode;
  state.matchFilter = "ALL";
  state.selectedMatchId = null;
  document.getElementById("tabPlayers").classList.toggle("active", mode === "players");
  document.getElementById("tabDuos").classList.toggle("active", mode === "duos");
  document.getElementById("scoreScopeGroup").style.display = mode === "players" ? "flex" : "none";
  document.getElementById("reliableWrap").style.display = mode === "players" ? "flex" : "none";
  document.getElementById("styleSection").style.display = mode === "players" ? "block" : "none";
  updateMatchFilterPills();
  renderAll();
}

function setFilter(kind, val) {
  state[kind] = val;
  const container = kind === "manpower" ? "manpowerPills" : "scorePills";
  document.querySelectorAll("#" + container + " .pill").forEach(function(b) {
    b.classList.toggle("active", b.dataset.val === val);
  });
  renderAll();
}

function setMatchFilter(mf) {
  state.matchFilter = mf;
  state.selectedMatchId = null;
  updateMatchFilterPills();
  renderDetail();
}

function updateMatchFilterPills() {
  document.querySelectorAll("#matchFilterPills .pill").forEach(function(b) {
    b.classList.toggle("active", b.dataset.mf === state.matchFilter);
  });
  const btnPlayed = document.querySelector('#matchFilterPills [data-mf="PLAYED"]');
  const btnDnp = document.querySelector('#matchFilterPills [data-mf="DNP"]');
  if (state.viewMode === "duos") {
    btnPlayed.textContent = "Partidos JUNTOS";
    btnDnp.textContent = "Partidos SEPARADOS";
  } else {
    btnPlayed.textContent = "Donde jugó";
    btnDnp.textContent = "Donde NO jugó";
  }
}

function getFilteredPlayers() {
  const onlyRel = document.getElementById("onlyReliable").checked;
  return DATA.onOff
    .filter(function(r) { return r.filter_mode === state.manpower && r.score_scope === state.score && r.delta_npxgd_p90 !== null; })
    .filter(function(r) { return !onlyRel || r.reliable_sample; })
    .sort(function(a, b) { return b.delta_npxgd_p90 - a.delta_npxgd_p90; });
}

function getFilteredDuos() {
  return DATA.duos
    .filter(function(r) { return r.filter_mode === state.manpower; })
    .sort(function(a, b) { return b.npxgd_p90 - a.npxgd_p90; });
}

function renderAll() {
  renderRanking();
  renderDetail();
}

function renderRanking() {
  const list = document.getElementById("rankingList");
  list.innerHTML = "";

  if (state.viewMode === "players") {
    document.getElementById("rankingTitle").textContent = "Ranking de Jugadores: Mejora del Huesca CON él vs. SIN él (por 90 min)";
    const rows = getFilteredPlayers();
    if (!rows.length) {
      list.innerHTML = '<p style="color:var(--sub);padding:12px;">Sin jugadores con este filtro. Desmarca el filtro de minutos mínimos.</p>';
      return;
    }
    if (!rows.some(function(r) { return r.player_name === state.selectedPlayer; })) {
      state.selectedPlayer = rows[0].player_name;
      state.selectedMatchId = null;
    }
    const maxAbs = Math.max(0.8, Math.max.apply(null, rows.map(function(r) { return Math.abs(r.delta_npxgd_p90 || 0); })));

    rows.forEach(function(r) {
      const v = r.delta_npxgd_p90;
      const pct = Math.min(48, (Math.abs(v) / maxAbs) * 48);
      const isPos = v >= 0;
      const div = document.createElement("div");
      div.className = "bar-row" + (r.player_name === state.selectedPlayer ? " selected" : "");
      div.onclick = function() { state.selectedPlayer = r.player_name; state.selectedMatchId = null; renderAll(); };
      const roleEs = DATA.roleLabels[r.tactical_role] || r.tactical_role || "";
      div.innerHTML =
        '<div><div class="bar-name">' + r.player_name + '</div>' +
        '<div class="bar-role">' + roleEs + ' · ' + Math.round(r.min_on) + ' min ON / ' + Math.round(r.min_off) + ' min OFF</div></div>' +
        '<div class="bar-track"><div class="bar-zero"></div>' +
        '<div class="bar-fill" style="left:' + (isPos ? 50 : (50 - pct)) + '%;width:' + pct + '%;background:' + (isPos ? 'var(--green)' : 'var(--red)') + ';"></div></div>' +
        '<div class="bar-val ' + (isPos ? 'pos-val' : 'neg-val') + '">' + fmt(v, 2, true) + '</div>';
      list.appendChild(div);
    });
  } else {
    document.getElementById("rankingTitle").textContent = "Parejas de Centrales y Doble Pivote: Saldo de Ocasiones JUNTOS (por 90 min)";
    const rows = getFilteredDuos();
    if (!rows.length) return;
    if (!rows.some(function(r) { return r.duo_label === state.selectedDuo; })) {
      state.selectedDuo = rows[0].duo_label;
      state.selectedMatchId = null;
    }
    const maxAbs = Math.max(0.7, Math.max.apply(null, rows.map(function(r) { return Math.abs(r.npxgd_p90 || 0); })));
    rows.forEach(function(r) {
      const v = r.npxgd_p90;
      const pct = Math.min(48, (Math.abs(v) / maxAbs) * 48);
      const isPos = v >= 0;
      const div = document.createElement("div");
      div.className = "bar-row" + (r.duo_label === state.selectedDuo ? " selected" : "");
      div.onclick = function() { state.selectedDuo = r.duo_label; state.selectedMatchId = null; renderAll(); };
      div.innerHTML =
        '<div><div class="bar-name">' + r.duo_label + '</div>' +
        '<div class="bar-role">' + r.duo_group + ' · ' + r.matches_together + ' PJ (' + Math.round(r.min_together) + ' min)</div></div>' +
        '<div class="bar-track"><div class="bar-zero"></div>' +
        '<div class="bar-fill" style="left:' + (isPos ? 50 : (50 - pct)) + '%;width:' + pct + '%;background:' + (isPos ? 'var(--green)' : 'var(--red)') + ';"></div></div>' +
        '<div class="bar-val ' + (isPos ? 'pos-val' : 'neg-val') + '">' + fmt(v, 2, true) + '</div>';
      list.appendChild(div);
    });
  }
}

function diffBadge(tier, rk) {
  if (tier && tier.indexOf("Top-6") === 0) return '<span class="tag tag-hard">Muy difícil (' + rk + 'º)</span>';
  if (tier && tier.indexOf("Zona baja") === 0) return '<span class="tag tag-easy">Zona baja (' + rk + 'º)</span>';
  return '<span class="tag tag-mid">Media tabla (' + rk + 'º)</span>';
}

function renderMomentumSvg(matchObj, entityLabel, minIn, minOut) {
  const svg = document.getElementById("momSvg");
  const mid = String(matchObj.match_id);
  const pts = DATA.matchMomentum[mid] || [];
  const incs = DATA.matchIncidents[mid] || [];

  const stintTxt = (minIn !== null && minOut !== null && minOut > minIn)
    ? ("EN EL CAMPO: min " + Math.round(minIn) + " a " + Math.round(minOut))
    : "NO ESTUVO EN EL CAMPO EN ESTE PARTIDO";
  document.getElementById("momTitle").textContent =
    "J" + matchObj.round_number + " (" + matchObj.venue + ") vs " + matchObj.opp_team_name + " (" + matchObj.score + ") — " + entityLabel + " · " + stintTxt;

  const hasSignal = pts.some(function(p) { return Math.abs(p[1]) > 0.01; });
  if (!pts.length) {
    svg.innerHTML = '<text x="460" y="110" fill="#9FB0CC" text-anchor="middle" font-size="14">Sin datos de momentum para este partido</text>';
    return;
  }

  const W = 920, H = 220, padL = 32, padR = 16, padT = 22, padB = 26;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const midY = padT + plotH / 2;
  const maxMin = Math.max(92, pts[pts.length - 1][0] + 1);
  const maxAbs = Math.max(100, Math.max.apply(null, pts.map(function(p) { return Math.abs(p[1]); })) * 1.12);

  function xOf(m) { return padL + (m / maxMin) * plotW; }
  function yOf(v) { return midY - (v / maxAbs) * (plotH / 2); }

  let out = "";
  out += '<rect x="' + padL + '" y="' + padT + '" width="' + plotW + '" height="' + plotH + '" fill="#101A2C" rx="4" />';

  // Highlight ON-pitch stint band
  if (minIn !== null && minOut !== null && minOut > minIn) {
    const x1 = xOf(minIn);
    const x2 = xOf(minOut >= 90 ? maxMin : minOut);
    out += '<rect x="' + x1.toFixed(1) + '" y="' + padT + '" width="' + Math.max(2, x2 - x1).toFixed(1) + '" height="' + plotH + '" fill="rgba(245,183,0,0.16)" />';
    if (minIn > 0) {
      out += '<line x1="' + x1.toFixed(1) + '" y1="' + padT + '" x2="' + x1.toFixed(1) + '" y2="' + (padT + plotH) + '" stroke="#2ECC71" stroke-width="2" stroke-dasharray="5,3" />';
      out += '<text x="' + (x1 + 5).toFixed(1) + '" y="' + (padT + 14) + '" fill="#2ECC71" font-size="11" font-weight="700">⬆ ENTRÓ (' + Math.round(minIn) + ')</text>';
    }
    if (minOut < 90) {
      out += '<line x1="' + x2.toFixed(1) + '" y1="' + padT + '" x2="' + x2.toFixed(1) + '" y2="' + (padT + plotH) + '" stroke="#E74C3C" stroke-width="2" stroke-dasharray="5,3" />';
      out += '<text x="' + (x2 + 5).toFixed(1) + '" y="' + (padT + 14) + '" fill="#E74C3C" font-size="11" font-weight="700">⬇ SALIÓ (' + Math.round(minOut) + ')</text>';
    }
  }

  // Halftime & zero line
  out += '<line x1="' + xOf(45).toFixed(1) + '" y1="' + padT + '" x2="' + xOf(45).toFixed(1) + '" y2="' + (padT + plotH) + '" stroke="#3B4D6B" stroke-dasharray="3,3" />';
  out += '<line x1="' + padL + '" y1="' + midY.toFixed(1) + '" x2="' + (padL + plotW) + '" y2="' + midY.toFixed(1) + '" stroke="#64748B" stroke-width="1.2" />';

  // Momentum bars (crisp broadcast style)
  const barW = Math.max(2.5, (plotW / pts.length) * 0.85);
  pts.forEach(function(p) {
    const cx = xOf(p[0]);
    const val = p[1];
    const cy = yOf(val);
    const h = Math.abs(cy - midY);
    const yTop = val >= 0 ? cy : midY;
    const col = val >= 0 ? "#2B7DE9" : "#E0316C";
    out += '<rect x="' + (cx - barW / 2).toFixed(1) + '" y="' + yTop.toFixed(1) + '" width="' + barW.toFixed(1) + '" height="' + Math.max(1, h).toFixed(1) + '" fill="' + col + '" opacity="0.85" />';
  });

  if (!hasSignal) {
    out += '<text x="' + (padL + plotW / 2).toFixed(1) + '" y="' + (midY - 8).toFixed(1) + '" fill="#9FB0CC" text-anchor="middle" font-size="12">SofaScore no registró curva de momentum en esta jornada (se muestran tramo en campo y goles)</text>';
  }

  // Goals & red cards markers
  incs.forEach(function(inc) {
    const cx = xOf(inc.t);
    const isHuesca = inc.h;
    const cy = isHuesca ? (padT + 26) : (padT + plotH - 12);
    const icon = inc.k === "goal" ? "⚽" : "🟥";
    const col = inc.k === "goal" ? "#F5B700" : "#E74C3C";
    out += '<line x1="' + cx.toFixed(1) + '" y1="' + padT + '" x2="' + cx.toFixed(1) + '" y2="' + (padT + plotH) + '" stroke="' + col + '" stroke-width="1" stroke-dasharray="2,3" opacity="0.6" />';
    out += '<text x="' + (cx + 3).toFixed(1) + '" y="' + cy.toFixed(1) + '" fill="' + col + '" font-size="11" font-weight="700">' + icon + ' ' + inc.t + ' ' + (inc.p || '') + '</text>';
  });

  // X-axis minute ticks
  [0, 15, 30, 45, 60, 75, 90].forEach(function(t) {
    out += '<text x="' + xOf(t).toFixed(1) + '" y="' + (H - 7) + '" fill="#9FB0CC" font-size="10.5" text-anchor="middle">' + t + '</text>';
  });

  svg.innerHTML = out;
  document.getElementById("momSummary").innerHTML =
    '<strong>Resumen del partido:</strong> Sede <strong>' + matchObj.venue + '</strong> · Rival <strong>' + matchObj.opp_team_name + '</strong> (' + matchObj.opp_difficulty + ', estilo <em>' + matchObj.opp_archetype + '</em>).';
}

function renderDetail() {
  if (state.viewMode === "players") {
    const row = DATA.onOff.find(function(r) { return r.player_name === state.selectedPlayer && r.filter_mode === state.manpower && r.score_scope === state.score; });
    if (!row) return;
    const style = DATA.style.find(function(s) { return s.player_name === state.selectedPlayer; }) || {};
    const roleEs = DATA.roleLabels[row.tactical_role] || row.tactical_role;

    document.getElementById("detailName").textContent = row.player_name + " (" + roleEs + ")";
    const scLabel = state.score === "NEUTRAL_CLOSE" ? "Partido vivo (±1 gol)" : (state.score === "TIED" ? "Solo con empate" : "Todo el partido");
    document.getElementById("detailSubtitle").textContent = "Impacto real CON él vs. SIN él · " + (state.manpower === "11v11" ? "Solo 11 contra 11" : "Todos los minutos") + " · " + scLabel;

    const mejorTxt = row.delta_npxgd_p90 >= 0
      ? '<strong style="color:var(--green)">MEJORA en ' + fmt(row.delta_npxgd_p90, 2, true) + ' goles esperados cada 90 minutos</strong>'
      : '<strong style="color:var(--red)">EMPEORA en ' + fmt(row.delta_npxgd_p90, 2, true) + ' goles esperados cada 90 minutos</strong>';
    document.getElementById("detailVerdict").innerHTML =
      'Con <strong>' + row.player_name + '</strong> en el campo, la SD Huesca ' + mejorTxt + ': crea <strong>' + fmt(row.npxg_p90_on) + '</strong> y concede <strong>' + fmt(row.npxga_p90_on) + '</strong> por partido (sin él: crea ' + fmt(row.npxg_p90_off) + ' y concede ' + fmt(row.npxga_p90_off) + ').';

    const alerts = [];
    if (!row.reliable_sample) alerts.push("⚠️ Muestra pequeña (" + Math.round(row.min_on) + " min con él / " + Math.round(row.min_off) + " min sin él). Tomar con cautela.");
    if (row.home_pct_on !== null && row.home_pct_off !== null && Math.abs(row.home_pct_on - row.home_pct_off) >= 12) {
      const lado = row.home_pct_on > row.home_pct_off ? "más minutos en El Alcoraz (Casa)" : "más minutos Fuera de casa";
      alerts.push("🏟️ Aviso de campo: jugó " + lado + " (" + fmt(row.home_pct_on, 0) + "% casa ON vs. " + fmt(row.home_pct_off, 0) + "% casa OFF).");
    }
    if (row.avg_opp_npxgd_on !== null && row.avg_opp_npxgd_off !== null && Math.abs(row.avg_opp_npxgd_on - row.avg_opp_npxgd_off) >= 2.5) {
      const dur = row.avg_opp_npxgd_on > row.avg_opp_npxgd_off ? "rivales MÁS fuertes" : "rivales MÁS asequibles";
      alerts.push("⚔️ Aviso de calendario: se midió a " + dur + " (fuerza rival " + fmt(row.avg_opp_npxgd_on, 1, true) + " vs. " + fmt(row.avg_opp_npxgd_off, 1, true) + " sin él).");
    }
    if (row.pct_min_losing_on !== null && row.pct_min_losing_on >= 35) {
      alerts.push("⏱️ Aviso de marcador: jugó el " + fmt(row.pct_min_losing_on, 0) + "% de sus minutos con el Huesca ya por debajo.");
    }
    document.getElementById("detailAlerts").innerHTML = alerts.map(function(a) { return '<div class="alert-pill">' + a + '</div>'; }).join("");

    document.getElementById("detailKpis").innerHTML =
      '<div class="kpi"><div class="kpi-lbl">Minutos CON / SIN</div><div class="kpi-num">' + Math.round(row.min_on) + ' / ' + Math.round(row.min_off) + ' min</div><div class="kpi-sub">En casa ON: ' + fmt(row.home_pct_on, 0) + '%</div></div>' +
      '<div class="kpi"><div class="kpi-lbl">Peligro Creado (CON vs SIN)</div><div class="kpi-num">' + fmt(row.npxg_p90_on) + ' vs ' + fmt(row.npxg_p90_off) + '</div><div class="kpi-sub">Diferencia: ' + fmt(row.delta_npxg_p90, 2, true) + ' / 90 min</div></div>' +
      '<div class="kpi"><div class="kpi-lbl">Peligro Concedido (CON vs SIN)</div><div class="kpi-num">' + fmt(row.npxga_p90_on) + ' vs ' + fmt(row.npxga_p90_off) + '</div><div class="kpi-sub">Diferencia: ' + fmt(row.delta_npxga_p90, 2, true) + ' (↓ mejor)</div></div>' +
      '<div class="kpi"><div class="kpi-lbl">Tiros a favor / 90 min</div><div class="kpi-num">' + fmt(row.shots_for_p90_on, 1) + ' vs ' + fmt(row.shots_for_p90_off, 1) + '</div><div class="kpi-sub">CON él vs. SIN él</div></div>' +
      '<div class="kpi"><div class="kpi-lbl">Tiros recibidos / 90 min</div><div class="kpi-num">' + fmt(row.shots_against_p90_on, 1) + ' vs ' + fmt(row.shots_against_p90_off, 1) + '</div><div class="kpi-sub">CON él vs. SIN él</div></div>' +
      '<div class="kpi"><div class="kpi-lbl">Marcador cuando juega</div><div class="kpi-num">G ' + fmt(row.pct_min_winning_on, 0) + '% · E ' + fmt(row.pct_min_drawing_on, 0) + '%</div><div class="kpi-sub">Perdiendo: ' + fmt(row.pct_min_losing_on, 0) + '%</div></div>';

    document.getElementById("detailStyle").innerHTML =
      '<div class="style-mini">Posesión Huesca<strong>' + fmt(style.poss_high, 1) + '% vs ' + fmt(style.poss_low, 1) + '%</strong><span>(' + fmt(style.delta_poss, 1, true) + '%)</span></div>' +
      '<div class="style-mini">Dominio campo rival<strong>' + fmt(style.field_tilt_high, 1) + '% vs ' + fmt(style.field_tilt_low, 1) + '%</strong><span>(' + fmt(style.delta_field_tilt, 1, true) + '%)</span></div>' +
      '<div class="style-mini">% Balón largo<strong>' + fmt(style.long_ball_pct_high, 1) + '% vs ' + fmt(style.long_ball_pct_low, 1) + '%</strong><span>(' + fmt(style.delta_long_ball_pct, 1, true) + '%)</span></div>' +
      '<div class="style-mini">Puntos esperados / p<strong>' + fmt(style.xpts_avg_high, 2) + ' vs ' + fmt(style.xpts_avg_low, 2) + '</strong><span>(' + fmt(style.delta_xpts_avg, 2, true) + ')</span></div>';

    let ms = DATA.playerMatches.filter(function(m) { return m.player_name === state.selectedPlayer; });
    if (state.matchFilter === "PLAYED") ms = ms.filter(function(m) { return m.played; });
    else if (state.matchFilter === "DNP") ms = ms.filter(function(m) { return !m.played; });
    else if (state.matchFilter === "HOME") ms = ms.filter(function(m) { return m.is_home; });
    else if (state.matchFilter === "AWAY") ms = ms.filter(function(m) { return !m.is_home; });
    else if (state.matchFilter === "TOP6") ms = ms.filter(function(m) { return m.opp_rank_xpts <= 6; });

    if (ms.length && !ms.some(function(m) { return m.match_id === state.selectedMatchId; })) {
      const withMom = ms.filter(function(m) {
        const pts = DATA.matchMomentum[String(m.match_id)] || [];
        return m.played && pts.some(function(p) { return Math.abs(p[1]) > 0.01; });
      });
      const firstPlayed = withMom.length ? withMom[withMom.length - 1] : ms.find(function(m) { return m.played; });
      state.selectedMatchId = firstPlayed ? firstPlayed.match_id : ms[0].match_id;
    }

    const head = '<thead><tr><th>J</th><th>Sede</th><th>Rival</th><th>Dureza</th><th>Estilo rival</th><th>Res.</th><th>Minutos</th><th>CON él (Saldo · F/C)</th><th>SIN él (F/C)</th><th>Actuación</th></tr></thead>';
    const body = ms.map(function(m) {
      const tramo = m.played ? (Math.round(m.min_in) + "–" + Math.round(m.min_out) + " (" + Math.round(m.min_on) + "')") : '<span class="tag tag-dnp">No jugó</span>';
      const onCell = m.played ? '<strong class="' + (m.npxgd_on >= 0 ? 'pos-val' : 'neg-val') + '">' + fmt(m.npxgd_on, 2, true) + '</strong> <span style="color:var(--sub)">(' + fmt(m.npxg_on) + '/' + fmt(m.npxga_on) + ')</span>' : "—";
      const offCell = m.min_off > 0 ? (fmt(m.npxg_off) + "/" + fmt(m.npxga_off)) : "—";
      const indCell = m.played ? ("Nota <strong>" + fmt(m.player_rating, 1) + "</strong> · " + m.player_goals + "G " + m.player_assists + "A · " + m.player_recoveries + " rec") : "—";
      const selCls = m.match_id === state.selectedMatchId ? ' class="selected-match"' : "";
      return '<tr' + selCls + ' onclick="selectMatch(' + m.match_id + ')">' +
        '<td><strong>J' + m.round_number + '</strong></td>' +
        '<td><span class="tag ' + (m.is_home ? 'tag-home' : 'tag-away') + '">' + m.venue + '</span></td>' +
        '<td><strong>' + m.opp_team_name + '</strong></td>' +
        '<td>' + diffBadge(m.opp_difficulty, m.opp_rank_xpts) + '</td>' +
        '<td style="color:var(--sub)">' + m.opp_archetype + '</td>' +
        '<td><strong>' + m.score + '</strong></td>' +
        '<td>' + tramo + '</td>' +
        '<td>' + onCell + '</td>' +
        '<td style="color:var(--sub)">' + offCell + '</td>' +
        '<td style="color:var(--sub)">' + indCell + '</td></tr>';
    }).join("");
    document.getElementById("matchTable").innerHTML = head + "<tbody>" + body + "</tbody>";

    const curM = ms.find(function(m) { return m.match_id === state.selectedMatchId; });
    if (curM) renderMomentumSvg(curM, row.player_name, curM.played ? curM.min_in : null, curM.played ? curM.min_out : null);

  } else {
    const row = DATA.duos.find(function(r) { return r.duo_label === state.selectedDuo && r.filter_mode === state.manpower; });
    if (!row) return;
    document.getElementById("detailName").textContent = row.duo_label;
    document.getElementById("detailSubtitle").textContent = row.duo_group + " · " + row.matches_together + " partidos juntos (" + Math.round(row.min_together) + " min)";
    document.getElementById("detailVerdict").innerHTML =
      'Cuando <strong>' + row.duo_label + '</strong> coinciden en el campo, el Huesca crea <strong>' + fmt(row.npxg_p90) + '</strong> y concede <strong>' + fmt(row.npxga_p90) + '</strong> por 90 min (saldo <strong class="' + (row.npxgd_p90 >= 0 ? 'pos-val' : 'neg-val') + '">' + fmt(row.npxgd_p90, 2, true) + '</strong>).';

    const alerts = [];
    if (row.home_pct >= 62 || row.home_pct <= 38) alerts.push("🏟️ Aviso de campo: esta pareja jugó el " + fmt(row.home_pct, 0) + "% de sus minutos juntos en El Alcoraz.");
    if (Math.abs(row.avg_opp_npxgd) >= 2.0) {
      const dur = row.avg_opp_npxgd > 0 ? "más fuertes que la media" : "más asequibles que la media";
      alerts.push("⚔️ Aviso de rivales: coincidieron frente a rivales " + dur + " (fuerza rival " + fmt(row.avg_opp_npxgd, 1, true) + ").");
    }
    document.getElementById("detailAlerts").innerHTML = alerts.map(function(a) { return '<div class="alert-pill">' + a + '</div>'; }).join("");

    document.getElementById("detailKpis").innerHTML =
      '<div class="kpi"><div class="kpi-lbl">Minutos JUNTOS</div><div class="kpi-num">' + Math.round(row.min_together) + ' min</div><div class="kpi-sub">' + row.matches_together + ' partidos</div></div>' +
      '<div class="kpi"><div class="kpi-lbl">Peligro Creado / 90 min</div><div class="kpi-num">' + fmt(row.npxg_p90) + '</div><div class="kpi-sub">' + fmt(row.shots_for_p90, 1) + ' tiros F/90</div></div>' +
      '<div class="kpi"><div class="kpi-lbl">Peligro Concedido / 90 min</div><div class="kpi-num">' + fmt(row.npxga_p90) + '</div><div class="kpi-sub">' + fmt(row.shots_against_p90, 1) + ' tiros C/90</div></div>' +
      '<div class="kpi"><div class="kpi-lbl">Saldo Ocasiones / 90</div><div class="kpi-num ' + (row.npxgd_p90 >= 0 ? 'pos-val' : 'neg-val') + '">' + fmt(row.npxgd_p90, 2, true) + '</div><div class="kpi-sub">Ataque menos Defensa</div></div>' +
      '<div class="kpi"><div class="kpi-lbl">Partidos en Casa</div><div class="kpi-num">' + fmt(row.home_pct, 0) + '%</div><div class="kpi-sub">En El Alcoraz</div></div>' +
      '<div class="kpi"><div class="kpi-lbl">Dominio (Momentum)</div><div class="kpi-num">' + fmt(row.momentum_avg, 1, true) + '</div><div class="kpi-sub">Fuerza rival: ' + fmt(row.avg_opp_npxgd, 1, true) + '</div></div>';

    let ms = DATA.duoMatches.filter(function(m) { return m.duo_label === state.selectedDuo; });
    if (state.matchFilter === "PLAYED") ms = ms.filter(function(m) { return m.played_together; });
    else if (state.matchFilter === "DNP") ms = ms.filter(function(m) { return !m.played_together; });
    else if (state.matchFilter === "HOME") ms = ms.filter(function(m) { return m.is_home; });
    else if (state.matchFilter === "AWAY") ms = ms.filter(function(m) { return !m.is_home; });
    else if (state.matchFilter === "TOP6") ms = ms.filter(function(m) { return m.opp_rank_xpts <= 6; });

    if (ms.length && !ms.some(function(m) { return m.match_id === state.selectedMatchId; })) {
      const withMom = ms.filter(function(m) {
        const pts = DATA.matchMomentum[String(m.match_id)] || [];
        return m.played_together && pts.some(function(p) { return Math.abs(p[1]) > 0.01; });
      });
      const firstT = withMom.length ? withMom[withMom.length - 1] : ms.find(function(m) { return m.played_together; });
      state.selectedMatchId = firstT ? firstT.match_id : ms[0].match_id;
    }

    const head = '<thead><tr><th>J</th><th>Sede</th><th>Rival</th><th>Dureza</th><th>Estilo rival</th><th>Res.</th><th>Min juntos</th><th>JUNTOS (Saldo · F/C)</th><th>Tiros</th><th>Resto (F/C)</th></tr></thead>';
    const body = ms.map(function(m) {
      const tramo = m.played_together ? (Math.round(m.min_in) + "–" + Math.round(m.min_out) + " (" + Math.round(m.min_together) + "')") : '<span class="tag tag-dnp">Separados</span>';
      const togCell = m.played_together ? '<strong class="' + (m.npxgd_together >= 0 ? 'pos-val' : 'neg-val') + '">' + fmt(m.npxgd_together, 2, true) + '</strong> <span style="color:var(--sub)">(' + fmt(m.npxg_together) + '/' + fmt(m.npxga_together) + ')</span>' : "—";
      const shCell = m.played_together ? (m.shots_for_together + "F · " + m.shots_against_together + "C") : "—";
      const selCls = m.match_id === state.selectedMatchId ? ' class="selected-match"' : "";
      return '<tr' + selCls + ' onclick="selectMatch(' + m.match_id + ')">' +
        '<td><strong>J' + m.round_number + '</strong></td>' +
        '<td><span class="tag ' + (m.is_home ? 'tag-home' : 'tag-away') + '">' + m.venue + '</span></td>' +
        '<td><strong>' + m.opp_team_name + '</strong></td>' +
        '<td>' + diffBadge(m.opp_difficulty, m.opp_rank_xpts) + '</td>' +
        '<td style="color:var(--sub)">' + m.opp_archetype + '</td>' +
        '<td><strong>' + m.score + '</strong></td>' +
        '<td>' + tramo + '</td>' +
        '<td>' + togCell + '</td>' +
        '<td style="color:var(--sub)">' + shCell + '</td>' +
        '<td style="color:var(--sub)">' + fmt(m.npxg_apart) + '/' + fmt(m.npxga_apart) + '</td></tr>';
    }).join("");
    document.getElementById("matchTable").innerHTML = head + "<tbody>" + body + "</tbody>";

    const curM = ms.find(function(m) { return m.match_id === state.selectedMatchId; });
    if (curM) renderMomentumSvg(curM, row.duo_label, curM.played_together ? curM.min_in : null, curM.played_together ? curM.min_out : null);
  }
}

function selectMatch(mid) {
  state.selectedMatchId = mid;
  renderDetail();
}

renderAll();
</script>
</body>
</html>
"""


def build_offline_tv_html(
    db_path: Path = DB_PATH,
    output_path: Path = OUTPUT_HTML,
) -> Path:
    """Export embedded DuckDB ON/OFF, duo, momentum, and incidents into a single offline HTML file."""
    with duckdb.connect(str(db_path), read_only=True) as con:
        on_off_df = con.execute("SELECT * FROM v_huesca_on_off_exact").df()
        style_df = con.execute("SELECT * FROM v_huesca_on_off_style").df()
        p_matches_df = con.execute(
            "SELECT * FROM v_huesca_player_match_on_off ORDER BY player_name, round_number"
        ).df()
        duo_df = con.execute("SELECT * FROM v_huesca_duo_impact").df()
        duo_matches_df = con.execute(
            "SELECT * FROM v_huesca_duo_match_on_off ORDER BY duo_label, round_number"
        ).df()

        # Huesca matches momentum (oriented: positive = Huesca dominance)
        h_matches = con.execute(
            "SELECT match_id, home_team_id FROM matches WHERE home_team_id = ? OR away_team_id = ?",
            [HUESCA_TEAM_ID, HUESCA_TEAM_ID],
        ).fetchall()
        home_map = {int(mid): (int(hid) == HUESCA_TEAM_ID) for mid, hid in h_matches}
        mids_sql = ", ".join(str(m) for m in home_map)

        mom_rows = con.execute(
            f"SELECT match_id, minute, value FROM match_momentum WHERE match_id IN ({mids_sql}) ORDER BY match_id, minute"
        ).fetchall()
        match_momentum: dict[str, list[list[float]]] = {}
        for mid, minute, val in mom_rows:
            signed_v = float(val) if home_map[int(mid)] else -float(val)
            match_momentum.setdefault(str(int(mid)), []).append([round(float(minute), 1), round(signed_v, 1)])

        inc_rows = con.execute(
            f"""
            SELECT i.match_id, i.incident_type, i.time, i.is_home, dp.short_name
            FROM incidents i
            LEFT JOIN dim_players dp ON dp.player_id = i.player_id
            WHERE i.match_id IN ({mids_sql})
              AND (i.incident_type = 'goal' OR (i.incident_type = 'card' AND i.incident_class IN ('red', 'yellowRed')))
            ORDER BY i.match_id, i.time
            """
        ).fetchall()
        match_incidents: dict[str, list[dict[str, Any]]] = {}
        for mid, itype, t, is_h, pname in inc_rows:
            huesca_evt = bool(is_h) if home_map[int(mid)] else (not bool(is_h))
            match_incidents.setdefault(str(int(mid)), []).append(
                {"k": itype, "t": int(t or 0), "h": huesca_evt, "p": pname or ""}
            )

    payload = {
        "roleLabels": ROLE_ES_MAP,
        "onOff": _clean_records(on_off_df),
        "style": _clean_records(style_df),
        "playerMatches": _clean_records(p_matches_df),
        "duos": _clean_records(duo_df),
        "duoMatches": _clean_records(duo_matches_df),
        "matchMomentum": match_momentum,
        "matchIncidents": match_incidents,
    }
    n_huesca_matches = int(p_matches_df["match_id"].nunique()) if not p_matches_df.empty else 0
    min_r = int(p_matches_df["round_number"].min()) if not p_matches_df.empty else 1
    max_r = int(p_matches_df["round_number"].max()) if not p_matches_df.empty else 1
    round_range = f"J{min_r}–J{max_r}"

    json_blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html = (
        HTML_TEMPLATE.replace("__DATA_JSON__", json_blob)
        .replace("__ROUND_RANGE__", round_range)
        .replace("__N_MATCHES__", str(n_huesca_matches))
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    logger.info("Generated 100%% offline interactive TV HTML -> %s (%.1f KB)", output_path, output_path.stat().st_size / 1024)
    return output_path


if __name__ == "__main__":
    build_offline_tv_html()
