// Othello LLM Arena viewer: hash-routed single page app, no build step.
//   #/            home: live games + tournaments
//   #/t/<id>      tournament: leaderboard, groups, cross-table, games
//   #/g/<id>      game: replay or live follow
"use strict";

const app = document.getElementById("app");
const crumbs = document.getElementById("crumbs");
const FILES = "abcdefgh";

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const enc = encodeURIComponent;

async function api(path) {
  const r = await fetch(path);
  if (!r.ok) {
    const err = new Error(`${r.status}: ${await r.text()}`);
    err.status = r.status;
    throw err;
  }
  return r.json();
}

function setConn(on) {
  document.getElementById("conn").classList.toggle("on", on);
}

function openSocket(path, onMessage) {
  let ws, closed = false;
  const connect = () => {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}${path}`);
    ws.onopen = () => setConn(true);
    ws.onmessage = (e) => onMessage(JSON.parse(e.data));
    ws.onclose = () => { setConn(false); if (!closed) setTimeout(connect, 1500); };
  };
  connect();
  return () => { closed = true; ws.close(); };
}

function count(rows) {
  let B = 0, W = 0;
  for (const r of rows) for (const ch of r) { if (ch === "B") B++; else if (ch === "W") W++; }
  return { B, W };
}

function squareIndex(name) {
  return (Number(name[1]) - 1) * 8 + FILES.indexOf(name[0].toLowerCase());
}

function fmtTime(ts) {
  return ts ? new Date(ts * 1000).toLocaleString() : "";
}

function resultText(result, score, black, white) {
  if (!result) return "";
  const s = score ? `${score.B}–${score.W}` : "";
  if (result === "draw") return `Draw ${s}`;
  return `${result === "B" ? esc(black) + " (black)" : esc(white) + " (white)"} wins ${s}`;
}

const INITIAL = ["........", "........", "........", "...WB...", "...BW...", "........", "........", "........"];

// ---------------------------------------------------------------------------
// boards
// ---------------------------------------------------------------------------
function miniBoard(rows) {
  let s = `<svg class="board-svg" viewBox="0 0 8 8" aria-hidden="true">`;
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    s += `<rect class="sq ${(r + c) % 2 ? "alt" : ""}" x="${c}" y="${r}" width="1" height="1"/>`;
    const ch = rows[r][c];
    if (ch !== ".") s += `<circle class="disc ${ch}" cx="${c + 0.5}" cy="${r + 0.5}" r="0.4"/>`;
  }
  return s + "</svg>";
}

class Board {
  constructor(container) {
    const NS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", "-0.6 -0.6 9.2 9.2");
    svg.setAttribute("class", "board-svg");
    svg.setAttribute("role", "img");
    const add = (tag, attrs, parent = svg) => {
      const el = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
      parent.appendChild(el);
      return el;
    };
    for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++)
      add("rect", { class: `sq ${(r + c) % 2 ? "alt" : ""}`, x: c, y: r, width: 1, height: 1 });
    for (let i = 0; i <= 8; i++) {
      add("line", { class: "gridline", x1: i, y1: 0, x2: i, y2: 8 });
      add("line", { class: "gridline", x1: 0, y1: i, x2: 8, y2: i });
    }
    for (let i = 0; i < 8; i++) {
      add("text", { class: "coord", x: i + 0.5, y: -0.3 }).textContent = FILES[i];
      add("text", { class: "coord", x: -0.3, y: i + 0.5 }).textContent = String(i + 1);
    }
    this.marks = [];
    this.discs = [];
    for (let i = 0; i < 64; i++) {
      const c = i % 8, r = Math.floor(i / 8);
      this.marks.push(add("circle", { class: "flipped", cx: c + 0.5, cy: r + 0.5, r: 0.47, visibility: "hidden" }));
    }
    for (let i = 0; i < 64; i++) {
      const c = i % 8, r = Math.floor(i / 8);
      this.discs.push(add("circle", { class: "disc", cx: c + 0.5, cy: r + 0.5, r: 0.4, visibility: "hidden" }));
    }
    this.last = add("rect", { class: "last", x: 0, y: 0, width: 1, height: 1, visibility: "hidden" });
    container.appendChild(svg);
  }

  update(rows, ply) {
    const flipped = new Set((ply && ply.flips || []).map(squareIndex));
    for (let i = 0; i < 64; i++) {
      const ch = rows[Math.floor(i / 8)][i % 8];
      const d = this.discs[i];
      if (ch === ".") d.setAttribute("visibility", "hidden");
      else { d.setAttribute("visibility", "visible"); d.setAttribute("class", `disc ${ch}`); }
      this.marks[i].setAttribute("visibility", flipped.has(i) ? "visible" : "hidden");
    }
    if (ply && ply.move && ply.move !== "pass") {
      const i = squareIndex(ply.move);
      this.last.setAttribute("x", i % 8);
      this.last.setAttribute("y", Math.floor(i / 8));
      this.last.setAttribute("visibility", "visible");
    } else {
      this.last.setAttribute("visibility", "hidden");
    }
  }
}

// ---------------------------------------------------------------------------
// live game cards (shared by home and tournament pages)
// ---------------------------------------------------------------------------
class LiveCards {
  constructor(container, emptyText) {
    this.container = container;
    this.emptyText = emptyText;
    this.games = new Map();
    this.render();
  }

  handle(msg) {
    if (msg.type === "live") {
      this.games = new Map(msg.games.filter((g) => g.status === "live").map((g) => [g.game_id, g]));
    } else if (msg.type === "game_start") {
      this.games.set(msg.game_id, { ...msg, status: "live", plies: 0 });
    } else if (msg.type === "move") {
      const g = this.games.get(msg.game_id);
      if (g) { g.board = msg.board; g.plies = msg.ply; }
    } else if (msg.type === "game_over") {
      const g = this.games.get(msg.game_id);
      if (g) {
        g.status = "finished"; g.result = msg.result; g.score = msg.score;
        setTimeout(() => { this.games.delete(msg.game_id); this.render(); }, 4000);
      }
    } else {
      return;
    }
    this.scheduleRender();
  }

  scheduleRender() {
    if (this.pending) return;
    this.pending = requestAnimationFrame(() => { this.pending = null; this.render(); });
  }

  render() {
    const games = [...this.games.values()];
    if (!games.length) { this.container.innerHTML = `<div class="empty">${esc(this.emptyText)}</div>`; return; }
    this.container.innerHTML = `<div class="cards">${games.map((g) => {
      const c = count(g.board || INITIAL);
      const status = g.status === "live" ? `<span class="badge live">live</span>` :
        `<span class="badge finished">${esc(resultText(g.result, g.score, g.black, g.white))}</span>`;
      return `<a class="card" href="#/g/${enc(g.game_id)}">
        ${miniBoard(g.board || INITIAL)}
        <div class="names"><span>● ${esc(g.black)}</span><b class="mono">${c.B}–${c.W}</b><span>○ ${esc(g.white)}</span></div>
        <div class="small muted" style="margin-top:4px">${status} ${esc(g.track || "")} · ${esc(g.opening_id || "")}</div>
      </a>`;
    }).join("")}</div>`;
  }
}

// ---------------------------------------------------------------------------
// pages
// ---------------------------------------------------------------------------
async function pageHome() {
  crumbs.innerHTML = "";
  app.innerHTML = `
    <div class="page-head"><h1>Overview</h1></div>
    <section class="panel"><h2>Live games</h2><div id="live"></div></section>
    <section class="panel"><h2>Tournaments</h2><div id="tournaments" class="table-wrap">Loading…</div></section>`;
  const cards = new LiveCards(document.getElementById("live"),
    "No games in progress. Start one with: arena tournament run <config> --serve");
  const close = openSocket("/ws", (m) => cards.handle(m));

  const list = await api("/api/tournaments");
  const el = document.getElementById("tournaments");
  if (!list.length) {
    el.innerHTML = `<div class="empty">No tournaments yet.</div>`;
  } else {
    el.innerHTML = `<table><thead><tr><th>Tournament</th><th>Status</th><th class="num">Games</th><th>Created</th></tr></thead>
      <tbody>${list.slice().reverse().map((t) => `
        <tr class="click" data-href="#/t/${enc(t.id)}">
          <td><a href="#/t/${enc(t.id)}">${esc(t.id)}</a></td>
          <td><span class="badge ${esc(t.status)}">${esc(t.status)}</span></td>
          <td class="num">${t.games}</td><td class="muted small">${fmtTime(t.created_at)}</td>
        </tr>`).join("")}</tbody></table>`;
  }
  return close;
}

async function pageTournament(id) {
  crumbs.innerHTML = `<a href="#/">Overview</a> / ${esc(id)}`;
  app.innerHTML = `<div id="head" class="page-head"><h1>${esc(id)}</h1></div>
    <section class="panel"><h2>Live games</h2><div id="live"></div></section>
    <div id="body">Loading…</div>`;
  const cards = new LiveCards(document.getElementById("live"), "No games in progress.");
  const state = { track: null, player: "" };
  let refreshTimer = null;

  const load = async () => {
    let rep;
    try { rep = await api(`/api/tournaments/${enc(id)}`); }
    catch (e) { document.getElementById("body").innerHTML = `<p class="error">${esc(e.message)}</p>`; return; }
    const tracks = rep.tracks.map((t) => t.track);
    if (!state.track || !tracks.includes(state.track)) state.track = tracks[0] || null;
    renderTournament(rep, state, load);
  };

  const close = openSocket(`/ws/tournaments/${enc(id)}`, (m) => {
    cards.handle(m);
    if (m.type === "game_over" && !refreshTimer) {
      refreshTimer = setTimeout(() => { refreshTimer = null; load(); }, 1500);
    }
  });
  await load();
  return () => { close(); clearTimeout(refreshTimer); };
}

function renderTournament(rep, state, reload) {
  const t = rep.tournament;
  document.getElementById("head").innerHTML = `<h1>${esc(t.id)}</h1>
    <span class="badge ${esc(t.status)}">${esc(t.status)}</span>
    <span class="muted small">created ${fmtTime(t.created_at)}${t.finished_at ? " · finished " + fmtTime(t.finished_at) : ""}</span>`;
  const body = document.getElementById("body");
  const track = rep.tracks.find((x) => x.track === state.track);
  const ineligible = rep.players.filter((p) => !p.eligible);

  let html = "";
  if (ineligible.length) {
    html += `<section class="panel"><h2>Failed conformance (not playing)</h2>
      ${ineligible.map((p) => `<span class="badge bad">${esc(p.name)}</span>`).join(" ")}</section>`;
  }
  if (!track) { body.innerHTML = html + `<section class="panel empty">No games played yet.</section>`; return; }

  html += `<div class="tabs">${rep.tracks.map((x) =>
    `<button class="tab ${x.track === state.track ? "active" : ""}" data-track="${esc(x.track)}">${esc(x.track)} track · ${x.games}</button>`).join("")}</div>`;

  // leaderboard
  const maxAbs = Math.max(1, ...track.standings.map((s) => Math.abs(s.rating || 0)));
  html += `<section class="panel"><h2>Leaderboard</h2>
    <p class="muted small" style="margin-top:-6px">Rating: Bradley–Terry on the Elo scale, ${esc(rep.anchor)} = 0.</p>
    <div class="table-wrap"><table><thead><tr>
      <th class="num">#</th><th>Player</th><th>Model</th><th class="num">Rating</th><th class="num">Games</th>
      <th class="num">W–D–L</th><th class="num">Points</th><th class="num">Avg discs</th><th>Infractions</th>
    </tr></thead><tbody>${track.standings.map((s, i) => {
      const r = s.rating ?? 0;
      const bar = `<span class="rating-bar ${r < 0 ? "neg" : ""}" style="width:${Math.round(60 * Math.abs(r) / maxAbs)}px"></span>`;
      const inf = Object.entries(s.infractions).map(([k, v]) => `<span class="badge bad">${esc(k)} ${v}</span>`).join(" ") || `<span class="muted">–</span>`;
      return `<tr class="click" data-player="${esc(s.player)}">
        <td class="num">${i + 1}</td><td><b>${esc(s.player)}</b></td><td class="muted">${esc(s.group || "")}</td>
        <td class="num"><span class="rating-cell">${bar}<span class="mono">${s.rating == null ? "–" : Math.round(s.rating)}</span></span></td>
        <td class="num">${s.games}</td><td class="num">${s.wins}–${s.draws}–${s.losses}</td>
        <td class="num">${s.points}</td><td class="num">${s.avg_disc_diff > 0 ? "+" : ""}${s.avg_disc_diff.toFixed(1)}</td>
        <td>${inf}</td></tr>`;
    }).join("")}</tbody></table></div></section>`;

  // model groups
  if (track.groups.length) {
    html += `<section class="panel"><h2>By model (best and median player)</h2><div class="table-wrap"><table>
      <thead><tr><th>Model</th><th class="num">Players</th><th class="num">Median rating</th><th class="num">Best rating</th><th>Best player</th></tr></thead>
      <tbody>${track.groups.map((g) => `<tr><td><b>${esc(g.group)}</b></td><td class="num">${g.players}</td>
        <td class="num mono">${g.median_rating == null ? "–" : Math.round(g.median_rating)}</td>
        <td class="num mono">${g.best_rating == null ? "–" : Math.round(g.best_rating)}</td><td>${esc(g.best)}</td></tr>`).join("")}
      </tbody></table></div></section>`;
  }

  // cross-table
  const ct = track.cross_table;
  html += `<section class="panel"><h2>Cross-table</h2>
    <p class="muted small" style="margin-top:-6px">Row player's record against the column player (W–D–L).</p>
    <div class="table-wrap"><table class="cross"><thead><tr><th></th>${ct.players.map((_, i) => `<th class="rot">${i + 1}</th>`).join("")}</tr></thead>
    <tbody>${ct.players.map((p, i) => `<tr><th>${i + 1}. ${esc(p)}</th>${ct.cells[i].map((c, j) => {
      if (i === j) return `<td class="self">·</td>`;
      const [w, , l] = c ? c.split("-").map(Number) : [0, 0, 0];
      return `<td class="${c ? (w > l ? "win" : w < l ? "loss" : "") : ""}">${esc(c.replaceAll("-", "–"))}</td>`;
    }).join("")}</tr>`).join("")}</tbody></table></div></section>`;

  // games
  html += `<section class="panel"><h2>Games</h2>
    <div class="filters"><label class="small muted">Player
      <select id="pfilter"><option value="">all players</option>${track.standings.map((s) =>
        `<option ${s.player === state.player ? "selected" : ""}>${esc(s.player)}</option>`).join("")}</select></label>
      <span id="gcount" class="small muted"></span></div>
    <div id="games" class="table-wrap">Loading…</div></section>`;
  body.innerHTML = html;

  body.querySelectorAll(".tab").forEach((b) => b.onclick = () => { state.track = b.dataset.track; reload(); });
  body.querySelectorAll("tr[data-player]").forEach((tr) => tr.onclick = () => {
    state.player = tr.dataset.player; document.getElementById("pfilter").value = state.player; loadGames();
    document.getElementById("games").scrollIntoView({ behavior: "smooth", block: "start" });
  });
  document.getElementById("pfilter").onchange = (e) => { state.player = e.target.value; loadGames(); };

  async function loadGames() {
    const q = new URLSearchParams({ track: state.track });
    if (state.player) q.set("player", state.player);
    const games = await api(`/api/tournaments/${enc(rep.tournament.id)}/games?${q}`);
    document.getElementById("gcount").textContent = `${games.length} games`;
    document.getElementById("games").innerHTML = `<table><thead><tr>
      <th>Opening</th><th>Black</th><th class="num">Score</th><th>White</th><th>Result</th><th class="num">Plies</th><th class="num">Max ms (B / W)</th>
      </tr></thead><tbody>${games.map((g) => {
        const res = g.termination === "normal"
          ? `<span class="muted">${g.result === "draw" ? "draw" : g.result === "B" ? "black wins" : "white wins"}</span>`
          : `<span class="badge bad">${esc(g.termination)} by ${esc(g.infraction_by)}</span>`;
        return `<tr class="click" data-href="#/g/${enc(g.game_id)}">
          <td>${esc(g.opening_id)}</td>
          <td>${g.result === "B" ? "<b>" + esc(g.black) + "</b>" : esc(g.black)}</td>
          <td class="num mono">${g.score_black}–${g.score_white}</td>
          <td>${g.result === "W" ? "<b>" + esc(g.white) + "</b>" : esc(g.white)}</td>
          <td>${res}</td><td class="num">${g.plies}</td>
          <td class="num mono">${g.black_ms_max ?? "–"} / ${g.white_ms_max ?? "–"}</td></tr>`;
      }).join("")}</tbody></table>`;
  }
  loadGames();
}

async function pageGame(id) {
  crumbs.innerHTML = `<a href="#/">Overview</a> / game`;
  app.innerHTML = `<p class="muted">Loading…</p>`;
  let data;
  try {
    data = await api(`/api/games/${enc(id)}`);
  } catch (e) {
    app.innerHTML = `<p class="error">${e.status === 404 ? "Game not found (it may not have started yet)." : esc(e.message)}</p>`;
    return null;
  }
  if (data.tournament_id) {
    crumbs.innerHTML = `<a href="#/">Overview</a> / <a href="#/t/${enc(data.tournament_id)}">${esc(data.tournament_id)}</a> / ${esc(id)}`;
  }

  const st = {
    data,
    plies: [...(data.opening_plies || []), ...(data.plies || [])],
    idx: 0,
    playing: false,
    follow: data.status === "live",
    timer: null,
  };
  st.idx = st.plies.length;

  app.innerHTML = `
    <div class="page-head"><h1>${esc(data.black)} <span class="muted">vs</span> ${esc(data.white)}</h1>
      <span class="muted small">${esc(data.track || "")} track · opening ${esc(data.opening_id || "—")}</span></div>
    <div class="game-layout">
      <div><div id="board" class="panel" style="padding:10px"></div></div>
      <div>
        <div class="players">
          <div class="player" id="pB"><span class="pdisc B"></span><span class="pname">${esc(data.black)}</span><span class="pcount" id="cB">2</span></div>
          <div class="player" id="pW"><span class="pdisc W"></span><span class="pname">${esc(data.white)}</span><span class="pcount" id="cW">2</span></div>
        </div>
        <div id="result"></div>
        <div class="controls">
          <button id="first" title="Start (Home)">⏮</button>
          <button id="prev" title="Back (←)">◀</button>
          <button id="play" title="Play / pause (space)">▶</button>
          <button id="next" title="Forward (→)">▶|</button>
          <button id="last" title="End (End)">⏭</button>
          <select id="speed" title="Playback speed">
            <option value="1000">1 s</option><option value="500" selected>0.5 s</option>
            <option value="250">0.25 s</option><option value="100">0.1 s</option></select>
          <span class="pos" id="pos"></span>
        </div>
        <input type="range" id="slider" min="0" value="0">
        <h2 style="margin-top:14px">Moves</h2>
        <div class="moves" id="moves"></div>
        <div id="debug"></div>
      </div>
    </div>`;

  const board = new Board(document.getElementById("board"));
  const $ = (x) => document.getElementById(x);

  function renderResult() {
    const d = st.data;
    const el = $("result");
    if (d.status === "live") {
      el.className = "result live";
      el.innerHTML = `● Live · ${st.plies.length} plies played`;
    } else if (d.infraction) {
      const inf = d.infraction;
      el.className = "result infraction";
      el.innerHTML = `<b>${esc(inf.player)}</b> (${inf.color === "B" ? "black" : "white"}) forfeited:
        <b>${esc(inf.reason)}</b> at move ${inf.move_number}<br><span class="small">${esc(inf.detail)}</span>
        ${inf.response ? `<br><span class="small mono">response: ${esc(inf.response)}</span>` : ""}
        <br>${resultText(d.result, d.score, d.black, d.white)}`;
    } else {
      el.className = "result";
      el.innerHTML = resultText(d.result, d.score, d.black, d.white) || "";
    }
  }

  function renderMoves() {
    let html = "";
    for (let i = 0; i < st.plies.length; i += 2) {
      html += `<span class="n">${i / 2 + 1}.</span>`;
      for (const k of [i, i + 1]) {
        const p = st.plies[k];
        if (!p) { html += "<span></span>"; continue; }
        const t = p.elapsed_ms != null ? `<span class="t">${p.elapsed_ms} ms</span>` : "";
        html += `<span class="m ${p.opening ? "op" : ""}" data-k="${k + 1}" title="${p.opening ? "opening" : esc(p.color)}">${esc(p.move)}${t}</span>`;
      }
    }
    $("moves").innerHTML = html;
    $("moves").querySelectorAll(".m").forEach((m) => m.onclick = () => go(Number(m.dataset.k)));
  }

  function show() {
    const k = st.idx;
    const ply = k > 0 ? st.plies[k - 1] : null;
    const rows = ply ? ply.board : (st.data.initial_board || INITIAL);
    board.update(rows, ply);
    const c = count(rows);
    $("cB").textContent = c.B;
    $("cW").textContent = c.W;
    let toMove = null;
    if (k < st.plies.length) toMove = st.plies[k].color;
    else if (st.data.status === "live") toMove = ply ? (ply.color === "B" ? "W" : "B") : "B";
    $("pB").classList.toggle("to-move", toMove === "B");
    $("pW").classList.toggle("to-move", toMove === "W");
    $("slider").max = st.plies.length;
    $("slider").value = k;
    $("pos").textContent = `ply ${k} / ${st.plies.length}`;
    $("moves").querySelectorAll(".m").forEach((m) => m.classList.toggle("cur", Number(m.dataset.k) === k));
    const cur = $("moves").querySelector(".m.cur");
    if (cur) cur.scrollIntoView({ block: "nearest" });
    $("debug").innerHTML = ply && ply.debug != null
      ? `<div class="debug"><b>debug (${esc(ply.color)}):</b> ${esc(JSON.stringify(ply.debug, null, 1))}</div>` : "";
    $("play").textContent = st.playing ? "⏸" : "▶";
  }

  function go(k) {
    st.idx = Math.max(0, Math.min(st.plies.length, k));
    st.follow = st.data.status === "live" && st.idx === st.plies.length;
    show();
  }

  function setPlaying(on) {
    st.playing = on;
    clearInterval(st.timer);
    if (on) {
      if (st.idx >= st.plies.length) st.idx = 0;
      st.timer = setInterval(() => {
        if (st.idx >= st.plies.length) { setPlaying(false); return; }
        go(st.idx + 1);
      }, Number($("speed").value));
    }
    show();
  }

  $("first").onclick = () => { setPlaying(false); go(0); };
  $("prev").onclick = () => { setPlaying(false); go(st.idx - 1); };
  $("next").onclick = () => { setPlaying(false); go(st.idx + 1); };
  $("last").onclick = () => { setPlaying(false); go(st.plies.length); };
  $("play").onclick = () => setPlaying(!st.playing);
  $("speed").onchange = () => { if (st.playing) setPlaying(true); };
  $("slider").oninput = (e) => { setPlaying(false); go(Number(e.target.value)); };
  const onKey = (e) => {
    if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
    if (e.key === "ArrowLeft") { setPlaying(false); go(st.idx - 1); }
    else if (e.key === "ArrowRight") { setPlaying(false); go(st.idx + 1); }
    else if (e.key === "Home") { setPlaying(false); go(0); }
    else if (e.key === "End") { setPlaying(false); go(st.plies.length); }
    else if (e.key === " ") { e.preventDefault(); setPlaying(!st.playing); }
    else return;
  };
  document.addEventListener("keydown", onKey);

  renderResult();
  renderMoves();
  show();

  let close = () => {};
  if (data.status === "live") {
    const append = (p) => {
      const last = st.plies.length ? st.plies[st.plies.length - 1].ply : 0;
      if (p.ply > last) st.plies.push(p);
    };
    close = openSocket(`/ws/games/${enc(id)}`, (m) => {
      if (m.type === "snapshot" && m.game) {
        m.game.plies.forEach(append);
      } else if (m.type === "move") {
        append(m);
      } else if (m.type === "game_over") {
        Object.assign(st.data, { status: "finished", result: m.result, score: m.score,
          termination: m.termination, infraction: m.infraction });
        renderResult();
        // Pick up the stored record (with timings) once it has been saved.
        setTimeout(async () => {
          try {
            const rec = await api(`/api/games/${enc(id)}`);
            if (rec.status === "finished") { st.data = rec; renderResult(); }
          } catch (_) { /* keep the live data */ }
        }, 1500);
      } else {
        return;
      }
      renderMoves();
      renderResult();
      if (st.follow) st.idx = st.plies.length;
      show();
    });
  }
  return () => { close(); clearInterval(st.timer); document.removeEventListener("keydown", onKey); };
}

// ---------------------------------------------------------------------------
// router
// ---------------------------------------------------------------------------
let cleanup = null;
let routeSeq = 0;

async function route() {
  if (cleanup) { cleanup(); cleanup = null; }
  const seq = ++routeSeq;
  const hash = location.hash.replace(/^#/, "") || "/";
  const [, kind, ...rest] = hash.split("/");
  const id = decodeURIComponent(rest.join("/"));
  let fn;
  try {
    if (kind === "t" && id) fn = await pageTournament(id);
    else if (kind === "g" && id) fn = await pageGame(id);
    else fn = await pageHome();
  } catch (e) {
    app.innerHTML = `<p class="error">${esc(e.message)}</p>`;
  }
  if (seq !== routeSeq) { if (fn) fn(); return; }  // navigated away while loading
  cleanup = fn || null;
}

document.addEventListener("click", (e) => {
  const tr = e.target.closest("tr[data-href]");
  if (tr && !e.target.closest("a")) location.hash = tr.getAttribute("data-href");
});
window.addEventListener("hashchange", route);
route();
