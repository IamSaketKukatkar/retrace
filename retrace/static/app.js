// Retrace UI: a dependency-free single-page app over the JSON API.

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const view = $("#view");

const STAGES = {
  chunking: { label: "Chunking", node: "Chunk", step: "01", lost: "split across chunks" },
  retrieval: { label: "Retrieval", node: "Retrieve", step: "02", lost: "never retrieved" },
  ranking: { label: "Ranking", node: "Rank", step: "03", lost: "ranked below k" },
  generation: { label: "Generation", node: "Generate", step: "04", lost: "wrong despite context" },
  eval: { label: "Eval set issue", node: "Eval data", step: "", lost: "answer not in corpus" },
};
const FAIL_STAGES = ["chunking", "retrieval", "ranking", "generation", "eval"];
const METRIC_LABELS = {
  accuracy: "Answer accuracy", recall_at_k: "Recall@k", mrr: "MRR", ndcg_at_k: "nDCG@k",
  f1: "Token F1", faithfulness: "Faithfulness",
};

const state = {
  runs: [],
  runId: localStorage.getItem("retrace-run") || null,
  cache: new Map(),
  meta: null,
};

// ---------- utilities ----------
function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}
const pct = (v, d = 1) => `${(v * 100).toFixed(d)}`;
const fmt3 = (v) => (v ?? 0).toFixed(3);
const ms = (v) => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2));
function timeAgo(iso) {
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}
const icon = {
  up: '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M6 10V2.5M2.5 6 6 2.5 9.5 6"/></svg>',
  down: '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M6 2v7.5M2.5 6 6 9.5 9.5 6"/></svg>',
  check: '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 6.2 5 8.5l4.5-5"/></svg>',
  x: '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M3 3l6 6M9 3 3 9"/></svg>',
  pin: '<svg viewBox="0 0 12 12" aria-hidden="true"><circle cx="6" cy="6" r="4"/><path d="M6 4v2.3"/></svg>',
  arrow: '<svg viewBox="0 0 12 12" aria-hidden="true" width="12" height="12" style="fill:none;stroke:currentColor;stroke-width:1.5"><path d="M1.5 6h8.5M7 3l3 3-3 3"/></svg>',
};

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: opts.body && !(opts.body instanceof FormData) ? { "Content-Type": "application/json" } : {}, ...opts });
  if (res.status === 204) return null;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map((d) => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("; ") : data.detail;
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return data;
}

function toast(message, kind = "info") {
  const el = document.createElement("div");
  el.className = `toast ${kind === "error" ? "error" : ""}`;
  el.textContent = message;
  $("#toasts").append(el);
  setTimeout(() => el.remove(), 4200);
}

function stageTag(stage) {
  if (stage === "pass") return `<span class="tag pass">${icon.check}Pass</span>`;
  return `<span class="tag stage-${stage}"><span class="dot"></span>${esc(STAGES[stage].label)}</span>`;
}

function deltaHtml(delta, { asPct = true, invert = false } = {}) {
  if (delta === null || delta === undefined || Number.isNaN(delta)) return "";
  const good = invert ? delta < 0 : delta > 0;
  if (Math.abs(delta) < 1e-9) return '<span class="delta flat">no change</span>';
  const txt = asPct ? `${delta > 0 ? "+" : ""}${(delta * 100).toFixed(1)} pts` : `${delta > 0 ? "+" : ""}${delta}`;
  return `<span class="delta ${good ? "up" : "down"}">${delta > 0 ? icon.up : icon.down}${txt}</span>`;
}

// ---------- tooltip for charts ----------
const tip = document.createElement("div");
tip.className = "chart-tip";
tip.setAttribute("role", "tooltip");
document.body.append(tip);
document.addEventListener("pointerover", (e) => {
  const t = e.target.closest("[data-tip]");
  if (!t) return;
  tip.textContent = t.dataset.tip;
  tip.classList.add("show");
});
document.addEventListener("pointermove", (e) => {
  if (!tip.classList.contains("show")) return;
  const x = Math.min(e.clientX + 12, window.innerWidth - tip.offsetWidth - 8);
  tip.style.left = `${x}px`;
  tip.style.top = `${e.clientY - tip.offsetHeight - 10}px`;
});
document.addEventListener("pointerout", (e) => {
  if (e.target.closest("[data-tip]")) tip.classList.remove("show");
});

// ---------- theme ----------
const media = window.matchMedia("(prefers-color-scheme: dark)");
function applyTheme(pref) {
  localStorage.setItem("retrace-theme", pref);
  const root = document.documentElement;
  root.dataset.themePref = pref;
  root.dataset.theme = pref === "system" ? (media.matches ? "dark" : "light") : pref;
  $$("[data-theme-choice]").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.themeChoice === pref)));
}
media.addEventListener("change", () => {
  if ((localStorage.getItem("retrace-theme") || "system") === "system") applyTheme("system");
});
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-theme-choice]");
  if (b) applyTheme(b.dataset.themeChoice);
});
$("#theme-toggle").addEventListener("keydown", (e) => {
  if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
  const btns = $$("#theme-toggle button");
  const i = btns.indexOf(document.activeElement);
  const next = btns[(i + (e.key === "ArrowRight" ? 1 : btns.length - 1)) % btns.length];
  next.focus();
  applyTheme(next.dataset.themeChoice);
});
applyTheme(localStorage.getItem("retrace-theme") || "system");

// ---------- sidebar ----------
function setCollapsed(collapsed) {
  document.documentElement.dataset.sidebar = collapsed ? "collapsed" : "expanded";
  localStorage.setItem("retrace-sidebar", collapsed ? "collapsed" : "expanded");
  const btn = $("#collapse-btn");
  btn.setAttribute("aria-expanded", String(!collapsed));
  btn.setAttribute("aria-label", collapsed ? "Expand sidebar" : "Collapse sidebar");
}
$("#collapse-btn").addEventListener("click", () => setCollapsed(document.documentElement.dataset.sidebar !== "collapsed"));
setCollapsed(localStorage.getItem("retrace-sidebar") === "collapsed");
function setMobileNav(open) {
  $("#sidebar").classList.toggle("open", open);
  $("#scrim").hidden = !open;
  $("#menu-btn").setAttribute("aria-expanded", String(open));
  if (open) $("#sidebar a")?.focus();
}
$("#menu-btn").addEventListener("click", () => setMobileNav(true));
$("#scrim").addEventListener("click", () => setMobileNav(false));
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && $("#sidebar").classList.contains("open")) setMobileNav(false);
});

// ---------- data ----------
async function loadRuns() {
  state.runs = await api("/api/runs");
  if (!state.runs.find((r) => r.id === state.runId)) state.runId = state.runs[0]?.id || null;
  renderRunSelect();
}
function setRun(id) {
  if (!id || id === state.runId) return;
  state.runId = id;
  localStorage.setItem("retrace-run", id);
  renderRunSelect();
}
async function getRun(id = state.runId) {
  if (!id) return null;
  if (!state.cache.has(id)) state.cache.set(id, api(`/api/runs/${id}`));
  return state.cache.get(id);
}
function previousRun(id) {
  const i = state.runs.findIndex((r) => r.id === id);
  return i >= 0 ? state.runs[i + 1] || null : null;
}
function renderRunSelect() {
  const sel = $("#run-select");
  sel.innerHTML = state.runs.map((r) => `<option value="${r.id}" ${r.id === state.runId ? "selected" : ""}>${esc(r.name)} · ${r.id} · ${pct(r.metrics.accuracy, 0)}%</option>`).join("");
  sel.disabled = !state.runs.length;
  const run = state.runs.find((r) => r.id === state.runId);
  $("#sidebar-run").innerHTML = run ? `<strong>${esc(run.name)}</strong><span class="mono">${run.id}</span> · ${timeAgo(run.created_at)}` : "No runs yet";
}
$("#run-select").addEventListener("change", (e) => {
  setRun(e.target.value);
  route();
});

// ---------- router ----------
function parseHash() {
  const raw = location.hash.replace(/^#\/?/, "") || "overview";
  const [path, query = ""] = raw.split("?");
  return { parts: path.split("/").filter(Boolean).map(decodeURIComponent), params: new URLSearchParams(query) };
}
function setCrumbs(items) {
  $("#crumbs").innerHTML = items.map((c, i) => (i === items.length - 1 ? `<strong>${esc(c)}</strong>` : `<span>${esc(c)}</span><span class="sep" aria-hidden="true">/</span>`)).join("");
}
function setNav(name) {
  $$("[data-nav]").forEach((a) => (a.dataset.nav === name ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
}
let routeToken = 0;
async function route() {
  const token = ++routeToken;
  const { parts, params } = parseHash();
  const page = parts[0] || "overview";
  if (params.get("run")) setRun(params.get("run"));
  setNav(page === "compare" ? "experiments" : page);
  setMobileNav(false);
  tip.classList.remove("show");
  const pages = { overview: renderOverview, failures: renderFailures, traces: renderTrace, experiments: renderExperiments, compare: renderCompare, corpus: renderCorpus, settings: renderSettings };
  const fn = pages[page] || renderOverview;
  if (!["corpus", "settings", "experiments"].includes(page) && !state.runId) {
    renderEmpty();
    return;
  }
  view.innerHTML = '<div class="skeleton" style="height:120px"></div><div class="skeleton" style="height:220px"></div>';
  try {
    await fn(parts, params, () => token === routeToken);
  } catch (err) {
    if (token !== routeToken) return;
    view.innerHTML = `<div class="panel"><div class="empty">Something went wrong: ${esc(err.message)}</div></div>`;
  }
}
window.addEventListener("hashchange", () => {
  route().then(() => {
    if (!location.hash.includes("/traces/")) window.scrollTo({ top: 0 });
  });
});

function renderEmpty() {
  setCrumbs(["Overview"]);
  view.innerHTML = `<div class="panel"><div class="empty"><p>No runs yet.</p><p style="margin-top:12px"><a class="btn btn-primary" href="#/experiments?new=1">Start a run</a></p></div></div>`;
}

// ---------- overview ----------
function stageConfig(stage, cfg) {
  const c = cfg.chunking, r = cfg.retrieval;
  switch (stage) {
    case "chunking": return c.strategy === "sentence_window" ? `sentence_window · ${c.window} sent` : `${c.strategy} · ${c.size}w / ${c.overlap}`;
    case "retrieval": return `${r.method}${r.method !== "bm25" ? ` (${r.dense_backend}${r.dense_backend === "lsa" ? `-${r.lsa_dims}` : ""})` : ""} · depth ${r.candidates}`;
    case "ranking": return `${cfg.rerank.method === "none" ? "no rerank" : `rerank:${cfg.rerank.method}`} · k=${r.k}`;
    case "generation": return `${cfg.generation.method}${cfg.generation.method === "extractive" ? ` · ${cfg.generation.max_sentences} sent` : ""}`;
    default: return "expected answers";
  }
}

async function renderOverview(_parts, _params, alive) {
  const run = await getRun();
  const prevSummary = previousRun(run.id);
  const prev = prevSummary ? await getRun(prevSummary.id) : null;
  if (!alive()) return;
  setCrumbs(["Overview", run.name]);
  const m = run.metrics, k = m.k, total = run.questions.length;
  const failures = total - m.passed;
  const kpis = [
    ["accuracy", "Answer accuracy", `${pct(m.accuracy)}<small>%</small>`, `${m.passed} of ${total} correct`],
    ["recall_at_k", `Recall@${k}`, `${pct(m.recall_at_k)}<small>%</small>`, "gold chunk in context"],
    ["mrr", "MRR", fmt3(m.mrr), `over top ${run.config.retrieval.candidates}`],
    ["ndcg_at_k", `nDCG@${k}`, fmt3(m.ndcg_at_k), "binary relevance"],
    ["faithfulness", "Faithfulness", `${pct(m.faithfulness)}<small>%</small>`, "answer grounded in context"],
  ];
  let survivors = total;
  const flowNodes = ["chunking", "retrieval", "ranking", "generation"].map((s) => {
    const n = run.stage_counts[s] || 0;
    const share = failures ? n / failures : 0;
    survivors -= n;
    return `<button class="flow-node stage-${s}" type="button" data-goto="#/failures?stage=${s}" aria-label="${STAGES[s].label}: ${n} failures. Show them.">
      <div class="flow-top"><span class="flow-name"><span class="dot"></span>${STAGES[s].node}</span><span class="flow-step">${STAGES[s].step}</span></div>
      <div class="flow-cfg" title="${esc(stageConfig(s, run.config))}">${esc(stageConfig(s, run.config))}</div>
      <div class="flow-count"><strong>${n}</strong><span>${n === 1 ? "failure" : "failures"} · ${pct(share, 0)}%</span></div>
      <div class="flow-meter" aria-hidden="true"><i style="width:${share * 100}%"></i></div>
      <div class="flow-survive"><b>${survivors}</b> of ${total} continue</div>
    </button>`;
  }).join("");
  const evalN = run.stage_counts.eval || 0;
  const evalNode = `<span class="flow-sep" aria-hidden="true"></span>
    <button class="flow-node terminal stage-eval" type="button" data-goto="#/failures?stage=eval" aria-label="Eval set issues: ${evalN}. Show them.">
      <div class="flow-top"><span class="flow-name"><span class="dot"></span>Eval data</span></div>
      <div class="flow-cfg">not a pipeline fault</div>
      <div class="flow-count"><strong>${evalN}</strong><span>${evalN === 1 ? "item" : "items"} to fix</span></div>
      <div class="flow-meter" aria-hidden="true"><i style="width:${failures ? (evalN / failures) * 100 : 0}%"></i></div>
      <div class="flow-survive">${m.passed} passed overall</div>
    </button>`;

  view.innerHTML = `
    <div class="page-head">
      <div><h1>${esc(run.name)} <span class="id">${run.id}</span></h1><p>${esc(run.config_summary)} · ${run.corpus.documents} docs · ${run.corpus.chunks} chunks · ${total} questions · ${ms(run.duration_ms)} ms</p></div>
      <div class="actions">
        ${prev ? `<a class="btn" href="#/compare/${prev.id}/${run.id}">Compare with ${esc(prev.name)}</a>` : ""}
        <a class="btn" href="#/failures">Open failures</a>
      </div>
    </div>
    <section class="panel" aria-label="Key metrics"><div class="kpis">
      ${kpis.map(([key, label, val, foot]) => `<div class="kpi"><div class="kpi-label">${label}</div><div class="kpi-value">${val}</div><div class="kpi-foot">${prev ? `${deltaHtml(m[key] - prev.metrics[key])}<span>vs ${esc(prev.name)}</span>` : esc(foot)}</div></div>`).join("")}
    </div></section>
    <section class="panel" aria-labelledby="flow-h">
      <div class="panel-head"><h2 id="flow-h">Pipeline</h2><span class="sub">Each failure is attributed to the first stage that lost the evidence. Select a stage to see its failures.</span></div>
      <div class="panel-body"><div class="flow">${flowNodes}${evalNode}</div></div>
    </section>
    <div class="grid grid-main-side">
      <div class="grid" style="align-content:start">
        <section class="panel" aria-labelledby="rank-h">
          <div class="panel-head"><h2 id="rank-h">Where the gold chunk landed</h2><span class="sub">Rank after re-ranking · cutoff k = ${k}</span></div>
          <div class="panel-body">${rankHistogram(run)}</div>
        </section>
        <section class="panel" aria-labelledby="bd-h">
          <div class="panel-head"><h2 id="bd-h">Failure breakdown</h2><span class="sub">${failures} of ${total} questions failed</span></div>
          <div class="panel-body">${breakdown(run.stage_counts, failures)}</div>
        </section>
      </div>
      <section class="panel" aria-labelledby="sg-h" style="align-self:start">
        <div class="panel-head"><h2 id="sg-h">Suggested fixes</h2><span class="sub">From this run's failure pattern</span></div>
        <div class="suggestions">${run.suggestions.length ? run.suggestions.map((s, i) => `
          <div class="suggestion stage-${s.stage}"><span class="rail" aria-hidden="true"></span>
            <div><h3>${esc(s.title)}</h3><p>${esc(s.detail)}</p>${Object.keys(s.patch).length ? `<code>${esc(patchText(s.patch))}</code>` : ""}</div>
            ${Object.keys(s.patch).length ? `<button class="btn btn-sm" type="button" data-try="${i}">Try it</button>` : ""}
          </div>`).join("") : '<div class="empty">No failures to fix.</div>'}</div>
      </section>
    </div>`;
  $$("[data-goto]", view).forEach((b) => b.addEventListener("click", () => (location.hash = b.dataset.goto)));
  $$("[data-try]", view).forEach((b) => b.addEventListener("click", () => tryPatch(run, run.suggestions[+b.dataset.try], b)));
}

function patchText(patch) {
  return Object.entries(patch).flatMap(([sec, vals]) => Object.entries(vals).map(([k, v]) => `${sec}.${k} = ${JSON.stringify(v)}`)).join(", ");
}
function mergeConfig(cfg, patch) {
  const out = structuredClone(cfg);
  for (const [sec, vals] of Object.entries(patch)) out[sec] = { ...out[sec], ...vals };
  return out;
}
async function tryPatch(run, suggestion, btn) {
  const cfg = mergeConfig(run.config, suggestion.patch);
  const change = Object.entries(suggestion.patch).flatMap(([sec, vals]) => Object.entries(vals).map(([key, v]) => `${key}=${v}`))[0];
  cfg.name = `${run.name} + ${change}`.slice(0, 40);
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner" aria-hidden="true"></span>Running';
  try {
    const created = await api("/api/runs", { method: "POST", body: JSON.stringify(cfg) });
    await loadRuns();
    setRun(created.id);
    toast(`Run ${created.id} finished: ${pct(created.metrics.accuracy)}% accuracy`);
    location.hash = `#/compare/${run.id}/${created.id}`;
  } catch (err) {
    toast(err.message, "error");
    btn.disabled = false;
    btn.textContent = "Try it";
  }
}

function breakdown(counts, failures) {
  if (!failures) return '<div class="empty">Every question passed.</div>';
  const segs = FAIL_STAGES.filter((s) => counts[s]);
  return `<div class="stack" role="img" aria-label="${segs.map((s) => `${STAGES[s].label} ${counts[s]}`).join(", ")}">${segs.map((s) => `<span class="stage-${s}" style="flex:${counts[s]}" data-tip="${STAGES[s].label}: ${counts[s]} (${pct(counts[s] / failures, 0)}%)"></span>`).join("")}</div>
    <div class="legend">${FAIL_STAGES.map((s) => `<a class="legend-item stage-${s}" href="#/failures?stage=${s}"><span class="dot"></span>${STAGES[s].label}<b>${counts[s] || 0}</b><span class="pct">${pct((counts[s] || 0) / failures, 0)}%</span></a>`).join("")}</div>`;
}

function rankHistogram(run) {
  const k = run.metrics.k;
  const depth = run.config.retrieval.candidates;
  const maxShown = Math.min(Math.max(depth, k + 2), 10);
  const buckets = [];
  for (let i = 1; i <= maxShown; i++) buckets.push({ key: String(i), label: String(i), n: 0, cls: i <= k ? "in" : "out", desc: `rank ${i}` });
  if (depth > maxShown) buckets.push({ key: "more", label: `${maxShown + 1}+`, n: 0, cls: "out", desc: `rank ${maxShown + 1} to ${depth}` });
  buckets.push({ key: "miss", label: "miss", n: 0, cls: "miss", desc: `not in top ${depth}` });
  buckets.push({ key: "split", label: "split", n: 0, cls: "split", desc: "evidence split across chunks" });
  for (const q of run.questions) {
    if (q.stage === "eval") continue;
    let key;
    if (!q.gold_chunk_ids.length) key = "split";
    else if (q.gold_rank == null) key = "miss";
    else key = q.gold_rank > maxShown ? "more" : String(q.gold_rank);
    const b = buckets.find((x) => x.key === key);
    if (b) b.n += 1;
  }
  const W = 640, H = 210, pl = 28, pr = 8, pt = 18, pb = 34;
  const maxN = Math.max(1, ...buckets.map((b) => b.n));
  const ticks = niceTicks(maxN);
  const top = ticks[ticks.length - 1];
  const bw = (W - pl - pr) / buckets.length;
  const y = (v) => pt + (H - pt - pb) * (1 - v / top);
  const cutX = pl + bw * k;
  const bars = buckets.map((b, i) => {
    const x = pl + i * bw + 3, w = bw - 6, h = (H - pt - pb) - (y(b.n) - pt);
    const cls = b.cls === "split" ? "bar split" : `bar ${b.cls}`;
    const r = Math.min(4, w / 2, h);
    const path = b.n ? `M${x},${y(0)} V${y(b.n) + r} Q${x},${y(b.n)} ${x + r},${y(b.n)} H${x + w - r} Q${x + w},${y(b.n)} ${x + w},${y(b.n) + r} V${y(0)} Z` : "";
    return `${b.n ? `<path class="${cls}" d="${path}"/>` : ""}
      ${b.n ? `<text class="value-label" x="${x + w / 2}" y="${y(b.n) - 5}" text-anchor="middle">${b.n}</text>` : ""}
      <text x="${x + w / 2}" y="${H - pb + 16}" text-anchor="middle">${b.label}</text>
      <rect class="hit" x="${pl + i * bw}" y="${pt}" width="${bw}" height="${H - pt - pb}" data-tip="${b.desc}: ${b.n} question${b.n === 1 ? "" : "s"}"/>`;
  }).join("");
  const grid = ticks.map((t) => `<line class="grid-line" x1="${pl}" x2="${W - pr}" y1="${y(t)}" y2="${y(t)}"/><text x="${pl - 6}" y="${y(t) + 3.5}" text-anchor="end">${t}</text>`).join("");
  const rows = buckets.map((b) => `<tr><td>${esc(b.desc)}</td><td class="num">${b.n}</td></tr>`).join("");
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-labelledby="rh-t rh-d">
      <title id="rh-t">Gold chunk rank distribution</title>
      <desc id="rh-d">${buckets.map((b) => `${b.desc}: ${b.n}`).join("; ")}</desc>
      ${grid}<line class="axis" x1="${pl}" x2="${W - pr}" y1="${y(0)}" y2="${y(0)}"/>
      ${bars}
      <line class="cutoff" x1="${cutX}" x2="${cutX}" y1="${pt - 8}" y2="${y(0)}"/>
      <text class="cutoff-label" x="${cutX + 6}" y="${pt - 1}">k = ${k}: sent to generator on the left</text>
      <text x="${pl}" y="${H - 4}">Gold chunk rank (questions with locatable evidence)</text>
    </svg>
    <div class="legend" style="grid-template-columns:repeat(auto-fill,minmax(170px,1fr))">
      <span class="legend-item"><span class="dot" style="background:var(--accent)"></span>In context (rank 1 to ${k})</span>
      <span class="legend-item stage-ranking"><span class="dot"></span>Retrieved, below cutoff</span>
      <span class="legend-item stage-retrieval"><span class="dot"></span>Not retrieved</span>
      <span class="legend-item stage-chunking"><span class="dot"></span>Split by chunking</span>
    </div>
    <details class="sr-only"><summary>Table view</summary><table><tbody>${rows}</tbody></table></details>`;
}
function niceTicks(max) {
  const step = max <= 5 ? 1 : max <= 10 ? 2 : max <= 25 ? 5 : 10;
  const out = [];
  for (let v = 0; v <= max + step - 1 && out.length < 8; v += step) out.push(v);
  if (out[out.length - 1] < max) out.push(out[out.length - 1] + step);
  return out;
}

// ---------- failures ----------
async function renderFailures(_parts, params, alive) {
  const run = await getRun();
  if (!alive()) return;
  setCrumbs(["Failures", run.name]);
  let stage = params.get("stage") || "all";
  let query = params.get("q") || "";
  const counts = run.stage_counts;
  const failN = run.questions.length - run.metrics.passed;
  const chips = [["all", "All failures", failN], ...FAIL_STAGES.map((s) => [s, STAGES[s].label, counts[s] || 0]), ["pass", "Passing", counts.pass || 0]];
  view.innerHTML = `
    <div class="page-head"><div><h1>Failures</h1><p>${failN} of ${run.questions.length} questions failed in <strong>${esc(run.name)}</strong>. Select a row to open its trace.</p></div></div>
    <section class="panel">
      <div class="toolbar">
        <div class="seg" role="group" aria-label="Filter by stage">${chips.map(([key, label, n]) => `<button type="button" class="chip-btn ${key !== "all" ? `stage-${key}` : ""}" data-stage="${key}" aria-pressed="${key === stage}">${key !== "all" ? '<span class="dot"></span>' : ""}${label}<span class="count">${n}</span></button>`).join("")}</div>
        <span class="spacer"></span>
        <label class="sr-only" for="fsearch">Search questions</label>
        <input class="input" id="fsearch" type="search" placeholder="Search questions and answers" value="${esc(query)}" autocomplete="off">
        <span class="kbd" aria-hidden="true">/</span>
      </div>
      <div class="table-wrap"><table class="data">
        <thead><tr><th scope="col">ID</th><th scope="col">Question</th><th scope="col">Stage</th><th scope="col" class="num">Gold rank</th><th scope="col">Answer</th><th scope="col" class="num">F1</th><th scope="col" class="num">Faithful</th></tr></thead>
        <tbody id="ftbody"></tbody>
      </table></div>
    </section>`;
  const draw = () => {
    const q = query.toLowerCase();
    const rows = run.questions.filter((x) => (stage === "all" ? x.stage !== "pass" : x.stage === stage) && (!q || `${x.id} ${x.question} ${x.answer} ${x.expected_answer}`.toLowerCase().includes(q)));
    $("#ftbody").innerHTML = rows.length ? rows.map((x) => `
      <tr class="clickable" data-href="#/traces/${x.id}">
        <td class="id">${x.id}</td>
        <td><a class="row-link" href="#/traces/${x.id}">${esc(x.question)}</a><div class="muted" style="font-size:12px;margin-top:2px">Expected: ${esc(x.expected_answer)}</div></td>
        <td>${stageTag(x.stage)}</td>
        <td class="num">${x.gold_rank ?? (x.gold_chunk_ids.length ? `<span class="muted">miss</span>` : '<span class="muted">n/a</span>')}</td>
        <td class="clip" title="${esc(x.answer)}">${esc(x.answer)}</td>
        <td class="num">${x.f1.toFixed(2)}</td>
        <td class="num">${pct(x.faithfulness, 0)}%</td>
      </tr>`).join("") : `<tr><td colspan="7"><div class="empty">No questions match.</div></td></tr>`;
  };
  draw();
  $$("[data-stage]", view).forEach((b) => b.addEventListener("click", () => {
    stage = b.dataset.stage;
    $$("[data-stage]", view).forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    history.replaceState(null, "", `#/failures?stage=${stage}${query ? `&q=${encodeURIComponent(query)}` : ""}`);
    draw();
  }));
  $("#fsearch").addEventListener("input", (e) => { query = e.target.value; draw(); });
  $("#ftbody").addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-href]");
    if (tr && !e.target.closest("a")) location.hash = tr.dataset.href;
  });
}

// ---------- trace ----------
async function renderTrace(parts, _params, alive) {
  const run = await getRun();
  const qid = parts[1] || (run.questions.find((q) => q.stage !== "pass") || run.questions[0]).id;
  const data = await api(`/api/runs/${run.id}/questions/${encodeURIComponent(qid)}`);
  if (!alive()) return;
  const q = data.question;
  const cfg = run.config;
  const k = cfg.retrieval.k;
  setCrumbs(["Traces", run.name, q.id]);
  const prevScroll = $(".qlist-items")?.scrollTop || 0;

  view.innerHTML = `
    <div class="trace-layout">
      <nav class="panel qlist" aria-label="Questions">
        <div class="panel-head"><h2>Questions</h2><span class="sub"><span class="kbd">[</span> <span class="kbd">]</span> to step</span></div>
        <div class="qlist-items">${run.questions.map((x) => `<a href="#/traces/${x.id}" ${x.id === q.id ? 'aria-current="true"' : ""} class="stage-${x.stage}"><span class="dot"></span><span class="id">${x.id}</span><span class="t">${esc(x.question)}</span></a>`).join("")}</div>
      </nav>
      <div class="grid" style="align-content:start">
        <section class="panel">
          <div class="trace-head">
            <div class="trace-meta"><span class="id">${q.id}</span>${stageTag(q.stage)}${q.gold_rank ? `<span class="tag">gold rank ${q.gold_rank}</span>` : ""}${q.tags.map((t) => `<span class="tag">${esc(t)}</span>`).join("")}
              <span style="margin-left:auto;display:flex;gap:6px">${data.prev ? `<a class="btn btn-sm" href="#/traces/${data.prev}" aria-label="Previous question">Prev</a>` : ""}${data.next ? `<a class="btn btn-sm" href="#/traces/${data.next}" aria-label="Next question">Next</a>` : ""}</span></div>
            <h1>${esc(q.question)}</h1>
            <div class="verdict stage-${q.stage}"><span class="rail" aria-hidden="true"></span><div><strong>${q.stage === "pass" ? "Passed" : `Attributed to ${STAGES[q.stage].label.toLowerCase()}`}</strong><p>${esc(q.reason)}</p></div></div>
            <div class="qa-grid">
              <div class="qa-box"><h3>Answer</h3><div class="answer">${renderAnswer(q)}</div>
                <div class="span-legend"><span><i style="background:var(--good-mark)"></i>Supported by context</span><span><i style="background:var(--bad-mark)"></i>Unsupported</span><span><i style="box-shadow:inset 0 -2px 0 var(--accent)"></i>Expected answer</span></div></div>
              <div class="qa-box"><h3>Expected</h3><div class="answer">${esc(q.expected_answer)}</div>
                <dl class="kv" style="margin-top:12px"><dt>Exact match</dt><dd>${q.exact_match ? "yes" : "no"}</dd><dt>Token F1</dt><dd>${q.f1.toFixed(3)}</dd><dt>Faithfulness</dt><dd>${pct(q.faithfulness, 0)}%</dd>${q.judge_reason ? `<dt>Judge</dt><dd>${esc(q.judge_reason)}</dd>` : ""}</dl></div>
            </div>
          </div>
        </section>
        <section class="panel" aria-labelledby="wf-h">
          <div class="panel-head"><h2 id="wf-h">Trace</h2><span class="sub">Spans in pipeline order · durations measured in this run</span></div>
          <div class="panel-body flush">${waterfall(q, data.run)}</div>
        </section>
        <section class="panel" aria-labelledby="ev-h">
          <div class="panel-head"><h2 id="ev-h">Gold evidence</h2>${q.evidence ? `<a class="sub" href="#/corpus/${encodeURIComponent(cfg.corpus)}/${encodeURIComponent(q.evidence.doc_id)}?hl=${q.evidence.start}-${q.evidence.end}">Open in ${esc(q.evidence.doc_id)}</a>` : ""}</div>
          <div class="panel-body">${evidenceBlock(q)}</div>
        </section>
        <section class="panel" aria-labelledby="rc-h">
          <div class="panel-head"><h2 id="rc-h">Retrieved chunks</h2><span class="sub">${q.retrieved.length} candidates · top ${k} sent to the generator</span></div>
          <div class="chunks" id="chunks">${chunkRows(q, k, false)}</div>
        </section>
        <section class="panel"><details class="prompt"><summary>Context sent to the generator</summary><pre>${esc(q.prompt)}</pre></details></section>
      </div>
    </div>`;
  const list = $(".qlist-items");
  list.scrollTop = prevScroll;
  const cur = $('.qlist a[aria-current="true"]');
  if (cur && (cur.offsetTop < list.scrollTop || cur.offsetTop > list.scrollTop + list.clientHeight - 40)) cur.scrollIntoView({ block: "nearest" });
  traceState = { q, k };
  traceNav = { prev: data.prev, next: data.next };
}
let traceNav = null;
let traceState = null;
view.addEventListener("click", (e) => {
  if (!traceState) return;
  if (e.target.closest("[data-more]")) {
    $("#chunks").innerHTML = chunkRows(traceState.q, traceState.k, true);
    return;
  }
  const exp = e.target.closest("[data-expand]");
  if (exp) {
    const row = exp.closest(".chunk-row");
    const open = row.classList.toggle("expanded");
    exp.textContent = open ? "Collapse" : "Expand";
    exp.setAttribute("aria-expanded", String(open));
  }
});
document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, textarea, select") || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "/" && $("#fsearch")) { e.preventDefault(); $("#fsearch").focus(); }
  if (!location.hash.startsWith("#/traces") || !traceNav) return;
  if ((e.key === "]" || e.key === "j") && traceNav.next) location.hash = `#/traces/${traceNav.next}`;
  if ((e.key === "[" || e.key === "k") && traceNav.prev) location.hash = `#/traces/${traceNav.prev}`;
});

function highlightExpected(text, expected) {
  const words = expected.trim().split(/\s+/).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (!words.length || !words[0]) return esc(text);
  const re = new RegExp(`(^|[^A-Za-z0-9])(${words.join("[\\s,]+")})(?=$|[^A-Za-z0-9])`, "i");
  const m = re.exec(text);
  if (!m) return esc(text);
  const s = m.index + m[1].length, e = s + m[2].length;
  return `${esc(text.slice(0, s))}<mark class="expected">${esc(text.slice(s, e))}</mark>${esc(text.slice(e))}`;
}
function renderAnswer(q) {
  const spans = q.answer_spans.length ? q.answer_spans : [{ text: q.answer, supported: true, support: 1 }];
  return spans.map((s) => `<span class="${s.supported ? "span-ok" : "span-bad"}" data-tip="${s.supported ? "Supported" : "Unsupported"}: best context match ${pct(s.support, 0)}%${s.source ? ` (${s.source})` : ""}">${highlightExpected(s.text, q.expected_answer)}</span>`).join(" ");
}

function waterfall(q, run) {
  const cfg = run.config;
  const t = q.timings;
  const stagePin = { chunking: "chunk", retrieval: "retrieve", ranking: "rank", generation: "generate" }[q.stage];
  const pin = (name) => (stagePin === name ? `<span class="fault-pin">${icon.pin}failure here</span>` : "");
  const shared = [
    { name: "chunk", stage: "chunking", dur: run.corpus.chunk_ms, attr: `${stageConfig("chunking", cfg)} · ${run.corpus.chunks} chunks` },
    { name: "index", stage: "retrieval", dur: run.corpus.index_ms, attr: `${cfg.retrieval.method} index build` },
  ];
  const gold = q.gold_full_rank ? `gold @ ${q.gold_full_rank}` : q.gold_chunk_ids.length ? "gold not found" : "no whole gold chunk";
  const own = [
    { name: "retrieve", stage: "retrieval", dur: t.retrieve, attr: `${cfg.retrieval.method} · depth ${cfg.retrieval.candidates} · ${gold}` },
    { name: "rank", stage: "ranking", dur: t.rerank, attr: `${cfg.rerank.method === "none" ? "no rerank" : `rerank:${cfg.rerank.method}`} · cutoff k=${cfg.retrieval.k}${q.gold_rank ? ` · gold @ ${q.gold_rank}` : ""}` },
    { name: "generate", stage: "generation", dur: t.generate, attr: `${cfg.generation.method} · ${q.context_ids.length} chunks in` },
    { name: "score", stage: "eval", dur: t.score, attr: `F1 ${q.f1.toFixed(2)} · faithful ${pct(q.faithfulness, 0)}%` },
  ];
  const sharedMax = Math.max(...shared.map((s) => s.dur), 0.001);
  const total = own.reduce((a, s) => a + s.dur, 0) || 0.001;
  let offset = 0;
  const row = (s, left, width, cached) => `
    <div class="wf-row ${stagePin === s.name ? "faulted" : ""} stage-${s.stage}">
      <div class="wf-name"><span class="dot"></span><span class="lbl">${s.name}<small>${esc(s.attr)}</small></span></div>
      <div class="wf-track">${pin(s.name)}<span class="wf-bar ${cached ? "cached" : ""}" style="left:${left}%;width:${Math.max(width, 0.6)}%" data-tip="${s.name}: ${ms(s.dur)} ms${cached ? " (run-level, shared by every question)" : ""}"></span></div>
      <div class="wf-dur">${s.name === "rank" && cfg.rerank.method === "none" ? "cutoff" : `${ms(s.dur)} ms`}</div>
    </div>`;
  const ticks = [0, 0.25, 0.5, 0.75].map((f) => `<span style="left:${f * 100}%">${ms(total * f)}</span>`).join("");
  return `<div class="waterfall" role="table" aria-label="Pipeline spans for this question">
    <div class="wf-axis" role="row"><div role="columnheader">Run-level spans</div><div role="columnheader">shared by all questions · cached</div><div role="columnheader" style="text-align:right">ms</div></div>
    ${shared.map((s) => row(s, 0, (s.dur / sharedMax) * 100, true)).join("")}
    <div class="wf-axis" role="row"><div role="columnheader">This question</div><div role="columnheader"><div class="wf-ticks">${ticks}</div></div><div role="columnheader" style="text-align:right">ms</div></div>
    ${own.map((s) => { const r = row(s, (offset / total) * 100, (s.dur / total) * 100, false); offset += s.dur; return r; }).join("")}
  </div>`;
}

function evidenceBlock(q) {
  if (!q.evidence) {
    return `<div class="callout">The expected answer <strong>&nbsp;${esc(q.expected_answer)}&nbsp;</strong> does not appear anywhere in the corpus. No retriever could find it: fix or remove this eval item.</div>`;
  }
  const ev = q.evidence;
  let body = esc(ev.text);
  if (q.stage === "chunking" || (!q.gold_chunk_ids.length && q.partial_chunks.length)) {
    const cuts = [...new Set(q.partial_chunks.map((p) => p.boundary).filter((b) => b > ev.start && b < ev.end))].sort((a, b) => a - b);
    const dedup = cuts.filter((c, i) => i === 0 || c - cuts[i - 1] > 2);
    let last = ev.start, html = "", n = 0;
    for (const c of dedup) {
      html += `<span class="${n % 2 ? "piece-b" : "piece-a"}">${esc(ev.text.slice(last - ev.start, c - ev.start))}</span><span class="boundary" role="img" aria-label="chunk boundary">chunk boundary</span>`;
      last = c;
      n++;
    }
    html += `<span class="${n % 2 ? "piece-b" : "piece-a"}">${esc(ev.text.slice(last - ev.start))}</span>`;
    body = html;
  }
  const pieces = q.partial_chunks.length && !q.gold_chunk_ids.length
    ? `<dt>Pieces</dt><dd>${q.partial_chunks.map((p) => `<span class="mono">${esc(p.chunk_id)}</span> holds ${pct(p.coverage, 0)}%`).join(" · ")}</dd>` : "";
  return `<div class="evidence">${body}</div>
    <dl class="kv" style="margin-top:12px">
      <dt>Document</dt><dd class="mono">${esc(ev.doc_id)} · chars ${ev.start} to ${ev.end}</dd>
      <dt>Located by</dt><dd>${ev.source === "gold_passage" ? "gold passage from the eval set" : "searching the corpus for the expected answer"}</dd>
      <dt>Gold chunks</dt><dd>${q.gold_chunk_ids.length ? q.gold_chunk_ids.map((c) => `<span class="mono">${esc(c)}</span>`).join(", ") : "none hold the whole passage"}</dd>
      ${pieces}
    </dl>`;
}

function chunkRows(q, k, all) {
  if (!q.retrieved.length) return '<div class="empty">Nothing retrieved.</div>';
  const maxScore = Math.max(...q.retrieved.map((r) => Math.abs(r.score)), 1e-9);
  const limit = all ? q.retrieved.length : Math.max(k + 3, Math.min(10, (q.gold_rank || 0) + 1));
  const rows = [];
  q.retrieved.slice(0, limit).forEach((r) => {
    const moved = r.retrieval_rank - r.rank;
    rows.push(`<div class="chunk-row ${r.relevance === "gold" ? "gold" : ""}">
      <div class="chunk-rank">#${r.rank}${moved ? `<small class="${moved > 0 ? "mv-up" : "mv-down"}">${moved > 0 ? "up" : "down"} ${Math.abs(moved)}</small>` : ""}</div>
      <div class="chunk-main">
        <div class="chunk-title"><span class="mono">${esc(r.chunk_id)}</span>${r.relevance === "gold" ? '<span class="tag accent">gold</span>' : r.relevance === "partial" ? '<span class="tag stage-chunking"><span class="dot"></span>partial evidence</span>' : ""}${r.in_context ? '<span class="tag">in context</span>' : ""}${r.heading ? `<span class="muted">${esc(r.heading)}</span>` : ""}</div>
        <div class="chunk-text">${esc(r.text)}</div>
        <button class="link-btn" type="button" data-expand aria-expanded="false">Expand</button>
      </div>
      <div class="chunk-score"><span>score <span class="mono">${r.score.toFixed(4)}</span></span><div class="scorebar" aria-hidden="true"><i style="width:${(Math.abs(r.score) / maxScore) * 100}%"></i></div>${r.retrieval_rank !== r.rank ? `<span>retrieval rank ${r.retrieval_rank}</span>` : ""}</div>
    </div>`);
    if (r.rank === k && q.retrieved.length > k) rows.push(`<div class="cutoff-row" role="separator">Cutoff k = ${k} <span>Chunks below this line never reach the generator.</span></div>`);
  });
  if (!all && limit < q.retrieved.length) rows.push(`<div class="cutoff-row" style="border-bottom:0;justify-content:center"><button class="link-btn" type="button" data-more>Show all ${q.retrieved.length} candidates</button></div>`);
  return rows.join("");
}

// ---------- experiments ----------
async function renderExperiments(_parts, params, alive) {
  state.meta = state.meta || (await api("/api/meta"));
  const datasets = await api("/api/datasets");
  const current = state.runId ? await getRun() : null;
  if (!alive()) return;
  setCrumbs(["Experiments"]);
  const showForm = params.get("new") === "1";
  const base = current ? current.config : state.meta.presets.default;
  view.innerHTML = `
    <div class="page-head"><div><h1>Experiments</h1><p>Change one thing, re-run, and compare. Runs are stored in SQLite and never overwritten.</p></div>
      <div class="actions"><button class="btn" type="button" id="cmp-btn" disabled>Compare selected</button><button class="btn btn-primary" type="button" id="toggle-form">${showForm ? "Hide form" : "New run"}</button></div></div>
    <section class="panel" id="run-form-panel" ${showForm ? "" : "hidden"} aria-labelledby="nr-h">
      <div class="panel-head"><h2 id="nr-h">New run</h2>
        <label class="seg" style="align-items:center;gap:8px"><span class="sub">Start from</span>
          <select class="select" id="preset" style="width:auto;height:30px;font-size:13px">
            ${current ? `<option value="current">Current run (${esc(current.name)})</option>` : ""}
            <option value="default">Preset: baseline</option><option value="tuned">Preset: tuned</option>
          </select></label></div>
      <form id="run-form" novalidate><div class="panel-body"><div class="form-grid">${configFields(base, datasets)}</div></div>
        <div class="form-actions"><span class="hint">Runs offline in about a second on the sample corpus.</span><button class="btn btn-primary" type="submit" id="run-submit">Run experiment</button></div></form>
    </section>
    <section class="panel" aria-labelledby="runs-h">
      <div class="panel-head"><h2 id="runs-h">Runs</h2><span class="sub">Select two to compare</span></div>
      <div class="table-wrap"><table class="data">
        <thead><tr><th scope="col"><span class="sr-only">Select</span></th><th scope="col">Run</th><th scope="col">Config</th><th scope="col" class="num">Accuracy</th><th scope="col" class="num">Recall@k</th><th scope="col" class="num">MRR</th><th scope="col">Failures by stage</th><th scope="col">Created</th><th scope="col"><span class="sr-only">Actions</span></th></tr></thead>
        <tbody>${state.runs.map((r) => {
          const f = r.n_questions - r.metrics.passed;
          return `<tr>
            <td><label class="check"><input type="checkbox" data-pick="${r.id}" aria-label="Select ${esc(r.name)} ${r.id}"></label></td>
            <td><a class="row-link" href="#/overview?run=${r.id}">${esc(r.name)}</a> <span class="id">${r.id}</span>${r.id === state.runId ? ' <span class="tag accent">active</span>' : ""}</td>
            <td class="mono" style="font-size:12px;color:var(--text-3)">${esc(r.config_summary)}</td>
            <td class="num"><div class="bar-cell">${pct(r.metrics.accuracy)}%<div class="scorebar" aria-hidden="true"><i style="width:${r.metrics.accuracy * 100}%"></i></div></div></td>
            <td class="num">${pct(r.metrics.recall_at_k)}%</td>
            <td class="num">${fmt3(r.metrics.mrr)}</td>
            <td>${f ? `<div class="stack mini" role="img" aria-label="${FAIL_STAGES.map((s) => `${STAGES[s].label} ${r.stage_counts[s] || 0}`).join(", ")}">${FAIL_STAGES.filter((s) => r.stage_counts[s]).map((s) => `<span class="stage-${s}" style="flex:${r.stage_counts[s]}" data-tip="${STAGES[s].label}: ${r.stage_counts[s]}"></span>`).join("")}</div>` : '<span class="muted">none</span>'}</td>
            <td class="muted" style="white-space:nowrap">${timeAgo(r.created_at)}</td>
            <td><button class="btn btn-sm btn-ghost btn-danger" type="button" data-del="${r.id}" aria-label="Delete run ${r.id}">Delete</button></td>
          </tr>`;
        }).join("") || '<tr><td colspan="9"><div class="empty">No runs yet.</div></td></tr>'}</tbody>
      </table></div>
    </section>`;

  const picks = [];
  $$("[data-pick]", view).forEach((cb) => cb.addEventListener("change", () => {
    if (cb.checked) picks.push(cb.dataset.pick); else picks.splice(picks.indexOf(cb.dataset.pick), 1);
    while (picks.length > 2) { const drop = picks.shift(); $(`[data-pick="${drop}"]`).checked = false; }
    $("#cmp-btn").disabled = picks.length !== 2;
  }));
  $("#cmp-btn").addEventListener("click", () => {
    const [x, y] = picks.map((id) => state.runs.find((r) => r.id === id)).sort((a, b) => a.created_at.localeCompare(b.created_at));
    location.hash = `#/compare/${x.id}/${y.id}`;
  });
  $("#toggle-form").addEventListener("click", () => {
    const p = $("#run-form-panel");
    p.hidden = !p.hidden;
    $("#toggle-form").textContent = p.hidden ? "New run" : "Hide form";
    if (!p.hidden) $("#run-form input, #run-form select")?.focus();
  });
  $("#preset").addEventListener("change", (e) => {
    const cfg = e.target.value === "current" ? current.config : state.meta.presets[e.target.value];
    $("#run-form .form-grid").innerHTML = configFields(cfg, datasets);
    bindFormLogic();
  });
  bindFormLogic();
  $("#run-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("#run-submit");
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner" aria-hidden="true"></span>Running';
    try {
      const created = await api("/api/runs", { method: "POST", body: JSON.stringify(readForm()) });
      const prevId = state.runId;
      await loadRuns();
      setRun(created.id);
      toast(`Run ${created.id} finished: ${pct(created.metrics.accuracy)}% accuracy`);
      location.hash = prevId ? `#/compare/${prevId}/${created.id}` : "#/overview";
    } catch (err) {
      toast(err.message, "error");
      btn.disabled = false;
      btn.textContent = "Run experiment";
    }
  });
  $$("[data-del]", view).forEach((b) => b.addEventListener("click", async () => {
    if (!window.confirm(`Delete run ${b.dataset.del}? This cannot be undone.`)) return;
    await api(`/api/runs/${b.dataset.del}`, { method: "DELETE" });
    state.cache.delete(b.dataset.del);
    await loadRuns();
    route();
  }));
}

function configFields(cfg, datasets) {
  const opt = (vals, cur) => vals.map(([v, l]) => `<option value="${v}" ${String(v) === String(cur) ? "selected" : ""}>${l}</option>`).join("");
  const ds = datasets.map((d) => [d.name, d.name === "sample" ? "Sample: Kestrel Grid handbook" : d.name]);
  const llm = state.meta?.llm_available, emb = state.meta?.embeddings_available, fe = state.meta?.fastembed_installed;
  return `
    <div class="form-section"><div class="form-section-title">Run</div>
      <label class="field"><span>Name</span><input class="input" name="name" value="${esc(cfg.name)}" required maxlength="40" autocomplete="off"></label>
      <label class="field"><span>Dataset</span><select class="select" name="dataset">${opt(ds, cfg.corpus)}</select></label></div>
    <div class="form-section"><div class="form-section-title">Chunk</div>
      <label class="field"><span>Strategy</span><select class="select" name="chunking.strategy">${opt([["fixed", "Fixed size"], ["recursive", "Recursive (headings, paragraphs)"], ["sentence_window", "Sentence window"]], cfg.chunking.strategy)}</select></label>
      <label class="field" data-for="size"><span>Size (words)</span><input class="input" type="number" name="chunking.size" min="10" max="4000" value="${cfg.chunking.size}"></label>
      <label class="field" data-for="window"><span>Window (sentences)</span><input class="input" type="number" name="chunking.window" min="1" max="20" value="${cfg.chunking.window}"></label>
      <label class="field"><span>Overlap</span><input class="input" type="number" name="chunking.overlap" min="0" value="${cfg.chunking.overlap}"><small>words (fixed) or sentences (window)</small></label></div>
    <div class="form-section"><div class="form-section-title">Retrieve and rank</div>
      <label class="field"><span>Retriever</span><select class="select" name="retrieval.method">${opt([["bm25", "BM25"], ["dense", "Dense"], ["hybrid", "Hybrid (RRF)"]], cfg.retrieval.method)}</select></label>
      <label class="field"><span>Dense backend</span><select class="select" name="retrieval.dense_backend">${opt([["lsa", "LSA (offline)"], ["openai", `Embeddings endpoint${emb ? "" : " (not configured)"}`], ["fastembed", `fastembed${fe ? "" : " (not installed)"}`]], cfg.retrieval.dense_backend)}</select></label>
      <label class="field"><span>LSA dimensions</span><input class="input" type="number" name="retrieval.lsa_dims" min="2" max="1024" value="${cfg.retrieval.lsa_dims}"></label>
      <label class="field"><span>Re-ranker</span><select class="select" name="rerank.method">${opt([["none", "None"], ["overlap", "Overlap cross-scorer (offline)"], ["llm", `LLM grader${llm ? "" : " (not configured)"}`]], cfg.rerank.method)}</select></label>
      <label class="field"><span>k (chunks to generator)</span><input class="input" type="number" name="retrieval.k" min="1" max="50" value="${cfg.retrieval.k}"></label>
      <label class="field"><span>Candidates (depth)</span><input class="input" type="number" name="retrieval.candidates" min="1" max="500" value="${cfg.retrieval.candidates}"></label></div>
    <div class="form-section"><div class="form-section-title">Generate and score</div>
      <label class="field"><span>Generator</span><select class="select" name="generation.method">${opt([["extractive", "Extractive (offline)"], ["llm", `LLM${llm ? "" : " (not configured)"}`]], cfg.generation.method)}</select></label>
      <label class="field"><span>Max sentences</span><input class="input" type="number" name="generation.max_sentences" min="1" max="10" value="${cfg.generation.max_sentences}"></label>
      <label class="field"><span>Judge</span><select class="select" name="scoring.judge">${opt([["none", "Rules (EM, F1, containment)"], ["llm", `LLM judge${llm ? "" : " (not configured)"}`]], cfg.scoring.judge)}</select></label>
      <label class="field"><span>F1 pass threshold</span><input class="input" type="number" step="0.05" min="0" max="1" name="scoring.f1_threshold" value="${cfg.scoring.f1_threshold}"></label></div>`;
}
function bindFormLogic() {
  const strat = $('[name="chunking.strategy"]');
  const sync = () => {
    const win = strat.value === "sentence_window";
    $('[data-for="size"]').hidden = win;
    $('[data-for="window"]').hidden = !win;
  };
  strat.addEventListener("change", sync);
  sync();
}
function readForm() {
  const f = $("#run-form");
  const cfg = { chunking: {}, retrieval: {}, rerank: {}, generation: {}, scoring: {} };
  for (const el of f.querySelectorAll("input[name], select[name]")) {
    const v = el.type === "number" ? Number(el.value) : el.value;
    if (el.name === "dataset") { cfg.corpus = v; cfg.eval_set = v; continue; }
    const [sec, key] = el.name.split(".");
    if (key) cfg[sec][key] = v; else cfg[sec] = v;
  }
  return cfg;
}

// ---------- compare ----------
async function renderCompare(parts, _params, alive) {
  const [a, b] = parts.slice(1);
  const d = await api(`/api/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
  if (!alive()) return;
  setCrumbs(["Experiments", "Compare"]);
  const maxStage = Math.max(1, ...d.stages.flatMap((s) => [s.a, s.b]));
  const list = (rows, kind) => rows.length ? rows.map((r) => `
    <a class="diff-item" href="#/traces/${r.id}?run=${d.b.id}"><span class="id">${r.id}</span><span>${esc(r.question)}</span>
      <span class="move">${r.from === "pass" ? '<span class="tag pass">Pass</span>' : stageTag(r.from)}${icon.arrow}${r.to === "pass" ? '<span class="tag pass">Pass</span>' : stageTag(r.to)}</span></a>`).join("") : `<div class="empty">Nothing ${kind}.</div>`;
  view.innerHTML = `
    <div class="page-head"><div><h1>Compare runs</h1><p>Per-question outcomes from A to B. Deltas are B minus A.</p></div>
      <div class="actions"><a class="btn" href="#/compare/${d.b.id}/${d.a.id}">Swap A and B</a><a class="btn" href="#/overview?run=${d.b.id}">Open B</a></div></div>
    <div class="vs">
      <div class="panel vs-card"><div class="label">Run A</div><h2>${esc(d.a.name)} <span class="id">${d.a.id}</span></h2><p>${esc(d.a.config_summary)}</p></div>
      <div class="vs-mid" aria-hidden="true">${icon.arrow}</div>
      <div class="panel vs-card"><div class="label">Run B</div><h2>${esc(d.b.name)} <span class="id">${d.b.id}</span></h2><p>${esc(d.b.config_summary)}</p></div>
    </div>
    <div class="grid grid-2">
      <section class="panel" aria-labelledby="cm-h"><div class="panel-head"><h2 id="cm-h">Metrics</h2></div>
        <table class="data"><thead><tr><th scope="col">Metric</th><th scope="col" class="num">A</th><th scope="col" class="num">B</th><th scope="col" class="num">Delta</th></tr></thead>
        <tbody>${d.metrics.map((m) => `<tr><td>${METRIC_LABELS[m.key] || m.key}</td><td class="num">${m.key === "mrr" || m.key === "ndcg_at_k" ? fmt3(m.a) : `${pct(m.a)}%`}</td><td class="num">${m.key === "mrr" || m.key === "ndcg_at_k" ? fmt3(m.b) : `${pct(m.b)}%`}</td><td class="num">${m.key === "mrr" || m.key === "ndcg_at_k" ? `<span class="delta ${m.delta > 0 ? "up" : m.delta < 0 ? "down" : "flat"}">${m.delta > 0 ? "+" : ""}${m.delta.toFixed(3)}</span>` : deltaHtml(m.delta)}</td></tr>`).join("")}</tbody></table></section>
      <section class="panel" aria-labelledby="cs-h"><div class="panel-head"><h2 id="cs-h">Failures by stage</h2><span class="sub">A on top, B below</span></div>
        <div class="panel-body" style="display:flex;flex-direction:column;gap:14px">${d.stages.map((s) => `
          <div class="stage-${s.stage}" style="display:grid;grid-template-columns:120px minmax(0,1fr) 64px;gap:12px;align-items:center">
            <span class="legend-item"><span class="dot"></span>${STAGES[s.stage].label}</span>
            <div style="display:flex;flex-direction:column;gap:3px">
              <div class="scorebar" style="height:8px" data-tip="A: ${s.a}"><i style="width:${(s.a / maxStage) * 100}%;background:var(--st-pass)"></i></div>
              <div class="scorebar" style="height:8px" data-tip="B: ${s.b}"><i style="width:${(s.b / maxStage) * 100}%;background:var(--stage)"></i></div>
            </div>
            <span class="num" style="text-align:right;font-size:13px">${s.a} ${icon.arrow} ${s.b}<br>${s.delta ? `<span class="delta ${s.delta < 0 ? "up" : "down"}">${s.delta > 0 ? "+" : ""}${s.delta}</span>` : '<span class="delta flat">0</span>'}</span>
          </div>`).join("")}</div></section>
    </div>
    <div class="grid grid-2">
      <section class="panel" aria-labelledby="fx-h"><div class="panel-head"><h2 id="fx-h">Fixed</h2><span class="tag pass">${d.fixed.length}</span></div><div class="diff-list">${list(d.fixed, "fixed")}</div></section>
      <section class="panel" aria-labelledby="br-h"><div class="panel-head"><h2 id="br-h">Broke</h2><span class="tag fail">${d.broke.length}</span></div><div class="diff-list">${list(d.broke, "broke")}</div></section>
    </div>
    <div class="grid grid-2">
      <section class="panel" aria-labelledby="mv-h"><div class="panel-head"><h2 id="mv-h">Still failing, different stage</h2><span class="tag">${d.moved.length}</span></div><div class="diff-list">${list(d.moved, "moved")}</div></section>
      <section class="panel" aria-labelledby="cd-h"><div class="panel-head"><h2 id="cd-h">Config changes</h2></div>
        ${d.config_diff.length ? `<table class="data"><thead><tr><th scope="col">Setting</th><th scope="col">A</th><th scope="col">B</th></tr></thead><tbody>${d.config_diff.map((c) => `<tr><td class="mono">${esc(c.key)}</td><td class="mono">${esc(JSON.stringify(c.a))}</td><td class="mono">${esc(JSON.stringify(c.b))}</td></tr>`).join("")}</tbody></table>` : '<div class="empty">Identical configs.</div>'}
        <div class="panel-head" style="border-top:1px solid var(--border)"><h2>Still failing, same stage</h2><span class="tag">${d.still_failing.length}</span></div>
        <div class="diff-list">${list(d.still_failing, "here")}</div></section>
    </div>`;
}

// ---------- corpus ----------
function renderMarkdown(text) {
  const lines = text.split("\n");
  let html = "", inList = false;
  const inline = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/`(.+?)`/g, "<code>$1</code>").replaceAll("\u0001", '<mark id="hl">').replaceAll("\u0002", "</mark>");
  let para = [];
  const flush = () => { if (para.length) { html += `<p>${inline(para.join(" "))}</p>`; para = []; } };
  for (const line of lines) {
    const h = /^(#{1,3})\s+(.*)$/.exec(line.replace(/^\u0001/, ""));
    if (h) { flush(); if (inList) { html += "</ul>"; inList = false; } const lvl = h[1].length; html += `<h${lvl}>${inline((line.startsWith("\u0001") ? "\u0001" : "") + h[2])}</h${lvl}>`; continue; }
    const li = /^\s*[-*]\s+(.*)$/.exec(line);
    if (li) { flush(); if (!inList) { html += "<ul>"; inList = true; } html += `<li>${inline(li[1])}</li>`; continue; }
    if (!line.trim()) { flush(); if (inList) { html += "</ul>"; inList = false; } continue; }
    para.push(line);
  }
  flush();
  if (inList) html += "</ul>";
  return html;
}

async function renderCorpus(parts, params, alive) {
  const datasets = await api("/api/datasets");
  const name = parts[1] || "sample";
  const ds = await api(`/api/datasets/${encodeURIComponent(name)}`);
  const docId = parts[2] || ds.documents[0]?.id;
  const doc = docId ? await api(`/api/datasets/${encodeURIComponent(name)}/documents/${encodeURIComponent(docId)}`) : null;
  if (!alive()) return;
  setCrumbs(["Corpus", name]);
  let text = doc?.text || "";
  const hl = params.get("hl");
  if (hl) {
    const [s, e] = hl.split("-").map(Number);
    if (e > s && e <= text.length) text = text.slice(0, s) + "\u0001" + text.slice(s, e) + "\u0002" + text.slice(e);
  }
  view.innerHTML = `
    <div class="page-head"><div><h1>Corpus</h1><p>Documents and eval sets. Upload your own to trace your pipeline.</p></div></div>
    <div class="seg" role="group" aria-label="Datasets">${datasets.map((d) => `<a class="chip-btn" href="#/corpus/${encodeURIComponent(d.name)}" aria-pressed="${d.name === name}">${esc(d.name === "sample" ? "Sample: Kestrel Grid handbook" : d.name)}<span class="count">${d.documents.length} docs · ${d.questions} q</span></a>`).join("")}</div>
    <div class="grid" style="grid-template-columns:minmax(240px,300px) minmax(0,1fr)">
      <section class="panel" style="align-self:start" aria-labelledby="dl-h"><div class="panel-head"><h2 id="dl-h">Documents</h2><span class="sub">${ds.words.toLocaleString()} words</span></div>
        <div class="doc-list">${ds.documents.map((d) => `<a href="#/corpus/${encodeURIComponent(name)}/${encodeURIComponent(d.id)}" ${d.id === docId ? 'aria-current="true"' : ""}><span>${esc(d.title)}</span><span class="muted num">${d.words}</span></a>`).join("")}</div></section>
      <section class="panel" aria-labelledby="dv-h"><div class="panel-head"><h2 id="dv-h" class="mono">${esc(docId || "")}</h2>${hl ? '<span class="tag accent">evidence highlighted</span>' : ""}</div>
        <div class="doc-view">${renderMarkdown(text)}</div></section>
    </div>
    <div class="grid grid-main-side">
      <section class="panel" aria-labelledby="es-h"><div class="panel-head"><h2 id="es-h">Eval set</h2><span class="sub">${ds.questions} questions · ${ds.with_gold_passage} with a gold passage</span></div>
        <div class="table-wrap" style="max-height:420px;overflow:auto"><table class="data"><thead><tr><th scope="col">ID</th><th scope="col">Question</th><th scope="col">Expected answer</th></tr></thead>
        <tbody>${ds.eval.map((i) => `<tr><td class="id">${esc(i.id)}</td><td class="q">${esc(i.question)}</td><td>${esc(i.expected_answer)}</td></tr>`).join("")}</tbody></table></div></section>
      <section class="panel" aria-labelledby="up-h" style="align-self:start"><div class="panel-head"><h2 id="up-h">Upload a dataset</h2></div>
        <form id="upload-form" class="panel-body" style="display:flex;flex-direction:column;gap:14px">
          <label class="field"><span>Name</span><input class="input" name="name" required pattern="[a-z0-9][a-z0-9_\\-]{0,47}" placeholder="my-handbook" autocomplete="off"><small>Lowercase letters, digits, dashes.</small></label>
          <label class="field"><span>Documents</span><input class="input" type="file" name="documents" multiple required accept=".md,.markdown,.txt,.pdf,.docx"><small>PDF, DOCX, Markdown or text. Up to 25 MB.</small></label>
          <label class="field"><span>Eval set</span><input class="input" type="file" name="eval_file" required accept=".jsonl,.json"><small>JSONL with question, expected_answer and optional gold_passage.</small></label>
          <div><button class="btn btn-primary" type="submit">Upload</button></div>
        </form></section>
    </div>`;
  if (hl) $("#hl")?.scrollIntoView({ block: "center" });
  $("#upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const form = e.target;
    if (!form.reportValidity()) return;
    const fd = new FormData();
    fd.append("name", form.name.value);
    for (const f of form.documents.files) fd.append("documents", f);
    fd.append("eval_file", form.eval_file.files[0]);
    const btn = form.querySelector("button");
    btn.disabled = true;
    try {
      const res = await api("/api/datasets", { method: "POST", body: fd });
      toast(`Uploaded ${res.name}: ${res.documents.length} documents, ${res.questions} questions`);
      location.hash = `#/corpus/${encodeURIComponent(res.name)}`;
    } catch (err) {
      toast(err.message, "error");
      btn.disabled = false;
    }
  });
}

// ---------- settings ----------
async function renderSettings(_parts, _params, alive) {
  state.meta = await api("/api/meta");
  if (!alive()) return;
  setCrumbs(["Settings"]);
  const m = state.meta;
  const pref = localStorage.getItem("retrace-theme") || "system";
  const yes = (b, on = "Configured", off = "Not set") => (b ? `<span class="tag pass">${icon.check}${on}</span>` : `<span class="tag">${off}</span>`);
  view.innerHTML = `
    <div class="page-head"><div><h1>Settings</h1><p>Appearance, optional model endpoints, and storage.</p></div></div>
    <div class="grid grid-2">
      <section class="panel" aria-labelledby="ap-h"><div class="panel-head"><h2 id="ap-h">Appearance</h2></div>
        <div class="panel-body" style="display:flex;flex-direction:column;gap:16px">
          <fieldset class="field" style="border:0;padding:0;margin:0"><legend>Theme</legend>
            <div class="seg" style="margin-top:6px">${["light", "dark", "system"].map((t) => `<button type="button" class="chip-btn" data-theme-choice="${t}" aria-pressed="${t === pref}">${t[0].toUpperCase() + t.slice(1)}</button>`).join("")}</div>
            <small>System follows your operating system and updates live.</small></fieldset>
          <div class="field"><span>Keyboard</span>
            <dl class="kv"><dt><span class="kbd">/</span></dt><dd>Search failures</dd><dt><span class="kbd">[</span> <span class="kbd">]</span></dt><dd>Previous and next trace</dd><dt><span class="kbd">Esc</span></dt><dd>Close navigation on small screens</dd></dl></div>
        </div></section>
      <section class="panel" aria-labelledby="mo-h"><div class="panel-head"><h2 id="mo-h">Optional model endpoints</h2></div>
        <div>
          <div class="status-row"><span>LLM (generation, re-ranking, judge)</span>${yes(m.llm_available)}</div>
          <div class="status-row"><span>Embeddings endpoint</span>${yes(m.embeddings_available)}</div>
          <div class="status-row"><span>fastembed package</span>${yes(m.fastembed_installed, "Installed", "Not installed")}</div>
          <div class="status-row"><span>Storage</span><span class="mono" style="font-size:12px">${esc(m.home)}</span></div>
          <div class="status-row"><span>Version</span><span class="mono">${esc(m.version)}</span></div>
        </div></section>
    </div>
    <section class="panel" aria-labelledby="env-h"><div class="panel-head"><h2 id="env-h">Environment variables</h2><span class="sub">Values are never sent to the browser, only whether each is set</span></div>
      <table class="data"><thead><tr><th scope="col">Variable</th><th scope="col">Status</th></tr></thead>
      <tbody>${Object.entries(m.env).map(([k, v]) => `<tr><td class="mono">${k}</td><td>${yes(v, "Set")}</td></tr>`).join("")}</tbody></table></section>`;
  $$("[data-theme-choice]", view).forEach((b) => b.addEventListener("click", () => $$("[data-theme-choice]", view).forEach((x) => x.setAttribute("aria-pressed", String(x === b)))));
}

// ---------- boot ----------
(async function boot() {
  try {
    await loadRuns();
  } catch (err) {
    toast(`Could not load runs: ${err.message}`, "error");
  }
  route();
})();
