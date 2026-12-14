/* SPDX-License-Identifier: Apache-2.0 */
/* HybridAFD Measured Runs Explorer — Pure Static UI over receipts.json */
/* Zero client-side sorting or estimator math: every number and order comes from receipts.json. */

import {
  REDUCED_MOTION,
  buildTopologyForReceipt,
  mountFabricDiagram,
} from "./fabric-view.js";

const state = {
  runId: null,
  view: "table", // table | cards
  gpu: "all",
  mac: "all",
  mode: "all", // all | hybrid | standalone
  tier: "all", // all | verified_native | verified_sim
  model: "all",
  fabricAnimate: false,
};

let fabricCtrl = null;

export const DATA = {
  receipts: null,
  allRuns: [],
  runById: new Map(),
  modelBySlug: new Map(),
};

const $ = id => document.getElementById(id);

function esc(str) {
  return String(str == null ? "" : str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtNum(v, dec = 1) {
  if (!Number.isFinite(v)) return "—";
  return Number(v).toLocaleString("en-US", {
    minimumFractionDigits: dec,
    maximumFractionDigits: dec,
  });
}

const number = v => fmtNum(v, 0);
const text = v => (v == null || v === "" ? "—" : esc(typeof v === "object" ? JSON.stringify(v) : v));
const cleanWords = v => text(typeof v === "string" ? v.replaceAll("_", " ") : v);

function check(ok, msg = "Invalid receipts payload") {
  if (!ok) throw new Error(msg);
}

function validateReceipts(doc) {
  check(doc && typeof doc === "object");
  check(doc.schema === "hybridafd.pages_receipts.v1");
  check(typeof doc.release === "string" && /^\d+\.\d+\.\d+$/.test(doc.release));
  check(typeof doc.source_sha256 === "string" && /^[0-9a-f]{64}$/.test(doc.source_sha256));
  check(Array.isArray(doc.hybrid_receipts) && Array.isArray(doc.standalone_baselines));
  for (const rec of [...doc.hybrid_receipts, ...doc.standalone_baselines]) {
    check(/^assets\/(?:receipts|baselines)\/[\w.-]+\.json$/.test(rec.receipt_json));
    if (rec.card_svg != null) check(/^assets\/cards\/[a-z0-9-]+\/card\.svg$/.test(rec.card_svg));
    if (rec.fidelity_svg != null) check(/^assets\/cards\/[a-z0-9-]+\/fidelity\.svg$/.test(rec.fidelity_svg));
  }
  for (const m of doc.models ?? []) {
    if (m.fidelity_suite_svg != null) check(/^assets\/models\/[a-z0-9-]+-fidelity\.svg$/.test(m.fidelity_suite_svg));
  }
}

export function evidenceBadge(rec) {
  if (rec.mode !== "hybrid") return '<span class="badge badge-standalone">STANDALONE</span>';
  if (rec.trust_tier === "verified_native") return '<span class="badge badge-native">NATIVE</span>';
  if (rec.trust_tier === "verified_sim") return '<span class="badge badge-sim">SIM CAP</span>';
  return '<span class="badge badge-unknown">UNVERIFIED</span>';
}

export function simProvenanceLine(rec) {
  if (rec.trust_tier !== "verified_sim") return "";
  const sim = rec.sim;
  const caps = sim?.node_caps?.length ? sim.node_caps : (sim ? [sim] : []);
  const parts = caps.map(n =>
    `${text(n?.host_device)} → ${text(n?.target)} · capped ${fmtNum(n?.cap_gib, 2)} GiB`
  );
  const body = parts.length ? parts.join(" · ") : "Memory-capped run on a larger host";
  const caveat = sim?.caveat ? `<span class="sim-caveat">${text(sim.caveat)}</span>` : "";
  return `<div class="sim-line"><strong>SIM</strong>${body}${caveat}</div>`;
}

function splitLabel(h) {
  if (!h) return "—";
  if (h.local_layer_mask != null) return `Mask ${text(h.local_layer_mask)}`;
  if (h.rank1_local_layers != null) return `K0=${number(h.local_layers)} / K1=${number(h.rank1_local_layers)}`;
  return h.local_layers == null ? "—" : `K=${number(h.local_layers)}`;
}

function peakMemCells(rec) {
  const m = rec.metrics ?? {};
  const gpu = rec.mode === "standalone_mac" ? "—" : fmtNum(m.gpu_peak_gib, 1);
  const mac = rec.mode === "standalone_gpu" ? "—" : fmtNum(m.mac_peak_gib, 1);
  return `<td class="num">${gpu}</td><td class="num">${mac}</td>`;
}

function c1CellHtml(hl) {
  const opt = hl?.opt_in;
  const useOpt = Boolean(opt?.c1_workloads && Object.keys(opt.c1_workloads).length);
  const w = useOpt ? opt.c1_workloads : (hl?.c1_workloads ?? {});
  const tag = useOpt ? "DF2" : "";
  if (Number.isFinite(w.code) || Number.isFinite(w.math) || Number.isFinite(w.prose)) {
    const c = Number.isFinite(w.code) ? number(Math.round(w.code)) : "—";
    const m = Number.isFinite(w.math) ? number(Math.round(w.math)) : "—";
    const p = Number.isFinite(w.prose) ? number(Math.round(w.prose)) : "—";
    return `<span class="c1-pair"><span class="cell-main">${c}</span><span class="c1-sep">/</span><span>${m}</span><span class="c1-sep">/</span><span>${p}</span><span class="cell-sub">${tag}</span></span>`;
  }
  const fallback = useOpt ? opt?.c1_tok_s : hl?.c1_tok_s;
  return `<span class="cell-main">${fmtNum(fallback, 1)}</span>${tag ? `<span class="cell-sub">${tag}</span>` : ""}`;
}

function bestBatchChoice(hl) {
  const prim = hl?.batch && Number.isFinite(hl.batch.agg_tok_s) ? hl.batch : null;
  const opt = hl?.opt_in?.batch && Number.isFinite(hl.opt_in.batch.agg_tok_s) ? hl.opt_in.batch : null;
  if (opt && (!prim || opt.agg_tok_s >= prim.agg_tok_s)) {
    return { best: opt, isOpt: true, alt: prim };
  }
  return { best: prim, isOpt: false, alt: opt };
}

function batchCellHtml(hl) {
  const { best, isOpt } = bestBatchChoice(hl);
  if (!best) return "—";
  const tag = isOpt ? `C=${number(best.c)} DF2` : `C=${number(best.c)}`;
  return `<span class="batch-pair"><span class="cell-main">${fmtNum(best.agg_tok_s, 1)}</span><span class="cell-sub">${tag}</span></span>`;
}

function tableHtml(title, heads, bodyHtml) {
  return `<div class="tbl-wrap" role="region" tabindex="0" aria-label="${esc(title)}">
    <table class="data-tbl"><caption class="sr-only">${esc(title)}</caption>
      <thead><tr>${heads.map(([label, cls]) => `<th scope="col" class="${cls || ""}">${label}</th>`).join("")}</tr></thead>
      <tbody>${bodyHtml}</tbody>
    </table></div>`;
}

function factsHtml(pairs) {
  return `<dl class="facts">${pairs.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${v}</dd></div>`).join("")}</dl>`;
}

function commandBlock(label, cmd) {
  return `<div class="cmd-item"><div class="cmd-item-body">
      <span class="cmd-step-label">${esc(label)}</span><code>${esc(cmd)}</code></div>
    <button type="button" class="copy-btn" data-copy="${esc(cmd)}" aria-label="Copy ${esc(label)}">COPY</button></div>`;
}

async function copyText(button) {
  const value = button.dataset.copy;
  if (!value) return;
  try {
    await navigator.clipboard.writeText(value);
    button.textContent = "COPIED";
  } catch {
    const code = button.parentElement?.querySelector("code");
    if (code) {
      const range = document.createRange();
      range.selectNodeContents(code);
      window.getSelection()?.removeAllRanges();
      window.getSelection()?.addRange(range);
      button.textContent = "SELECTED";
    }
  }
  setTimeout(() => { button.textContent = "COPY"; }, 1500);
}

function applyTheme(theme) {
  if (theme === "light") {
    document.documentElement.setAttribute("data-theme", "light");
    $("theme-label").textContent = "DARK";
  } else {
    document.documentElement.removeAttribute("data-theme");
    $("theme-label").textContent = "LIGHT";
  }
  try {
    window.localStorage.setItem("hybridafd_pages_theme", theme);
  } catch { /* ignore storage restrictions */ }
}

function initTheme() {
  let saved = null;
  try {
    saved = window.localStorage.getItem("hybridafd_pages_theme");
  } catch { /* ignore */ }
  if (!saved && window.matchMedia?.("(prefers-color-scheme: light)").matches) {
    saved = "light";
  }
  applyTheme(saved || "dark");
  $("theme-toggle").addEventListener("click", () => {
    const isLight = document.documentElement.getAttribute("data-theme") === "light";
    applyTheme(isLight ? "dark" : "light");
  });
}

function parseHash() {
  const raw = (window.location.hash || "").replace(/^#/, "");
  if (!raw || raw === "all" || raw === "main") {
    state.runId = null;
    return;
  }
  if (raw.startsWith("run=")) {
    try {
      state.runId = decodeURIComponent(raw.slice(4));
    } catch {
      state.runId = null;
    }
    return;
  }
  const params = new URLSearchParams(raw.includes("?") ? raw.split("?")[1] : raw);
  if (params.get("run")) {
    state.runId = params.get("run");
    return;
  }
  state.runId = null;
  state.view = params.get("view") === "cards" ? "cards" : "table";
  state.gpu = params.get("gpu") || "all";
  state.mac = params.get("mac") || "all";
  const m = params.get("mode") || "all";
  state.mode = ["all", "hybrid", "standalone"].includes(m) ? m : "all";
  const t = params.get("tier") || "all";
  state.tier = ["all", "verified_native", "verified_sim"].includes(t) ? t : "all";
  state.model = params.get("model") || "all";
}

function syncHash() {
  let nextHash = "#all";
  if (state.runId) {
    nextHash = `#run=${encodeURIComponent(state.runId)}`;
  } else {
    const params = new URLSearchParams();
    if (state.view === "cards") params.set("view", "cards");
    if (state.gpu !== "all") params.set("gpu", state.gpu);
    if (state.mac !== "all") params.set("mac", state.mac);
    if (state.mode !== "all") params.set("mode", state.mode);
    if (state.tier !== "all") params.set("tier", state.tier);
    if (state.model !== "all") params.set("model", state.model);
    const qs = params.toString();
    if (qs) nextHash = `#all?${qs}`;
  }
  if (window.location.hash !== nextHash) {
    window.history.replaceState(null, "", nextHash);
  }
}

function matchesFilters(rec) {
  if (state.gpu !== "all" && rec.facets?.gpu !== state.gpu) return false;
  if (state.mac !== "all" && rec.facets?.mac !== state.mac) return false;
  if (state.mode === "hybrid" && rec.mode !== "hybrid") return false;
  if (state.mode === "standalone" && rec.mode === "hybrid") return false;
  if (state.tier === "verified_native" && (rec.mode !== "hybrid" || rec.trust_tier !== "verified_native")) return false;
  if (state.tier === "verified_sim" && (rec.mode !== "hybrid" || rec.trust_tier !== "verified_sim")) return false;
  if (state.model !== "all" && rec.model_slug !== state.model) return false;
  return true;
}

function renderFilterControls() {
  const facets = DATA.receipts.facets ?? { gpu: [], mac: [] };
  const allTotal = DATA.allRuns.length;
  const hybridCount = DATA.receipts.hybrid_receipts.length;
  const standaloneCount = DATA.receipts.standalone_baselines.length;
  const nativeHybridCount = DATA.receipts.hybrid_receipts.filter(r => r.trust_tier === "verified_native").length;
  const simHybridCount = DATA.receipts.hybrid_receipts.filter(r => r.trust_tier === "verified_sim").length;

  const chip = (group, id, label, count, active) =>
    `<button type="button" class="fchip" data-filter-group="${group}" data-filter-value="${esc(id)}" aria-pressed="${active}">
      <span>${esc(label)}</span>${count != null ? `<span class="cnt">${number(count)}</span>` : ""}
    </button>`;

  $("filter-gpu").innerHTML = chip("gpu", "all", "All", null, state.gpu === "all") +
    facets.gpu.map(f => chip("gpu", f.id, f.label, f.count, state.gpu === f.id)).join("");

  $("filter-mac").innerHTML = chip("mac", "all", "All", null, state.mac === "all") +
    facets.mac.map(f => chip("mac", f.id, f.label, f.count, state.mac === f.id)).join("");

  const segBtn = (group, id, label, count, active) =>
    `<button type="button" data-filter-group="${group}" data-filter-value="${esc(id)}" aria-pressed="${active}">
      ${esc(label)}${count != null ? `<span class="cnt">${number(count)}</span>` : ""}
    </button>`;

  $("filter-mode").innerHTML =
    segBtn("mode", "all", "All", allTotal, state.mode === "all") +
    segBtn("mode", "hybrid", "Hybrid", hybridCount, state.mode === "hybrid") +
    segBtn("mode", "standalone", "Standalone", standaloneCount, state.mode === "standalone");

  $("filter-tier").innerHTML =
    segBtn("tier", "all", "All", null, state.tier === "all") +
    segBtn("tier", "verified_native", "Native", nativeHybridCount, state.tier === "verified_native") +
    segBtn("tier", "verified_sim", "SIM cap", simHybridCount, state.tier === "verified_sim");

  if (state.model !== "all" && !DATA.modelBySlug.has(state.model)) state.model = "all";
  $("filter-model").value = state.model;
}

export function renderIndexRows(runs, models) {
  const groups = [];
  for (const model of models) {
    const matching = runs.filter(r => r.model_slug === model.slug);
    if (!matching.length) continue;
    const hybrid = matching.filter(r => r.mode === "hybrid");
    const standalone = matching.filter(r => r.mode !== "hybrid");
    const ordered = [...hybrid, ...standalone];
    const header = `<tr class="group-row"><th colspan="9" scope="colgroup">${text(model.name)}<span class="group-quant">${text(model.quant)}</span></th></tr>`;
    const body = ordered.map(rec => {
      const h = rec.hardware ?? {}, hl = rec.headline ?? {};
      const batch = hl.batch;
      const pf = hl.prefill_32k;
      const subBits = rec.mode === "hybrid"
        ? [splitLabel(h), h.max_context ? `${number(h.max_context)} ctx` : null, (h.link_label || h.link_topology) ? text(h.link_label || h.link_topology) : null].filter(Boolean)
        : [h.max_context ? `${number(h.max_context)} ctx` : null, h.slots ? `${number(h.slots)} slots` : null].filter(Boolean);
      return `<tr class="run-row ${rec.mode === "hybrid" ? "is-hybrid" : "is-standalone"}" data-open-run="${esc(rec.id)}">
        <td>
          <div class="rig-cell">
            <button type="button" class="row-link" data-open-run="${esc(rec.id)}">
              <span class="rig-name">${text(rec.short_rig || rec.title)}</span>
              ${subBits.length ? `<span class="rig-sub">${subBits.join(" · ")}</span>` : ""}
            </button>
            ${rec.card_svg ? `<a class="row-card-link" href="./${esc(rec.card_svg)}" target="_blank" rel="noopener noreferrer" title="Open benchmark SVG card">SVG</a>` : ""}
          </div>
        </td>
        <td class="weights-cell">${text(rec.weights_label || rec.quant)}</td>
        <td>${evidenceBadge(rec)}</td>
        <td class="num">${c1CellHtml(hl)}</td>
        <td class="num">${batchCellHtml(hl)}</td>
        <td class="num">${pf ? `<span class="pf-pair"><span class="cell-main">${number(pf.cold_tok_s)}</span><span class="cell-sub">@ ${number(pf.prompt_tokens)}</span></span>` : "—"}</td>
        <td class="num">${pf && Number.isFinite(pf.warm_ttft_s) ? fmtNum(pf.warm_ttft_s, 3) : "—"}</td>
        ${peakMemCells(rec)}
      </tr>`;
    }).join("");
    groups.push(header + body);
  }
  return groups.join("");
}

export function renderIndexCards(runs, models) {
  const groups = [];
  for (const model of models) {
    const matching = runs.filter(r => r.model_slug === model.slug);
    if (!matching.length) continue;
    const ordered = [
      ...matching.filter(r => r.mode === "hybrid"),
      ...matching.filter(r => r.mode !== "hybrid"),
    ];
    const tiles = ordered.map(rec => {
      const h = rec.hardware ?? {}, m = rec.metrics ?? {}, hl = rec.headline ?? {};
      const pf = hl.prefill_32k;
      if (rec.card_svg) {
        return `<article class="card-tile">
          <button type="button" class="card-tile-media" data-open-run="${esc(rec.id)}" aria-label="Open ${esc(rec.model_name)} ${esc(rec.short_rig || rec.title)} details">
            <img src="./${esc(rec.card_svg)}" alt="${esc(rec.model_name)} ${esc(rec.title)} summary card" loading="lazy" />
          </button>
          <div class="card-tile-foot">
            <div class="card-tile-meta">
              <button type="button" class="row-link" data-open-run="${esc(rec.id)}">
                <span class="rig-name">${text(rec.short_rig || rec.title)}</span>
              </button>
              ${evidenceBadge(rec)}
            </div>
            <div class="card-tile-actions">
              <button type="button" class="tbtn" data-open-run="${esc(rec.id)}">DETAILS</button>
              <a class="tbtn" href="./${esc(rec.card_svg)}" target="_blank" rel="noopener noreferrer">SVG</a>
              ${rec.fidelity_svg ? `<a class="tbtn" href="./${esc(rec.fidelity_svg)}" target="_blank" rel="noopener noreferrer">FIDELITY</a>` : ""}
            </div>
          </div>
        </article>`;
      }
      const peakStr = rec.mode === "standalone_mac"
        ? `Mac ${fmtNum(m.mac_peak_gib, 1)} GiB`
        : `GPU ${fmtNum(m.gpu_peak_gib, 1)} GiB`;
      return `<article class="card-tile card-tile-standalone">
        <div class="standalone-tile-body" data-open-run="${esc(rec.id)}">
          <div class="standalone-tile-head">
            <span class="rig-name">${text(rec.short_rig || rec.title)}</span>
            ${evidenceBadge(rec)}
          </div>
          <div class="standalone-tile-sub">${text(rec.weights_label || rec.quant)} · ${h.slots ? `${number(h.slots)} slots` : "1 slot"} · ${h.max_context ? `${number(h.max_context)} ctx` : "—"}</div>
          <dl class="standalone-tile-stats">
            <div><dt>C=1 Code / Math / Prose</dt><dd>${c1CellHtml(hl)}</dd></div>
            <div><dt>Batch</dt><dd>${batchCellHtml(hl)}</dd></div>
            <div><dt>Cold prefill</dt><dd>${pf ? `${number(pf.cold_tok_s)} tok/s @ ${number(pf.prompt_tokens)}` : "—"}</dd></div>
            <div><dt>Peak memory</dt><dd>${peakStr}</dd></div>
          </dl>
        </div>
        <div class="card-tile-foot">
          <span class="mono" style="font-size:11px;color:var(--ink-3)">Summary SVG unavailable</span>
          <div class="card-tile-actions">
            <button type="button" class="tbtn" data-open-run="${esc(rec.id)}">DETAILS</button>
            <a class="tbtn" href="./${esc(rec.receipt_json)}" target="_blank" rel="noopener noreferrer">JSON</a>
          </div>
        </div>
      </article>`;
    }).join("");
    groups.push(`<section class="card-group">
      <div class="card-group-head">
        <h2>${text(model.name)}<span class="group-quant">${text(model.quant)}</span></h2>
        ${model.fidelity_suite_svg ? `<a class="tbtn" href="./${esc(model.fidelity_suite_svg)}" target="_blank" rel="noopener noreferrer">FIDELITY SUITE SVG</a>` : ""}
      </div>
      <div class="cards-grid">${tiles}</div>
    </section>`);
  }
  return groups.join("");
}

function renderIndex() {
  renderFilterControls();
  const filtered = DATA.allRuns.filter(matchesFilters);
  const anyFilter = state.gpu !== "all" || state.mac !== "all" || state.mode !== "all" ||
    state.tier !== "all" || state.model !== "all";
  $("index-showing").textContent = anyFilter
    ? `Showing ${filtered.length} of ${DATA.allRuns.length} measured runs`
    : `${DATA.allRuns.length} measured runs grouped by model`;
  $("clear-filters").hidden = !anyFilter;
  for (const btn of document.querySelectorAll("#index-view-toggle button[data-index-view]")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.indexView === state.view));
  }
  const showCards = state.view === "cards";
  $("index-table-wrap").hidden = showCards || filtered.length === 0;
  $("index-cards").hidden = !showCards || filtered.length === 0;
  if (showCards) {
    $("index-cards").innerHTML = renderIndexCards(filtered, DATA.receipts.models);
  } else {
    $("index-tbody").innerHTML = renderIndexRows(filtered, DATA.receipts.models);
  }
  $("index-empty").hidden = filtered.length > 0;
}

function speedupCell(effect) {
  if (!Number.isFinite(effect?.speedup)) return "—";
  const cls = effect.speedup < 1 ? "ratio-miss" : "";
  return `<span class="${cls}">${fmtNum(effect.speedup, 2)}×</span> <span class="cell-sub">${fmtNum(effect.drafted_tok_s)} / ${fmtNum(effect.undrafted_tok_s)}</span>`;
}

function renderFidelitySection(rec, model) {
  const fid = rec.fidelity;
  if (!fid) return "";
  const kl = fid.kl, s2 = fid.stage2;
  const stats = [];
  if (kl) {
    stats.push(`<div class="fid-stat"><span>Full-vocab KL vs BF16</span><strong>${kl.is_reference ? "0.0000 nats (reference)" : `${fmtNum(kl.mean_kl, 5)} nats`}</strong></div>`);
    if (Number.isFinite(kl.top1_agreement_pct)) {
      stats.push(`<div class="fid-stat"><span>Top-1 agreement</span><strong>${fmtNum(kl.top1_agreement_pct, 2)}%</strong></div>`);
    }
    if (Number.isFinite(kl.delta_pct) && kl.comparison_label) {
      stats.push(`<div class="fid-stat"><span>vs ${text(kl.comparison_label)}</span><strong>${kl.delta_pct > 0 ? "+" : ""}${fmtNum(kl.delta_pct, 1)}% KL</strong></div>`);
    }
  }
  if (s2) {
    const verdictLabel = s2.is_reference ? "BF16 Reference" :
      s2.verdict === "no_sig_degradation" ? "No significant degradation" :
      cleanWords(s2.verdict);
    stats.push(`<div class="fid-stat"><span>Stage 2 verdict</span><strong>${esc(verdictLabel)}${Number.isFinite(s2.min_holm_p) ? ` (min Holm p=${fmtNum(s2.min_holm_p, 3)})` : ""}</strong></div>`);
  }
  const s2Table = s2?.benchmarks?.length ? tableHtml(
    "Stage 2 benchmark suite",
    [
      ["Benchmark"], ["Score %", "num"], ["Passed / n", "num"], ["Ref %", "num"],
      ["Delta pp", "num"], ["±95% CI", "num"], ["McNemar p", "num"], ["Holm p", "num"],
    ],
    s2.benchmarks.map(b => `<tr>
      <th scope="row">${text(b.label)}</th>
      <td class="num"><span class="cell-main">${fmtNum(b.pct, 2)}</span></td>
      <td class="num">${number(b.passed)} / ${number(b.n)}</td>
      <td class="num">${Number.isFinite(b.ref_pct) ? fmtNum(b.ref_pct, 2) : "—"}</td>
      <td class="num">${Number.isFinite(b.delta_vs_ref_pp) ? `${b.delta_vs_ref_pp > 0 ? "+" : ""}${fmtNum(b.delta_vs_ref_pp, 2)}` : "—"}</td>
      <td class="num">${Number.isFinite(b.ci95_half_pp) ? `±${fmtNum(b.ci95_half_pp, 2)}` : "—"}</td>
      <td class="num">${Number.isFinite(b.mcnemar_p) ? fmtNum(b.mcnemar_p, 4) : "—"}</td>
      <td class="num">${Number.isFinite(b.holm_p) ? fmtNum(b.holm_p, 4) : "—"}</td>
    </tr>`).join("")
  ) : "";
  const noteParts = [kl?.method, s2?.suite, s2?.thinking_mode ? `thinking ${s2.thinking_mode}` : null].filter(Boolean);
  const fidSvg = rec.fidelity_svg;
  const suiteSvg = model?.fidelity_suite_svg;
  const svgLinks = [
    fidSvg ? `<a class="tbtn" href="./${esc(fidSvg)}" target="_blank" rel="noopener noreferrer">OPEN FIDELITY SVG</a>` : "",
    suiteSvg ? `<a class="tbtn" href="./${esc(suiteSvg)}" target="_blank" rel="noopener noreferrer">ALL-ARMS SUITE SVG</a>` : "",
  ].filter(Boolean).join("");
  const primarySvg = fidSvg || suiteSvg;
  const primarySvgHtml = primarySvg
    ? `<div class="card-preview"><img src="./${esc(primarySvg)}" alt="${esc(rec.model_name)} fidelity chart" loading="lazy" /></div>`
    : "";
  const extraSuiteHtml = (fidSvg && suiteSvg)
    ? `<details class="drawer"><summary>All-arms model fidelity comparison SVG</summary><div class="card-preview"><img src="./${esc(suiteSvg)}" alt="${esc(rec.model_name)} all-arms fidelity suite" loading="lazy" /></div></details>`
    : "";
  return `<div class="sec-head">
      <div>
        <h2>Model fidelity</h2>
        ${noteParts.length ? `<p class="sec-sub">${esc(noteParts.join(" · "))}</p>` : ""}
      </div>
      ${svgLinks ? `<div class="evidence-links">${svgLinks}</div>` : ""}
    </div>
    ${stats.length ? `<div class="fidelity-summary">${stats.join("")}</div>` : ""}
    ${primarySvgHtml}
    ${s2Table}
    ${extraSuiteHtml}`;
}

function renderSiblingsSection(rec) {
  const siblings = DATA.allRuns.filter(r => r.model_slug === rec.model_slug);
  const others = siblings.filter(r => r.id !== rec.id);
  const hasStandalone = siblings.some(r => r.mode !== "hybrid");
  if (!others.length) {
    return `<div class="sec-head"><h2>Same model, other measured runs</h2></div>
      <p class="note">${hasStandalone ? "No other runs measured for this model." : "No standalone baseline or other configuration measured for this model."}</p>`;
  }
  const rowsHtml = siblings.map(r => {
    const isCurrent = r.id === rec.id;
    const h = r.hardware ?? {}, hl = r.headline ?? {};
    const batch = hl.batch, pf = hl.prefill_32k;
    return `<tr class="${isCurrent ? "current-row" : "run-row"}" ${isCurrent ? "" : `data-open-run="${esc(r.id)}"`}>
      <td>${isCurrent
        ? `<strong>${text(r.short_rig || r.title)}</strong><span class="current-tag">THIS RUN</span>`
        : `<button type="button" class="row-link" data-open-run="${esc(r.id)}"><span class="rig-name">${text(r.short_rig || r.title)}</span></button>`}
      </td>
      <td>${evidenceBadge(r)}</td>
      <td class="weights-cell">${text(r.weights_label || r.quant)}</td>
      <td class="num">${c1CellHtml(hl)}</td>
      <td class="num">${batchCellHtml(hl)}</td>
      <td class="num">${pf ? `<span class="pf-pair"><span>${number(pf.cold_tok_s)}</span><span class="cell-sub">@ ${number(pf.prompt_tokens)}</span></span>` : "—"}</td>
      ${peakMemCells(r)}
      <td class="num">${number(h.slots)} · ${number(h.max_context)}</td>
    </tr>`;
  }).join("");
  return `<div class="sec-head">
      <h2>Same model, other measured runs</h2>
      <span class="sec-sub">Different hardware, slots, or context — shown for context, not a speedup ratio.</span>
    </div>
    ${tableHtml(
      "Other measured runs for this model",
      [
        ["Run"], ["Evidence"], ["Weights"], ["C=1 <small>Code / Math / Prose</small>", "num"], ["Batch", "num"],
        ["Cold @ tokens", "num"], ["GPU GiB", "num"], ["Mac GiB", "num"], ["Slots · ctx", "num"],
      ],
      rowsHtml
    )}`;
}

function renderFabricSection(rec) {
  fabricCtrl?.destroy();
  fabricCtrl = null;
  const model = DATA.modelBySlug.get(rec.model_slug);
  const diagram = buildTopologyForReceipt({ rec, model });
  const stage = $("run-fabric-stage");
  const listing = $("run-layer-list");
  const animBtn = $("run-fabric-animate");
  animBtn.disabled = !diagram || REDUCED_MOTION;
  animBtn.setAttribute("aria-pressed", String(Boolean(diagram && state.fabricAnimate && !REDUCED_MOTION)));
  if (!diagram) {
    $("run-fabric-sub").textContent = "Layer placement topology unavailable for this receipt.";
    stage.textContent = "Topology unavailable for this receipt.";
    listing.replaceChildren();
    return;
  }
  const { topo, opts } = diagram;
  $("run-fabric-sub").textContent = `${topo.placement.summary} · hover a layer or open the layer table`;
  const rows = topo.placement.layers.map(l => `<tr><th scope="row">L${l.layer}</th>
    <td>${l.local_complete ? "Local" : "Remote experts"}</td><td>${text(l.attention_node)}</td>
    <td>${Object.entries(l.experts).map(([id, e]) => `${text(id)} × ${number(e)}`).join(" · ") || "No routed experts"}</td></tr>`).join("");
  listing.innerHTML = `<details><summary>Layer placement table (${topo.placement.layers.length} layers)</summary>
    ${tableHtml("Layer ownership", [["Layer"], ["Placement"], ["Attention"], ["Expert owner and count"]], rows)}</details>`;
  fabricCtrl = mountFabricDiagram(stage, topo, opts, { animate: state.fabricAnimate });
  for (const el of stage.querySelectorAll("svg [tabindex]")) el.setAttribute("tabindex", "-1");
}

function renderRunDetail(rec) {
  const h = rec.hardware ?? {}, m = rec.metrics ?? {}, hl = rec.headline ?? {};
  const idx = DATA.allRuns.findIndex(r => r.id === rec.id);
  const prev = idx > 0 ? DATA.allRuns[idx - 1] : null;
  const next = idx >= 0 && idx < DATA.allRuns.length - 1 ? DATA.allRuns[idx + 1] : null;
  $("run-pager").innerHTML =
    (prev ? `<a class="tbtn" href="#run=${encodeURIComponent(prev.id)}">‹ PREV</a>` : '<button type="button" class="tbtn" disabled>‹ PREV</button>') +
    `<span class="mono" style="font-size:12px;color:var(--ink-3)">${idx + 1} / ${DATA.allRuns.length}</span>` +
    (next ? `<a class="tbtn" href="#run=${encodeURIComponent(next.id)}">NEXT ›</a>` : '<button type="button" class="tbtn" disabled>NEXT ›</button>');

  const metaParts = [
    rec.mode === "hybrid" ? splitLabel(h) : "Standalone",
    h.slots ? `${number(h.slots)} slots` : null,
    h.max_context ? `${number(h.max_context)} ctx` : null,
    rec.mode === "hybrid" ? (h.link_label || h.link_topology) : null,
    h.drafter_name || null,
    rec.prompt_set_epoch && rec.prompt_set_epoch !== "unknown" ? `${rec.prompt_set_epoch} completions` : null,
    rec.date && rec.date !== "—" ? rec.date : null,
  ].filter(Boolean);

  $("run-header").innerHTML = `
    <div class="run-title-row">
      <h1>${text(rec.model_name)}<span class="run-weights">${text(rec.weights_label || rec.quant)}</span></h1>
      ${evidenceBadge(rec)}
    </div>
    <p class="run-rig-title">${text(rec.title)}</p>
    ${simProvenanceLine(rec)}
    <div class="run-meta-line">${metaParts.map(esc).join(" · ")}</div>`;

  const batch = hl.batch, opt = hl.opt_in, pf = hl.prefill_32k;
  const useOptWork = Boolean(opt?.c1_workloads && Number.isFinite(opt.c1_workloads.code));
  const activeWork = useOptWork ? opt.c1_workloads : (hl.c1_workloads ?? {});
  const c1CodeVal = Number.isFinite(activeWork.code) ? activeWork.code : (useOptWork ? opt.c1_tok_s : hl.c1_tok_s);
  const c1SubParts = [];
  if (Number.isFinite(activeWork.math)) c1SubParts.push(`Math ${fmtNum(activeWork.math, 1)}`);
  if (Number.isFinite(activeWork.prose)) c1SubParts.push(`Prose ${fmtNum(activeWork.prose, 1)}`);
  if (useOptWork) c1SubParts.push(opt.name || "DFlash2");
  else if (h.drafter_name) c1SubParts.push(h.drafter_name);
  const c1Sub = c1SubParts.length ? c1SubParts.join(" · ") : "exact decode";

  const { best: topBatch, isOpt: batchUsesOpt, alt: altBatch } = bestBatchChoice(hl);
  const batchSubParts = [];
  if (topBatch) {
    if (batchUsesOpt) {
      batchSubParts.push(opt?.name || "DFlash2");
      if (altBatch) batchSubParts.push(`${fmtNum(altBatch.agg_tok_s, 1)} MTP`);
    } else {
      batchSubParts.push(`${topBatch.agg_method} aggregate`);
      if (altBatch) batchSubParts.push(`${fmtNum(altBatch.agg_tok_s, 1)} ${opt?.name || "DF2"}`);
    }
  }
  const batchSub = batchSubParts.length ? batchSubParts.join(" · ") : "not recorded";

  const memLines = [];
  if (rec.mode !== "standalone_mac" && Number.isFinite(m.gpu_peak_gib)) {
    memLines.push(`GPU ${fmtNum(m.gpu_peak_gib, 1)} / ${fmtNum(m.gpu_limit_gib, 1)} GiB`);
  }
  if (rec.mode !== "standalone_gpu" && Number.isFinite(m.mac_peak_gib)) {
    memLines.push(`Mac ${fmtNum(m.mac_peak_gib, 1)} / ${fmtNum(m.mac_limit_gib, 1)} GiB`);
  }
  const swapSub = Number.isFinite(m.swap_delta_mb)
    ? `swap Δ ${fmtNum(m.swap_delta_mb, 2)} MB`
    : (Number.isFinite(m.swap_used_mb) ? `swap ${fmtNum(m.swap_used_mb, 2)} MB` : "—");

  $("run-kpis").innerHTML = `
    <div class="kpi-tile">
      <div class="kpi-lab">C=1 code</div>
      <div class="kpi-val">${fmtNum(c1CodeVal, 1)}<span class="unit">tok/s</span></div>
      <div class="kpi-sub">${esc(c1Sub)}</div>
    </div>
    <div class="kpi-tile">
      <div class="kpi-lab">Batch ${topBatch ? `C=${number(topBatch.c)}` : ""}</div>
      <div class="kpi-val">${topBatch ? fmtNum(topBatch.agg_tok_s, 1) : "—"}<span class="unit">${topBatch ? "tok/s" : ""}</span></div>
      <div class="kpi-sub">${esc(batchSub)}</div>
    </div>
    <div class="kpi-tile pf">
      <div class="kpi-lab">Cold prefill</div>
      <div class="kpi-val">${pf ? number(pf.cold_tok_s) : "—"}<span class="unit">${pf ? "tok/s" : ""}</span></div>
      <div class="kpi-sub">${pf ? `@ ${number(pf.prompt_tokens)} tokens` : "not recorded"}</div>
    </div>
    <div class="kpi-tile pf">
      <div class="kpi-lab">Warm TTFT</div>
      <div class="kpi-val">${pf && Number.isFinite(pf.warm_ttft_s) ? fmtNum(pf.warm_ttft_s, 3) : "—"}<span class="unit">${pf && Number.isFinite(pf.warm_ttft_s) ? "s" : ""}</span></div>
      <div class="kpi-sub">${pf ? `@ ${number(pf.prompt_tokens)} tokens` : "not recorded"}</div>
    </div>
    <div class="kpi-tile">
      <div class="kpi-lab">Peak / cap</div>
      <div class="kpi-val" style="font-size:15px;line-height:1.35">${memLines.join("<br/>") || "—"}</div>
      <div class="kpi-sub">${esc(swapSub)}</div>
    </div>`;

  const runCardEl = $("run-card");
  if (rec.card_svg) {
    runCardEl.hidden = false;
    runCardEl.innerHTML = `
      <div class="sec-head">
        <h2>Summary card</h2>
        <div class="evidence-links">
          <a class="tbtn" href="./${esc(rec.card_svg)}" target="_blank" rel="noopener noreferrer">OPEN SVG CARD</a>
          ${rec.fidelity_svg ? `<a class="tbtn" href="./${esc(rec.fidelity_svg)}" target="_blank" rel="noopener noreferrer">OPEN FIDELITY SVG</a>` : ""}
          <a class="tbtn" href="./${esc(rec.receipt_json)}" target="_blank" rel="noopener noreferrer">RECEIPT JSON</a>
        </div>
      </div>
      <div class="card-preview"><img src="./${esc(rec.card_svg)}" alt="${esc(rec.model_name)} ${esc(rec.title)} summary card" /></div>`;
  } else {
    runCardEl.hidden = true;
    runCardEl.innerHTML = "";
  }

  const primWork = m.c1_workloads ?? {};
  const optWork = m.opt_in?.c1_workloads ?? {};
  const domainKeys = ["code", "math", "prose"].filter(k => Number.isFinite(primWork[k]) || Number.isFinite(optWork[k]));
  let workloadsHtml = "";
  if (domainKeys.length) {
    const hasOptWork = domainKeys.some(k => Number.isFinite(optWork[k]));
    const heads = hasOptWork
      ? [["Domain"], [esc(m.opt_in?.name || "DFlash2") + " tok/s", "num"], [esc(h.drafter_name || "Primary") + " tok/s", "num"]]
      : [["Domain"], ["C=1 tok/s", "num"]];
    const rows = domainKeys.map(k => {
      const label = k[0].toUpperCase() + k.slice(1);
      return hasOptWork
        ? `<tr><th scope="row">${label}</th><td class="num"><span class="cell-main">${fmtNum(optWork[k], 1)}</span></td><td class="num">${fmtNum(primWork[k], 1)}</td></tr>`
        : `<tr><th scope="row">${label}</th><td class="num"><span class="cell-main">${fmtNum(primWork[k], 1)}</span></td></tr>`;
    }).join("");
    workloadsHtml = tableHtml("C=1 throughput by prompt domain", heads, rows);
  }

  const batchRows = m.concurrency ?? [];
  const ladderHtml = batchRows.length ? tableHtml(
    "Concurrent batch throughput",
    [["C", "num"], ["Method"], ["Total tok/s", "num"], ["Per user", "num"], ["Draft / off", "num"]],
    batchRows.map(c => `<tr>
      <th scope="row" class="num">${number(c.c)}</th>
      <td>${text(c.agg_method)}</td>
      <td class="num"><span class="cell-main">${fmtNum(c.agg_tok_s, 1)}</span></td>
      <td class="num">${fmtNum(c.per_user_tok_s, 1)}</td>
      <td class="num">${speedupCell(m.draft_effect?.primary?.[String(c.c)])}</td>
    </tr>`).join("")
  ) : "";

  let optLadderHtml = "";
  if (m.opt_in?.concurrency?.length) {
    optLadderHtml = `<h3 style="margin:12px 0 0;font:600 13.5px/1.3 var(--f-ui);color:var(--ink-1)">Opt-in drafter · ${text(m.opt_in.name)}</h3>` +
      tableHtml(
        `${m.opt_in.name} batch throughput`,
        [["C", "num"], ["Method"], ["Total tok/s", "num"], ["Per user", "num"], ["Draft / off", "num"]],
        m.opt_in.concurrency.map(c => `<tr>
          <th scope="row" class="num">${number(c.c)}</th>
          <td>${text(c.agg_method)}</td>
          <td class="num"><span class="cell-main">${fmtNum(c.agg_tok_s, 1)}</span></td>
          <td class="num">${fmtNum(c.per_user_tok_s, 1)}</td>
          <td class="num">${speedupCell(m.draft_effect?.optional?.[String(c.c)])}</td>
        </tr>`).join("")
      );
  }

  const prefillHtml = (m.prefill ?? []).length ? tableHtml(
    "Measured prompt windows",
    [["Prompt tokens", "num"], ["Cold tok/s", "num"], ["Warm TTFT (s)", "num"]],
    m.prefill.map(p => `<tr>
      <th scope="row" class="num">${number(p.prompt_tokens)}</th>
      <td class="num"><span class="cell-main">${fmtNum(p.cold_tok_s, 1)}</span></td>
      <td class="num">${fmtNum(p.warm_ttft_s, 3)}</td>
    </tr>`).join("")
  ) : '<p class="note">No prompt prefill windows recorded.</p>';

  const nodeFacts = h.nodes?.length
    ? h.nodes.map(n => [n.label ?? n.id, `${fmtNum(n.used_gib, 2)} / ${fmtNum(n.mem_limit_gib, 2)} GiB`])
    : [];
  const guardFacts = [
    ...nodeFacts,
    ["System swap", Number.isFinite(m.swap_used_mb) ? `${fmtNum(m.swap_used_mb, 2)} MB` : "—"],
    ["Swap delta", Number.isFinite(m.swap_delta_mb) ? `${fmtNum(m.swap_delta_mb, 2)} MB` : "—"],
    ["Parity", text(rec.parity_status)],
    ["Offload", cleanWords(h.offload_mode)],
    ["Overflows", number(m.reserve_overflows)],
    ["Growth", Number.isFinite(m.max_mid_pass_growth_bytes) ? `${number(m.max_mid_pass_growth_bytes)} B` : "—"],
  ];

  $("run-tables").innerHTML = `
    <div class="detail-card">
      <h2>C=1 by prompt domain</h2>
      ${workloadsHtml}
      ${ladderHtml ? `<h2 style="margin-top:14px">Batch throughput${m.opt_in?.concurrency?.length ? ` · ${esc(h.drafter_name || "Primary")}` : ""}</h2>${ladderHtml}` : ""}
      ${optLadderHtml}
      <p class="note">Batch throughput reports end-to-end wall rate (total output tokens ÷ wall seconds). Draft / off ratios require a matching undrafted control with identical slots and requests.</p>
    </div>
    <div class="detail-card">
      <h2>Prompt windows &amp; guards</h2>
      ${prefillHtml}
      ${factsHtml(guardFacts)}
    </div>`;

  const model = DATA.modelBySlug.get(rec.model_slug);
  const fidHtml = renderFidelitySection(rec, model);
  $("run-fidelity").hidden = !fidHtml;
  $("run-fidelity").innerHTML = fidHtml;

  $("run-siblings").innerHTML = renderSiblingsSection(rec);
  renderFabricSection(rec);

  const rep = rec.reproduce;
  const offlineFallback = "./hybridafd plan --model auto --vram 32 --mac-ram 96";
  let repHtml = '<div class="sec-head"><h2>Reproduce</h2></div>';
  if (rep?.plan_cmd) {
    const setupEntries = Object.entries(rep.commands ?? {});
    repHtml += commandBlock("CLI preset", rep.plan_cmd);
    if (setupEntries.length) {
      repHtml += `<details class="drawer"><summary>Setup commands (${setupEntries.length} steps)</summary>
        <p class="note">Review memory limits, model paths, authentication, and prerequisites before running.</p>
        <div class="cmd-list">${setupEntries.map(([k, v]) => commandBlock(k.replaceAll("_", " "), v)).join("")}</div>
      </details>`;
    }
    repHtml += `<p class="note">Different hardware? Run <code>${esc(offlineFallback)}</code> offline.</p>`;
  } else if (rep?.runner) {
    repHtml += commandBlock("Standalone runner", rep.runner);
  } else {
    repHtml += `<p class="note">No named CLI preset for this receipt yet. Plan your split offline with:</p>
      ${commandBlock("Offline planner", offlineFallback)}`;
  }
  $("run-reproduce").innerHTML = repHtml;

  const idFacts = [
    ["Receipt ID", text(rec.id)],
    ["Date", text(rec.date)],
    ["Kernel fingerprint", text(rec.kernel_fingerprint)],
    ["Numerics fingerprint", text(rec.numerics_fingerprint)],
  ];
  $("run-evidence").innerHTML = `
    <div class="sec-head">
      <h2>Evidence</h2>
      <div class="evidence-links">
        ${rec.card_svg ? `<a class="tbtn" href="./${esc(rec.card_svg)}" target="_blank" rel="noopener noreferrer">OPEN SVG CARD</a>` : ""}
        ${rec.fidelity_svg ? `<a class="tbtn" href="./${esc(rec.fidelity_svg)}" target="_blank" rel="noopener noreferrer">OPEN FIDELITY SVG</a>` : ""}
        <a class="tbtn" href="./${esc(rec.receipt_json)}" target="_blank" rel="noopener noreferrer">RECEIPT JSON</a>
      </div>
    </div>
    ${factsHtml(idFacts)}`;
}

function render() {
  const activeRun = state.runId ? DATA.runById.get(state.runId) : null;
  if (state.runId && !activeRun) {
    state.runId = null;
  }
  const onRun = Boolean(activeRun);
  $("view-index").hidden = onRun;
  $("view-run").hidden = !onRun;
  if (onRun) {
    renderRunDetail(activeRun);
  } else {
    fabricCtrl?.destroy();
    fabricCtrl = null;
    renderIndex();
  }
  syncHash();
}

function bindEvents() {
  $("brand-home").addEventListener("click", e => {
    e.preventDefault();
    state.runId = null;
    render();
    window.scrollTo({ top: 0 });
  });
  $("back-to-index").addEventListener("click", e => {
    e.preventDefault();
    state.runId = null;
    render();
    window.scrollTo({ top: 0 });
  });
  $("filter-model").addEventListener("change", e => {
    state.model = e.target.value;
    renderIndex();
    syncHash();
  });
  $("clear-filters").addEventListener("click", () => {
    Object.assign(state, { gpu: "all", mac: "all", mode: "all", tier: "all", model: "all" });
    renderIndex();
    syncHash();
  });
  const animBtn = $("run-fabric-animate");
  if (REDUCED_MOTION) animBtn.title = "Disabled by reduced motion preference";
  animBtn.addEventListener("click", () => {
    if (REDUCED_MOTION) return;
    state.fabricAnimate = !state.fabricAnimate;
    animBtn.setAttribute("aria-pressed", String(state.fabricAnimate));
    fabricCtrl?.setAnimate(state.fabricAnimate);
  });

  document.addEventListener("click", e => {
    if (e.target.closest("a")) return;
    const copyBtn = e.target.closest("button[data-copy]");
    if (copyBtn) {
      copyText(copyBtn);
      return;
    }
    const viewBtn = e.target.closest("button[data-index-view]");
    if (viewBtn) {
      state.view = viewBtn.dataset.indexView === "cards" ? "cards" : "table";
      renderIndex();
      syncHash();
      return;
    }
    const filterBtn = e.target.closest("button[data-filter-group]");
    if (filterBtn) {
      const { filterGroup, filterValue } = filterBtn.dataset;
      if (["gpu", "mac", "mode", "tier"].includes(filterGroup)) {
        state[filterGroup] = filterValue;
        renderIndex();
        syncHash();
      }
      return;
    }
    const runTarget = e.target.closest("[data-open-run]");
    if (runTarget) {
      const id = runTarget.dataset.openRun;
      if (DATA.runById.has(id)) {
        state.runId = id;
        render();
        window.scrollTo({ top: 0 });
      }
    }
  });

  window.addEventListener("hashchange", () => {
    if (window.location.hash === "#main") return;
    parseHash();
    render();
  });
}

async function boot() {
  initTheme();
  parseHash();
  try {
    const resp = await fetch("./data/receipts.json");
    check(resp.ok && !resp.redirected, "Missing receipts data");
    const receipts = await resp.json();
    validateReceipts(receipts);
    DATA.receipts = receipts;
    DATA.allRuns = [...receipts.hybrid_receipts, ...receipts.standalone_baselines];
    DATA.runById = new Map(DATA.allRuns.map(r => [r.id, r]));
    DATA.modelBySlug = new Map(receipts.models.map(m => [m.slug, m]));

    $("hdr-version").textContent = "v" + receipts.release;
    $("ftr-meta").textContent = `v${receipts.release} · ${receipts.source_sha256.slice(0, 12)}`;
    const nativeCount = receipts.hybrid_receipts.filter(r => r.trust_tier === "verified_native").length;
    const simCount = receipts.hybrid_receipts.filter(r => r.trust_tier === "verified_sim").length;
    $("intro-counts").textContent =
      `${receipts.hybrid_receipts.length} hybrid runs (${nativeCount} native, ${simCount} sim cap) · ` +
      `${receipts.standalone_baselines.length} standalone baselines · ${receipts.models.length} models`;
    $("filter-model").innerHTML = '<option value="all">All models</option>' +
      receipts.models.map(m => `<option value="${esc(m.slug)}">${text(m.name)} · ${text(m.quant)}</option>`).join("");

    bindEvents();
    render();
  } catch {
    $("load-error").textContent = "Unable to load measured receipts. Reload the page or browse benchmarks/receipts/ in the repository.";
    $("load-error").hidden = false;
    $("intro-counts").textContent = "Receipts unavailable";
  }
}

if (typeof document !== "undefined") {
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
}
