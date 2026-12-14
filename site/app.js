/* SPDX-License-Identifier: Apache-2.0 */
/* HybridAFD Static GitHub Pages v1 — Pure UI, Filtering, Hash Deep-Linking, Fabric Topology & CLI Assembly */
/* Zero physics or solver math in JavaScript: all predictions come verbatim from CI-precomputed JSON. */

import {
  REDUCED_MOTION,
  buildTopologyForPlan,
  buildTopologyForReceipt,
  mountFabricDiagram,
} from "./fabric-view.js";

const state = {
  view: "planner",
  mode: "hybrid",
  goal: "balanced",
  preset: null,
  gpu: "rtx_5090_32g",
  mac: "mac_48g_m4pro",
  macCount: 1,
  link: "2.5gbe",
  fabricModel: null,
  fabricAnimate: false,
  modalReceiptId: null,
  modalTab: "card", // card | fabric
  modalAnimate: false,
  recModel: "all",
  recTier: "all",
  recEpoch: "all",
  recSearch: "",
  calTier: "sku_only", // sku_only | arch_fallback | lock_digest
  calMetric: "decode_c1_base",
};

let plannerFabricCtrl = null;
let modalFabricCtrl = null;

const DATA = {
  receipts: null,
  predictions: null,
  calibration: null,
  receiptById: new Map(),
  modelBySlug: new Map(),
};

const QUICK_RIGS = [
  { label: "1× RTX 5090 + 48 GB M4 Pro (2.5 GbE)", mode: "hybrid", gpu: "rtx_5090_32g", mac: "mac_48g_m4pro", macCount: 1, link: "2.5gbe" },
  { label: "1× RTX 5090 + 512 GB M5 Ultra (10 GbE)", mode: "hybrid", gpu: "rtx_5090_32g", mac: "mac_512g_m5ultra", macCount: 1, link: "10gbe" },
  { label: "1× RTX PRO 6000 + 256 GB M5 Ultra (10 GbE)", mode: "hybrid", gpu: "rtx_pro_6000_96g", mac: "mac_256g_m5ultra", macCount: 1, link: "10gbe" },
  { label: "2× RTX PRO 6000 + 2× 512 GB M5 Ultra (25G+ TB5)", mode: "hybrid", gpu: "2x_rtx_pro_6000_192g", mac: "mac_512g_m5ultra", macCount: 2, link: "tb5_pcie_100gbe" },
  { label: "2× DGX Spark GB10 + 128 GB M5 Max (2.5 GbE)", mode: "hybrid", gpu: "2x_dgx_spark_256g", mac: "mac_128g_m5max", macCount: 1, link: "2.5gbe" },
  { label: "1× RTX 5080 + 128 GB M5 Max (2.5 GbE)", mode: "hybrid", gpu: "rtx_5080_16g", mac: "mac_128g_m5max", macCount: 1, link: "2.5gbe" },
];

const TIER_HUMAN = {
  sku_only: "SKU only",
  arch_fallback: "Architecture fallback",
  lock_digest: "Tuned lock",
  memory_budget: "Memory budget",
};

const $ = (id) => document.getElementById(id);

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

function parseHash() {
  const raw = (window.location.hash || "").replace(/^#/, "");
  if (!raw) return;
  const [viewPart, queryPart] = raw.split("?");
  if (["planner", "receipts", "calibration"].includes(viewPart)) {
    state.view = viewPart;
  }
  const params = new URLSearchParams(queryPart || "");
  if (state.view === "planner") {
    const m = params.get("mode");
    if (m && ["hybrid", "standalone_gpu", "standalone_mac", "preset"].includes(m)) state.mode = m;
    if (params.get("gpu")) state.gpu = params.get("gpu");
    if (params.get("mac")) state.mac = params.get("mac");
    if (params.get("macs")) state.macCount = Number(params.get("macs")) === 2 ? 2 : 1;
    if (params.get("link")) state.link = params.get("link");
    state.fabricModel = params.get("model");
    state.goal = params.get("goal") || "balanced";
    state.preset = params.get("preset");
  } else if (state.view === "receipts") {
    // Reset absent filter params cleanly so deep links never collide with stale filters
    state.recModel = params.get("model") || "all";
    const tier = params.get("tier") || "all";
    state.recTier = ["all", "verified_native", "verified_sim", "unverified", "standalone"].includes(tier) ? tier : "all";
    const ep = params.get("epoch") || "all";
    state.recEpoch = ["all", "256-tok", "128-tok", "512-tok", "unknown"].includes(ep) ? ep : "all";
    state.recSearch = params.get("q") || "";
  } else if (state.view === "calibration") {
    const ct = params.get("cal_tier");
    if (ct && ["sku_only", "arch_fallback", "lock_digest"].includes(ct)) state.calTier = ct;
    const mt = params.get("metric");
    if (mt && ["decode_c1_base", "decode_c1_spec", "prefill_cold", "memory_fit"].includes(mt)) state.calMetric = mt;
  }
}

function syncHash() {
  const params = new URLSearchParams();
  if (state.view === "planner") {
    params.set("mode", state.mode);
    if (state.mode === "preset") params.set("preset", state.preset);
    else {
      if (state.mode !== "standalone_mac") params.set("gpu", state.gpu);
      if (state.mode !== "standalone_gpu") params.set("mac", state.mac);
    }
    if (state.mode === "hybrid") {
      params.set("macs", String(state.macCount));
      params.set("link", state.link);
      params.set("goal", state.goal);
    }
    if (state.fabricModel) {
      params.set("model", state.fabricModel);
    }
  } else if (state.view === "receipts") {
    if (state.recModel !== "all") params.set("model", state.recModel);
    if (state.recTier !== "all") params.set("tier", state.recTier);
    if (state.recEpoch !== "all") params.set("epoch", state.recEpoch);
    if (state.recSearch.trim()) params.set("q", state.recSearch.trim());
  } else if (state.view === "calibration") {
    params.set("cal_tier", state.calTier);
    params.set("metric", state.calMetric);
  }
  const qs = params.toString();
  const nextHash = `#${state.view}${qs ? "?" + qs : ""}`;
  if (window.location.hash !== nextHash) {
    window.history.replaceState(null, "", nextHash);
  }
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
  } catch (_) { /* ignore storage errors */ }
}

function initTheme() {
  let saved = null;
  try {
    saved = window.localStorage.getItem("hybridafd_pages_theme");
  } catch (_) { /* ignore */ }
  if (!saved && window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches) {
    saved = "light";
  }
  applyTheme(saved || "dark");
  $("theme-toggle").addEventListener("click", () => {
    const isLight = document.documentElement.getAttribute("data-theme") === "light";
    applyTheme(isLight ? "dark" : "light");
  });
}

function setView(viewName) {
  state.view = viewName;
  for (const v of ["planner", "receipts", "calibration"]) {
    const tab = $(`tab-${v}`);
    const sec = $(`view-${v}`);
    const active = v === viewName;
    tab.setAttribute("aria-selected", active ? "true" : "false");
    tab.tabIndex = active ? 0 : -1;
    sec.hidden = !active;
  }
  if ($("card-modal").open) {
    closeCardModal();
  }
  if (viewName !== "planner" && plannerFabricCtrl) {
    plannerFabricCtrl.setAnimate(false);
  }
  if (viewName === "planner") renderPlanner();
  else if (viewName === "receipts") renderReceipts();
  else if (viewName === "calibration") renderCalibration();
}

const isRecord = v => v !== null && typeof v === "object" && !Array.isArray(v);
const integer = n => Number.isSafeInteger(n) && n >= 0;
const text = v => v == null || v === "" ? "—" : esc(typeof v === "object" ? JSON.stringify(v) : v);
const reason = value => text(typeof value === "string" ? value.replaceAll("_", " ") : value);
const number = v => fmtNum(v, 0);
const has = (object, key) => Object.prototype.hasOwnProperty.call(object, key);
const safeKey = k => typeof k === "string" && !["__proto__", "prototype", "constructor"].includes(k);
function check(ok, message = "Invalid plan data") {
  if (!ok) throw new Error(message);
}

// The builder supplies exact UTF-8 JSON fragments. Never reserialize numbers
// or recompute a planner decision here. WebCrypto is available on Pages (HTTPS).
export async function restorePlanDigests(tables) {
  check(Array.isArray(tables));
  const encoder = new TextEncoder();
  const output = tables.map(([names, columns]) => [names, columns.slice()]);
  for (const [t, [names, columns]] of tables.entries()) {
    for (const [k, col] of columns.entries()) {
      if (!isRecord(col) || !has(col, "pieces")) continue;
      check(["request_id", "prediction_inputs_sha256"].includes(names?.[k]));
      const { pieces, rows, placement_column: ref } = col;
      check(Array.isArray(pieces) && pieces.every(p => typeof p === "string") &&
        Array.isArray(rows) && rows.length <= 100000);
      let placement;
      if (has(col, "placement_column")) {
        check(Array.isArray(ref) && ref.length === 2 && ref.every(integer) &&
          tables[ref[0]]?.[0]?.[ref[1]] === "placements_sha256");
        placement = tables[ref[0]][1][ref[1]];
        check(Array.isArray(placement) && placement.length === rows.length);
      }
      let budget = 128 * 1024 * 1024;
      const digests = [];
      async function digest(row, i) {
        check(Array.isArray(row) && row.length > 0 && row.length <= 256);
        const fields = row.map(j => {
          let field;
          if (j === -1) {
            check(typeof placement?.[i] === "string" && /^[a-f0-9]{64}$/.test(placement[i]));
            field = '"placements_sha256":"' + placement[i] + '"';
          } else {
            check(integer(j) && j < pieces.length);
            field = pieces[j];
          }
          budget -= field.length + 1;
          check(budget >= 0);
          return field;
        });
        const bytes = encoder.encode("{" + fields.join(",") + "}");
        const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
        return Array.from(hash, b => b.toString(16).padStart(2, "0")).join("");
      }
      for (let base = 0; base < rows.length; base += 64) {
        const batch = rows.slice(base, base + 64).map((row, i) => digest(row, base + i));
        digests.push(...await Promise.all(batch));
      }
      output[t][1][k] = digests;
    }
  }
  return output;
}

// Inverse of PlanTables.packed. Only a requested cell is expanded into CLI objects.
export function hydratePlanTables(tables) {
  check(Array.isArray(tables));
  return tables.map(([names, columns]) => {
    check(Array.isArray(columns) && (names === null || (Array.isArray(names) &&
      names.every(safeKey) && names.length === columns.length && new Set(names).size === names.length)));
    const data = columns.map(col => {
      if (Array.isArray(col)) return col;
      if (has(col, "values")) {
        const { values, indices } = col;
        check(Array.isArray(values) && values.every(v => v === null || typeof v === "string") &&
          Array.isArray(indices) && indices.every(i => integer(i) && i < values.length));
        return indices.map(i => values[i]);
      }
      const { tables: ids, deltas } = col;
      check(Array.isArray(ids) && Array.isArray(deltas) && ids.length === deltas.length);
      const prev = new Map();
      return ids.map((id, i) => {
        if (id === null) return null;
        const row = (prev.get(id) ?? 0) + deltas[i];
        check(integer(id) && id < tables.length && Number.isSafeInteger(deltas[i]) && integer(row));
        prev.set(id, row);
        return [id, row];
      });
    });
    check(data.every(col => col.length === data[0].length));
    return [names, data];
  });
}

export function decodePlan(tables, ref) {
  let budget = 100000;
  function expand(v, depth) {
    check(--budget >= 0 && depth <= 64 && !isRecord(v), "Malformed plan reference");
    if (!Array.isArray(v)) return v;
    check(v.length === 2 && v.every(integer) && v[0] < tables.length);
    const [names, columns] = tables[v[0]];
    check(v[1] < (columns[0]?.length ?? 1));
    const values = columns.map(c => expand(c[v[1]], depth + 1));
    return names === null ? values : Object.fromEntries(names.map((k, i) => [k, values[i]]));
  }
  return expand(ref, 0);
}

const rowId = row => row?.candidate_id ?? row?.id ?? row?.model;
const section = payload => payload.ok ? payload : (payload.details ?? {});
const resultRows = result => result.candidates ?? (result.selected ? [result.selected] : result.plan ? [result.plan] : []);

function validatePlan(payload) {
  check(isRecord(payload) && typeof payload.ok === "boolean");
  if (!payload.ok) check(typeof payload.code === "string" && typeof payload.message === "string");
  const result = section(payload), rows = resultRows(result);
  check(isRecord(result) && Array.isArray(rows) && rows.every(r => isRecord(r) && typeof rowId(r) === "string"));
  const d = result.plan_decision, f = result.fidelity_pareto, deck = result.finalist_deck;
  if (d != null) {
    check(d.schema === "hybridafd.plan_decision.v1" && typeof d.request_id === "string" &&
      typeof d.execution_topology === "string" && Array.isArray(d.ranked_ids) &&
      d.ranked_ids.every(id => typeof id === "string") && isRecord(d.rejections) &&
      Array.isArray(d.near_misses) && Array.isArray(d.unranked) &&
      (d.selected_id === null || typeof d.selected_id === "string"), "Incompatible plan decision");
  }
  if (f != null) {
    check(f.schema === "hybridafd.fidelity_pareto.v1" && Array.isArray(f.points) &&
      f.points.every(p => isRecord(p) && typeof p.id === "string" && Number.isFinite(p.kl) &&
        p.kl >= 0 && Number.isFinite(p.speed) && p.speed > 0) && Array.isArray(f.frontier) &&
      Array.isArray(f.dominated) && isRecord(f.excluded), "Incompatible fidelity report");
  }
  if (deck != null) check(deck.schema === "hybridafd.finalist_deck.v1", "Incompatible finalist report");
  return result;
}

function validateRelease(receipts, predictions, calibration) {
  const { release, priors_version: priors, source_sha256: digest } = predictions;
  check(/^\d+\.\d+\.\d+$/.test(release) && typeof priors === "string" && priors && /^[0-9a-f]{64}$/.test(digest));
  for (const [name, root] of Object.entries({ receipts, predictions, calibration })) {
    check(root.schema === `hybridafd.pages_${name}.v1` && root.release === release &&
      root.priors_version === priors && root.source_sha256 === digest, "Mixed release data. Refresh all three files.");
  }
  for (const rec of [...receipts.hybrid_receipts, ...receipts.standalone_baselines]) {
    check(/^assets\/(?:receipts|baselines)\/[\w.-]+\.json$/.test(rec.receipt_json));
    if (rec.card_svg != null) check(/^assets\/cards\/[a-z0-9-]+\/card\.svg$/.test(rec.card_svg));
  }
}

function badge(trust) {
  if (trust === "verified_native") return '<span class="tier-badge tier-native">NATIVE</span>';
  if (trust === "verified_sim") return '<span class="tier-badge tier-sim">SIM CAP</span>';
  return '<span class="tier-badge tier-unknown">UNVERIFIED</span>';
}

const chip = label => `<span class="hw-pill">${label}</span>`;
const table = (title, heads, rows) => `<div class="tbl-wrap" role="region" tabindex="0" aria-label="${esc(title)}">
  <table class="lb"><caption class="sr-only">${esc(title)}</caption><thead><tr>
    ${heads.map(label => `<th scope="col">${esc(label)}</th>`).join("")}
  </tr></thead><tbody>${rows}</tbody></table></div>`;
const kv = pairs => `<dl class="facts">${pairs.map(([key, value]) =>
  `<div><dt>${esc(key)}</dt><dd>${value}</dd></div>`).join("")}</dl>`;
const details = (label, data) => data == null ? "" :
  `<details class="raw"><summary>${esc(label)}</summary><pre>${esc(JSON.stringify(data, null, 2))}</pre></details>`;

function splitLabel(s) {
  if (!s) return "—";
  if (s.local_layer_mask != null) return `Mask ${text(s.local_layer_mask)}`;
  if (s.rank1_local_layers != null) return `K0=${number(s.local_layers)} / K1=${number(s.rank1_local_layers)}`;
  return s.local_layers == null ? "—" : `K=${number(s.local_layers)}`;
}

function command(label, cmd) {
  return `<div class="cmd-item"><div class="cmd-item-body">
      <span class="cmd-step-label">${esc(label)}</span><code>${esc(cmd)}</code></div>
    <button type="button" class="copy-btn" data-copy="${esc(cmd)}" aria-label="Copy ${esc(label)}">COPY</button></div>`;
}

async function copyCommandText(button) {
  try {
    await navigator.clipboard.writeText(button.dataset.copy);
    button.textContent = "COPIED";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(button.parentElement.querySelector("code"));
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    button.textContent = "SELECTED";
  }
  setTimeout(() => { button.textContent = "COPY"; }, 1600);
}


// Formatting only. Ranking, filtering, floors and recommendations belong to the planner.
function band(point, key = "tok_s") {
  const value = point?.[key], width = point?.band_pct;
  if (!Number.isFinite(value) || value <= 0 || !Number.isFinite(width) || width < 0) return "—";
  const lo = Math.max(1, Math.floor(value * (1 - width / 100)));
  const hi = Math.max(lo + 1, Math.ceil(value * (1 + width / 100)));
  return `<span class="band">${number(lo)}–${number(hi)}</span> <small>±${fmtNum(width, 1)}%</small>`;
}

function rates(row) {
  const p = row.predicted_benchmark, c1 = p?.decode_c1;
  const cold = n => band(p?.prefill?.find(point => point.prompt_tokens === n), "cold_tok_s");
  return [
    ["C=1 base", band(c1?.base)], ["C=1 drafted", band(c1?.speculative)],
    ["C=4 total", band(p?.decode_batch?.["4"])], ["C=8 total", band(p?.decode_batch?.["8"])],
    ["8,192 cold", cold(8192)], ["32,768 cold", cold(32768)],
  ];
}

function renderComparison(result, focus, local = false) {
  const decision = result.plan_decision;
  const ranked = decision?.ranked_ids ?? [];
  const rows = resultRows(result).filter(r => r.fits === true);
  if (!rows.length) return "";
  // Show the producer's explicit ordering. Preserve CLI order for every unranked row.
  const byId = new Map(rows.map(row => [rowId(row), row]));
  const ordered = [...ranked.map(id => byId.get(id)).filter(Boolean), ...rows.filter(r => !ranked.includes(rowId(r)))];
  const lines = ordered.map(r => {
    const id = rowId(r), rank = ranked.indexOf(id);
    const meta = local ? null : DATA.modelBySlug.get(r.model);
    const label = text(r.name ?? r.model ?? id);
    const chosen = id === (decision ? decision.selected_id : rowId(result.selected));
    const pick = local ? label : `<button type="button" data-select-fabric="${esc(id)}" aria-pressed="${id === focus}">${label}</button>`;
    const tag = decision?.rejections?.[id];
    const rankLabel = rank < 0 ? (tag ? "Excluded" : decision ? "Unranked" : "—") : `#${rank + 1}`;
    const values = rates(r).map(([label, range], i) =>
      `<td data-axis="${label}" class="${i >= 4 ? "pf" : "dc"}">${range}</td>`).join("");
    return `<tr class="${id === focus ? "focused" : ""}">
      <th scope="row">${pick}<small>${text(r.quant ?? meta?.quant)} · ${reason(r.quality_tier)} · ${reason(r.predicted_benchmark?.calibration_tier)}</small></th>
      <td data-axis="CLI rank">${rankLabel}${chosen ? '<strong class="chosen">Selected</strong>' : ""}${tag ? `<small>${reason(tag)}</small>` : ""}</td>
      <td data-axis="Placement">${splitLabel(r.split)}<small>${number(r.split?.slots)} slots · ${number(r.split?.context_tokens)} ctx</small></td>
      ${values}</tr>`;
  }).join("");
  return `<div class="ph"><h2>Plans that fit <small>${rows.length} candidates · projected tok/s · cold prompts in tokens</small></h2>
    <span class="tier-badge tier-physics">PROJECTED</span></div>
    <div class="compare">${table("Candidate plans", ["Model · quant · tier", "CLI rank", "Placement", ...rates(rows[0]).map(r => r[0])], lines)}</div>`;
}

function exclusions(result) {
  const d = result.plan_decision;
  const rejected = d?.rejections ?? {};
  const rows = resultRows(result).filter(row => row.fits !== true);
  const items = rows.map(r => `<article class="infeasible-card">
    <div class="infeasible-head"><b>${text(r.name ?? r.model)}</b><span class="infeasible-badge">${r.fits === false ? "NO FIT" : "UNKNOWN"}</span></div>
    <div class="infeasible-reason">${reason(rejected[rowId(r)] ?? r.reason)}</div>
    ${r.split ? `<div class="mono note">${splitLabel(r.split)} · GPU ${fmtNum(r.split.gpu_total_gib)} GiB · Mac ${fmtNum(r.split.mac_total_gib)} GiB</div>` : ""}
  </article>`).join("");
  const other = Object.entries(rejected).filter(([id]) => !rows.some(r => rowId(r) === id));
  const near = d?.near_misses ?? result.near_misses;
  const unranked = d?.unranked ?? result.unranked;
  return `${items ? `<div class="group-header"><h3>Outside the fit limits · ${rows.length}</h3></div>
    <div class="infeasible-list">${items}</div>` : ""}
    ${other.length ? kv(other.map(([id, why]) => [id, reason(why)])) : ""}
    ${unranked?.length ? details("Unranked candidates", unranked) : ""}
    ${near?.length ? details("Near misses and thresholds", near) : ""}
    ${result.staleness_warnings?.length ? details("Staleness warnings", result.staleness_warnings) : ""}`;
}

function memory(kind, label, used, cap) {
  const valid = Number.isFinite(used) && used >= 0 && Number.isFinite(cap) && cap > 0;
  const width = valid ? Math.min(100, used / cap * 100) : 0;
  return `<div class="mem-row"><div class="mem-meta"><span>${label}</span>
    <span>${fmtNum(used, 2)} / ${fmtNum(cap, 2)} GiB</span></div>
    ${valid ? `<div class="mem-track"><div class="mem-fill hatched-${kind}" style="width:${width}%"></div></div>` : ""}</div>`;
}

function evidenceFor(row, decision) {
  // Evidence is joined per metric by the planner. A compatible preset alone
  // cannot establish that a particular workload was measured.
  const related = [...DATA.receiptById.values()].filter(rec => rec.model_slug === row.model &&
    rec.mode === (row.execution_topology ?? "hybrid").replace(/^split$/, "hybrid"));
  const axes = row.metric_evidence ?? row.evidence ?? decision?.evidence?.[rowId(row)];
  const link = rec => `<a href="#receipts?model=${encodeURIComponent(rec.model_slug)}&amp;q=${encodeURIComponent(rec.id)}">${text(rec.title)}</a>`;
  const rows = Object.entries(axes ?? {}).map(([key, item]) => {
    const rec = related.find(r => r.id === item?.receipt_id);
    const source = item?.source;
    const rate = item?.tok_s ?? item?.value;
    let value = "—", provenance = reason(source);
    if (source === "projected") {
      value = band({ tok_s: rate, band_pct: item.band_pct });
    } else if (source === "measured" || source === "sim") {
      const expected = source === "sim" ? "verified_sim" : "verified_native";
      if (rec?.trust_tier === expected) {
        value = fmtNum(rate, 2);
        provenance = `${badge(rec.trust_tier)} ${link(rec)}`;
      } else {
        provenance = "Unverified measurement";
      }
    }
    return `<tr><th scope="row">${reason(key)}</th><td>${value}</td>
      <td>${provenance}<small>${text(item?.metric_path ?? item?.basis)}</small></td></tr>`;
  }).join("");
  return `<div class="evidence"><h3>Workload evidence</h3>
    ${rows ? table("Planner evidence", ["Metric", "tok/s", "Source and basis"], rows) + details("Metric paths and guards", axes) :
      '<p class="note">Exact workload evidence unavailable. Predictions retain their own uncertainty bands.</p>'}
    ${related.length ? `<div class="note">Related runs for this model may use different hardware, caps or workloads.</div>
      ${related.map(rec => `<div class="related">${badge(rec.trust_tier)} ${link(rec)}</div>`).join("")}` : ""}
  </div>`;
}

function focusedPlan(row, decision) {
  if (!row) return "";
  const h = row.hardware ?? {}, s = row.split ?? {};
  return `<article class="panel focused-plan">
    <div><div class="ph"><h2>${text(row.name ?? row.model)} <small>In focus</small></h2></div>
      <div class="summary-hw">${chip(splitLabel(s))}${chip(reason(row.quality_tier))}${chip(row.memory_basis ? `Memory · ${reason(row.memory_basis)}` : reason(row.predicted_benchmark?.calibration_tier))}</div>
      <div class="fit-block">
        ${h.gpus ? memory("gpu", "GPU total / usable", s.gpu_total_gib, h.usable_vram_gib) : ""}
        ${h.mac_count ? memory("mac", "Per Mac / wired cap", s.mac_total_gib, h.mac_wired_cap_gib) : ""}
      </div>
      ${kv([["Context", number(s.context_tokens)], ["Slots", number(s.slots)], ["KV pool", number(s.kv_pool_tokens)],
        ["KV mode", reason(s.kv_budget_mode)], ["Wire", text(row.wire_format)], ["Offload", reason(s.engram_offload ?? s.ple_offload)],
        ["Bytes per remote layer", number(s.wire_bytes_per_layer_per_token)], ["Bytes per token", number(s.wire_bytes_per_token)]])}
      ${s.engram_note ? `<p class="note">${text(s.engram_note)}</p>` : ""}
    </div>${evidenceFor(row, decision)}
  </article>`;
}


function frontierPlot(points, xLabel, yLabel) {
  if (!points.length) return '<p class="note">No eligible points.</p>';
  const maxX = Math.max(...points.map(p => p.x)), maxY = Math.max(...points.map(p => p.y));
  const x = v => 64 + (maxX ? v / maxX * 524 : 0);
  const y = v => 222 - (maxY ? v / maxY * 194 : 0);
  return `<svg class="frontier" viewBox="0 0 638 282" role="img" aria-label="${esc(xLabel)} and ${esc(yLabel)}. Values follow in the table.">
    <path d="M64 28V222H588" fill="none" stroke="var(--line-2)"/>
    <text x="12" y="16">${esc(yLabel)}</text>
    <text x="326" y="274" text-anchor="middle">${esc(xLabel)}</text>
    ${[0, .5, 1].map(f => `<path d="M64 ${y(f * maxY)}H588" stroke="var(--grid)"/>
      <text x="52" y="${y(f * maxY) + 4}" text-anchor="end">${fmtNum(f * maxY)}</text>
      <text x="${x(f * maxX)}" y="246" text-anchor="middle">${fmtNum(f * maxX, maxX < 1 ? 4 : 1)}</text>`).join("")}
    ${points.map(({ id, x: vx, y: vy, frontier }, i) => `<g transform="translate(${x(vx)} ${y(vy)})">
      <title>${text(id)} · ${frontier ? "Frontier" : "Other"}</title>
      <circle r="6" stroke="var(--cyan)" stroke-width="2" fill="${frontier ? "var(--cyan)" : "var(--screen)"}"/>
      <text x="9" y="-6">${i + 1}</text></g>`).join("")}
  </svg>`;
}

function reports(result) {
  const { fidelity_pareto: f, pareto: iq, finalist_deck: deck, quality_tiers: tiers } = result;
  const blocks = [];
  if (tiers?.length) {
    blocks.push(`<details><summary>Sibling quantizations by family</summary>
      ${tiers.map(t => table(t.family, ["Model", "Quant", "Quality", "K", "C=1 projected tok/s"],
        t.siblings.map(r => `<tr><td>${text(r.model)}</td><td>${text(r.quant)}</td><td>${reason(r.quality_tier)}</td><td>${number(r.local_layers)}</td>
          <td>${band({tok_s: r.predicted_c1_tok_s, band_pct: r.predicted_c1_band_pct})}</td></tr>`).join(""))).join("")}
    </details>`);
  }
  if (iq) {
    const points = iq.ranked_candidates.map(r => ({ id: r.model_id, x: r.active_c1_tok_s, y: r.effective_iq,
      frontier: iq.frontier.some(p => p.model_id === r.model_id) }));
    blocks.push(`<article><h3>Local intelligence and speed</h3>
      ${kv([["Domain", text(iq.iq_domain)], ["Workload", text(iq.workload_profile)], ["Speed floor", reason(iq.floor_mode)],
        ...Object.entries(iq.picks).map(([k, r]) => [k.replaceAll("_", " "), text(r.model_id)])])}
      ${frontierPlot(points, "Active C=1 · projected tok/s", "Effective IQ")}
      ${table("Planner utility order", ["#", "Candidate", "Effective IQ", "C=1 projection", "Utility", "Frontier"],
        iq.ranked_candidates.map((r, i) => `<tr><td>${i + 1}</td><td>${text(r.model_id)}</td><td>${fmtNum(r.effective_iq, 2)}</td>
          <td>${band({tok_s: r.active_c1_tok_s, band_pct: r.active_c1_band_pct})}</td><td>${fmtNum(r.u_balanced_iq, 4)}</td>
          <td>${points[i].frontier ? "Yes" : "No"}</td></tr>`).join(""))}
      ${details("IQ frontier, floors, stale and unranked entries", iq)}</article>`);
  }
  if (f) {
    const points = f.points.map(p => ({ id: p.id, x: p.kl, y: p.speed, frontier: f.frontier.includes(p.id) }));
    blocks.push(`<article><h3>Speed and fidelity · ${reason(f.speed_metric)}</h3>
      <p class="note">Filled points mark the supplied frontier. Lower coarsened KL is better. The extremes describe this panel only.</p>
      ${kv([["Base", text(f.base_slug)], ["Noise floor", text(f.floor_slug)], ["Fastest", text(f.fastest)],
        ["Highest fidelity", text(f.highest_fidelity)], ["Conclusion", reason(f.conclusion)], ["Recommendation", text(f.recommendation)]])}
      ${frontierPlot(points, "Coarsened KL lower bound · nats", "Speed · tok/s")}
      ${table("Fidelity points", ["#", "ID", "KL lower bound", "Speed · tok/s", "Source", "Standing"],
        f.points.map((p, i) => `<tr><td>${i + 1}</td><td>${text(p.id)}</td><td>${fmtNum(p.kl, 6)}</td>
          <td>${p.band_pct != null ? band(p, "speed") : fmtNum(p.speed, 2)}</td><td>${text(p.source)} · ${reason(p.basis)}<small>${text(p.receipt_id)}</small></td>
          <td>${points[i].frontier ? "Frontier" : f.dominated.includes(p.id) ? "Dominated" : "—"}</td></tr>`).join(""))}
      ${kv(Object.entries(f.excluded).map(([id, why]) => [id, reason(why)]))}
      ${details("Fidelity report, guards and reference", f)}</article>`);
  }
  if (deck) blocks.push(`<article><h3>Finalists · ${reason(deck.status)}</h3>
    ${kv([["Conclusion", reason(deck.conclusion)], ["Recommendation", text(deck.recommendation)]])}
    ${details("Finalist comparisons and reference checks", deck)}</article>`);
  return blocks.join("");
}

function summary(payload, result) {
  const d = result.plan_decision;
  const selected = d ? d.selected_id : rowId(result.selected);
  const basis = d ? `${reason(d.basis)} · ${reason(d.recommendation)}` : "Ranking and decision basis unavailable";
  return `<div class="choice"><span class="lab">CLI selection</span>
    <strong>${text(selected)}</strong><span class="note">${basis}</span></div>
    ${!payload.ok ? `<div class="typed-error"><b>${text(payload.code)}</b> ${text(payload.message)} <span>${text(payload.fix)}</span></div>` : ""}`;
}

const PRIVATE_LIMIT = 2 * 1024 * 1024;
export function parsePrivatePlan(raw, release) {
  check(typeof raw === "string" && raw.length <= PRIVATE_LIMIT, "Plan is too large");
  const input = JSON.parse(raw);
  // JSON.parse alone accepts duplicate keys, including escaped copies of "release".
  const stack = [];
  for (const [token] of raw.matchAll(/[{}]|"(?:[^"\\]|\\.)*"\s*:?/g)) {
    if (token === "{") stack.push(new Set());
    else if (token === "}") stack.pop();
    else if (token.endsWith(":")) {
      const key = JSON.parse(token.slice(0, -1)), keys = stack[stack.length - 1];
      check(!keys.has(key));
      keys.add(key);
    }
    check(stack.length <= 48);
  }
  let synth = false, budget = 80000;
  function visit(value, depth) {
    check(depth <= 48 && --budget >= 0 && (typeof value !== "number" || Number.isFinite(value)));
    if (typeof value === "string") {
      check(!/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f\u202a-\u202e\u2066-\u2069]/u.test(value));
      if (value.includes("SYNTH_")) synth = true;
    }
    if (!value || typeof value !== "object") return;
    if (value.synthetic === true) synth = true;
    for (const [k, v] of Object.entries(value)) {
      check(safeKey(k));
      visit(v, depth + 1);
    }
  }
  visit(input, 0);
  check(isRecord(input));
  const payload = input.payload ?? input;
  const result = validatePlan(payload);
  const versions = [input.release, payload.release, result.plan_decision?.release].filter(v => v != null);
  check(versions.length && versions.every(v => v === release), "Missing or mismatched release");
  return { payload, result, synth };
}

let importVersion = 0;
async function readPrivatePlan(file) {
  const version = ++importVersion;
  $("import-results").replaceChildren();
  $("plan-file").value = "";
  $("import-status").textContent = "";
  if (!file) return;
  try {
    check(file.size <= PRIVATE_LIMIT);
    const raw = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
    if (version !== importVersion) return;
    const { payload, result, synth } = parsePrivatePlan(raw, DATA.predictions.release);
    const label = synth ? "SYNTH · test data" : "LOCAL · unverified input";
    $("import-results").innerHTML = `<strong class="tier-badge tier-sim">${label}</strong>
      ${summary(payload, result)}${renderComparison(result, null, true)}${reports(result)}${exclusions(result)}
      ${details("Local decision", result.plan_decision)}`;
    $("import-status").textContent = `${label} · Visible only in this tab`;
  } catch {
    // Parser exceptions may contain fragments of private input.
    $("import-status").textContent = "Could not read this plan. Check the release, schema, size and UTF-8 encoding.";
  }
}


function populatePlannerSelectors() {
  const p = DATA.predictions;
  const preset = state.mode === "preset", hybrid = state.mode === "hybrid";
  const choices = (name, key, items) => {
    const element = $("sel-" + name);
    element.innerHTML = items.map(i => `<option value="${esc(i.id)}">${esc(i.label)}</option>`).join("");
    const active = items.find(i => i.id === state[key]) ?? items[0];
    state[key] = active?.id;
    element.value = state[key] ?? "";
    return active;
  };
  const gpu = choices("gpu", "gpu", p.gpu_profiles.filter(g => state.mode !== "standalone_gpu" || g.standalone));
  const mac = choices("mac", "mac", p.mac_profiles.map(m => ({ ...m, label: `${m.label} · ${m.wired_cap_gib} GiB cap` })));
  $("sel-mac-count").options[1].disabled = !mac.supports_ep2;
  if (!mac.supports_ep2) state.macCount = 1;
  $("sel-mac-count").value = String(state.macCount);
  const link = choices("link", "link", p.link_profiles.filter(l => !l.ep2_only || state.macCount === 2));
  const labels = { c1: "C=1 decode", prefill: "Cold prefill", context: "Context", batch: "Batch", balanced: "Balanced" };
  if (!p.goals.includes(state.goal)) state.goal = "balanced";
  choices("goal", "goal", p.goals.map(id => ({ id, label: labels[id] ?? id })));
  const profile = choices("preset", "preset", p.preset_profiles.map(r => ({ ...r, id: r.name, label: r.name })));
  $("mode-preset").disabled = !profile;
  $("planner-controls").classList.toggle("single", !hybrid);
  $("field-gpu").hidden = preset || state.mode === "standalone_mac";
  $("field-mac").hidden = preset || state.mode === "standalone_gpu";
  $("field-preset").hidden = !preset;
  for (const id of ["field-goal", "field-link", "field-mac-count", "quick-rigs"]) $(id).hidden = !hybrid;
  for (const b of document.querySelectorAll("[data-mode]")) b.setAttribute("aria-pressed", String(b.dataset.mode === state.mode));
  return { gpu, mac, link, profile };
}

function showFabric(key, diagram, animate) {
  const target = $(key + "-fabric-stage");
  const listing = $(key + "-layer-list");
  $(key + "-fabric-animate").disabled = !diagram || REDUCED_MOTION;
  if (!diagram) {
    target.textContent = "Topology unavailable for this placement.";
    listing.replaceChildren();
    return null;
  }
  const { topo, opts } = diagram;
  const rows = topo.placement.layers.map(l => `<tr><th scope="row">L${l.layer}</th>
    <td>${l.local_complete ? "Local" : "Remote experts"}</td><td>${text(l.attention_node)}</td>
    <td>${Object.entries(l.experts).map(([id, e]) => `${text(id)} × ${number(e)}`).join(" · ") || "No routed experts"}</td></tr>`).join("");
  listing.innerHTML = `<details><summary>${text(topo.placement.summary)} · layer table</summary>
    ${table("Layer ownership", ["Layer", "Placement", "Attention", "Expert owner and count"], rows)}</details>`;
  const control = mountFabricDiagram(target, topo, opts, { animate });
  // The companion table exposes every layer without hundreds of repeated tab stops.
  for (const el of target.querySelectorAll("svg [tabindex]")) el.setAttribute("tabindex", "-1");
  return control;
}

function plannerFabric(rows, row, profiles) {
  plannerFabricCtrl?.destroy();
  plannerFabricCtrl = null;
  $("planner-fabric-panel").hidden = !row;
  if (!row) return;
  const model = DATA.modelBySlug.get(row.model), preset = state.mode === "preset";
  let { gpu, mac, link } = profiles;
  if (preset) {
    const topology = row.hardware?.link_topology;
    const profile = DATA.predictions.link_profiles.find(l => l.link_topology === topology);
    // Several physical links use the same CLI topology name. No inferred RTT or SKU.
    link = profile && { link_topology: topology, striped: profile.striped, short_label: topology };
    gpu = mac = null;
  }
  $("planner-fabric-models").innerHTML = rows.map(r => `<button type="button" class="fabric-pill"
    data-select-fabric="${esc(rowId(r))}" aria-pressed="${rowId(r) === rowId(row)}">
      ${text(r.model)} <span class="pill-k">${splitLabel(r.split)}</span></button>`).join("");
  $("planner-fabric-sub").textContent = `${row.model} · hover a layer or open the layer table`;
  const diagram = buildTopologyForPlan({ mode: preset ? "hybrid" : state.mode, gpuProf: gpu, macProf: mac, linkProf: link, row, model });
  plannerFabricCtrl = showFabric("planner", diagram, state.fabricAnimate);
}

function planCommands(argv, row) {
  const cmd = "./hybridafd " + argv.join(" ");
  const commands = row?.commands ? Object.entries(row.commands) : [];
  $("plan-replay").innerHTML = `<h3>Reproduce this request offline</h3>${command("CLI plan", cmd)}
    ${commands.length ? `<details class="cmd-details">
      <summary>Setup commands for ${text(row.model)}</summary>
      <p class="note">Review memory limits, paths, authentication and local prerequisites before running any command.</p>
      <div class="cmd-list">${commands.map(([key, value]) => command(key.replaceAll("_", " "), value)).join("")}</div>
    </details>` : ""}`;
  const examples = [];
  const hardware = state.mode === "hybrid" ? cmd.split(" --goal ")[0] :
    "./hybridafd plan --model auto --vram 32 --mac-ram 96";
  examples.push(["Hybrid · quality and workload floors", hardware + " --goal balanced --all-quants --min-quality tier_b --min-ctx 32768 --min-tok-s 20 --json"]);
  examples.push(["Local IQ registry", hardware + " --goal pareto --intelligence-file ./intelligence.json --floor-mode lower_band --json"]);
  const opts = DATA.predictions.report_options;
  if (opts.includes("fidelity_report") && opts.includes("speed_metric")) {
    for (const metric of ["c1_tok_s", "c8_agg_tok_s", "prefill_32k_tok_s"]) {
      examples.push(["Fidelity · " + metric, hardware + ` --fidelity-report ./report.json --speed-metric ${metric} --json`]);
    }
  }
  if (opts.includes("finalists")) examples.push(["Finalists", hardware + " --finalists ./deck.json --json"]);
  $("plan-examples").innerHTML = examples.map(([label, value]) => command(label, value)).join("");
}

function renderPlanner() {
  const p = DATA.predictions, profiles = populatePlannerSelectors();
  const hybrid = state.mode === "hybrid", preset = state.mode === "preset";
  const key = hybrid ? [state.gpu, state.mac, state.macCount, state.link].join("|") :
    state.mode === "standalone_gpu" ? "gpu|" + state.gpu : "mac|" + state.mac;
  const ref = preset ? p.presets[state.preset]?.balanced :
    hybrid ? p.hybrid[key]?.[state.goal] : p.standalone[key]?.balanced;
  if (!ref) {
    $("planner-summary-bar").textContent = "This request is unavailable in the current grid.";
    for (const id of ["comparison", "plan-detail", "planner-exclusions", "plan-replay", "plan-examples"]) $(id).replaceChildren();
    plannerFabric([], null);
    return;
  }
  const { argv, payload } = decodePlan(p.tables, ref);
  check(Array.isArray(argv) && argv[0] === "plan" && argv.every(v => typeof v === "string" && /^[\w.-]+$/.test(v)));
  const result = validatePlan(payload), decision = result.plan_decision;
  const rows = resultRows(result).filter(r => r.fits === true);
  const selected = decision ? decision.selected_id : rowId(result.selected);
  const focus = rows.find(r => rowId(r) === state.fabricModel) ?? rows.find(r => rowId(r) === selected);
  state.fabricModel = rowId(focus) ?? null;
  const info = preset ? text(profiles.profile.description) : [
    state.mode !== "standalone_mac" ? chip(`<i class="hw-dot gpu"></i>${text(profiles.gpu.short_label)}`) : "",
    state.mode !== "standalone_gpu" ? chip(`<i class="hw-dot mac"></i>${hybrid ? state.macCount : 1}× ${text(profiles.mac.short_label)}`) : "",
    hybrid ? chip(`<i class="hw-dot link"></i>${text(profiles.link.short_label)}`) : "",
  ].join("");
  $("planner-summary-bar").innerHTML = `${summary(payload, result)}<div class="summary-hw">${info}</div>`;
  const comparison = renderComparison(result, rowId(focus)) + reports(result) + details("CLI decision", decision);
  $("comparison").hidden = !comparison;
  $("comparison").innerHTML = comparison;
  $("plan-detail").innerHTML = focusedPlan(focus, decision);
  $("planner-exclusions").innerHTML = exclusions(result);
  plannerFabric(rows, focus, profiles);
  planCommands(argv, focus);
  syncHash();
}


function simulation(rec) {
  if (rec.trust_tier !== "verified_sim") return "";
  const sim = rec.sim;
  const caps = sim?.node_caps?.length ? sim.node_caps : [sim];
  return `<div class="sim-callout"><strong>SIM · physical host and effective cap</strong>
    ${caps.map(n => `<div>${text(n?.host_device)} → ${text(n?.target)} · ${fmtNum(n?.cap_gib, 2)} GiB</div>`).join("")}
    ${sim?.caveat ? `<details><summary>Cap details</summary>${text(sim.caveat)}</details>` : ""}</div>`;
}

function speedup(effect) {
  if (!Number.isFinite(effect?.speedup)) return "—";
  return `<span class="${effect.speedup < 1 ? "band-miss" : ""}">${fmtNum(effect.speedup, 2)}×</span>
    <small>${fmtNum(effect.drafted_tok_s)} / ${fmtNum(effect.undrafted_tok_s)} · ${text(effect.control)}</small>`;
}

function renderReceiptCardHtml(rec) {
  const { hardware: h, metrics: m } = rec;
  const style = rec.trust_tier === "verified_native" ? "native" : rec.trust_tier === "verified_sim" ? "sim" : "unknown";
  const kpi = (label, rate, color = "") => `<div class="kpi-cell ${color}">
    <div class="klab">${label}</div><div class="kval">${fmtNum(rate)}</div><div class="ksub">tok/s</div></div>`;
  const batchRows = [{ c: 1, agg_method: "pooled", agg_tok_s: m.c1_active_tok_s }, ...m.concurrency];
  // Headline the actual window. A nominal 32K test is rarely exactly 32,768 tokens.
  const cold = m.prefill.find(p => p.prompt_tokens === 32768) ?? m.prefill.find(p => p.window === "32k");
  const optional = m.draft_effect.optional;
  const nodes = h.nodes?.map(n => [n.label ?? n.id, `${fmtNum(n.used_gib, 2)} / ${fmtNum(n.mem_limit_gib, 2)} GiB`]) ?? [
    h.gpus ? ["GPU", `${fmtNum(m.gpu_peak_gib, 2)} / ${fmtNum(m.gpu_limit_gib, 2)} GiB`] :
      ["Mac", `${fmtNum(m.mac_peak_gib, 2)} / ${fmtNum(m.mac_limit_gib, 2)} GiB`],
  ];
  return `<article class="receipt-card card-tier-${style}">
    <div class="card-top"><div class="card-title-group">
      <h4 class="card-title">${text(rec.model_name)}</h4>
      <div class="card-sub">${text(rec.title)}</div></div>${badge(rec.trust_tier)}</div>
    <div class="summary-hw">${chip(text(rec.quant))}${chip(rec.mode === "hybrid" ? splitLabel(h) : reason(rec.mode))}
      ${chip(`${number(h.slots)} slots · ${number(h.max_context)} ctx`)}</div>
    ${simulation(rec)}
    <div class="kpi-row">
      ${kpi("C=1 active", m.c1_active_tok_s)}
      ${kpi("C=8 total", m.concurrency.find(r => r.c === 8)?.agg_tok_s)}
      ${kpi(`${number(cold?.prompt_tokens)} cold`, cold?.cold_tok_s, "pf")}
    </div>
    <div class="note">Completion budget · ${text(rec.prompt_set_epoch)} · ${text(h.drafter_name)}</div>
    ${table("Throughput and net effect of drafting", ["C", "Method", "tok/s", "Per user", "Draft / off"],
      batchRows.map(c => `<tr><th scope="row">${number(c.c)}</th><td>${text(c.agg_method)}</td>
        <td>${fmtNum(c.agg_tok_s)}</td><td>${fmtNum(c.per_user_tok_s)}</td>
        <td>${speedup(m.draft_effect.primary?.[c.c])}</td></tr>`).join(""))}
    <div class="note">A ratio requires matching requests, slots and concurrency with an undrafted control.</div>
    ${m.prefill.length ? table("Measured prompt windows", ["Prompt tokens", "Cold tok/s", "Warm TTFT (s)"],
      m.prefill.map(p => `<tr><th scope="row">${number(p.prompt_tokens)}</th><td>${fmtNum(p.cold_tok_s)}</td>
        <td>${fmtNum(p.warm_ttft_s, 3)}</td></tr>`).join("")) : ""}
    <div><div class="lab">Peak / cap</div>${kv(nodes)}</div>
    ${kv([["System swap · MB", fmtNum(m.swap_used_mb, 2)], ["Swap change · MB", fmtNum(m.swap_delta_mb, 2)],
      ["Parity", text(rec.parity_status)], ["Offload", text(h.offload_mode)]])}
    <details><summary>Run identity, workloads and guards</summary>
      ${kv([["C=1 base", fmtNum(m.c1_base_tok_s)], ["C=1 DFlash2", fmtNum(m.c1_dflash2_tok_s)],
        ...Object.entries(m.c1_workloads).map(([k, v]) => [k + " · tok/s", fmtNum(v)]),
        ["Overflows", number(m.reserve_overflows)], ["Growth · bytes", number(m.max_mid_pass_growth_bytes)],
        ["Kernel", text(rec.kernel_fingerprint)], ["Numerics", text(rec.numerics_fingerprint)],
        ["Receipt", text(rec.id)], ["Date", text(rec.date)]])}
      ${optional ? kv(Object.entries(optional).map(([c, effect]) => ["Opt-in draft / off · C=" + c, speedup(effect)])) : ""}
      ${details("Hardware, links and placement", h)}
    </details>
    ${rec.card_svg ? `<button type="button" class="card-thumb-btn" data-open-card="${esc(rec.id)}" aria-label="Expand summary card for ${esc(rec.title)}">
      <img src="./${esc(rec.card_svg)}" alt="${esc(rec.model_name)} summary card" loading="lazy" /></button>` :
      rec.mode === "hybrid" ? '<p class="note">Summary card unavailable.</p>' : ""}
    <div class="card-links">
      <button type="button" class="tbtn" data-open-fabric="${esc(rec.id)}">FABRIC</button>
      <a class="tbtn" href="./${esc(rec.receipt_json)}" target="_blank" rel="noopener noreferrer">RECEIPT JSON</a>
    </div></article>`;
}

function renderReceipts() {
  if (!DATA.modelBySlug.has(state.recModel)) state.recModel = "all";
  $("rec-filter-model").value = state.recModel;
  $("rec-filter-tier").value = state.recTier;
  $("rec-filter-epoch").value = state.recEpoch;
  $("rec-filter-search").value = state.recSearch;
  const query = state.recSearch.toLowerCase().trim();
  const groups = [
    ["verified_native", "Native hybrid runs"], ["verified_sim", "SIM hybrid runs"],
    ["unverified", "Hybrid runs · native status unverified"], ["standalone", "Standalone baselines"],
  ];
  const matched = [...DATA.receiptById.values()].filter(rec => {
    const tier = rec.mode === "hybrid" ? rec.trust_tier : "standalone";
    const haystack = [rec.id, rec.title, rec.model_name, rec.model_slug, rec.quant, rec.sim?.host_device,
      splitLabel(rec.hardware), rec.hardware.link_topology, rec.hardware.link_label, rec.hardware.device].join(" ");
    return (state.recModel === "all" || state.recModel === rec.model_slug) &&
      (state.recTier === "all" || state.recTier === tier) &&
      (state.recEpoch === "all" || state.recEpoch === rec.prompt_set_epoch) && haystack.toLowerCase().includes(query);
  });
  $("receipt-count").textContent = `${matched.length} of ${DATA.receiptById.size} runs`;
  $("receipt-groups").innerHTML = groups.map(([key, title]) => {
    const rows = matched.filter(r => (r.mode === "hybrid" ? r.trust_tier : "standalone") === key);
    return rows.length ? `<section class="results-group"><div class="group-header"><h3>${title} · ${rows.length}</h3></div>
      <div class="receipt-cards-grid">${rows.map(renderReceiptCardHtml).join("")}</div></section>` : "";
  }).join("") || '<div class="empty-state">No matching runs. Clear the filters or try another model.</div>';
  syncHash();
}


const percent = n => Number.isFinite(n) ? fmtNum(n) + "%" : "—";
const measurement = p => `${fmtNum(p.measured, p.unit === "GiB" ? 2 : 1)} ${text(p.unit)}`;
const windowLabel = p => text(p.prompt_label ?? p.node_kind ?? p.unit);
const limits = p => `${fmtNum(p.disp_lo, p.unit === "GiB" ? 1 : 0)}–${fmtNum(p.disp_hi, p.unit === "GiB" ? 1 : 0)} ${text(p.unit)}`;
const bandCheck = p => p.inside_band ? '<span class="band-pass">Inside</span>' : '<span class="band-miss">Outside</span>';

function renderCalibrationInspector(p) {
  $("cal-inspector").innerHTML = !p ? "No point selected." : `
    <div class="card-top"><span class="lab">Run details</span>${badge(p.trust_tier)}</div>
    <b>${text(p.model_name)} · ${windowLabel(p)}</b><div class="note">${text(p.title)}</div>
    ${p.sim_summary ? `<div class="sim-callout">${text(p.sim_summary)}</div>` : ""}
    ${kv([["Projected", limits(p)], ["Measured", measurement(p)], ["Deviation / prediction", percent(p.rel_to_pred_pct)],
      ["Error / measured", percent(p.abs_err_pct)], ["Band ±" + percent(p.band_pct), bandCheck(p)]])}
    <a href="#receipts?model=${encodeURIComponent(p.model_slug)}&amp;q=${encodeURIComponent(p.receipt_id)}">Open this receipt →</a>`;
}

function calibrationPlot(points) {
  const max = Math.max(...points.map(p => Math.max(p.disp_hi, p.predicted, p.measured))) * 1.12;
  const sx = n => 66 + 608 * n / max;
  const sy = n => 338 - 302 * n / max;
  const unit = text(points[0].unit);
  return `<svg class="plot" viewBox="0 0 710 408" role="group" aria-label="Predicted and measured values. Select a point to inspect the receipt.">
    ${[0, .25, .5, .75, 1].map(f => {
      const n = f * max;
      return `<path d="M66 ${sy(n)}H674 M${sx(n)} 36V338" stroke="var(--grid)" fill="none"/>
        <text x="54" y="${sy(n) + 4}" text-anchor="end">${number(n)}</text>
        <text x="${sx(n)}" y="358" text-anchor="middle">${number(n)}</text>`;
    }).join("")}
    <text x="12" y="18">Measured · ${unit}</text><text x="370" y="386" text-anchor="middle">Predicted · ${unit}</text>
    <path d="M66 338L674 36" fill="none" stroke="var(--cyan)" stroke-dasharray="5 4"/>
    ${points.map((p, i) => {
      const x = sx(p.predicted), y = sy(p.measured);
      const sim = p.trust_tier === "verified_sim", native = p.trust_tier === "verified_native";
      const color = sim ? "var(--warn)" : native ? "var(--rtx-t)" : "var(--ink-2)";
      const label = `${p.title} · ${p.trust_tier} · ${p.measured} ${p.unit} · ${p.inside_band ? "inside" : "outside"}`;
      const glyph = sim ? '<path d="M0 -7L7 0L0 7L-7 0Z"/>' : native ? '<circle r="6"/>' : '<rect x="-6" y="-6" width="12" height="12"/>';
      return `<path d="M${x} ${sy(p.disp_lo)}V${sy(p.disp_hi)}" stroke="${color}" opacity=".62" stroke-width="2"/>
        <g class="scatter-pt" tabindex="0" role="button" aria-label="${esc(label)}" data-index="${i}"
          transform="translate(${x} ${y})" fill="${p.inside_band ? color : "var(--screen)"}" stroke="${color}" stroke-width="2">
          <title>${esc(label)}</title>${glyph}<circle r="12" fill="transparent" stroke="none"/></g>`;
    }).join("")}
  </svg><p class="note">● Native · ◆ SIM · ■ Unverified. Hollow points fall outside the band. Each bar shows that run’s predicted range.</p>`;
}

function renderCalibration() {
  syncHash();
  const cal = DATA.calibration, tier = cal.tiers[state.calTier];
  for (const b of document.querySelectorAll(".cal-tier-btn")) b.setAttribute("aria-pressed", String(b.dataset.calTier === state.calTier));
  for (const b of document.querySelectorAll(".cal-metric-btn")) b.setAttribute("aria-pressed", String(b.dataset.metric === state.calMetric));
  const target = $("cal-svg-wrap");
  const points = tier?.metrics[state.calMetric] ?? [];
  $("cal-table-sub").textContent = `${points.length} points · ${TIER_HUMAN[state.calTier]} · coverage uses unrounded bands`;
  const kpi = (label, value, hint) => `<div class="cal-kpi"><div class="lab">${label}</div>
    <div class="v">${value}</div><div class="d">${hint}</div></div>`;
  $("cal-kpi-strip").replaceChildren();
  if (tier) {
    const m = tier.summary[state.calMetric], all = tier.summary.overall;
    const fraction = (hit, n) => n ? `${number(hit)}/${number(n)}` : "—";
    const memory = state.calMetric === "memory_fit";
    $("cal-kpi-strip").innerHTML =
      kpi("Metric coverage", percent(m.coverage_pct), fraction(m.hits, m.count) + " inside band") +
      kpi("Overall coverage", percent(all.coverage_pct), "Native " + fraction(all.native_hits, all.native_count) +
        " · SIM " + fraction(all.sim_hits, all.sim_count) + " · Unverified " + fraction(all.unverified_hits, all.unverified_count)) +
      kpi(memory ? "Median error" : "Mean error", percent(memory ? m.medae_pct : m.mape_pct), "Absolute % of measured") +
      kpi("Calibrated runs", number(cal.receipt_count), text(TIER_HUMAN[state.calTier]));
  }
  if (!points.length) {
    target.textContent = tier ? "No points for this metric." : "No calibration manifest for this release.";
    $("cal-tbody").replaceChildren();
    renderCalibrationInspector(null);
    return;
  }
  target.innerHTML = calibrationPlot(points);
  $("cal-tbody").innerHTML = points.map((p, i) => `<tr>
    <td><button type="button" class="inspect" data-index="${i}">${text(p.title)} · ${windowLabel(p)}</button></td>
    <td>${text(p.model_name)}</td><td>${badge(p.trust_tier)}</td><td class="num">${limits(p)}<small>±${percent(p.band_pct)}</small></td>
    <td class="num">${measurement(p)}</td><td class="num">${percent(p.rel_to_pred_pct)}</td><td>${bandCheck(p)}</td></tr>`).join("");
  for (const el of $("view-calibration").querySelectorAll("[data-index]")) {
    const select = () => renderCalibrationInspector(points[Number(el.dataset.index)]);
    for (const event of ["click", "focus", "mouseenter"]) el.addEventListener(event, select);
    el.addEventListener("keydown", e => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(); }
    });
  }
  renderCalibrationInspector(points[0]);
}


function renderModalTab() {
  const rec = DATA.receiptById.get(state.modalReceiptId);
  if (!rec) return;
  const fabric = state.modalTab === "fabric" || !rec.card_svg;
  $("modal-tab-card").hidden = $("modal-svg-link").hidden = !rec.card_svg;
  $("modal-tab-card").setAttribute("aria-pressed", String(!fabric));
  $("modal-tab-fabric").setAttribute("aria-pressed", String(fabric));
  $("modal-fabric-animate").hidden = !fabric;
  $("modal-fabric-animate").setAttribute("aria-pressed", String(state.modalAnimate));
  $("modal-img").hidden = fabric;
  $("modal-fabric-wrap").hidden = !fabric;
  modalFabricCtrl?.destroy();
  modalFabricCtrl = null;
  if (fabric) {
    const model = DATA.modelBySlug.get(rec.model_slug);
    modalFabricCtrl = showFabric("modal", buildTopologyForReceipt({ rec, model }), state.modalAnimate);
  } else {
    $("modal-img").src = "./" + rec.card_svg;
    $("modal-img").alt = `${rec.model_name} · ${rec.title} · summary card`;
  }
}

function openCardModal(id, tab) {
  const rec = DATA.receiptById.get(id);
  if (!rec) return;
  state.modalReceiptId = id;
  state.modalTab = tab;
  state.modalAnimate = false;
  $("modal-title").textContent = `${rec.model_name} · ${rec.title}`;
  $("modal-sub").innerHTML = `${badge(rec.trust_tier)} ${text(rec.date)} · ${text(rec.prompt_set_epoch)} ·
    ${rec.mode === "hybrid" ? splitLabel(rec.hardware) : reason(rec.mode)}${simulation(rec)}`;
  $("modal-json-link").href = "./" + rec.receipt_json;
  if (rec.card_svg) $("modal-svg-link").href = "./" + rec.card_svg;
  else $("modal-svg-link").removeAttribute("href");
  $("card-modal").append($("tip"));
  renderModalTab();
  $("card-modal").showModal();
  $("modal-close").focus();
}

function closeCardModal() {
  $("card-modal").close();
}

function bindGlobalEvents() {
  const tabs = [...document.querySelectorAll(".nav-tab")];
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => setView(tab.dataset.view));
    tab.addEventListener("keydown", e => {
      const next = { ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: tabs.length - 1 };
      if (!has(next, e.key)) return;
      e.preventDefault();
      const target = tabs[(next[e.key] + tabs.length) % tabs.length];
      target.focus();
      setView(target.dataset.view);
    });
  });
  const update = values => {
    Object.assign(state, values, { fabricModel: null });
    renderPlanner();
  };
  for (const b of document.querySelectorAll("[data-mode]")) b.addEventListener("click", () => update({ mode: b.dataset.mode }));
  for (const [id, k] of Object.entries({ gpu: "gpu", mac: "mac", "mac-count": "macCount", link: "link", goal: "goal", preset: "preset" })) {
    $("sel-" + id).addEventListener("change", e => update({ [k]: k === "macCount" ? Number(e.target.value) : e.target.value }));
  }
  $("quick-rig-list").innerHTML = QUICK_RIGS.map((r, i) =>
    `<button type="button" class="quick-btn" data-quick="${i}">${esc(r.label)}</button>`).join("");
  $("quick-rig-list").addEventListener("click", e => {
    const queue = e.target.closest("[data-quick]");
    if (queue) update(QUICK_RIGS[Number(queue.dataset.quick)]);
  });
  $("plan-file").addEventListener("change", e => readPrivatePlan(e.target.files[0]));
  $("clear-import").addEventListener("click", () => readPrivatePlan(null));
  for (const [field, key] of Object.entries({ model: "recModel", tier: "recTier", epoch: "recEpoch", search: "recSearch" })) {
    $("rec-filter-" + field).addEventListener(field === "search" ? "input" : "change", e => {
      state[key] = e.target.value;
      renderReceipts();
    });
  }
  for (const b of document.querySelectorAll(".cal-tier-btn")) {
    b.addEventListener("click", () => { state.calTier = b.dataset.calTier; renderCalibration(); });
  }
  for (const b of document.querySelectorAll(".cal-metric-btn")) {
    b.addEventListener("click", () => { state.calMetric = b.dataset.metric; renderCalibration(); });
  }
  document.addEventListener("click", e => {
    const b = e.target.closest("button");
    if (!b) return;
    const a = b.dataset;
    if (a.copy) copyCommandText(b);
    if (a.openCard) openCardModal(a.openCard, "card");
    if (a.openFabric) openCardModal(a.openFabric, "fabric");
    if (a.selectFabric) {
      const container = b.classList.contains("fabric-pill") ? $("planner-fabric-models") : $("comparison");
      state.fabricModel = a.selectFabric;
      renderPlanner();
      const current = [...container.querySelectorAll("[data-select-fabric]")].find(el => el.dataset.selectFabric === state.fabricModel);
      current?.focus({ preventScroll: true });
      $("plan-detail").scrollIntoView({ block: "nearest" });
    }
  });
  for (const key of ["planner", "modal"]) {
    const b = $(key + "-fabric-animate");
    if (REDUCED_MOTION) b.title = "Disabled by reduced motion preference";
    b.addEventListener("click", () => {
      if (REDUCED_MOTION) return;
      const prop = key === "planner" ? "fabricAnimate" : "modalAnimate";
      state[prop] = !state[prop];
      b.setAttribute("aria-pressed", String(state[prop]));
      (key === "planner" ? plannerFabricCtrl : modalFabricCtrl)?.setAnimate(state[prop]);
    });
  }
  for (const b of document.querySelectorAll("[data-modal-tab]")) b.addEventListener("click", () => {
    state.modalTab = b.dataset.modalTab;
    renderModalTab();
  });
  $("modal-close").addEventListener("click", closeCardModal);
  $("card-modal").addEventListener("click", e => { if (e.target === $("card-modal")) closeCardModal(); });
  $("card-modal").addEventListener("close", () => {
    modalFabricCtrl?.destroy();
    modalFabricCtrl = null;
    state.modalReceiptId = null;
    $("modal-img").removeAttribute("src");
    $("modal-fabric-stage").replaceChildren();
    document.body.append($("tip"));
  });
  window.addEventListener("hashchange", () => {
    if (location.hash === "#main") return;
    parseHash();
    setView(state.view);
  });
}

async function boot() {
  initTheme();
  parseHash();
  try {
    const responses = await Promise.all([
      fetch("./data/receipts.json"),
      fetch("./data/predictions.json"),
      fetch("./data/calibration.json"),
    ]);
    check(responses.every(r => r.ok && !r.redirected), "Missing static data");
    const [receipts, predictions, calibration] = await Promise.all(responses.map(r => r.json()));
    validateRelease(receipts, predictions, calibration);
    predictions.tables = hydratePlanTables(await restorePlanDigests(predictions.tables));
    Object.assign(DATA, { receipts, predictions, calibration });
    for (const model of predictions.models) DATA.modelBySlug.set(model.slug, model);
    for (const r of [...receipts.hybrid_receipts, ...receipts.standalone_baselines]) DATA.receiptById.set(r.id, r);
    $("hdr-version").textContent = "v" + predictions.release;
    $("hdr-priors").textContent = "physics " + predictions.priors_version;
    $("ftr-meta").textContent = `v${predictions.release} · physics ${predictions.priors_version} · ${predictions.source_sha256.slice(0, 12)}`;
    $("import-envelope").textContent = `{"release":"${predictions.release}","payload":…}`;
    $("count-receipts").textContent = String(DATA.receiptById.size);
    $("count-calibration").textContent = percent(calibration.tiers.sku_only?.summary.overall.coverage_pct);
    $("rec-filter-model").innerHTML = '<option value="all">All models</option>' +
      receipts.models.map(m => `<option value="${esc(m.slug)}">${text(m.name)} · ${text(m.quant)}</option>`).join("");
    setView(state.view);
    bindGlobalEvents();
  } catch {
    $("load-error").textContent = "Unable to read a complete matching release. Reload the page or use ./hybridafd plan --help offline.";
    $("load-error").hidden = false;
    $("planner-summary-bar").textContent = "Plan unavailable";
  }
}

if (typeof document !== "undefined") {
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
}
