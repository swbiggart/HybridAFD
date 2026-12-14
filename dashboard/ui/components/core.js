// Shared DOM, SVG, formatting, tooltip, and topology helpers for HybridAFD Dashboard & Batch Exporter.

export const NS = "http://www.w3.org/2000/svg";
export const $ = (sel, r = document) => r.querySelector(sel);

export function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const k in (attrs || {})) {
    const v = attrs[k];
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of kids.flat()) {
    if (c != null) e.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return e;
}

export function s(tag, attrs, ...kids) {
  const e = document.createElementNS(NS, tag);
  for (const k in (attrs || {})) {
    const v = attrs[k];
    if (v == null || v === false) continue;
    if (k === "text") e.textContent = v;
    else e.setAttribute(k, String(v));
  }
  for (const c of kids.flat()) {
    if (c != null) e.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return e;
}

export const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
export const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
export const fmt = (x, d = 1) =>
  (x == null || !isFinite(x)) ? "—" : Number(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
export const fint = (x) =>
  (x == null || !isFinite(x)) ? "—" : Math.round(x).toLocaleString("en-US");
export const pct = (x, d = 0) =>
  (x == null || !isFinite(x)) ? "—" : (x * 100).toFixed(d) + "%";

export function lin(d0, d1, r0, r1) {
  const f = (x) => r0 + (x - d0) * (r1 - r0) / (d1 - d0 || 1);
  f.inv = (y) => d0 + (y - r0) * (d1 - d0) / (r1 - r0 || 1);
  return f;
}

export function niceMax(v, steps = 4) {
  if (!(v > 0)) return 1;
  const raw = v / steps;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  return ([1, 2, 2.5, 5, 10].find((k) => k * p >= raw) || 10) * p * steps;
}

export function polyline(pts) {
  return pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join("");
}

export const SER_COLS = [
  "var(--ser-0)",
  "var(--ser-1)",
  "var(--ser-2)",
  "var(--ser-3)",
  "var(--ser-4)",
  "var(--ser-5)",
];

export function nodeColor(idx, bright = false) {
  const i = idx % 5;
  return `var(--node-${i}${bright ? "-t" : ""})`;
}

export const Tip = (() => {
  function getEl() {
    return document.getElementById("tip");
  }
  function show(evt, title, rows, src) {
    const el = getEl();
    if (!el) return;
    el.replaceChildren(
      h("h4", { text: title }),
      ...rows.map((r) =>
        h("div", { class: "row" },
          h("span", {}, r.key ? h("i", { class: "key", style: `background:${r.key}` }) : null, r[0]),
          h("b", { text: r[1] })
        )
      ),
      src ? h("div", { class: "src", text: src }) : null
    );
    el.style.display = "block";
    move(evt);
  }
  function move(evt) {
    const el = getEl();
    if (!el) return;
    const w = el.offsetWidth;
    const hh = el.offsetHeight;
    let x = evt.clientX + 14;
    let y = evt.clientY + 14;
    if (x + w > innerWidth - 8) x = evt.clientX - w - 14;
    if (y + hh > innerHeight - 8) y = evt.clientY - hh - 14;
    el.style.left = Math.max(8, x) + "px";
    el.style.top = Math.max(8, y) + "px";
  }
  function hide() {
    const el = getEl();
    if (el) el.style.display = "none";
  }
  function bind(node, fn) {
    if (!getEl()) return;
    node.addEventListener("pointerenter", (e) => {
      const t = fn();
      if (t) show(e, t.title, t.rows, t.src);
    });
    node.addEventListener("pointermove", move);
    node.addEventListener("pointerleave", hide);
    node.setAttribute("tabindex", "0");
    node.addEventListener("focus", () => {
      const t = fn();
      const b = node.getBoundingClientRect();
      if (t) show({ clientX: b.right, clientY: b.top }, t.title, t.rows, t.src);
    });
    node.addEventListener("blur", hide);
  }
  return { show, move, hide, bind };
})();

export function seal(label, state) {
  const cls = "seal" + (state === "warn" ? " warn" : state === "fault" ? " fault" : state === "na" ? " na" : state === "ok" ? " ok" : "");
  const ic = s("svg", { viewBox: "0 0 12 12" },
    state === "ok" ? s("path", { d: "M2 6.4l2.6 2.6L10 3.4", fill: "none", stroke: "currentColor", "stroke-width": 1.8 }) :
    state === "warn" ? s("path", { d: "M6 1.5l5 9H1z M6 5v2.6 M6 9.2v.2", fill: "none", stroke: "currentColor", "stroke-width": 1.4 }) :
    state === "fault" ? s("path", { d: "M3 3l6 6 M9 3l-6 6", stroke: "currentColor", "stroke-width": 1.6 }) :
    s("path", { d: "M3 6h6", stroke: "currentColor", "stroke-width": 1.6 })
  );
  return h("span", { class: cls }, ic, label);
}

export function panel(cls, title, sub, right) {
  const p = h("div", { class: cls ? "panel " + cls : "panel" });
  p.append(
    h("div", { class: "ph" },
      h("h2", {}, title, sub ? h("small", { text: sub }) : null),
      h("div", { class: "r" }, ...(right || []))
    )
  );
  return p;
}

export function meter(label, value, unit, frac, color, notches, detail) {
  const w = h("div", { style: "margin-bottom:13px" });
  w.append(
    h("div", { style: "display:flex;justify-content:space-between;align-items:baseline;gap:8px" },
      h("span", { class: "lab", text: label }),
      h("span", { class: "fig", style: "font-size:15px" },
        value,
        h("small", { style: "font:700 10.5px var(--f-lab);letter-spacing:.1em;color:var(--ink-3);margin-left:4px", text: unit })
      )
    )
  );
  const tr = h("div", { style: `position:relative;height:8px;margin-top:6px;background:color-mix(in srgb,${color} 17%,transparent)` },
    h("div", { style: `position:absolute;left:0;top:0;bottom:0;width:${(clamp(frac, 0, 1) * 100).toFixed(2)}%;background:${color}` })
  );
  (notches || []).forEach(([f, t]) =>
    tr.append(h("i", {
      title: t,
      style: `position:absolute;left:calc(${(clamp(f, 0, 1) * 100).toFixed(2)}% - 1px);top:-3px;width:1.5px;height:14px;background:var(--ink-1)`,
    }))
  );
  w.append(tr, h("div", { class: "mono", style: "font-size:10.5px;color:var(--ink-3);margin-top:6px", text: detail }));
  return w;
}

export function frame(W, H, m, into) {
  const svg = into || s("svg", { viewBox: `0 0 ${W} ${H}` });
  const box = { x0: m.l, x1: W - m.r, y0: m.t, y1: H - m.b };
  const T = (x, y, text, o = {}) => s("text", Object.assign({ x, y, fill: "var(--ink-3)", "font-family": "var(--f-lab)", "font-weight": 700, "font-size": 11, "letter-spacing": "1.1" }, o), text);
  const M = (x, y, text, o = {}) => s("text", Object.assign({ x, y, fill: "var(--ink-2)", "font-family": "var(--f-mono)", "font-size": 10 }, o), text);
  const F = (x, y, text, o = {}) => s("text", Object.assign({ x, y, fill: "var(--ink-1)", "font-family": "var(--f-fig)", "font-weight": 700, "font-size": 12.5 }, o), text);
  function yAxis(max, unit, steps = 4, min = 0) {
    const Y = lin(min, max, box.y1, box.y0);
    for (let i = 0; i <= steps; i++) {
      const v = min + (max - min) * i / steps;
      const y = Math.round(Y(v)) + 0.5;
      svg.append(
        s("path", { d: `M${box.x0} ${y}H${box.x1}`, stroke: i ? "var(--grat)" : "var(--grat-2)" }),
        M(box.x0 - 8, y + 3.5, fmt(v, max - min < 15 ? 1 : 0), { "text-anchor": "end", fill: "var(--ink-3)" })
      );
    }
    svg.append(T(box.x0 - 8, box.y0 - 11, unit, { "text-anchor": "end", "font-size": 10 }));
    return Y;
  }
  return { svg, box, T, M, F, yAxis };
}

export function activeNodes(topo) {
  return (topo && Array.isArray(topo.nodes)) ? topo.nodes : [];
}

export function coordNodes(topo) {
  const ns = activeNodes(topo);
  const cs = ns.filter((n) => n.role === "coordinator");
  if (cs.length) return cs;
  return ns.length ? [ns[0]] : [{ id: "coord", label: "Coordinator", role: "coordinator", kind: "cuda", device: "CUDA", mem_total_gib: 96 }];
}

export function coordNode(topo) {
  return coordNodes(topo)[0];
}

function _shortCoordRowName(label, device, idx, multi = false) {
  const raw = String(label || device || `GPU ${idx}`).trim();
  const low = `${raw} ${device || ""}`.toLowerCase();
  if (multi) {
    // Multi-GPU rows sit beside the V1 bracket at x=42: keep compact (<=7 chars) with explicit rank
    const rankMatch = raw.match(/(?:^|\s)#?(\d)\s*$/);
    const rank = rankMatch ? rankMatch[1] : String(idx);
    if (low.includes("spark") || low.includes("gb10")) return `Spark ${rank}`;
    if (raw.length <= 7 && /\d$/.test(raw)) return raw;
    return `GPU ${rank}`;
  }
  if (raw.length <= 9) return raw;
  if (low.includes("spark") || low.includes("gb10")) return `Spark ${idx}`;
  if (low.includes("5090")) return "RTX 5090";
  if (low.includes("6000") || low.includes("rtx") || low.includes("gpu")) return `GPU ${idx}`;
  return raw.slice(0, 8) + "…";
}

export function coordDevices(topo) {
  const cs = coordNodes(topo);
  if (cs.length > 1) {
    return cs.map((c, idx) => ({
      id: c.id,
      parentId: c.id,
      name: _shortCoordRowName(c.short_label || c.label, c.device, c.rank ?? idx, true),
      rank: c.rank ?? idx,
      device: c.device || c.label,
      mem_total_gib: c.mem_total_gib,
      mem_limit_gib: c.mem_limit_gib,
      head: c.head ?? idx === 0,
    }));
  }
  const c = cs[0];
  if (Array.isArray(c.members) && c.members.length > 0) {
    return c.members.map((m, idx) => ({
      id: m.id || `${c.id}:${idx}`,
      parentId: c.id,
      name: _shortCoordRowName(m.name, c.device, m.rank ?? idx, c.members.length > 1),
      rank: m.rank ?? idx,
      device: c.device || c.label,
      mem_total_gib: m.mem_total_gib ?? (c.mem_total_gib ? c.mem_total_gib / c.members.length : null),
      mem_limit_gib: m.mem_limit_gib ?? (c.mem_limit_gib ? c.mem_limit_gib / c.members.length : null),
      head: m.head ?? idx === 0,
    }));
  }
  const gpus = Math.max(1, parseInt(String(c.gpus || 1), 10) || 1);
  if (gpus > 1) {
    const devLow = `${c.device || ""} ${c.label || ""}`.toLowerCase();
    const prefix = (devLow.includes("spark") || devLow.includes("gb10")) ? "Spark" : "GPU";
    return Array.from({ length: gpus }, (_, idx) => ({
      id: `${c.id}:${idx}`,
      parentId: c.id,
      name: `${prefix} ${idx}`,
      rank: idx,
      device: c.device || c.label,
      mem_total_gib: c.mem_total_gib ? c.mem_total_gib / gpus : null,
      mem_limit_gib: c.mem_limit_gib ? c.mem_limit_gib / gpus : null,
      head: idx === 0,
    }));
  }
  return [{
    id: c.id,
    parentId: c.id,
    name: _shortCoordRowName(c.short_label || c.label, c.device, 0, false),
    rank: 0,
    device: c.device || c.label,
    mem_total_gib: c.mem_total_gib,
    mem_limit_gib: c.mem_limit_gib,
    head: true,
  }];
}

export function workerNodes(topo) {
  const cIds = new Set(coordNodes(topo).map((c) => c.id));
  return activeNodes(topo).filter((n) => !cIds.has(n.id));
}

export function linkScope(lk, topo) {
  if (lk?.scope) return String(lk.scope).toLowerCase();
  const cIds = new Set(coordNodes(topo).map((c) => c.id));
  const fC = cIds.has(lk?.from);
  const tC = cIds.has(lk?.to);
  if (fC && tC) return "intra";
  if (!fC && !tC && lk?.from && lk?.to) return "peer";
  return "afd";
}

export function linkMedium(lk) {
  if (lk?.medium) return String(lk.medium).toLowerCase();
  const s = `${lk?.transport || ""} ${lk?.label || ""}`.toLowerCase();
  if (s.includes("tb4") || s.includes("thunderbolt4") || s.includes("thunderbolt_4") || s.includes("thunderbolt 4")) return "tb4";
  if (s.includes("tb5") || s.includes("thunderbolt5") || s.includes("thunderbolt_5") || s.includes("thunderbolt 5")) return "tb5";
  if (s.includes("pcie")) return "pcie";
  if (s.includes("rdma") || s.includes("roce") || s.includes("connectx")) return "rdma";
  return "eth";
}

export function intraCoordLink(topo) {
  const links = topo?.links || [];
  const explicit = links.find((lk) => linkScope(lk, topo) === "intra");
  if (explicit) return explicit;
  const c = coordNode(topo);
  if (c?.intra_link) return c.intra_link;
  const devs = coordDevices(topo);
  if (devs.length <= 1) return null;
  const devLow = `${c.device || ""} ${c.label || ""}`.toLowerCase();
  if (devLow.includes("spark") || devLow.includes("gb10")) {
    return { scope: "intra", medium: "rdma", transport: "roce_rdma", link_gbps: 400, label: "400G RoCEv2", synthesized: true };
  }
  return { scope: "intra", medium: "pcie", transport: "pcie_5_x16", link_gbps: 64, label: "PCIe 5.0 ×16", synthesized: true };
}

export function afdLinks(topo) {
  return (topo?.links || []).filter((lk) => linkScope(lk, topo) === "afd");
}

export function peerWorkerLinks(topo) {
  return (topo?.links || []).filter((lk) => linkScope(lk, topo) === "peer");
}

export function nodeColorMap(topo) {
  const m = {};
  let metalRank = 0;
  let cudaWorkerRank = 0;
  activeNodes(topo).forEach((n, idx) => {
    const kind = String(n.kind || "").toLowerCase();
    const role = String(n.role || "").toLowerCase();
    if (role === "coordinator" || (kind === "cuda" && role !== "worker")) {
      m[n.id] = { fill: "var(--node-0)", bright: "var(--node-0-t)", idx, kind: "cuda" };
    } else if (kind === "metal") {
      const fill = metalRank % 2 === 0 ? "var(--node-1)" : "var(--mac-2)";
      const bright = metalRank % 2 === 0 ? "var(--node-1-t)" : "var(--mac-2)";
      m[n.id] = { fill, bright, idx, kind: "metal", rank: metalRank };
      metalRank += 1;
    } else if (kind === "cuda") {
      const fill = cudaWorkerRank % 2 === 0 ? "var(--node-2)" : "var(--node-3)";
      const bright = cudaWorkerRank % 2 === 0 ? "var(--node-2-t)" : "var(--node-3-t)";
      m[n.id] = { fill, bright, idx, kind: "cuda", rank: cudaWorkerRank };
      cudaWorkerRank += 1;
    } else {
      m[n.id] = { fill: nodeColor(idx, false), bright: nodeColor(idx, true), idx, kind };
    }
  });
  return m;
}

export function runPeakConc(r) {
  const arr = r.metrics?.concurrency || [];
  let best = null;
  arr.forEach((x) => {
    if (x.agg_tok_s != null && (!best || x.agg_tok_s > best.agg_tok_s)) best = x;
  });
  if (r.metrics?.b32?.agg_tok_s != null && (!best || r.metrics.b32.agg_tok_s > best.agg_tok_s)) {
    best = { concurrency: r.metrics.b32.batch || 32, agg_tok_s: r.metrics.b32.agg_tok_s, isB32: true };
  }
  return best;
}

export function runLcEntry(r, targetK) {
  const arr = r.metrics?.long_context || [];
  return arr.find((x) => Math.abs((x.target_tokens || 0) - targetK * 1024) <= targetK * 256) || null;
}

export function pickInitialPinned(runs) {
  const byKey = new Map();
  runs.forEach((r) => {
    const k = `${r.topology?.model?.name || ""}::${r.rig?.id || ""}`;
    const score =
      (r.metrics?.c1?.code_tok_s || 0) +
      (r.metrics?.concurrency?.length ? 50 : 0) +
      (r.metrics?.long_context?.length ? 30 : 0) +
      (r.tags?.includes("champion") ? 100 : 0);
    if (!byKey.has(k) || score > byKey.get(k).score) byKey.set(k, { r, score });
  });
  return [...byKey.values()].sort((a, b) => b.score - a.score).slice(0, 4).map((x) => x.r.id);
}

export function buildColorMap(runs, existing = null) {
  if (existing && Object.keys(existing).length) return existing;
  const m = {};
  (runs || []).forEach((r, idx) => {
    m[r.id] = SER_COLS[idx % SER_COLS.length];
  });
  return m;
}

export function renderPinnedLegend(runs, colorById) {
  const wrap = h("div", { class: "tile-legend" });
  (runs || []).forEach((r) => {
    wrap.append(
      h("span", { class: "item" },
        h("i", { class: "pin-dot", style: `background:${colorById[r.id]};margin:0` }),
        h("b", { text: r.title }),
        r.rig?.short_name ? h("span", { class: "mono", style: "color:var(--ink-3);font-size:10.5px", text: `(${r.rig.short_name})` }) : null
      )
    );
  });
  return wrap;
}

export function serializeStandaloneSvg(svgEl, opts = {}) {
  if (!svgEl) return null;
  const clone = svgEl.cloneNode(true);
  clone.setAttribute("xmlns", NS);
  const rootStyle = getComputedStyle(document.documentElement);
  const resolveVars = (val) => {
    if (typeof val !== "string" || !val.includes("var(")) return val;
    return val.replace(/var\((--[a-zA-Z0-9_-]+)\)/g, (_, name) => {
      const resolved = rootStyle.getPropertyValue(name).trim();
      return resolved || "#888888";
    });
  };
  const walk = (node) => {
    if (node.nodeType !== 1) return;
    for (const attr of Array.from(node.attributes)) {
      const next = resolveVars(attr.value);
      if (next !== attr.value) node.setAttribute(attr.name, next);
    }
    for (const child of node.children) walk(child);
  };
  walk(clone);

  // Add dark Dashboard screen background rect behind all elements so standalone SVG opens cleanly anywhere
  const vb = (clone.getAttribute("viewBox") || "0 0 1400 382").split(/\s+/).map(Number);
  const bg = document.createElementNS(NS, "rect");
  bg.setAttribute("x", String(vb[0] || 0));
  bg.setAttribute("y", String(vb[1] || 0));
  bg.setAttribute("width", String(vb[2] || 1400));
  bg.setAttribute("height", String(vb[3] || 382));
  bg.setAttribute("fill", opts.bg || rootStyle.getPropertyValue("--screen").trim() || "#07080A");
  clone.insertBefore(bg, clone.firstChild);

  if (!clone.getAttribute("width") && vb[2]) clone.setAttribute("width", String(vb[2]));
  if (!clone.getAttribute("height") && vb[3]) clone.setAttribute("height", String(vb[3]));
  return new XMLSerializer().serializeToString(clone);
}
