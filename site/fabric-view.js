/* SPDX-License-Identifier: Apache-2.0 */
/* One bridge for planned and recorded placements. The dashboard owns SVG geometry. */
import { Tip } from "./components/core.js";
import { renderFabricSvg } from "./components/fabric.js";

export const REDUCED_MOTION = typeof window !== "undefined" &&
  window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

const index = (i, n) => Number.isInteger(i) && i >= 0 && i < n;
const positive = n => Number.isFinite(n) && n > 0;

// Masks have already been parsed by cli.catalog. Never infer a prefix for a missing mask.
export function buildPlacement(model, split, coordinator, workers) {
  const arch = model?.arch;
  if (!arch || !split || !coordinator || !Array.isArray(workers)) return null;
  const { layers: n, experts: e, moe_layer_indices: indices } = arch;
  if (!index(n, 4097) || !n || !Number.isInteger(e) || e <= 0 ||
      !Array.isArray(indices) || !indices.every(i => index(i, n)) ||
      (split.backbone_layers != null && split.backbone_layers !== n)) return null;
  const moe = new Set(indices);
  if (moe.size !== indices.length) return null;
  const k = split.local_layers, k1 = split.rank1_local_layers, mask = split.local_layer_mask;
  let local, policy, spec, summary;
  if (!workers.length) {
    policy = "local";
    spec = `standalone:${n}L`;
    summary = "All layers local";
  } else {
    if (!index(k, n + 1) || workers.length > 2 || e % workers.length) return null;
    if (mask == null && [split.policy, split.placement_policy].includes("mask")) return null;
    if (mask != null) {
      const resolved = model.mask_layers?.[mask];
      if (k1 != null || !Array.isArray(resolved) || !resolved.every(i => index(i, n))) return null;
      local = new Set(resolved);
      if (local.size !== k || local.size !== resolved.length) return null;
      policy = "mask";
      spec = `mask:${mask}`;
      summary = `${k} layers in explicit set`;
    } else if (k1 != null) {
      if (coordinator.gpus !== 2 || !index(k1, n + 1) || k1 <= k) return null;
      policy = "asym";
      spec = `asym:${k}:${k1}`;
      summary = `Rank 1 owns routed experts from L${k} to L${k1 - 1}`;
    } else {
      policy = "prefix";
      spec = `prefix:${k}`;
      summary = k ? `Local cutoff K=${k}` : "All routed experts remote";
    }
  }
  const layers = Array.from({ length: n }, (_, layer) => {
    const complete = !workers.length || !moe.has(layer) ||
      (local ? local.has(layer) : layer < (k1 ?? k));
    const experts = {};
    let expertRank = null;
    if (moe.has(layer)) {
      if (complete) {
        if (k1 != null && layer >= k && layer < k1) expertRank = 1;
        experts[expertRank == null ? coordinator.id : "GPU rank 1"] = e;
      } else {
        for (const w of workers) experts[w.id] = e / workers.length;
      }
    }
    return { layer, attention_node: coordinator.id, local_complete: complete, expert_rank: expertRank, experts };
  });
  return { policy, spec, summary, layers, local_layers: workers.length ? k : n, rank1_local_layers: k1 ?? null };
}

function diagram(model, split, nodes, links, mode, metrics, footer, speculative = false) {
  const [coord, ...workers] = nodes;
  const ids = new Set(nodes.map(n => n.id));
  if (!coord || coord.role !== "coordinator" || ids.size !== nodes.length ||
      (coord.kind === "cuda" ? ![1, 2].includes(coord.gpus) : coord.kind !== "metal" || workers.length) ||
      nodes.some(n => !n.label || typeof n.id !== "string" || !/^[\w.-]+$/.test(n.id)) ||
      workers.some(w => w.kind !== "metal" || w.role !== "worker" || !links.some(l => l.to === w.id)) ||
      (workers.length && !links.some(l => l.from === coord.id)) ||
      links.some(l => !ids.has(l.from) || !ids.has(l.to) || l.from === l.to || !(l.transport || l.label))) return null;
  const placement = buildPlacement(model, split, coord, workers);
  if (!placement) return null;
  const features = { ...model.arch.features };
  // The shared renderer defaults to a host-RAM badge if no mode is given.
  if (!["mac", "mac_ram", "rtx_ram", "nvme", "l14_nvme"].includes(mode)) delete features.engram_layers;
  const memMap = Object.fromEntries(nodes.map(n => [n.id, {
    used_gib: n.used_gib, total_gib: n.mem_total_gib, limit_gib: n.mem_limit_gib,
  }]));
  if (coord.gpus > 1) {
    // The renderer otherwise assumes equal memory per rank and a particular TP link.
    // Aggregate capacity belongs only to memMap. Keep per-device peaks when recorded.
    coord.mem_total_gib = coord.mem_limit_gib = null;
    coord.intra_link = { scope: "intra", medium: "unknown", label: "TP link —" };
  }
  const perGpu = metrics?.per_gpu_peak_gib;
  // Only display a projected breakdown when it matches the complete CLI byte budget.
  const [tx, rx] = metrics ? [split.wire_req_bytes, split.wire_resp_bytes] :
    (model.arch.wire_by_total?.[split.wire_bytes_per_layer_per_token] ?? []);
  const drafter = metrics ? (split.drafter_enabled !== false && split.drafter_name ?
    { name: split.drafter_name } : null) : (speculative ? model.arch.drafter : null);
  return {
    topo: {
      model: { ...model.arch, features, id: model.slug, name: model.arch.short_name, quant: model.quant,
        drafter, wire_req_bytes: positive(tx) && positive(rx) ? tx : null, wire_resp_bytes: rx },
      nodes, links, placement,
    },
    opts: {
      memMap, engramMode: mode, perGpuVram: perGpu?.length === coord.gpus && perGpu.every(positive) ? perGpu : null,
      swapMb: metrics?.swap_used_mb, overflows: metrics?.reserve_overflows, growthBytes: metrics?.max_mid_pass_growth_bytes,
      footerNote: `${footer} · ${placement.spec} · illustrative flow`,
    },
  };
}

export function buildTopologyForPlan({ mode, gpuProf, macProf, linkProf, row, model }) {
  const hw = row?.hardware, split = row?.split;
  if (!hw || !split || row.fits !== true || row.model !== model?.slug) return null;
  const metal = mode === "standalone_mac", hybrid = mode === "hybrid";
  if (!hybrid && !metal && (mode !== "standalone_gpu" || hw.mac_count !== 0)) return null;
  if ((metal || hybrid) && !positive(hw.mac_ram_gib)) return null;
  if (metal ? hw.mac_count !== 1 || hw.gpus !== 0 : ![1, 2].includes(hw.gpus)) return null;
  if (hybrid && (![1, 2].includes(hw.mac_count) || !linkProf || linkProf.link_topology !== hw.link_topology)) return null;
  if ((gpuProf && !metal && (hw.gpus !== gpuProf.gpus || hw.total_vram_gib !== gpuProf.vram_gib)) ||
      (macProf && (metal || hybrid) && hw.mac_ram_gib !== macProf.mac_ram_gib)) return null;
  const gpu = gpuProf?.short_label ?? `${hw.gpus}× ${hw.gpu_arch ?? "CUDA"}`;
  const mac = macProf?.short_label ?? `${hw.mac_ram_gib} GB Mac`;
  const nodes = [{
    id: "coord", kind: metal ? "metal" : "cuda", role: "coordinator", label: metal ? mac : gpu,
    gpus: hw.gpus, mem_total_gib: metal ? hw.mac_ram_gib : hw.total_vram_gib,
    mem_limit_gib: metal ? hw.mac_wired_cap_gib : hw.usable_vram_gib,
    used_gib: metal ? split.mac_total_gib : split.gpu_total_gib,
  }];
  const links = [];
  if (hybrid) {
    for (let i = 0; i < hw.mac_count; i++) {
      const id = "mac" + i;
      nodes.push({ id, kind: "metal", role: "worker", label: hw.mac_count === 2 ? `${mac} (Rank ${i})` : mac,
        mem_total_gib: hw.mac_ram_gib, mem_limit_gib: hw.mac_wired_cap_gib, used_gib: split.mac_total_gib });
      if (i && !linkProf.striped) {
        links.push({ from: "mac0", to: id, scope: "peer", transport: "peer", label: "Peer" });
      } else {
        const usb = linkProf.link_class === "40g_usb4";
        links.push({ from: "coord", to: id, scope: "afd", medium: usb ? "usb4" : "eth",
          transport: usb ? "usb4" : linkProf.link_class ? "tcp" : "—",
          label: usb ? "40G USB4" : linkProf.short_label,
          link_gbps: usb ? null : linkProf.link_gbps, rtt_us: linkProf.rtt_us, mtu: linkProf.mtu });
      }
    }
  }
  return diagram(model, split, nodes, links, split.engram_offload, null, "Projected placement",
    Boolean(row.predicted_benchmark?.decode_c1?.speculative));
}

export function buildTopologyForReceipt({ rec, model }) {
  const hw = rec?.hardware, m = rec?.metrics;
  if (!hw || !m || rec.model_slug !== model?.slug) return null;
  let nodes, links;
  if (rec.mode === "hybrid") {
    if (!Array.isArray(hw.nodes) || !Array.isArray(hw.links) || ![1, 2].includes(hw.mac_count) ||
        hw.nodes.length !== hw.mac_count + 1 || hw.nodes[0]?.gpus !== hw.gpus) return null;
    nodes = hw.nodes.map(n => ({ ...n, label: n.label || n.device }));
    links = hw.links.map(l => l.transport === "tb5_pcie_100gbe" ?
      { ...l, medium: "eth", transport: "tcp" } : { ...l });
  } else if (["standalone_gpu", "standalone_mac"].includes(rec.mode)) {
    const gpu = rec.mode === "standalone_gpu";
    nodes = [{ id: "coord", kind: gpu ? "cuda" : "metal", role: "coordinator", label: hw.device?.split(" (")[0],
      gpus: hw.gpus, mem_total_gib: gpu ? hw.gpu_vram_total_gib : hw.mac_ram_gib,
      mem_limit_gib: gpu ? m.gpu_limit_gib : m.mac_limit_gib, used_gib: gpu ? m.gpu_peak_gib : m.mac_peak_gib }];
    links = [];
  } else return null;
  const label = rec.trust_tier === "verified_sim" ? "SIM cap" :
    rec.trust_tier === "verified_native" ? "Native" : "Unverified hardware";
  return diagram(model, hw, nodes, links, hw.offload_mode, m, label);
}

// Flow animation is illustrative. No live measurements or replay files are used.
export function mountFabricDiagram(container, topo, opts = {}, { animate = false } = {}) {
  Tip.hide();
  if (!container) return { setAnimate() {}, destroy() {} };
  const { svg, setActiveFrame } = renderFabricSvg(topo, opts);
  container.replaceChildren(svg);

  let rafId = 0;
  let running = false;
  let startTs = 0;
  const CYCLE_MS = 3400;

  function step(ts) {
    if (!running) return;
    if (!startTs) startTs = ts;
    const phi = ((ts - startTs) % CYCLE_MS) / CYCLE_MS;
    setActiveFrame(true, phi);
    rafId = requestAnimationFrame(step);
  }

  function setAnimate(on) {
    const next = Boolean(on) && !REDUCED_MOTION;
    if (next === running) return;
    running = next;
    if (running) {
      startTs = 0;
      rafId = requestAnimationFrame(step);
    } else {
      if (rafId) cancelAnimationFrame(rafId);
      rafId = 0;
      setActiveFrame(false, 0);
    }
  }

  function destroy() {
    running = false;
    if (rafId) cancelAnimationFrame(rafId);
    rafId = 0;
    Tip.hide();
  }

  if (animate && !REDUCED_MOTION) {
    setAnimate(true);
  } else {
    setActiveFrame(false, 0);
  }

  return { setAnimate, destroy };
}
