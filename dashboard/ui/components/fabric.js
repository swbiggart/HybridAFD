// Universal N-layer Direction D (Classic Panes) + V1 Left-Edge Mirror Bracket
// Fabric SVG renderer + phi-driven sliding-gradient & packet animator (Live Console + Benchmarks).

import {
  h, s, clamp, fmt, fint, pct, lin,
  Tip, panel, activeNodes, coordNode, coordNodes, coordDevices, workerNodes,
  intraCoordLink, afdLinks, peerWorkerLinks, linkMedium, nodeColorMap,
} from "./core.js";

export const FAB = {
  W: 1400,
  H: 404,
  portL: 834,
  portR: 1042,
  headW: 58,
  mx0: 1070,
  mW: 300,
  topH: 66,
  sockGap: 4,
  botH: 58,
};

function _n2(v) {
  return Math.round(v * 100) / 100;
}

function _formatRange(a, b) {
  return a === b ? `L${a}` : `L${a}..${b}`;
}

function _formatSpeedLabel(lk) {
  if (!lk) return "Ethernet";
  const gbps = Number(lk.link_gbps || 0);
  const med = linkMedium(lk);
  if (med === "tb4") return lk.label || "TB4";
  if (med === "tb5") return lk.label || (gbps ? `TB5 ${Math.round(gbps)}G` : "TB5");
  if (med === "pcie") return lk.label || "PCIe";
  if (med === "rdma") return gbps ? `${Math.round(gbps)}G RoCEv2` : (lk.label || "RoCEv2");
  if (gbps >= 100) return `${Math.round(gbps)} GbE`;
  if (gbps > 0) return `${Number.isInteger(gbps) ? gbps : gbps} GbE`;
  return lk.label || String(lk.transport || "TCP").toUpperCase();
}

function _shortSpeedToken(lk) {
  if (!lk) return "ETH";
  const gbps = Number(lk.link_gbps || 0);
  const med = linkMedium(lk);
  if (med === "tb4") return "TB4";
  if (med === "tb5") return gbps ? `TB5 ${Math.round(gbps)}G` : "TB5";
  if (med === "rdma") return gbps ? `${Math.round(gbps)}G RDMA` : "RDMA";
  if (gbps > 0) return `${Number.isInteger(gbps) ? gbps : gbps}G`;
  return String(lk.label || lk.transport || "TCP").slice(0, 8);
}

function _shortLinkSub(lk) {
  if (!lk) return "TCP";
  const med = linkMedium(lk);
  const parts = [];
  if (lk.mtu) parts.push(`MTU ${lk.mtu}`);
  if (med === "rdma") parts.push("RoCEv2");
  else if (med === "tb4") parts.push("Thunderbolt 4");
  else if (med === "tb5") parts.push("TB5 RDMA");
  else parts.push(String(lk.transport || "tcp").toUpperCase().replace(/^TCP_[\d.P]+GBE$/, "TCP"));
  if (lk.rtt_us) parts.push(`${fmt(lk.rtt_us, 0)} µs`);
  return parts.join(" · ");
}

function _shortWorkerBusName(label) {
  const s = String(label || "Worker");
  const rm = s.match(/(?:EP|TP)?\s*Rank\s*(\d+)/i);
  const rs = rm ? ` R${rm[1]}` : "";
  if (/512\s*GB\s*M5\s*Ultra|M5\s*Ultra\s*\(512\s*GB\)/i.test(s)) return (rs ? `M5 ULTRA${rs}` : "512G M5 ULTRA");
  if (/sim-256\s*GB\s*M5\s*Ultra|M5\s*Ultra\s*\(sim\s*256\s*GB\)/i.test(s)) return (rs ? `SIM-256G${rs}` : "M5U SIM-256");
  const clean = s.replace(/\s*\((?:EP|TP)?\s*Rank\s*\d+.*$/i, "").trim().toUpperCase();
  return rs ? `${clean.slice(0, Math.max(4, 14 - rs.length))}${rs}` : clean.slice(0, 14);
}

function _workerShardTag(wk) {
  const sh = wk?.shard;
  if (!sh) return "";
  if (Array.isArray(sh.expert_range) && sh.expert_range.length === 2) {
    return `E ${sh.expert_range[0]}–${sh.expert_range[1]}`;
  }
  if (sh.expert_count != null) return `${sh.expert_count} E`;
  if (sh.expert_count_min != null && sh.expert_count_max != null) {
    return `${sh.expert_count_min}–${sh.expert_count_max} E`;
  }
  if (Array.isArray(sh.layer_range) && sh.layer_range.length === 2) {
    return _formatRange(sh.layer_range[0], sh.layer_range[1]);
  }
  return "";
}

function _engramBadge(feats, opts) {
  const mode = String(opts.engramMode || feats.engram_mode || feats.engram_offload || "").toLowerCase();
  const engGib = opts.engramGib ?? feats.engram_gib?.total ?? null;
  const layers = Array.isArray(feats.engram_layers) ? feats.engram_layers : [];
  const lStr = layers.map((x) => "L" + x).join(", ");
  const gibStr = engGib != null ? `${fmt(engGib, 1)} GiB ` : "";
  if (mode.includes("nvme")) {
    return {
      tier: "NVME 24T ASYNC · ENGRAM",
      sub: `${gibStr}NVMe (${lStr})`,
      stroke: "var(--node-0)",
      text: "var(--node-0-t)",
    };
  }
  if (mode.includes("mac")) {
    return {
      tier: "MAC RAM · ENGRAM",
      sub: `${gibStr}pinned (${lStr})`,
      stroke: "var(--node-1)",
      text: "var(--node-1-t)",
    };
  }
  return {
    tier: "HOST RAM · ENGRAM",
    sub: `${gibStr}pinned (${lStr})`,
    stroke: "var(--node-0)",
    text: "var(--node-0-t)",
  };
}

export function computeFabricGeom(topo) {
  const model = topo?.model || {};
  const feats = model.features || {};
  const layersArr = topo?.placement?.layers || [];
  const N = model.layers || layersArr.length || 40;
  const cDevs = coordDevices(topo);
  const tp = cDevs.length > 1;
  const workers = workerNodes(topo);
  const nW = Math.max(1, workers.length);
  const hasEngram = Array.isArray(feats.engram_layers) && feats.engram_layers.length > 0;
  const hasCed = Boolean(feats.ced_boundary && feats.ced_boundary < N);
  const pLinks = peerWorkerLinks(topo);
  const peerLayout = [];
  const trackSpans = [];
  if (workers.length > 1 && pLinks.length) {
    const rawPeers = pLinks
      .map((plk) => {
        const iA = workers.findIndex((w) => w.id === plk.from);
        const iB = workers.findIndex((w) => w.id === plk.to);
        if (iA < 0 || iB < 0 || iA === iB) return null;
        return { plk, lo: Math.min(iA, iB), hi: Math.max(iA, iB) };
      })
      .filter(Boolean)
      .sort((a, b) => (a.hi - a.lo) - (b.hi - b.lo) || a.lo - b.lo);
    rawPeers.forEach((item) => {
      let tr = 0;
      while (trackSpans[tr]?.some((sp) => item.lo < sp.hi && sp.lo < item.hi)) {
        tr += 1;
      }
      if (!trackSpans[tr]) trackSpans[tr] = [];
      trackSpans[tr].push(item);
      peerLayout.push({ ...item, track: tr });
    });
  }
  const peerTrackCount = trackSpans.length;
  const peerTrackStep = peerTrackCount > 2 ? 18 : 22;
  const peerGutter = peerTrackCount > 0 ? Math.min(96, 32 + (peerTrackCount - 1) * peerTrackStep) : 0;

  const x0 = tp ? 88 : 72;
  const availRailW = FAB.portL - x0 - FAB.headW - 22;
  const p = availRailW / Math.max(1, N);
  const w = Math.max(3.2, p - (p >= 12 ? 3 : p >= 8 ? 2 : 1.4));

  // Detect overlap between Engram box (x0 .. x0+236) and CED Cone left mouth (x0 + (ced-4)*p)
  const cedLeftX = hasCed ? x0 + Math.max(0, feats.ced_boundary - 4) * p : Infinity;
  const engramCedStacked = hasEngram && hasCed && cedLeftX < x0 + 244;
  const y0 = engramCedStacked ? 128 : ((hasEngram || hasCed) ? 114 : 102);

  const railH = FAB.topH + FAB.sockGap + FAB.botH;
  const remoteIndices = layersArr.filter((l) => !l.local_complete).map((l) => l.layer);
  const nRem = Math.max(1, remoteIndices.length);
  const availCombW = peerTrackCount > 0 ? FAB.mW - peerGutter : (nW > 1 ? FAB.mW - 14 : FAB.mW);
  const pm = Math.min(18, availCombW / nRem);
  const wm = Math.max(2.4, pm - (pm >= 10 ? 2.5 : pm >= 6 ? 1.6 : 1));
  const remPos = {};
  remoteIndices.forEach((li, idx) => { remPos[li] = idx; });

  const laneCount = nW === 1 ? 2 : nW;
  const busBaseY = y0 + railH + 56;
  const busStep = laneCount <= 2 ? 16 : 22;
  const busY = Array.from({ length: laneCount }, (_, idx) => busBaseY + idx * busStep);

  // Keep all risers strictly inside [FAB.portR + 6, FAB.mx0 - 6] even for 5+ workers
  const riserSpan = Math.max(4, (FAB.mx0 - 6) - (FAB.portR + 6));
  const riserStep = laneCount <= 1 ? 0 : Math.min(7, riserSpan / (laneCount - 1));
  const riserX = Array.from({ length: laneCount }, (_, idx) => _n2(FAB.portR + 6 + idx * riserStep));

  const leftNeedH = busY[busY.length - 1] + 74;
  const rightNeedH = nW <= 2 ? 404 : (76 + nW * 112 + 78);
  const H = Math.max(FAB.H, leftNeedH, rightNeedH);

  return {
    W: FAB.W,
    H,
    N,
    x0,
    y0,
    topH: FAB.topH,
    sockGap: FAB.sockGap,
    botH: FAB.botH,
    railH,
    p,
    w,
    pm,
    wm,
    remoteIndices,
    nRem,
    remPos,
    availCombW,
    busY,
    riserX,
    tp,
    engramCedStacked,
    peerLayout,
    peerTrackCount,
    peerTrackStep,
    xr: (i) => x0 + i * p,
    xm: (li) => FAB.mx0 + (remPos[li] ?? 0) * pm,
    railEnd: x0 + N * p,
  };
}

export function renderFabricSvg(topo, opts = {}) {
  const model = topo.model || {};
  const ns = activeNodes(topo);
  const cNodes = coordNodes(topo);
  const coord = coordNode(topo);
  const coordIdSet = new Set(cNodes.map((c) => c.id));
  const cDevs = coordDevices(topo);
  const workers = workerNodes(topo);
  const aLinks = afdLinks(topo);
  const pLinks = peerWorkerLinks(topo);
  const tpLink = intraCoordLink(topo);
  const pl = topo.placement || { policy: "prefix", layers: [] };
  const cMap = nodeColorMap(topo);
  const g = computeFabricGeom(topo);
  const feats = model.features || {};
  const drafter = model.drafter || null;
  const memMap = opts.memMap || {};
  const stepData = opts.stepData || null;
  const m = stepData?.ms || null;
  const swapMb = opts.swapMb;
  const ovf = opts.overflows;
  const grw = opts.growthBytes;
  const uid = opts.patternSuffix || Math.random().toString(36).slice(2, 7);

  const nC = cDevs.length;
  const nW = workers.length;
  const hasEngram = Array.isArray(feats.engram_layers) && feats.engram_layers.length > 0;
  const hasCed = Boolean(feats.ced_boundary && feats.ced_boundary < g.N);
  const denseLayers = Array.isArray(feats.dense_layers) ? feats.dense_layers.length : Number(feats.dense_layers || 0);

  const svg = s("svg", {
    viewBox: `0 0 ${g.W} ${g.H}`,
    role: "img",
    "aria-label": `${model.name || "Model"} ${g.N}-layer ${pl.policy} placement across ${ns.length} nodes`,
  });
  const defs = s("defs");
  svg.append(defs);

  const patId = `grat-${uid}`;
  defs.append(
    s("pattern", { id: patId, width: 40, height: 40, patternUnits: "userSpaceOnUse" },
      s("path", { d: "M40 0H0V40", fill: "none", stroke: "var(--grat)", "stroke-width": 1 })
    )
  );
  svg.append(s("rect", { width: g.W, height: g.H, fill: `url(#${patId})` }));
  svg.append(
    s("rect", { x: 14, y: 34, width: FAB.portL - 14, height: g.H - 48, fill: cMap[coord.id]?.fill || "var(--node-0)", opacity: 0.045 }),
    s("rect", { x: FAB.portR, y: 34, width: g.W - FAB.portR - 14, height: g.H - 48, fill: workers[0] ? cMap[workers[0].id]?.fill : "var(--node-1)", opacity: 0.058 }),
    s("path", { d: `M${FAB.portL} 34V${g.H - 14} M${FAB.portR} 34V${g.H - 14}`, stroke: "var(--line-2)" })
  );

  const T = (x, y, text, o = {}) => s("text", Object.assign({ x, y, fill: "var(--ink-3)", "font-family": "var(--f-lab)", "font-weight": 700, "font-size": 11, "letter-spacing": "1.2" }, o), text);
  const M = (x, y, text, o = {}) => s("text", Object.assign({ x, y, fill: "var(--ink-2)", "font-family": "var(--f-mono)", "font-size": 10 }, o), text);

  // ── Pane Headers (supports both single multi-GPU node and explicit multi-coordinator nodes) ──
  const coordMem = memMap[coord.id] || {};
  let perGpu = Array.isArray(opts.perGpuVram) && opts.perGpuVram.length >= 2
    ? opts.perGpuVram
    : (Array.isArray(coordMem.per_gpu_peak_gib) && coordMem.per_gpu_peak_gib.length >= 2 ? coordMem.per_gpu_peak_gib : null);
  if (!perGpu && cNodes.length > 1) {
    const cNodeUsed = cNodes.map((cn) => memMap[cn.id]?.used_gib);
    if (cNodeUsed.some((v) => v != null)) {
      perGpu = cNodeUsed.map((v) => v ?? 0);
    }
  }

  let coordMemTxt = "";
  if (perGpu) {
    const perTot = cDevs[0]?.mem_total_gib || (coord.mem_total_gib ? coord.mem_total_gib / perGpu.length : null);
    const shown = perGpu.slice(0, 4).map((v, idx) => `${cDevs[idx]?.name || `GPU ${idx}`} ${fmt(v, 1)}`).join(" · ");
    coordMemTxt = shown + (perGpu.length > 4 ? " …" : "") + (perTot ? ` / ${fmt(perTot, 1)} GiB` : " GiB");
  } else if (cNodes.length > 1) {
    const totSum = cNodes.reduce((a, cn) => a + Number(cn.mem_total_gib || 0), 0);
    coordMemTxt = totSum ? `${cNodes.length} × ${fmt(totSum / cNodes.length, 1)} GiB` : "";
  } else if (coordMem.used_gib != null) {
    coordMemTxt = `${fmt(coordMem.used_gib, 1)} / ${fmt(coordMem.total_gib || coord.mem_total_gib, 1)} GiB`;
  } else if (coord.mem_total_gib) {
    coordMemTxt = `${fmt(coord.mem_total_gib, 1)} GiB ${coord.memory_type || ""}`;
  }

  const baseCoordName = cNodes.length > 1
    ? `${cNodes.length}× ${String(cNodes[0].device || cNodes[0].label).replace(/^\d+×\s*/, "").replace(/\s+(?:#?\d|rank\s*\d+)$/i, "").toUpperCase()}`
    : coord.label.toUpperCase();
  const coordHdr = `${baseCoordName} · ${coord.kind.toUpperCase()}${g.tp && !baseCoordName.includes("TP=") ? ` · TP=${nC}` : ""}`;

  const midLinkCount = aLinks.length;
  const mediaSet = new Set(aLinks.map((lk) => linkMedium(lk)));
  const midHdr = nW === 0
    ? "FABRIC · LOCAL ONLY"
    : mediaSet.size > 1
      ? `FABRIC · MIXED (${Math.max(1, midLinkCount)})`
      : mediaSet.has("rdma") ? `FABRIC · RDMA (${Math.max(1, midLinkCount)})`
      : mediaSet.has("tb5") ? `FABRIC · TB5 (${Math.max(1, midLinkCount)})`
      : mediaSet.has("tb4") ? `FABRIC · TB4 (${Math.max(1, midLinkCount)})`
      : `FABRIC · COPPER (${Math.max(1, midLinkCount)})`;

  const w2Raw = nW === 2 ? workers.map((wk) => wk.label.toUpperCase()).join(" + ") : "";
  const w2Txt = w2Raw.length > 26 ? w2Raw.slice(0, 25) + "…" : w2Raw;
  const workersHdr = nW === 0
    ? "WORKERS · NONE"
    : nW >= 3
      ? `${nW} WORKERS`
      : nW === 2
        ? `2 WORKERS · ${w2Txt}`
        : `${workers[0].label.toUpperCase()} · ${(workers[0].kind || "metal").toUpperCase()}`;

  const workersMemTxt = nW === 1 && workers[0]
    ? (() => {
        const wm = memMap[workers[0].id] || {};
        const u = wm.used_gib;
        const lim = wm.limit_gib || workers[0].mem_limit_gib || workers[0].mem_total_gib;
        return u != null ? `${fmt(u, 1)} / ${fmt(lim, 0)} GiB` : (lim ? `${fmt(lim, 0)} GiB cap` : "");
      })()
    : (nW > 1
        ? (() => {
            const usedVals = workers.map((wk) => memMap[wk.id]?.used_gib).filter((v) => v != null);
            if (!usedVals.length) {
              const totSum = workers.reduce((a, wk) => a + Number(wk.mem_total_gib || 0), 0);
              return totSum ? `${fmt(totSum, 0)} GiB pool` : "";
            }
            if (nW >= 3) {
              const sumU = usedVals.reduce((a, b) => a + Number(b), 0);
              return `${fmt(sumU, 1)} GiB (${nW}w)`;
            }
            return workers.map((wk) => memMap[wk.id]?.used_gib != null ? fmt(memMap[wk.id].used_gib, 1) : "—").join(" + ") + " GiB";
          })()
        : "");

  svg.append(
    T(22, 24, coordHdr, { fill: cMap[coord.id]?.bright || "var(--node-0-t)" }),
    M(FAB.portL - 12, 24, coordMemTxt, { "text-anchor": "end" }),
    T(FAB.portL + 10, 24, midHdr, { fill: "var(--wire-t)" }),
    T(FAB.portR + 10, 24, workersHdr, { fill: workers[0] ? cMap[workers[0].id]?.bright : "var(--node-1-t)" }),
    workersMemTxt ? M(g.W - 22, 24, workersMemTxt, { "text-anchor": "end" }) : null
  );

  // ── 1. Capability-Gated Upper Track (Engram + CED Cone on DS4.1; clean spec strip otherwise) ──
  const firstRem = g.remoteIndices.length ? g.remoteIndices[0] : g.N;
  const isPrefixSplit = pl.policy === "prefix" && pl.local_layers != null && pl.local_layers > 0 && pl.local_layers < g.N;
  const splitK = isPrefixSplit ? pl.local_layers : firstRem;
  const busStartX = splitK < g.N ? g.xr(splitK) : g.railEnd;

  // Precompute K-flag bounds so Engram stem labels and A/B badges dodge it cleanly at ANY K (K=1, K=15, K=16, ...)
  let kFlagBounds = null;
  if (isPrefixSplit) {
    const kxPre = g.xr(splitK) - 1.2;
    const flagYPre = g.engramCedStacked ? (g.y0 - 32) : (g.y0 - 31);
    const fxPre = splitK >= 8 ? kxPre - 48 : kxPre + 2;
    kFlagBounds = { kx: kxPre, x0: fxPre, x1: fxPre + 47, y0: flagYPre, y1: flagYPre + 16 };
  }

  let engBoxEl = null;
  const engStems = {};
  const engStemXs = [];
  if (hasEngram) {
    const eb = _engramBadge(feats, opts);
    const ex = g.x0;
    const ey = g.engramCedStacked ? 38 : 44;
    const ew = 236;
    const eh = g.engramCedStacked ? 26 : 30;
    engBoxEl = s("rect", {
      x: ex, y: ey, width: ew, height: eh,
      fill: eb.stroke, "fill-opacity": 0.07, stroke: eb.stroke, "stroke-opacity": 0.78, "stroke-width": 1.1,
    });
    svg.append(
      engBoxEl,
      T(ex + 8, ey + 11.5, eb.tier, { "font-size": 9.8, fill: eb.text }),
      M(ex + 8, ey + eh - 4.5, eb.sub, { "font-size": 8.8 })
    );
    feats.engram_layers.forEach((L) => {
      if (L >= g.N) return;
      const cx = g.xr(L) + g.w / 2;
      engStemXs.push(cx);
      // Drop straight from bottom if within box width; route from right edge only if past box
      const dd = cx <= ex + ew - 4
        ? `M${_n2(cx)} ${ey + eh}V${g.y0}`
        : `M${ex + ew} ${ey + Math.round(eh * 0.62)}H${_n2(cx - 6)}l6 6V${g.y0}`;
      const stem = s("path", { d: dd, fill: "none", stroke: eb.stroke, "stroke-width": 1.35, "stroke-opacity": 0.78 });
      engStems[L] = stem;
      // Place stem label clear of K-flag (vertically below y1) and K-divider (horizontally clear of kx) at ALL K values
      let lblX = cx + 4;
      let lblAnc = "start";
      if (kFlagBounds) {
        if (cx <= kFlagBounds.kx && lblX + 22 >= kFlagBounds.kx - 2) {
          lblX = cx - 4;
          lblAnc = "end";
        } else if (cx > kFlagBounds.kx && cx - 22 <= kFlagBounds.kx + 2) {
          lblX = cx + 4;
          lblAnc = "start";
        }
      }
      svg.append(stem, M(lblX, g.y0 - 3.5, "L" + L, { "font-size": 8.8, fill: eb.text, "text-anchor": lblAnc }));
    });
  }

  let cedBodyEl = null;
  if (hasCed) {
    const ced = feats.ced_boundary;
    const xa = g.xr(Math.max(0, ced - 4));
    const xb = Math.max(xa + 8, g.xr(ced) - 2);
    const cTop = g.engramCedStacked ? 69 : 46;
    const cMid = g.engramCedStacked ? 81 : 64;
    const cBot = g.engramCedStacked ? 93 : 82;
    const cNeckHalf = g.engramCedStacked ? 4.5 : 6;
    cedBodyEl = s("path", {
      d: `M${_n2(xa)} ${cTop}L${_n2(xb)} ${cMid - cNeckHalf}V${cMid + cNeckHalf}L${_n2(xa)} ${cBot}Z`,
      fill: "var(--tok)", "fill-opacity": 0.18, stroke: "var(--tok-t)", "stroke-opacity": 0.85, "stroke-width": 1.1,
    });
    const cedTitle = `CED CONE${feats.ced_cone_rows ? " · " + fint(feats.ced_cone_rows) + " ROWS" : ""}`;
    const cedSubFull = `prompt rows stop at L${ced - 1}; only the suffix cone crosses`;
    const cedSubShort = `suffix cone ${_formatRange(ced, g.N - 1)}`;

    // In stacked mode, start CED text past any Engram stem that falls inside the CED label zone
    let labelStart = xb + 9;
    if (g.engramCedStacked) {
      const blockingStems = engStemXs.filter((sx) => sx >= xb - 4 && sx <= xb + 190);
      if (blockingStems.length) {
        labelStart = Math.max(labelStart, Math.max(...blockingStems) + 10);
      }
    }

    const rightSpace = (FAB.portL - 12) - labelStart;
    const cedTitleX = rightSpace >= 135 ? labelStart : FAB.portL - 12;
    const cedTitleAnc = rightSpace >= 135 ? "start" : "end";

    const engRightEdge = hasEngram ? (g.x0 + 244) : g.x0;
    const leftClearForSub = xa - 8 - engRightEdge;
    let cedSub = cedSubFull;
    let cedSubX = labelStart;
    let cedSubAnc = "start";
    if (rightSpace >= 265) {
      cedSub = cedSubFull;
      cedSubX = labelStart;
      cedSubAnc = "start";
    } else if (rightSpace >= 120) {
      cedSub = cedSubShort;
      cedSubX = labelStart;
      cedSubAnc = "start";
    } else if (leftClearForSub >= 250) {
      cedSub = cedSubFull;
      cedSubX = xa - 8;
      cedSubAnc = "end";
    } else {
      cedSub = cedSubShort;
      cedSubX = FAB.portL - 12;
      cedSubAnc = "end";
    }
    svg.append(
      cedBodyEl,
      s("path", { d: `M${_n2(xb)} ${cMid}H${_n2(g.railEnd - 3)}`, stroke: "var(--tok-t)", "stroke-opacity": 0.58, "stroke-width": 1.3 }),
      T(cedTitleX, cTop + 8, cedTitle, { fill: "var(--tok-t)", "font-size": 10, "text-anchor": cedTitleAnc }),
      M(cedSubX, cBot - 3, cedSub, { "font-size": 8.8, fill: "var(--ink-3)", "text-anchor": cedSubAnc })
    );
  }

  if (!hasEngram && !hasCed) {
    const qClean = model.quant && String(model.quant).toLowerCase() !== "unknown" ? ` · ${model.quant}` : "";
    const specTxt = `${model.name || "Model"}${qClean} · ${g.N}L · ${model.experts || "?"}E · top-${model.topk || "?"}${model.params_total_b ? ` · ${model.params_total_b}B (${model.params_active_b || "?"}B act)` : ""}`;
    svg.append(M(g.x0, 56, specTxt, { fill: "var(--ink-2)", "font-size": 10.6 }));
    if (denseLayers > 0 && denseLayers < g.N) {
      const dx1 = g.xr(denseLayers) - 2;
      // Avoid collision with K flag when K < 8
      const denseY = (isPrefixSplit && splitK < 8) ? 70 : 73;
      const denseLblX = (isPrefixSplit && splitK < 8 && splitK <= denseLayers + 4) ? g.xr(splitK) + 56 : dx1 + 7;
      svg.append(
        s("path", { d: `M${g.x0} ${denseY}H${_n2(dx1)}M${g.x0} ${denseY}V${denseY + 6}M${_n2(dx1)} ${denseY}V${denseY + 6}`, fill: "none", stroke: "var(--node-0-t)", "stroke-width": 1.1, "stroke-opacity": 0.72 }),
        M(denseLblX, denseY + 3, `${_formatRange(0, denseLayers - 1)} dense`, { "font-size": 9, fill: "var(--node-0-t)" })
      );
    }
  }

  // ── 2. V1 Left-Edge Mirror Bracket (Multi-GPU Coordinators) ──
  const rowGap = nC > 4 ? 1.5 : 3;
  const yTop = g.y0;
  const yBot = g.y0 + g.topH + g.sockGap;
  const hr = (g.topH - (nC - 1) * rowGap) / nC;
  const hb = (g.botH - (nC - 1) * rowGap) / nC;
  const topMid0 = yTop + hr / 2;
  const botMidLast = yBot + (nC - 1) * (hb + rowGap) + hb / 2;

  const tpPacketEls = [];
  if (g.tp && tpLink) {
    const med = linkMedium(tpLink);
    const isRdma = med === "rdma";
    const tpCol = isRdma ? "var(--cyan)" : "var(--node-0-t)";
    const bx = 30;
    let dAll = `M${bx + 12} ${_n2(topMid0)}H${bx}V${_n2(botMidLast)}H${bx + 12}`;
    for (let j = 0; j < nC; j++) {
      const yt = yTop + j * (hr + rowGap) + hr / 2;
      const yb = yBot + j * (hb + rowGap) + hb / 2;
      if (j > 0) dAll += `M${bx} ${_n2(yt)}H${bx + 12}`;
      if (j < nC - 1) dAll += `M${bx} ${_n2(yb)}H${bx + 12}`;
    }
    const dDown = `M${bx} ${_n2(topMid0)}V${_n2(botMidLast)}`;
    const dUp = `M${bx} ${_n2(botMidLast)}V${_n2(topMid0)}`;
    const p1 = s("path", { d: dDown, fill: "none", stroke: tpCol, "stroke-width": 2.8, "stroke-linecap": "round", "stroke-dasharray": "2.8 21.2", opacity: 0 });
    const p2 = s("path", { d: dUp, fill: "none", stroke: tpCol, "stroke-width": 2.8, "stroke-linecap": "round", "stroke-dasharray": "2.8 21.2", opacity: 0 });
    // Both paths travel forward along their own direction (dDown goes down, dUp goes up -> both use dir: -1!)
    tpPacketEls.push({ el: p1, dir: -1, period: 24, phase: 0 }, { el: p2, dir: -1, period: 24, phase: 12 });
    const lblText = `${_formatSpeedLabel(tpLink)} · TP=${nC}`;
    const rotLbl = T(0, 0, lblText, {
      "font-size": 9.5,
      fill: tpCol,
      "text-anchor": "middle",
      transform: `translate(${bx - 7} ${_n2((topMid0 + botMidLast) / 2)}) rotate(-90)`,
    });
    svg.append(
      s("path", { d: dAll, fill: "none", stroke: tpCol, "stroke-width": 1.6, "stroke-dasharray": "4 3", "stroke-opacity": 0.82 }),
      p1, p2, rotLbl
    );
  }

  // Coordinator GPU row labels (scale down cleanly for >4 GPUs so labels never overlap)
  const devFont = nC > 4 ? 7 : 9;
  const labelStride = nC > 6 ? 2 : 1;
  cDevs.forEach((dev, j) => {
    if (j % labelStride !== 0 && j !== nC - 1) return;
    const yt = yTop + j * (hr + rowGap) + hr / 2 + devFont * 0.35;
    const yb = yBot + j * (hb + rowGap) + hb / 2 + devFont * 0.35;
    svg.append(
      M(g.x0 - 7, yt, dev.name, { "text-anchor": "end", "font-size": devFont, fill: "var(--node-0-t)" }),
      M(g.x0 - 7, yb, dev.name, { "text-anchor": "end", "font-size": devFont, fill: "var(--node-0-t)", opacity: 0.65 })
    );
  });

  // ── 3. Universal N-Layer Rail (Multi-GPU Green Rows + Hollow Worker Socket Rows with ∨ Chevrons) ──
  const layersArr = pl.layers || [];
  const byLayer = {};
  layersArr.forEach((l) => { byLayer[l.layer] = l; });
  const kvSrc = new Set(feats.kv_source_layers || []);
  const engSet = new Set(feats.engram_layers || []);
  const tapSet = new Set((drafter && Array.isArray(drafter.tap_layers)) ? drafter.tap_layers : []);
  const labelStep = g.N > 50 ? 10 : 5;
  const gc = [];
  const gmByColor = {};
  const gkByColor = {};
  const pushBox = (map, colKey, box) => {
    if (!map[colKey]) map[colKey] = [];
    map[colKey].push(box);
  };

  for (let i = 0; i < g.N; i++) {
    const info = byLayer[i] || { layer: i, attention_node: coord.id, local_complete: true, experts: { [coord.id]: model.experts || 1 } };
    const x = g.xr(i);
    const exps = info.experts || {};
    const expEntries = Object.entries(exps).filter(([, v]) => v > 0);
    const totalExp = expEntries.reduce((a, [, v]) => a + v, 0) || 1;
    const isLocalOnly = info.local_complete;
    const isDense = i < denseLayers;
    const hitEls = [];

    // Top band: Attention + KV on every coordinator GPU row
    cDevs.forEach((dev, j) => {
      const ry = yTop + j * (hr + rowGap);
      gc.push([x, ry, g.w, hr]);
      const r = s("rect", {
        x, y: ry, width: g.w, height: hr,
        fill: cMap[coord.id]?.fill || "var(--node-0)",
        "fill-opacity": isDense ? 0.38 : (isLocalOnly ? 0.28 : 0.20),
        stroke: cMap[coord.id]?.fill || "var(--node-0)",
        "stroke-opacity": 0.82,
        "stroke-width": 0.85,
      });
      svg.append(r);
      hitEls.push(r);
    });

    if (kvSrc.has(i)) {
      svg.append(s("path", { d: `M${_n2(x + 1.8)} ${yTop + 4}h${_n2(Math.max(1, g.w - 3.6))}`, stroke: "var(--ink-1)", "stroke-opacity": 0.85, "stroke-width": 1.8 }));
    }

    // Bottom band: local MoE green rows OR hollow worker socket rows with ∨ chevrons
    if (isLocalOnly) {
      cDevs.forEach((dev, j) => {
        const ry = yBot + j * (hb + rowGap);
        gc.push([x, ry, g.w, hb]);
        const r = s("rect", {
          x, y: ry, width: g.w, height: hb,
          fill: cMap[coord.id]?.fill || "var(--node-0)",
          "fill-opacity": isDense ? 0.38 : 0.28,
          stroke: cMap[coord.id]?.fill || "var(--node-0)",
          "stroke-opacity": 0.82,
          "stroke-width": 0.85,
        });
        svg.append(r);
        hitEls.push(r);
      });
    } else {
      const slotGap = nW > 1 ? 3 : 0;
      const activeRem = workers.map((wk, k) => ({ wk, k, cnt: Number(exps[wk.id] || 0) })).filter((q) => q.cnt > 0);
      const localRemCnt = cNodes.reduce((acc, cn) => acc + Number(exps[cn.id] || 0), 0);
      const segments = [];
      if (localRemCnt > 0) {
        segments.push({ nid: coord.id, cnt: localRemCnt, col: cMap[coord.id]?.fill || "var(--node-0)", bright: cMap[coord.id]?.bright || "var(--node-0-t)", isCoord: true });
      }
      activeRem.forEach((q) => {
        segments.push({ nid: q.wk.id, cnt: q.cnt, col: cMap[q.wk.id]?.fill || "var(--node-1)", bright: cMap[q.wk.id]?.bright || "var(--node-1-t)", isCoord: false, wIdx: q.k });
      });
      if (!segments.length && workers[0]) {
        segments.push({ nid: workers[0].id, cnt: totalExp, col: cMap[workers[0].id]?.fill || "var(--node-1)", bright: cMap[workers[0].id]?.bright || "var(--node-1-t)", isCoord: false, wIdx: 0 });
      }
      const isLayerSharded = nW > 1 && activeRem.length === 1 && localRemCnt === 0;
      if (isLayerSharded) {
        const sh = (g.botH - (nW - 1) * slotGap) / nW;
        const q = activeRem[0];
        const sy = yBot + q.k * (sh + slotGap);
        const col = cMap[q.wk.id]?.fill || "var(--node-1)";
        const bright = cMap[q.wk.id]?.bright || "var(--node-1-t)";
        pushBox(gmByColor, bright, [x + 0.4, sy, Math.max(1, g.w - 0.8), sh]);
        const r = s("rect", {
          x: x + 0.4, y: sy, width: Math.max(1, g.w - 0.8), height: sh,
          fill: col, "fill-opacity": q.k % 2 ? 0.16 : 0.10, stroke: col, "stroke-opacity": 0.82, "stroke-width": 0.9,
        });
        svg.append(r);
        hitEls.push(r);
        if (g.w >= 6 && sh >= 12) {
          svg.append(s("path", { d: `M${_n2(x + g.w / 2 - 2.2)} ${_n2(sy + sh - 6)}l2.2 2.8l2.2-2.8`, fill: "none", stroke: bright, "stroke-opacity": 0.85, "stroke-width": 1 }));
        }
      } else {
        const segTotal = segments.reduce((a, b) => a + b.cnt, 0) || 1;
        const availH = g.botH - Math.max(0, segments.length - 1) * 2.5;
        let curY = yBot;
        segments.forEach((seg, sIdx) => {
          const sh = Math.max(3, (seg.cnt / segTotal) * availH);
          const clampH = Math.min(sh, yBot + g.botH - curY);
          if (seg.isCoord) gc.push([x + 0.4, curY, Math.max(1, g.w - 0.8), clampH]);
          else pushBox(gmByColor, seg.bright, [x + 0.4, curY, Math.max(1, g.w - 0.8), clampH]);
          const r = s("rect", {
            x: x + 0.4, y: curY, width: Math.max(1, g.w - 0.8), height: clampH,
            fill: seg.col, "fill-opacity": seg.isCoord ? 0.30 : (sIdx % 2 ? 0.16 : 0.10),
            stroke: seg.col, "stroke-opacity": 0.82, "stroke-width": 0.9,
          });
          svg.append(r);
          hitEls.push(r);
          if (!seg.isCoord && g.w >= 6 && clampH >= 12) {
            svg.append(s("path", { d: `M${_n2(x + g.w / 2 - 2.2)} ${_n2(curY + clampH - 6)}l2.2 2.8l2.2-2.8`, fill: "none", stroke: seg.bright, "stroke-opacity": 0.85, "stroke-width": 1 }));
          }
          curY += sh + 2.5;
        });
      }
    }

    const tipRows = [
      ["attention + KV", g.tp ? `${cDevs.map((d) => d.name).join(" ∥ ")} (TP=${nC})` : coord.label],
      ...expEntries.map(([nid, cnt]) => {
        const nd = ns.find((z) => z.id === nid);
        return Object.assign([`${nd ? nd.label : nid} experts`, `${cnt} / ${totalExp} (${pct(cnt / totalExp)})`], { key: cMap[nid]?.bright });
      }),
    ];
    if (isDense) tipRows.push(["layer kind", "dense (local complete)"]);
    if (info.bits != null) tipRows.push(["bitwidth", `${info.bits}-bit`]);
    if (engSet.has(i)) {
      const eGib = opts.engramGib ?? feats.engram_gib?.total ?? null;
      tipRows.push(["engram", eGib != null ? `${fmt(eGib, 1)} GiB table fetch` : "table fetch"]);
    }
    if (kvSrc.has(i)) tipRows.push(["KV source", "yes"]);
    if (hasCed && i >= feats.ced_boundary) {
      tipRows.push(["CED suffix cone", feats.ced_cone_rows ? `${fint(feats.ced_cone_rows)} rows` : "active"]);
    }
    if (tapSet.has(i) && drafter) tipRows.push(["drafter tap", drafter.name]);
    if (!isLocalOnly && model.wire_req_bytes) tipRows.push(["wire / row", `→ ${fint(model.wire_req_bytes)} B · ← ${fint(model.wire_resp_bytes || model.wire_req_bytes)} B`]);
    hitEls.forEach((el) => Tip.bind(el, () => ({ title: `Layer ${i} · ${String(pl.policy || "prefix").toUpperCase()}`, rows: tipRows, src: pl.spec || pl.summary })));

    if (tapSet.has(i) && drafter) {
      svg.append(s("path", { d: `M${_n2(x + g.w / 2 - 3.2)} ${g.y0 - 4}l3.2-5.5l3.2 5.5z`, fill: "var(--tok-t)" }));
    }
    if ((i % labelStep === 0 && (g.N - 1 - i) > 2) || i === g.N - 1) {
      svg.append(M(x + g.w / 2, g.y0 + g.railH + 13, (i === 0 ? "L" : "") + i, { "text-anchor": "middle", "font-size": 9, fill: "var(--ink-3)" }));
    }
  }

  // Midpoint K divider flag (using precomputed kFlagBounds)
  if (isPrefixSplit && kFlagBounds) {
    svg.append(
      s("path", { d: `M${_n2(kFlagBounds.kx)} ${kFlagBounds.y0}V${g.busY[g.busY.length - 1] + 10}`, stroke: "var(--ink-1)", "stroke-width": 1.5 }),
      s("rect", { x: kFlagBounds.x0, y: kFlagBounds.y0, width: 47, height: 16, fill: "var(--ink-1)" }),
      s("text", { x: kFlagBounds.x0 + 23.5, y: kFlagBounds.y0 + 12, "text-anchor": "middle", fill: "var(--plane)", "font-family": "var(--f-fig)", "font-weight": 700, "font-size": 11.5 }, "K = " + splitK)
    );
  }

  // LM Head + Drafter block + Second-Half Drafter Strip (clipped cleanly to strip width!)
  const hx = g.railEnd + 10;
  const hw = FAB.headW;
  const lmHeadEl = s("rect", {
    x: hx, y: yTop, width: hw, height: drafter ? g.topH : g.railH,
    fill: cMap[coord.id]?.fill || "var(--node-0)", "fill-opacity": 0.22, stroke: cMap[coord.id]?.fill || "var(--node-0)",
  });
  svg.append(
    lmHeadEl,
    T(hx + hw / 2, yTop + (drafter ? g.topH / 2 - 8 : g.railH / 2 - 6), "LM", { "text-anchor": "middle", fill: "var(--ink-1)" }),
    T(hx + hw / 2, yTop + (drafter ? g.topH / 2 + 6 : g.railH / 2 + 8), "HEAD", { "text-anchor": "middle", fill: "var(--ink-1)" }),
    M(hx + hw / 2, yTop + (drafter ? g.topH / 2 + 20 : g.railH / 2 + 22), "BF16", { "text-anchor": "middle", "font-size": 8.5, fill: "var(--ink-3)" })
  );

  let drafterEl = null;
  let dsBarEl = null;
  if (drafter) {
    const drName = String(drafter.name || "DRAFT").toUpperCase();
    const drFont = drName.length > 9 ? 7.8 : drName.length > 7 ? 8.8 : 10;
    drafterEl = s("rect", {
      x: hx, y: yBot, width: hw, height: g.botH,
      fill: "var(--tok)", "fill-opacity": 0.22, stroke: "var(--tok)",
    });
    svg.append(
      drafterEl,
      T(hx + hw / 2, yBot + g.botH / 2 - 2, drName.slice(0, 12), { "text-anchor": "middle", fill: "var(--ink-1)", "font-size": drFont, "letter-spacing": drName.length > 8 ? "0.4" : "1.1" }),
      M(hx + hw / 2, yBot + g.botH / 2 + 13, drafter.block ? "×" + drafter.block : "spec", { "text-anchor": "middle", "font-size": 9.5, fill: "var(--tok-t)" })
    );
    if (g.remoteIndices.length) {
      const dsY = g.y0 + g.railH + 20;
      const dsH = 15;
      const dsX1 = hx + hw;
      const dsX0 = Math.min(dsX1 - 116, Math.max(g.x0, busStartX + 2));
      const dsW = Math.max(116, dsX1 - dsX0);
      const dsClipId = `dsc-${uid}`;
      defs.append(s("clipPath", { id: dsClipId }, s("rect", { x: dsX0 + 4, y: dsY, width: Math.max(20, dsW - 8), height: dsH })));
      const tapStr = Array.isArray(drafter.tap_layers) && drafter.tap_layers.length
        ? ` · TAPS ${drafter.tap_layers.map((L) => "L" + L).join(", ")}`
        : "";
      const fullLbl = `${drName}${drafter.block ? " ×" + drafter.block : ""} VERIFY${hasCed ? " · SUFFIX CONE" : ""}${tapStr}`;
      const shortLbl = `${drName}${drafter.block ? " ×" + drafter.block : ""} VERIFY`;
      const dsLbl = dsW >= fullLbl.length * 5.6 + 16 ? fullLbl : (dsW >= shortLbl.length * 5.6 + 16 ? shortLbl : drName);
      dsBarEl = s("rect", {
        x: dsX0, y: dsY, width: dsW, height: dsH, rx: 2,
        fill: "var(--tok)", "fill-opacity": 0.14, stroke: "var(--tok)", "stroke-opacity": 0.75, "stroke-width": 1,
      });
      svg.append(
        dsBarEl,
        s("g", { "clip-path": `url(#${dsClipId})` }, T(dsX0 + 8, dsY + 11, dsLbl, { "font-size": 9, fill: "var(--tok-t)" })),
        s("path", { d: `M${_n2(hx + hw / 2)} ${yBot + g.botH}V${dsY}`, stroke: "var(--tok-t)", "stroke-width": 1.2, "stroke-opacity": 0.8 })
      );
    }
  }

  // ── 4. Clean Middle Fabric Pane (100% Coordinator ⇄ Worker Networking; supports heterogeneous links) ──
  const WX = (FAB.portL + FAB.portR) / 2;
  const primaryLink = aLinks[0] || null;
  if (nW === 0) {
    svg.append(
      s("text", { x: WX, y: 112, "text-anchor": "middle", fill: "var(--ink-2)", "font-family": "var(--f-fig)", "font-weight": 700, "font-size": 24 }, "LOCAL ONLY"),
      M(WX, 134, "no remote AFD wire", { "text-anchor": "middle", "font-size": 9.5 }),
      s("path", { d: `M${FAB.portL + 22} 152H${FAB.portR - 22}`, stroke: "var(--line-2)" }),
      M(WX, 176, `${g.N} local layers`, { "text-anchor": "middle", fill: "var(--ink-2)", "font-size": 11 }),
      M(WX, 195, "0 remote workers", { "text-anchor": "middle", fill: "var(--ink-3)" })
    );
  } else {
    const effPrimary = primaryLink || { from: coord.id, to: workers[0]?.id || "worker", transport: "tcp", label: "AFD" };
    const distinctSpds = [...new Set(aLinks.map((lk) => _formatSpeedLabel(lk)))];
    const isHeteroLinks = distinctSpds.length > 1;
    let bigSpd;
    if (isHeteroLinks) {
      bigSpd = aLinks.slice(0, 2).map((lk) => _shortSpeedToken(lk)).join(" + ") + (aLinks.length > 2 ? "…" : "");
    } else {
      const baseSpd = _formatSpeedLabel(effPrimary);
      bigSpd = (nW > 1 && aLinks.length >= nW) ? `${nW}× ${baseSpd}` : baseSpd;
    }
    const bigFontSize = bigSpd.length > 13 ? 19 : bigSpd.length > 10 ? 23 : bigSpd.length > 7 ? 27 : 32;
    const primaryCol = mediaSet.size === 1 && (mediaSet.has("rdma") || mediaSet.has("tb5")) ? "var(--cyan)" : "var(--ink-1)";

    const kibPerStep = stepData?.wire?.kib_per_window ?? null;
    const rpcsWin = stepData?.rpcs_per_window ?? null;
    const wireOnlyUs = (m && rpcsWin) ? (m.wire_only * 1000 / Math.max(1, rpcsWin)) : effPrimary.rtt_us;
    const line1 = kibPerStep != null ? `${fint(kibPerStep)} KiB per step` : `${g.remoteIndices.length} remote layers`;
    const line2 = rpcsWin != null
      ? `${fmt(rpcsWin, 1)} round trips · ${fint(wireOnlyUs)} µs wire`
      : (isHeteroLinks
          ? `${aLinks.length} heterogeneous links`
          : (effPrimary.rtt_us ? `${fmt(effPrimary.rtt_us, 0)} µs RTT · ${nW > 1 ? `parallel ${nW}w` : "AFD RPC"}` : `${nW} worker${nW > 1 ? "s" : ""} · AFD RPC`));
    const subLine = isHeteroLinks
      ? aLinks.slice(0, 2).map((lk) => `${_shortSpeedToken(lk)}${lk.rtt_us ? ` ${fmt(lk.rtt_us, 0)}µs` : ""}`).join(" · ")
      : _shortLinkSub(effPrimary);

    svg.append(
      s("text", { x: WX, y: 112, "text-anchor": "middle", fill: primaryCol, "font-family": "var(--f-fig)", "font-weight": 700, "font-size": bigFontSize }, bigSpd),
      M(WX, 134, subLine, { "text-anchor": "middle", "font-size": 9.5 }),
      s("path", { d: `M${FAB.portL + 22} 152H${FAB.portR - 22}`, stroke: "var(--line-2)" }),
      M(WX, 176, line1, { "text-anchor": "middle", fill: "var(--wire-t)", "font-size": 11 }),
      M(WX, 195, line2, { "text-anchor": "middle", fill: "var(--ink-2)" }),
      model.wire_req_bytes
        ? M(WX, 218, `per row → ${fint(model.wire_req_bytes)} B  ← ${fint(model.wire_resp_bytes || model.wire_req_bytes)} B`, { "text-anchor": "middle", "font-size": 9, fill: "var(--ink-3)" })
        : null
    );
  }

  // ── 5. Right Pane: Worker Comb(s), Midpoint Bus → Riser → Comb Rails, Residency, Peer Bracket, Sentinels ──
  const combBoxes = [];
  const busPacketEls = [];
  const peerPacketEls = [];
  const combStep = g.nRem > 30 ? 10 : 5;

  if (nW === 0) {
    svg.append(
      T(FAB.mx0, 54, "NO REMOTE WORKERS", { fill: "var(--ink-3)", "font-size": 10.5 }),
      M(FAB.mx0, 84, "Coordinator-only execution", { fill: "var(--ink-2)", "font-size": 10.5 }),
      M(FAB.mx0, 102, `All ${g.N} layers stay on ${coord.label}`, { fill: "var(--ink-3)", "font-size": 9.5 })
    );
  } else if (nW === 1) {
    const wk = workers[0];
    const mY = 80;
    const mH = 74;
    const distY = [170, 179];
    combBoxes.push({ wk, mY, mH, distY });

    if (g.remoteIndices.length) {
      const mEnd = FAB.mx0 + g.nRem * g.pm - 2;
      const effPrimary = primaryLink || { transport: "tcp" };
      const isCyanLink = linkMedium(effPrimary) === "rdma" || linkMedium(effPrimary) === "tb5";
      const wCol = isCyanLink ? "var(--cyan)" : "var(--wire-t)";
      const wBase = isCyanLink ? "var(--cyan)" : "var(--wire)";
      [0, 1].forEach((lane) => {
        const by = g.busY[lane];
        const rx = g.riserX[lane];
        const dy = distY[lane];
        const pkF = s("path", { d: `M${_n2(busStartX)} ${by - 2}H${FAB.portR}`, fill: "none", stroke: "var(--pkt)", "stroke-width": 3.8, "stroke-linecap": "round", "stroke-dasharray": "4 44", opacity: 0 });
        const pkR = s("path", { d: `M${FAB.portR} ${by + 2}H${_n2(busStartX)}`, fill: "none", stroke: "var(--pkt)", "stroke-width": 3.8, "stroke-linecap": "round", "stroke-dasharray": "4 44", opacity: 0 });
        // pkR path is drawn right->left, so dir: -1 moves packets forward along pkR (worker -> coordinator)
        busPacketEls.push({ lane, el: pkF, dir: -1, period: 48, phase: 0 }, { lane, el: pkR, dir: -1, period: 48, phase: 24 });
        svg.append(
          s("path", { d: `M${_n2(busStartX)} ${by}H${rx}V${dy}H${_n2(mEnd)}`, fill: "none", stroke: wBase, "stroke-opacity": 0.62, "stroke-width": 1.4 }),
          s("path", { d: `M${FAB.portL} ${by - 2.5}H${FAB.portR}`, fill: "none", stroke: wCol, "stroke-width": 1.4, "stroke-opacity": 0.58 }),
          s("path", { d: `M${FAB.portR} ${by + 2.5}H${FAB.portL}`, fill: "none", stroke: wCol, "stroke-width": 1.4, "stroke-opacity": 0.58 }),
          pkF, pkR,
          s("rect", { x: FAB.portL - 5, y: by - 5, width: 10, height: 10, fill: "var(--screen)", stroke: wCol }),
          s("rect", { x: FAB.portR - 5, y: by - 5, width: 10, height: 10, fill: "var(--screen)", stroke: wCol }),
          T(FAB.portL + 10, by + (lane ? 16 : -9), `LANE ${"AB"[lane]} · SOCKET ${lane} · MICROBATCH ${lane}`, { "font-size": 9.2, fill: "var(--ink-2)" })
        );
      });
    }

    const rawQ = String(model.quant || "").trim();
    const qLbl = rawQ && rawQ.toLowerCase() !== "unknown" ? `${rawQ.split(" ")[0].toUpperCase()} ` : "";
    svg.append(T(FAB.mx0, 54, `OFFLOADED ${qLbl}EXPERTS (${g.remoteIndices.length} OF ${g.N})`, { fill: "var(--ink-2)", "font-size": 10.5 }));
    const wCol = cMap[wk.id]?.fill || "var(--node-1)";
    const wBright = cMap[wk.id]?.bright || "var(--node-1-t)";
    g.remoteIndices.forEach((li, idx) => {
      const x = FAB.mx0 + idx * g.pm;
      pushBox(gkByColor, wBright, [x, mY, g.wm, mH]);
      const r = s("rect", { x, y: mY, width: g.wm, height: mH, fill: wCol, "fill-opacity": 0.28, stroke: wCol, "stroke-opacity": 0.85, "stroke-width": 0.85 });
      svg.append(r);
      const cnt = Number((byLayer[li]?.experts || {})[wk.id] || model.experts || 0);
      Tip.bind(r, () => ({ title: `Layer ${li} · ${wk.label}`, rows: [["routed experts", `${cnt} / ${model.experts || cnt}`], ["node kind", wk.kind || "worker"]], src: pl.spec || "placement" }));
      if (idx === 0 || idx === g.remoteIndices.length - 1 || (idx % combStep === 0 && (g.remoteIndices.length - 1 - idx) > 3)) {
        svg.append(M(x + g.wm / 2, mY - 6, (idx === 0 ? "L" : "") + li, { "text-anchor": "middle", "font-size": 9, fill: "var(--ink-3)" }));
      }
    });

    const wm = memMap[wk.id] || {};
    const tot = wm.total_gib ?? wk.mem_total_gib ?? null;
    const lim = wm.limit_gib ?? wk.mem_limit_gib ?? tot;
    const act = wm.used_gib ?? null;
    const khUs = opts.keepHotUs ?? null;
    const khRef = opts.keepHotRefUs ?? null;
    const ly = khUs != null ? (khRef != null ? 276 : 250) : 226;

    if (khUs != null) {
      const ky = 220;
      if (khRef != null && khRef > 0) {
        const ratio = clamp(khUs / khRef, 0.6, 2.6);
        const kr = lin(0.6, 2.6, FAB.mx0, FAB.mx0 + FAB.mW);
        const coldRatio = opts.keepHotColdRatio ?? null;
        svg.append(
          T(FAB.mx0, ky - 12, "KEEPHOT · DVFS", { "font-size": 10 }),
          M(FAB.mx0 + FAB.mW, ky - 12, `${fint(khUs)} µs/RPC · ×${fmt(ratio, 2)} of hot`, { "text-anchor": "end", "font-size": 9 }),
          s("rect", { x: FAB.mx0, y: ky, width: FAB.mW, height: 8, fill: wCol, "fill-opacity": 0.16 }),
          s("rect", { x: kr(0.6), y: ky, width: kr(1.15) - kr(0.6), height: 8, fill: wCol, "fill-opacity": 0.55 }),
          s("path", { d: `M${_n2(kr(1))} ${ky - 3}v14${coldRatio != null ? ` M${_n2(kr(coldRatio))} ${ky - 3}v14` : ""}`, stroke: "var(--ink-2)" }),
          M(kr(1) - 4, ky + 20, "hot", { "text-anchor": "end", "font-size": 8.5, fill: "var(--ink-3)" }),
          coldRatio != null ? M(kr(coldRatio) + 4, ky + 20, "no keepHot", { "font-size": 8.5, fill: "var(--ink-3)" }) : null,
          s("path", { d: `M${_n2(kr(ratio))} ${ky - 1}l-4.5-6h9z`, fill: "var(--ink-1)" })
        );
      } else {
        svg.append(
          T(FAB.mx0, ky - 6, "WORKER RPC LATENCY", { "font-size": 10 }),
          M(FAB.mx0 + FAB.mW, ky - 6, `${fint(khUs)} µs/RPC`, { "text-anchor": "end", "font-size": 9.5, fill: "var(--ink-1)" }),
          s("path", { d: `M${FAB.mx0} ${ky + 4}H${FAB.mx0 + FAB.mW}`, stroke: "var(--line-2)" })
        );
      }
    }

    const wkDev = wk.device || wk.label || "";
    const wkSub = [wkDev, wk.bw_gb_s ? `${fint(wk.bw_gb_s)} GB/s` : ""].filter(Boolean).join(" · ");
    if (tot != null && tot > 0) {
      const lr = lin(0, tot, FAB.mx0, FAB.mx0 + FAB.mW);
      const barCol = (act != null && lim != null && lim > 0 && act / lim >= 0.95) ? "var(--caution)" : wCol;
      svg.append(
        T(FAB.mx0, ly - 10, `${wk.label.toUpperCase()} RESIDENCY`, { fill: wBright, "font-size": 10 }),
        M(FAB.mx0 + FAB.mW, ly - 10, act != null ? `${fmt(act, 1)} / ${fmt(lim, 0)} GiB (${fmt(tot, 0)} tot)` : `${fmt(tot, 0)} GiB ${wk.memory_type || ""}`, { "text-anchor": "end", "font-size": 9 }),
        s("rect", { x: FAB.mx0, y: ly, width: FAB.mW, height: 10, fill: wCol, "fill-opacity": 0.16 }),
        act != null ? s("rect", { x: FAB.mx0, y: ly, width: Math.max(2, lr(Math.min(act, tot)) - FAB.mx0), height: 10, fill: barCol }) : null,
        lim != null ? s("path", { d: `M${_n2(clamp(lr(lim), FAB.mx0, FAB.mx0 + FAB.mW))} ${ly - 3}v16`, stroke: "var(--ink-1)", "stroke-width": 1.25 }) : null
      );
      if (wkSub) svg.append(M(FAB.mx0, ly + 23, wkSub, { "font-size": 9, fill: "var(--ink-3)" }));
    } else {
      svg.append(
        T(FAB.mx0, ly - 10, `${wk.label.toUpperCase()} RESIDENCY`, { fill: wBright, "font-size": 10 }),
        M(FAB.mx0 + FAB.mW, ly - 10, act != null ? `${fmt(act, 1)} GiB active` : "capacity unreported", { "text-anchor": "end", "font-size": 9, fill: "var(--ink-3)" })
      );
      if (wkSub) svg.append(M(FAB.mx0, ly + 8, wkSub, { "font-size": 9, fill: "var(--ink-3)" }));
    }
  } else {
    // Multi-Worker (2..N workers): stacked combs, per-worker midpoint buses & risers, staggered peer brackets
    const kw = g.availCombW;
    const mH = nW === 2 ? 44 : 34;
    const rowPitch = nW === 2 ? 132 : 112;
    const startY = 74;
    const effPrimary = primaryLink || { transport: "tcp" };
    const distinctSpds = [...new Set(aLinks.map((lk) => _formatSpeedLabel(lk)))];
    const isHeteroLinks = distinctSpds.length > 1;

    workers.forEach((wk, k) => {
      const mY = startY + k * rowPitch;
      const distY = mY + mH + 12;
      combBoxes.push({ wk, mY, mH, distY });
      const lk = aLinks.find((l) => l.to === wk.id || l.from === wk.id) || aLinks[k] || effPrimary;
      const isCyanLink = linkMedium(lk) === "rdma" || linkMedium(lk) === "tb5";
      const wCol = isCyanLink ? "var(--cyan)" : "var(--wire-t)";
      const wBase = isCyanLink ? "var(--cyan)" : "var(--wire)";
      const by = g.busY[k];
      const rx = g.riserX[k];
      const mEnd = FAB.mx0 + g.nRem * g.pm - 2;

      if (g.remoteIndices.length) {
        const pkF = s("path", { d: `M${_n2(busStartX)} ${by - 2}H${FAB.portR}`, fill: "none", stroke: "var(--pkt)", "stroke-width": 3.8, "stroke-linecap": "round", "stroke-dasharray": "4 44", opacity: 0 });
        const pkR = s("path", { d: `M${FAB.portR} ${by + 2}H${_n2(busStartX)}`, fill: "none", stroke: "var(--pkt)", "stroke-width": 3.8, "stroke-linecap": "round", "stroke-dasharray": "4 44", opacity: 0 });
        busPacketEls.push({ wIdx: k, wid: wk.id, el: pkF, dir: -1, period: 48, phase: 0 }, { wIdx: k, wid: wk.id, el: pkR, dir: -1, period: 48, phase: 24 });
        const shardLbl = _workerShardTag(wk);
        const busDetail = isHeteroLinks ? _shortSpeedToken(lk) : (shardLbl || _shortSpeedToken(lk));
        const lblY = (nW === 2 && k === 1) ? by + 15 : by - 9;
        svg.append(
          s("path", { d: `M${_n2(busStartX)} ${by}H${rx}V${distY}H${_n2(mEnd)}`, fill: "none", stroke: wBase, "stroke-opacity": 0.65, "stroke-width": 1.4 }),
          s("path", { d: `M${FAB.portL} ${by - 2.5}H${FAB.portR}`, fill: "none", stroke: wCol, "stroke-width": 1.4, "stroke-opacity": 0.58 }),
          s("path", { d: `M${FAB.portR} ${by + 2.5}H${FAB.portL}`, fill: "none", stroke: wCol, "stroke-width": 1.4, "stroke-opacity": 0.58 }),
          pkF, pkR,
          s("rect", { x: FAB.portL - 5, y: by - 5, width: 10, height: 10, fill: "var(--screen)", stroke: wCol }),
          s("rect", { x: FAB.portR - 5, y: by - 5, width: 10, height: 10, fill: "var(--screen)", stroke: wCol }),
          T(FAB.portL + 10, lblY, `BUS ${k} · ${_shortWorkerBusName(wk.label)} (${busDetail})`, { "font-size": 8.8, fill: "var(--ink-2)" })
        );
      }

      // Worker comb header + cells (every worker labels its own owned layers!)
      const wFill = cMap[wk.id]?.fill || "var(--node-1)";
      const wBright = cMap[wk.id]?.bright || "var(--node-1-t)";
      const shardTag = _workerShardTag(wk);
      svg.append(
        T(FAB.mx0, mY - 15, `${wk.label.toUpperCase()}${shardTag ? " · " + shardTag : ""}`, { "font-size": 10, fill: wBright }),
        M(FAB.mx0 + kw, mY - 15, `${wk.kind.toUpperCase()}`, { "text-anchor": "end", "font-size": 8.5, fill: "var(--ink-3)" })
      );

      const wkOwned = [];
      g.remoteIndices.forEach((li, idx) => {
        const cnt = Number((byLayer[li]?.experts || {})[wk.id] || 0);
        if (cnt > 0) wkOwned.push({ li, idx, cnt });
      });
      const wkStep = wkOwned.length > 30 ? 10 : 5;
      wkOwned.forEach(({ li, idx, cnt }, oi) => {
        const x = FAB.mx0 + idx * g.pm;
        pushBox(gkByColor, wBright, [x, mY, g.wm, mH]);
        const r = s("rect", { x, y: mY, width: g.wm, height: mH, fill: wFill, "fill-opacity": 0.32, stroke: wBright, "stroke-opacity": 0.85, "stroke-width": 0.8 });
        svg.append(r);
        Tip.bind(r, () => ({ title: `Layer ${li} · ${wk.label}`, rows: [["routed experts", `${cnt} / ${model.experts || cnt}`], ["node kind", wk.kind || "worker"]], src: pl.spec || "placement" }));
        if (oi === 0 || oi === wkOwned.length - 1 || (oi % wkStep === 0 && (wkOwned.length - 1 - oi) > 3)) {
          svg.append(M(x + g.wm / 2, mY - 4, (oi === 0 ? "L" : "") + li, { "text-anchor": "middle", "font-size": 8, fill: "var(--ink-3)" }));
        }
      });

      const wm = memMap[wk.id] || {};
      const tot = wm.total_gib ?? wk.mem_total_gib ?? null;
      const lim = wm.limit_gib ?? wk.mem_limit_gib ?? tot;
      const act = wm.used_gib ?? null;
      const my = mY + mH + 28;
      if (tot != null && tot > 0) {
        const lr = lin(0, tot, FAB.mx0, FAB.mx0 + kw);
        const barCol = (act != null && lim != null && lim > 0 && act / lim >= 0.95) ? "var(--caution)" : wFill;
        svg.append(
          M(FAB.mx0, my - 5, String(wk.device || wk.label).slice(0, 26), { "font-size": 8.5, fill: "var(--ink-3)" }),
          M(FAB.mx0 + kw, my - 5, act != null ? `${fmt(act, 1)} / ${fmt(lim, 0)} GiB` : `${fmt(tot, 0)} GiB`, { "text-anchor": "end", "font-size": 8.5, fill: "var(--ink-1)" }),
          s("rect", { x: FAB.mx0, y: my, width: kw, height: 7, fill: wFill, "fill-opacity": 0.16 }),
          act != null ? s("rect", { x: FAB.mx0, y: my, width: Math.max(2, lr(Math.min(act, tot)) - FAB.mx0), height: 7, fill: barCol }) : null,
          lim != null ? s("path", { d: `M${_n2(clamp(lr(lim), FAB.mx0, FAB.mx0 + kw))} ${my - 2.5}v12`, stroke: "var(--ink-1)", "stroke-width": 1.1 }) : null
        );
      } else {
        svg.append(
          M(FAB.mx0, my - 5, String(wk.device || wk.label).slice(0, 26), { "font-size": 8.5, fill: "var(--ink-3)" }),
          M(FAB.mx0 + kw, my - 5, act != null ? `${fmt(act, 1)} GiB active` : "—", { "text-anchor": "end", "font-size": 8.5, fill: "var(--ink-3)" })
        );
      }
    });

    // Right-edge Peer Worker Bracket(s) — staggered tracks prevent overlap on 3+ worker meshes
    g.peerLayout.forEach(({ plk, lo, hi, track }) => {
      const cA = combBoxes[lo];
      const cB = combBoxes[hi];
      if (!cA || !cB) return;
      const px = g.W - 32 - (g.peerTrackCount - 1 - track) * g.peerTrackStep;
      const stubLen = g.peerTrackCount > 2 ? 6 : 8;
      const lblOff = g.peerTrackCount > 2 ? 9.5 : 11;
      const lblFont = g.peerTrackCount > 2 ? 8 : 9.2;
      const ya = cA.mY + cA.mH / 2;
      const yb = cB.mY + cB.mH / 2;
      const ym = (ya + yb) / 2;
      const pd = `M${px - stubLen} ${_n2(ya)}H${px}V${_n2(yb)}H${px - stubLen}`;
      const pCol = linkMedium(plk) === "tb4" ? "var(--wire-t)" : "var(--cyan)";
      const peerPkD = s("path", {
        d: `M${px} ${_n2(ya)}V${_n2(yb)}`,
        fill: "none", stroke: pCol, "stroke-width": 2.8, "stroke-linecap": "round", "stroke-dasharray": "3 29", opacity: 0,
      });
      const peerPkU = s("path", {
        d: `M${px} ${_n2(yb)}V${_n2(ya)}`,
        fill: "none", stroke: pCol, "stroke-width": 2.8, "stroke-linecap": "round", "stroke-dasharray": "3 29", opacity: 0,
      });
      peerPacketEls.push({ el: peerPkD, dir: -1, period: 32, phase: 0 }, { el: peerPkU, dir: -1, period: 32, phase: 16 });
      svg.append(
        s("path", { d: pd, fill: "none", stroke: pCol, "stroke-width": 1.6, "stroke-dasharray": "4 3" }),
        peerPkD, peerPkU,
        T(0, 0, plk.label || _formatSpeedLabel(plk), {
          "font-size": lblFont,
          fill: pCol,
          "text-anchor": "middle",
          transform: `translate(${_n2(px + lblOff)} ${_n2(ym)}) rotate(90)`,
        })
      );
    });
  }

  // Sentinels row safely anchored at bottom of right pane
  const sentY = g.H - 54;
  const sents = [
    ["SWAP", swapMb != null ? fmt(swapMb, 2) + " MB" : "—", swapMb != null && swapMb > 0],
    ["OVERFLOWS", ovf != null ? String(ovf) : "—", ovf != null && ovf > 0],
    ["GROWTH", grw != null ? grw + " B" : "—", grw != null && grw > 0],
  ];
  sents.forEach(([n, v, trip], i) => {
    const x = FAB.mx0 + i * 102;
    svg.append(
      s("circle", { cx: x + 4, cy: sentY, r: 3.5, fill: trip ? "var(--fault)" : "none", stroke: trip ? "var(--fault)" : "var(--ink-3)", "stroke-width": 1.5 }),
      T(x + 13, sentY + 4, n, { "font-size": 9.5 }),
      M(x + 13, sentY + 18, v, { fill: trip ? "var(--fault)" : "var(--ink-1)", "font-size": 10 })
    );
  });

  // ── 6. Bottom Legend & Placement Summary (clamped cleanly inside left pane!) ──
  const footY = g.busY[g.busY.length - 1] + 24;
  const cnTxt = cDevs.map((d) => d.name).join(" + ");
  if (isPrefixSplit) {
    const leftRng = _formatRange(0, splitK - 1);
    const rightRng = _formatRange(splitK, g.N - 1);
    const leftLbl = `${leftRng} COMPLETE ON ${cnTxt}${g.tp && tpLink ? ` (${_formatSpeedLabel(tpLink)})` : ""}`;
    const rightLblFull = `${rightRng} · ATTN + KV STAY · ROUTED MoE LEAVES TO BUS`;
    const rightLblShort = `${rightRng} · REMOTE MoE → BUS`;
    const rX = Math.max(g.x0 + leftLbl.length * 5.8 + 18, busStartX + 6);
    const availRight = (FAB.portL - 12) - rX;
    if (availRight >= rightLblFull.length * 5.6) {
      svg.append(
        T(g.x0, footY, leftLbl, { "font-size": 10, fill: "var(--ink-2)" }),
        T(rX, footY, rightLblFull, { "font-size": 10, fill: "var(--ink-2)" })
      );
    } else if (availRight >= rightLblShort.length * 5.6) {
      svg.append(
        T(g.x0, footY, leftLbl, { "font-size": 10, fill: "var(--ink-2)" }),
        T(rX, footY, rightLblShort, { "font-size": 10, fill: "var(--ink-2)" })
      );
    } else {
      svg.append(
        T(g.x0, footY, leftLbl.slice(0, 54), { "font-size": 10, fill: "var(--ink-2)" }),
        T(FAB.portL - 12, footY, rightLblShort, { "font-size": 10, fill: "var(--ink-2)", "text-anchor": "end" })
      );
    }
  } else {
    svg.append(T(g.x0, footY, `POLICY: ${String(pl.policy || "prefix").toUpperCase()} · ${pl.spec || ""} · ${(pl.summary || "").slice(0, 68)}`, { "font-size": 10, fill: "var(--ink-2)" }));
  }

  const legItems = [];
  if (kvSrc.size) legItems.push(["▬ KV source layer", "var(--ink-3)"]);
  if (denseLayers > 0) legItems.push([`■ ${_formatRange(0, denseLayers - 1)} dense`, "var(--node-0-t)"]);
  if (drafter) legItems.push([`▲ ${drafter.name} tap`, "var(--tok-t)"]);
  if (g.remoteIndices.length && nW > 0) {
    legItems.push(["▯∨ socket = routed experts leave to worker", "var(--node-1-t)"]);
    legItems.push(["— red packets = active wire", "var(--pkt)"]);
  }
  let lx = g.x0;
  legItems.forEach(([txt, col]) => {
    if (lx + txt.length * 5.4 > FAB.portL - 12) return;
    svg.append(M(lx, footY + 18, txt, { "font-size": 9, fill: col }));
    lx += txt.length * 5.5 + 16;
  });
  svg.append(
    M(g.x0, footY + 36, m
      ? `live · ${fmt(m.upper_total, 1)} ms upper wall hiding ${fmt(m.hidden, 1)} ms of ${fmt(m.wire_rtt, 1)} ms RTT (overlap ×${fmt(stepData.overlap, 2)})`
      : (opts.footerNote || "Schema-driven multi-node placement · hover any layer for exact split"),
    { fill: "var(--ink-2)", "font-size": 9.8 })
  );

  // ── 7. Live SVG Animation Layers (Per-Worker Color Sweeps + Active Drop/Rise Connectors) ──
  const mkGrad = (id, col) => {
    const gr = s("linearGradient", { id, x1: 0, x2: 1, y1: 0, y2: 0 });
    gr.append(
      s("stop", { offset: 0, "stop-color": col, "stop-opacity": 0 }),
      s("stop", { offset: 0.48, "stop-color": col, "stop-opacity": 0.22 }),
      s("stop", { offset: 0.84, "stop-color": col, "stop-opacity": 0.64 }),
      s("stop", { offset: 1, "stop-color": col, "stop-opacity": 0.96 })
    );
    return gr;
  };
  const mkClip = (id, boxes) => {
    const cp = s("clipPath", { id });
    boxes.forEach((b) => cp.append(s("rect", { x: _n2(b[0]), y: _n2(b[1]), width: _n2(b[2]), height: _n2(b[3]) })));
    return cp;
  };

  const gCoordId = `gc-${uid}`;
  const cCoordId = `cc-${uid}`;
  defs.append(mkGrad(gCoordId, "var(--node-0-t)"), mkClip(cCoordId, gc));
  const TW = Math.max(6 * g.p, 84);
  const TWm = Math.max(6 * g.pm, 54);
  const swCoord = s("rect", { x: -999, y: g.y0, width: TW, height: g.railH, fill: `url(#${gCoordId})` });
  svg.append(s("g", { "clip-path": `url(#${cCoordId})` }, swCoord));

  // Per-worker-color sweeps for sockets & combs (cyan for CUDA worker, violet for Metal worker!)
  const swSocks = [];
  const swCombs = [];
  const workerColors = [...new Set([...Object.keys(gmByColor), ...Object.keys(gkByColor)])];
  workerColors.forEach((col, ci) => {
    const gid = `gw-${ci}-${uid}`;
    defs.append(mkGrad(gid, col));
    if (gmByColor[col]?.length) {
      const cid = `cm-${ci}-${uid}`;
      defs.append(mkClip(cid, gmByColor[col]));
      const r = s("rect", { x: -999, y: yBot, width: TW, height: g.botH, fill: `url(#${gid})` });
      swSocks.push(r);
      svg.append(s("g", { "clip-path": `url(#${cid})` }, r));
    }
    if (gkByColor[col]?.length) {
      const cid = `ck-${ci}-${uid}`;
      defs.append(mkClip(cid, gkByColor[col]));
      const r = s("rect", { x: -999, y: 60, width: TWm, height: Math.max(240, g.H - 120), fill: `url(#${gid})` });
      swCombs.push(r);
      svg.append(s("g", { "clip-path": `url(#${cid})` }, r));
    }
  });

  // Mount live connectors & microbatch badges AFTER sweeps so A/B/EP badges always paint on top
  const connG = s("g", { class: "fab-live-connectors" });
  svg.append(connG);

  // Phi-driven animator (no CSS animation resets on 900 ms DOM re-renders; crisp standalone SVG export!)
  let lastLayer = -2;
  const setActiveFrame = (active, phi = 0) => {
    if (!active) {
      swCoord.setAttribute("x", "-999");
      swSocks.forEach((r) => r.setAttribute("x", "-999"));
      swCombs.forEach((r) => r.setAttribute("x", "-999"));
      connG.replaceChildren();
      tpPacketEls.forEach(({ el }) => el.setAttribute("opacity", "0"));
      busPacketEls.forEach(({ el }) => el.setAttribute("opacity", "0"));
      peerPacketEls.forEach(({ el }) => el.setAttribute("opacity", "0"));
      lastLayer = -2;
      return;
    }

    const locSeq = layersArr.filter((l) => l.local_complete).map((l) => l.layer);
    const remSeq = g.remoteIndices;
    const totalMs = Math.max(1, m?.wall || 1);
    const lmFrac = clamp((m?.lm_head || 0) / totalMs, 0.04, 0.12);
    const drFrac = drafter ? clamp((m?.drafter || 0) / totalMs, 0.04, 0.12) : 0;
    const bodyFrac = Math.max(0.2, 1 - lmFrac - drFrac);

    let aFrac;
    let uFrac;
    if (!locSeq.length) {
      aFrac = 0;
      uFrac = remSeq.length ? bodyFrac : 0;
    } else if (!remSeq.length) {
      aFrac = bodyFrac;
      uFrac = 0;
    } else {
      const rawA = clamp((m?.l0_to_k || 0) / totalMs, 0.08, bodyFrac - 0.12);
      const rawU = clamp((m?.upper_total || 0) / totalMs, 0.12, bodyFrac - rawA);
      const scale = bodyFrac / Math.max(1e-5, rawA + rawU);
      aFrac = rawA * scale;
      uFrac = rawU * scale;
    }

    let layer = g.N;
    let frac = 0;
    let phase = "lm";
    if (aFrac > 0 && phi < aFrac && locSeq.length) {
      phase = "local";
      const pos = (phi / Math.max(1e-5, aFrac)) * locSeq.length;
      const idx = Math.min(locSeq.length - 1, Math.floor(pos));
      layer = locSeq[idx];
      frac = pos - idx;
    } else if (uFrac > 0 && phi < aFrac + uFrac && remSeq.length) {
      phase = "remote";
      const pos = ((phi - aFrac) / Math.max(1e-5, uFrac)) * remSeq.length;
      const idx = Math.min(remSeq.length - 1, Math.floor(pos));
      layer = remSeq[idx];
      frac = pos - idx;
    } else if (phi < aFrac + uFrac + lmFrac) {
      phase = "lm";
      layer = g.N;
      frac = (phi - aFrac - uFrac) / Math.max(1e-5, lmFrac);
    } else {
      phase = drafter ? "drafter" : "lm";
      layer = g.N + 1;
      frac = 0.5;
    }

    // Slide gradients & phi-driven packet stroke-dashoffset smoothly every frame
    const xh = layer < g.N ? g.xr(layer) + frac * g.p : g.railEnd + frac * TW;
    swCoord.setAttribute("x", String(_n2(xh - TW)));
    swSocks.forEach((r) => r.setAttribute("x", String(_n2(xh - TW))));
    if (phase === "remote" && g.remPos[layer] != null) {
      const xmPos = g.xm(layer) + frac * g.pm;
      swCombs.forEach((r) => r.setAttribute("x", String(_n2(xmPos - TWm))));
    } else {
      swCombs.forEach((r) => r.setAttribute("x", "-999"));
    }

    const inL = layer < g.N;
    const isRem = phase === "remote";
    const info = byLayer[layer];
    const exps = info?.experts || {};

    // Continuous phi-driven dash offsets (6 cycles per step -> ~0.53s per loop, seamless across DOM rebuilds!)
    const pktCycles = phi * 6;
    tpPacketEls.forEach(({ el, dir, period, phase }) => {
      el.setAttribute("opacity", inL ? "1" : "0");
      if (inL) el.setAttribute("stroke-dashoffset", String(_n2(dir * ((pktCycles * period + (phase || 0)) % period))));
    });
    busPacketEls.forEach((b) => {
      let on = false;
      if (b.lane != null) {
        const remIdx = g.remPos[layer] ?? 0;
        on = isRem && (b.lane === 0 || remIdx > 0);
      } else {
        on = isRem && Number(exps[b.wid] || 0) > 0;
      }
      b.el.setAttribute("opacity", on ? "1" : "0");
      if (on) b.el.setAttribute("stroke-dashoffset", String(_n2(b.dir * ((pktCycles * b.period + (b.phase || 0)) % b.period))));
    });
    peerPacketEls.forEach(({ el, dir, period, phase }) => {
      el.setAttribute("opacity", isRem ? "1" : "0");
      if (isRem) el.setAttribute("stroke-dashoffset", String(_n2(dir * ((pktCycles * period + (phase || 0)) % period))));
    });

    if (layer === lastLayer) return;
    lastLayer = layer;
    lmHeadEl.setAttribute("fill-opacity", phase === "lm" ? "0.62" : "0.22");
    if (drafterEl) drafterEl.setAttribute("fill-opacity", phase === "drafter" ? "0.60" : "0.22");
    if (dsBarEl) dsBarEl.setAttribute("fill-opacity", (phase === "drafter" || tapSet.has(layer)) ? "0.36" : "0.14");
    if (engBoxEl) {
      engBoxEl.setAttribute("fill-opacity", (inL && engSet.has(layer)) ? "0.28" : "0.07");
      Object.entries(engStems).forEach(([L, el]) => {
        const hit = inL && Number(L) === layer;
        el.setAttribute("stroke-width", hit ? "2.6" : "1.35");
        el.setAttribute("stroke-opacity", hit ? "1" : "0.78");
      });
    }
    if (cedBodyEl) cedBodyEl.setAttribute("fill-opacity", (inL && layer >= feats.ced_boundary) ? "0.42" : "0.18");

    // Active drop/rise connector + microbatch ping-pong badge(s)
    connG.replaceChildren();
    if (!isRem || !combBoxes.length) return;
    const badgeY = (cx, idx) => {
      const base = g.y0 - 11 - idx * 12;
      const hitK = kFlagBounds && cx >= kFlagBounds.x0 - 8 && cx <= kFlagBounds.x1 + 8 && base <= kFlagBounds.y1 + 6;
      const hitStem = engStemXs.some((sx) => Math.abs(cx - sx) < 12) && base < g.y0;
      if (hitK || hitStem) {
        return g.y0 + 10 + idx * 13;
      }
      return base;
    };
    if (nW === 1) {
      const remIdx = g.remPos[layer] ?? 0;
      const lanes = [{ li: layer, idx: 0, lbl: "A" }];
      if (remIdx > 0) lanes.push({ li: remSeq[remIdx - 1], idx: 1, lbl: "B" });
      lanes.forEach(({ li, idx, lbl }) => {
        const cx = g.xr(li) + g.w / 2;
        const mx = g.xm(li) + g.wm / 2;
        const by = g.busY[idx];
        const rx = g.riserX[idx];
        const dy = combBoxes[0].distY[idx];
        const mBot = combBoxes[0].mY + combBoxes[0].mH;
        const cyB = badgeY(cx, idx);
        connG.append(
          s("path", { d: `M${_n2(cx)} ${g.y0 + g.railH}V${by}H${rx}V${dy}H${_n2(mx)}V${mBot}`, fill: "none", stroke: "var(--wire-t)", "stroke-width": idx === 0 ? 2.1 : 1.4, "stroke-opacity": idx === 0 ? 0.92 : 0.55 }),
          s("circle", { cx: _n2(cx), cy: cyB, r: 6.2, fill: "var(--tok-t)", stroke: "var(--screen)", "stroke-width": 1.8 }),
          s("text", { x: _n2(cx), y: cyB + 3.2, "text-anchor": "middle", fill: "var(--on-fill)", "font-family": "var(--f-mono)", "font-weight": 700, "font-size": 8.5 }, lbl)
        );
      });
    } else {
      const cx = g.xr(layer) + g.w / 2;
      const mx = g.xm(layer) + g.wm / 2;
      let activeCount = 0;
      combBoxes.forEach((cb, k) => {
        if (Number(exps[cb.wk.id] || 0) <= 0) return;
        activeCount += 1;
        const by = g.busY[k];
        const rx = g.riserX[k];
        const dy = cb.distY;
        const mBot = cb.mY + cb.mH;
        connG.append(
          s("path", { d: `M${_n2(cx)} ${g.y0 + g.railH}V${by}H${rx}V${dy}H${_n2(mx)}V${mBot}`, fill: "none", stroke: "var(--wire-t)", "stroke-width": 1.8, "stroke-opacity": 0.85 })
        );
      });
      if (activeCount > 0) {
        const cyB = badgeY(cx, 0);
        connG.append(
          s("circle", { cx: _n2(cx), cy: cyB, r: 6.5, fill: "var(--tok-t)", stroke: "var(--screen)", "stroke-width": 1.8 }),
          s("text", { x: _n2(cx), y: cyB + 3.2, "text-anchor": "middle", fill: "var(--on-fill)", "font-family": "var(--f-mono)", "font-weight": 700, "font-size": 7 }, activeCount > 1 ? "EP" : "W")
        );
      }
    }
  };

  return { svg, g, setActiveFrame };
}

export function render(props = {}) {
  const topo = props.topology || props.snapshot?.topology || null;
  const S = props.sample || null;
  const snap = props.snapshot || {};
  const stepData = props.stepData || S?.step || null;
  const cls = props.cls ?? "c12";
  if (!topo) return panel(cls, "Fabric", "awaiting cluster topology...", []);

  const m = stepData?.ms || null;
  const active = Boolean(S && S.state === "active" && m);
  const memMap = {};
  let perGpuVram = null;
  activeNodes(topo).forEach((n) => {
    const ns = snap.node_status?.[n.id] || {};
    const sw = S?.workers?.[n.id] || {};
    let used = sw.mem_active_gib ?? ns.used_gib ?? null;
    if (n.role === "coordinator" && Array.isArray(S?.gpu) && S.gpu.length) {
      if (S.gpu.length >= 2) {
        perGpuVram = S.gpu.map((x) => Number(x.vram_gib || 0));
      }
      used = S.gpu.reduce((a, x) => a + (x.vram_gib || 0), 0);
    }
    memMap[n.id] = { used_gib: used, total_gib: n.mem_total_gib, limit_gib: sw.mem_limit_gib || n.mem_limit_gib };
  });

  // Aggregate sentinels and keepHot across ALL reporting workers (never just worker 0!)
  const allWorkers = Object.values(S?.workers || {}).filter(Boolean);
  const totalOverflows = allWorkers.length
    ? allWorkers.reduce((a, w) => a + Number(w.overflows || 0), 0)
    : undefined;
  const maxGrowth = allWorkers.length
    ? Math.max(...allWorkers.map((w) => Number(w.growth_bytes || 0)))
    : undefined;
  const keepHotVals = allWorkers.map((w) => w.gpu_us_per_rpc).filter((v) => v != null && isFinite(v));
  const keepHotUs = keepHotVals.length ? Math.max(...keepHotVals) : null;

  const right = [
    h("span", {
      class: "chip",
      text: active
        ? `live burst · step ${fmt(m.wall, 1)} ms${S?.tok_s ? ` · ${fmt(S.tok_s, 1)} tok/s` : ""}`
        : (S?.state === "prefill" ? "prefill in progress" : "standby"),
    }),
  ];
  if (!props.exportMode && props.onToggleAnimate) {
    right.push(h("button", { class: "tbtn", "aria-pressed": Boolean(props.animate), text: "Animate", onclick: props.onToggleAnimate }));
  }

  const pan = panel(cls, "Fabric", `${topo.model?.name || "Model"} · ${topo.model?.layers || "?"}L · ${topo.placement?.policy || "prefix"}`, right);
  const scr = h("div", { class: "screen" });
  pan.append(scr);

  const { svg, g, setActiveFrame } = renderFabricSvg(topo, {
    memMap,
    perGpuVram,
    stepData,
    engramGib: S?.host?.engram_gib,
    keepHotUs,
    swapMb: S?.host?.swap_mb,
    overflows: totalOverflows,
    growthBytes: maxGrowth,
    patternSuffix: props.exportMode ? "live" : undefined,
  });
  scr.append(svg);

  const isLiveAnim = active || Boolean(props.exportMode && m);
  pan._fabricHandle = {
    svg,
    screen: scr,
    g,
    ctxState: { active: isLiveAnim, g, m, stepData, topo },
    paint: (phiVal) => setActiveFrame(isLiveAnim, phiVal),
  };
  if (props.exportMode) {
    pan._postMount = () => setActiveFrame(isLiveAnim, props.phi ?? 0.44);
  } else {
    setActiveFrame(isLiveAnim, props.phi ?? 0);
  }
  return pan;
}
