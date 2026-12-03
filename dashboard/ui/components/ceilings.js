// Live Console Per-Node Memory & Swap Ceilings for 2..N nodes.

import {
  fmt, panel, seal, meter, activeNodes, nodeColorMap,
} from "./core.js";

export function render(props = {}) {
  const topo = props.topology || props.snapshot?.topology || null;
  const snap = props.snapshot || {};
  const S = props.sample || null;
  const cMap = nodeColorMap(topo);
  const swapMb = S?.host?.swap_mb;
  const cls = props.cls ?? "c3";

  const swapSeal = swapMb == null
    ? seal("SWAP —", "na")
    : seal(`SWAP ${fmt(swapMb, 2)} MB`, swapMb > 0 ? "fault" : "ok");
  const pan = panel(cls, "Ceilings", `${activeNodes(topo).length} nodes`, [swapSeal]);

  activeNodes(topo).forEach((n) => {
    const ns = snap.node_status?.[n.id] || {};
    const sw = S?.workers?.[n.id] || {};
    let used = sw.mem_active_gib ?? ns.used_gib ?? null;
    if (n.role === "coordinator" && S?.gpu?.length) {
      used = S.gpu.reduce((a, g) => a + (g.vram_gib || 0), 0);
    }
    const tot = n.mem_total_gib || 128;
    const lim = sw.mem_limit_gib || n.mem_limit_gib || tot;
    const col = cMap[n.id]?.fill || "var(--node-0)";
    const notches = lim < tot ? [[lim / tot, `cap ${fmt(lim, 0)} GiB`]] : [];
    pan.append(
      meter(
        `${n.label} · ${(n.memory_type || n.kind).toUpperCase()}`,
        used != null ? fmt(used, 1) : "—",
        used != null ? "GiB" : "",
        used != null ? (used / Math.max(1, tot)) : 0,
        col,
        notches,
        used != null
          ? `${fmt(Math.max(0, lim - used), 1)} GiB under cap · ${fmt(tot, 1)} GiB total`
          : `unmonitored · ${fmt(tot, 1)} GiB total`
      )
    );
  });

  // CAPABILITY-GATED: Engram Host RAM meter ONLY when model advertises engram_layers
  const feats = topo?.model?.features || {};
  if (Array.isArray(feats.engram_layers) && feats.engram_layers.length > 0) {
    const engG = S?.host?.engram_gib ?? feats.engram_gib?.total ?? 0;
    const rssG = S?.host?.host_rss_gib ?? engG;
    const memTot = Math.max(256, rssG * 1.2);
    pan.append(
      meter(
        "Host RAM · Engram",
        fmt(rssG, 1),
        "GiB",
        rssG / memTot,
        "var(--node-0)",
        [[engG / memTot, `Engram L${feats.engram_layers.join("+L")}`]],
        `engram ${fmt(engG, 1)} GiB · ${S?.host?.active_snapshots || 0} snapshots`
      )
    );
  }
  return pan;
}
