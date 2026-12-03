// Benchmarks Per-Node Memory & Swap Footprint tile (used GiB vs hardware caps).

import {
  h, fmt, nodeColor, panel, meter, buildColorMap,
} from "./core.js";

export function render(props = {}) {
  const runs = props.runs || [];
  const colorById = buildColorMap(runs, props.colorById);
  const cls = props.cls ?? "c6";

  const memRuns = runs.filter((r) => (r.metrics?.memory?.nodes || []).length > 0);
  const pan = panel(cls, "Per-Node Memory & Swap Footprint", "used GiB vs hardware cap across all cluster nodes", []);

  if (!memRuns.length) {
    pan.append(h("div", { class: "note", text: "N/A — no per-node memory measurements in pinned runs." }));
    return pan;
  }

  const boxDiv = h("div", { style: "display:flex;flex-direction:column;gap:12px" });
  memRuns.forEach((r) => {
    const card = h("div", { style: "border:1px solid var(--line);background:var(--screen);padding:10px 12px;border-radius:var(--r)" });
    const ovf = r.metrics.memory.reserve_overflows;
    const swp = r.metrics.memory.swap_mb;
    const rightTxt = [
      swp != null ? `swap ${fmt(swp, 1)} MB` : null,
      ovf != null ? `ovf ${ovf}` : null,
    ].filter(Boolean).join(" · ");

    card.append(
      h("div", { style: "display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;gap:8px" },
        h("span", {}, h("i", { class: "pin-dot", style: `background:${colorById[r.id]}` }), h("b", { text: r.title })),
        h("span", { class: "mono", style: "font-size:10.5px;color:var(--ink-3)", text: rightTxt })
      )
    );
    r.metrics.memory.nodes.forEach((mn, idx) => {
      const tot = mn.total_gib || Math.max(1, mn.used_gib * 1.2);
      const lim = mn.limit_gib || tot;
      const col = mn.kind === "metal" ? "var(--node-1)" : nodeColor(idx, false);
      card.append(
        meter(
          `${mn.label} (${mn.kind})`,
          fmt(mn.used_gib, 1),
          `/ ${fmt(tot, 0)} GiB`,
          mn.used_gib / tot,
          col,
          lim < tot ? [[lim / tot, `cap ${fmt(lim, 0)} GiB`]] : [],
          `${fmt(Math.max(0, lim - mn.used_gib), 1)} GiB under cap`
        )
      );
    });
    boxDiv.append(card);
  });
  pan.append(boxDiv);
  return pan;
}
