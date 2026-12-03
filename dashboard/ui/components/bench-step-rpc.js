// Benchmarks Step Anatomy / Worker RPC Breakdown tile (per-step ms or per-RPC us).

import {
  h, s, fmt, fint, pct, lin, niceMax,
  Tip, panel, frame, buildColorMap,
} from "./core.js";

export function render(props = {}) {
  const runs = props.runs || [];
  const colorById = buildColorMap(runs, props.colorById);
  const cls = props.cls ?? "c6";

  const bdRuns = runs.filter((r) => r.metrics?.breakdown != null);
  const pan = panel(cls, "Step Anatomy / Worker RPC Breakdown", "measured per-step ms or per-RPC µs from receipts", []);

  if (!bdRuns.length) {
    pan.append(h("div", { class: "note", text: "N/A — none of the pinned runs include step or worker RPC timing breakdowns." }));
    return pan;
  }

  const boxDiv = h("div", { style: "display:flex;flex-direction:column;gap:10px" });
  const stepRuns = bdRuns.filter((r) => r.metrics.breakdown.kind === "step_ms");
  const rpcRuns = bdRuns.filter((r) => r.metrics.breakdown.kind === "worker_rpc");

  if (stepRuns.length) {
    const maxMs = niceMax(Math.max(...stepRuns.map((r) => r.metrics.breakdown.work_ms || r.metrics.breakdown.wall_ms || 10)) * 1.08, 5);
    const W = 720, H = 52 + stepRuns.length * 64;
    const f = frame(W, H, { l: 176, r: 96, t: 18, b: 28 });
    const { svg, box } = f;
    const X = lin(0, maxMs, box.x0, box.x1);
    for (let i = 0; i <= 5; i++) {
      const v = maxMs * i / 5, x = X(v);
      svg.append(
        s("path", { d: `M${x} ${box.y0}V${box.y1}`, stroke: i ? "var(--grat)" : "var(--grat-2)" }),
        f.M(x, box.y1 + 15, fmt(v, 0) + (i === 5 ? " ms" : ""), { "text-anchor": "middle", fill: "var(--ink-3)" })
      );
    }
    stepRuns.forEach((r, ri) => {
      const d = r.metrics.breakdown, ms = d.ms || {}, y = box.y0 + 8 + ri * 60;
      svg.append(
        f.T(8, y + 14, r.title.slice(0, 24).toUpperCase(), { fill: colorById[r.id], "font-size": 10 }),
        f.M(8, y + 32, `hidden ${pct(d.hidden_ratio)} · ×${fmt(d.overlap, 2)}`, { fill: "var(--ink-3)", "font-size": 9 })
      );
      const drawRow = (yy, segs) => {
        let acc = 0;
        segs.forEach(([lbl, v, col, op, hol]) => {
          if (!(v > 0)) return;
          const xa = X(acc), xb = X(acc + v);
          const rect = s("rect", {
            x: xa + 1, y: yy, width: Math.max(1.5, xb - xa - 2), height: 16,
            fill: hol ? "none" : col, "fill-opacity": op, stroke: hol ? "var(--ink-3)" : "none",
          });
          Tip.bind(rect, () => ({ title: `${r.title} · ${lbl}`, rows: [["per step", fmt(v, 2) + " ms"]], src: r.source?.file }));
          svg.append(rect);
          acc += v;
        });
        return acc;
      };
      const xw = drawRow(y, [
        ["local", ms.l0_to_k, "var(--node-0)", 1],
        ["coord up", ms.coord_upper_only, "var(--node-0)", 0.7],
        ["exposed wait", ms.exposed_wait, "", 1, true],
        ["lm", ms.lm_head, "var(--node-0)", 0.5],
        ["drafter", ms.drafter, "var(--tok)", 1],
      ]);
      const xk = drawRow(y + 20, [
        ["local", ms.l0_to_k, "var(--node-0)", 1],
        ["coord up", ms.coord_upper_only, "var(--node-0)", 0.7],
        ["wire Σ", ms.wire_only, "var(--wire)", 1],
        ["worker ovh", ms.worker_overhead, "var(--node-1)", 0.55],
        ["worker GPU", ms.worker_gpu, "var(--node-1)", 1],
        ["lm", ms.lm_head, "var(--node-0)", 0.5],
        ["drafter", ms.drafter, "var(--tok)", 1],
      ]);
      svg.append(
        f.F(X(xw) + 6, y + 13, fmt(d.wall_ms, 1) + " ms", { "font-size": 11.5 }),
        f.M(X(xk) + 6, y + 32, fmt(d.work_ms, 1) + " work", { fill: "var(--ink-3)", "font-size": 9.5 })
      );
    });
    const scr = h("div", { class: "screen" });
    scr.append(svg);
    boxDiv.append(scr);
  }

  if (rpcRuns.length) {
    const flat = rpcRuns.flatMap((r) => (r.metrics.breakdown.workers || []).map((w) => ({ r, w })));
    const maxUs = niceMax(Math.max(100, ...flat.map((x) => x.w.avg_rtt_us || 0)) * 1.12, 5);
    const W = 780, H = 46 + flat.length * 42;
    const f = frame(W, H, { l: 248, r: 120, t: 16, b: 28 });
    const { svg, box } = f;
    const X = lin(0, maxUs, box.x0, box.x1);
    for (let i = 0; i <= 5; i++) {
      const v = maxUs * i / 5, x = X(v);
      svg.append(
        s("path", { d: `M${x} ${box.y0}V${box.y1}`, stroke: i ? "var(--grat)" : "var(--grat-2)" }),
        f.M(x, box.y1 + 15, fint(v) + (i === 5 ? " µs" : ""), { "text-anchor": "middle", fill: "var(--ink-3)" })
      );
    }
    flat.forEach(({ r, w }, idx) => {
      const y = box.y0 + 8 + idx * 40;
      const mShort = (r.topology?.model?.name || r.title).replace(/HybridAFD\s*/i, "");
      const wShort = String(w.label || w.node_id || "worker").replace(/\s*\(CUDA RDMA\)/i, " RDMA").replace(/\s*\(256 GB\)/i, "").replace(/\s*\(128 GB\)/i, "");
      const rowLabel = `${mShort} · ${wShort}`;
      svg.append(f.T(8, y + 13, rowLabel.length > 36 ? rowLabel.slice(0, 35) + "…" : rowLabel, { fill: colorById[r.id], "font-size": 9.5 }));
      let acc = 0;
      [["wire", w.wire_only_us, "var(--wire)", 1], ["ovh", w.worker_ovh_us, "var(--node-1)", 0.55], ["GPU", w.avg_gpu_us, "var(--node-1)", 1]].forEach(([lbl, val, col, op]) => {
        if (!(val > 0)) return;
        const xa = X(acc), xb = X(acc + val);
        const rect = s("rect", { x: xa + 1, y, width: Math.max(1.5, xb - xa - 2), height: 18, fill: col, "fill-opacity": op });
        Tip.bind(rect, () => ({
          title: `${r.title} · ${w.label} (${lbl})`,
          rows: [[lbl, fint(val) + " µs"], ["total RTT", fint(w.avg_rtt_us) + " µs"], ["calls", fint(w.calls)]],
          src: r.source?.file,
        }));
        svg.append(rect);
        acc += val;
      });
      svg.append(f.M(X(acc) + 6, y + 13, `${fint(w.avg_rtt_us)} µs (${fint(w.avg_gpu_us)} GPU)`, { fill: "var(--ink-2)", "font-size": 9.5 }));
    });
    const scr = h("div", { class: "screen" });
    scr.append(svg);
    boxDiv.append(scr);
  }

  pan.append(
    boxDiv,
    h("div", { class: "legend", style: "margin-top:8px" },
      h("span", {}, h("i", { style: "background:var(--node-0)" }), "coordinator"),
      h("span", {}, h("i", { style: "background:var(--wire)" }), "wire"),
      h("span", {}, h("i", { style: "background:var(--node-1)" }), "worker GPU / ovh"),
      h("span", {}, h("i", { style: "background:var(--tok)" }), "drafter")
    )
  );
  return pan;
}
