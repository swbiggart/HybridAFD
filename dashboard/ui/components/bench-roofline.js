// Benchmarks Gate 5 Empirical Roofline & CUDA-Parity Proof tile.

import {
  h, s, fmt, fint, lin, niceMax,
  Tip, panel, seal, frame, buildColorMap,
} from "./core.js";

export function render(props = {}) {
  const runs = props.runs || [];
  const colorById = buildColorMap(runs, props.colorById);
  const cls = props.cls ?? "c12";

  const rfRuns = runs.filter((r) => r.metrics?.roofline && typeof r.metrics.roofline === "object");

  if (!rfRuns.length) {
    const pan = panel(
      cls,
      "Gate 5 · Empirical Roofline & CUDA-Parity Proof",
      "4-bucket silicon decomposition · two-tier pathology guard",
      [seal("NO GATE 5 PROBE ATTACHED", "na")]
    );
    const box = h("div", { style: "background:var(--screen);border:1px solid var(--line);border-radius:var(--r);padding:14px 16px;display:flex;flex-direction:column;gap:10px" });

    // Clean schematic bar showing the 4 Gate 5 buckets so the empty state is informative & visually crisp
    const W = 1040, H = 86;
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}` });
    const buckets = [
      ["PHYSICS (DRAM FLOOR)", 0.78, "var(--node-0)"],
      ["PARITY TAX", 0.06, "var(--tok-t)"],
      ["KERNEL OVH", 0.09, "var(--node-1)"],
      ["HOST+WIRE", 0.07, "var(--wire-t)"],
    ];
    let cx = 0;
    buckets.forEach(([lbl, frac, col]) => {
      const bw = frac * W;
      svg.append(
        s("rect", { x: cx + 1, y: 8, width: Math.max(4, bw - 2), height: 22, rx: 2, fill: col, "fill-opacity": 0.28, stroke: col, "stroke-dasharray": "4 3" }),
        bw > 110 ? s("text", { x: cx + bw / 2, y: 23, "text-anchor": "middle", fill: "var(--ink-2)", "font-family": "var(--f-lab)", "font-weight": 700, "font-size": 10.5, "letter-spacing": "1.1" }, lbl) : null
      );
      cx += bw;
    });
    let lx = 2;
    buckets.forEach(([lbl, , col]) => {
      svg.append(
        s("rect", { x: lx, y: 40, width: 9, height: 9, rx: 1.5, fill: col, "fill-opacity": 0.7 }),
        s("text", { x: lx + 14, y: 48, fill: "var(--ink-3)", "font-family": "var(--f-mono)", "font-size": 10 }, lbl)
      );
      lx += 220;
    });
    svg.append(
      s("text", { x: 2, y: 74, fill: "var(--ink-3)", "font-family": "var(--f-mono)", "font-size": 11 },
        "No metrics.roofline attached yet · run: python3 bench/gate5_roofline.py --receipt <json> --bench <parity.json> --wire <echo.json> --write-back"
      )
    );
    box.append(svg);
    pan.append(box);
    return pan;
  }

  // Primary inspected roofline run (first pinned run carrying metrics.roofline)
  const r = rfRuns[0];
  const rf = r.metrics.roofline;
  const st = String(rf.status || "pass").toLowerCase();
  const sealState = st === "pass" ? "ok" : (st === "warn" ? "warn" : "fault");
  const sealLbl = st === "pass"
    ? `GATE 5 PASS${rf.dram_efficiency_pct != null ? ` · ${fmt(rf.dram_efficiency_pct, 1)}% DRAM` : ""}`
    : (st === "warn" ? "GATE 5 WARN (SOFT TRIGGER)" : "GATE 5 FAIL (PATHOLOGY)");

  const right = [
    rf.wire_precision_tax_pct != null ? h("span", { class: "chip", text: `Wire BF16 vs FP8 tax: ${fmt(rf.wire_precision_tax_pct, 1)}%` }) : null,
    seal(sealLbl, sealState),
  ].filter(Boolean);

  const pan = panel(
    cls,
    `Gate 5 · Empirical Roofline & CUDA-Parity · ${r.title}`,
    "measured DRAM copy floor vs relaxed vs exact kernel · 4-bucket latency breakdown",
    right
  );

  // 1. 4-Bucket Stacked Roofline Bar SVG
  const b = rf.buckets_pct || {};
  const bSegs = [
    { id: "physics", label: "Physics (DRAM Floor)", v: Number(b.physics || 0), col: "var(--node-0)" },
    { id: "parity_tax", label: "CUDA-Parity Tax", v: Number(b.parity_tax || 0), col: "var(--tok-t)" },
    { id: "kernel_overhead", label: "Kernel Overhead", v: Number(b.kernel_overhead || 0), col: "var(--node-1)" },
    { id: "host_wire_slack", label: "Host + Wire Slack", v: Number(b.host_wire_slack || 0), col: "var(--wire-t)" },
  ];
  const bTot = bSegs.reduce((a, x) => a + Math.max(0, x.v), 0) || 100;

  const pts = (rf.empirical_floors?.batch_points || []).filter((p) => p && p.batch != null);
  const W = 1080;
  const barH = 92;
  const chartH = pts.length ? 216 : 0;
  const H = barH + chartH;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}` });

  const T = (x, y, text, o = {}) => s("text", Object.assign({ x, y, fill: "var(--ink-3)", "font-family": "var(--f-lab)", "font-weight": 700, "font-size": 11, "letter-spacing": "1.2" }, o), text);
  const M = (x, y, text, o = {}) => s("text", Object.assign({ x, y, fill: "var(--ink-2)", "font-family": "var(--f-mono)", "font-size": 10.5 }, o), text);

  svg.append(
    T(18, 22, "4-BUCKET WALL DECOMPOSITION", { fill: "var(--ink-2)" }),
    M(W - 18, 22, `DRAM eff ${rf.dram_efficiency_pct != null ? fmt(rf.dram_efficiency_pct, 1) + "%" : "—"} · Parity tax ${rf.parity_tax_pct != null ? fmt(rf.parity_tax_pct, 2) + "%" : "—"}`, { "text-anchor": "end" })
  );

  const bx0 = 18, bwTot = W - 36;
  let accX = bx0;
  bSegs.forEach((seg) => {
    if (!(seg.v > 0)) return;
    const sw = (seg.v / bTot) * bwTot;
    const rect = s("rect", { x: accX + 0.5, y: 32, width: Math.max(2, sw - 1), height: 28, rx: 2, fill: seg.col });
    Tip.bind(rect, () => ({ title: seg.label, rows: [["share of RPC wall", fmt(seg.v, 1) + "%"]], src: "metrics.roofline.buckets_pct" }));
    svg.append(rect);
    if (sw > 64) {
      svg.append(s("text", { x: accX + sw / 2, y: 50, "text-anchor": "middle", fill: "#08090B", "font-family": "var(--f-mono)", "font-weight": 700, "font-size": 11 }, `${fmt(seg.v, 1)}%`));
    }
    accX += sw;
  });

  // Inline legend row below bar
  let lx = bx0;
  bSegs.forEach((seg) => {
    svg.append(
      s("rect", { x: lx, y: 71, width: 10, height: 10, rx: 1.5, fill: seg.col }),
      M(lx + 15, 80, `${seg.label}: ${fmt(seg.v, 1)}%`, { fill: "var(--ink-2)", "font-size": 10.5 })
    );
    lx += 245;
  });

  // 2. Batch-Scaling Floor Comparison (T_mem_copy vs T_relaxed vs T_exact)
  if (pts.length) {
    const yOff = barH + 10;
    svg.append(
      s("line", { x1: 18, y1: yOff - 4, x2: W - 18, y2: yOff - 4, stroke: "var(--line)" }),
      T(18, yOff + 14, "OFFLINE --BENCH-PARITY-COST SCALING (T_MEM_COPY VS T_RELAXED VS T_EXACT)", { fill: "var(--ink-2)" })
    );
    const maxUs = niceMax(Math.max(10, ...pts.flatMap((p) => [p.t_mem_copy_us || 0, p.t_relaxed_us || 0, p.t_exact_us || 0])) * 1.15, 4);
    const box = { x0: 76, x1: W - 28, y0: yOff + 28, y1: H - 36 };
    const Y = lin(0, maxUs, box.y1, box.y0);
    for (let i = 0; i <= 4; i++) {
      const v = maxUs * i / 4, yy = Math.round(Y(v)) + 0.5;
      svg.append(
        s("path", { d: `M${box.x0} ${yy}H${box.x1}`, stroke: i ? "var(--grat)" : "var(--grat-2)" }),
        M(box.x0 - 8, yy + 3.5, fint(v) + (i === 4 ? " µs" : ""), { "text-anchor": "end", fill: "var(--ink-3)", "font-size": 10 })
      );
    }
    const gw = (box.x1 - box.x0) / Math.max(1, pts.length);
    const bw = Math.min(34, Math.max(12, Math.floor((gw - 36) / 3) - 4));
    const series = [
      { k: "t_mem_copy_us", lbl: "T_mem_copy", col: "var(--node-0)" },
      { k: "t_relaxed_us", lbl: "T_relaxed", col: "var(--cyan)" },
      { k: "t_exact_us", lbl: "T_exact", col: "var(--tok-t)" },
    ];
    pts.forEach((pt, gi) => {
      const cx = box.x0 + gw * (gi + 0.5);
      const totW = 3 * (bw + 4) - 4;
      series.forEach((ser, si) => {
        const val = pt[ser.k];
        if (val == null) return;
        const x = cx - totW / 2 + si * (bw + 4);
        const y = Y(val);
        const bar = s("rect", { x, y, width: bw, height: Math.max(2, box.y1 - y), rx: 1.5, fill: ser.col });
        Tip.bind(bar, () => ({
          title: `B=${pt.batch} · ${ser.lbl}`,
          rows: [
            ["latency", fmt(val, 1) + " µs"],
            ...(pt.max_abs_diff != null ? [["max_abs_diff", String(pt.max_abs_diff)]] : []),
            ...(pt.exact_bf16_pct != null ? [["exact BF16", fmt(pt.exact_bf16_pct, 1) + "%"]] : []),
          ],
          src: "metrics.roofline.empirical_floors",
        }));
        svg.append(
          bar,
          M(x + bw / 2, y - 4, fmt(val, val < 100 ? 1 : 0), { "text-anchor": "middle", fill: "var(--ink-1)", "font-size": 9.5 })
        );
      });
      const exactTxt = pt.exact_bf16_pct != null ? ` (${fmt(pt.exact_bf16_pct, 1)}% exact)` : "";
      svg.append(M(cx, box.y1 + 16, `B=${pt.batch}${exactTxt}`, { "text-anchor": "middle", fill: "var(--ink-2)", "font-size": 10 }));
    });
  }

  const scr = h("div", { class: "screen" });
  scr.append(svg);
  pan.append(scr);

  // 3. Pathology Status Strip + Documented Waivers
  const patho = rf.pathologies || {};
  const pStrip = h("div", { class: "pair-strip" });
  const addChip = (name, val, bad) => {
    pStrip.append(h("div", { class: "pair-card" },
      `${name}: `,
      h("b", { style: `color:${bad ? "var(--fault)" : "var(--node-0-t)"}`, text: val })
    ));
  };
  if (patho.dvfs_droop_ratio != null) addChip("DVFS droop", `${fmt(patho.dvfs_droop_ratio, 2)}×`, patho.dvfs_droop_ratio > 1.35);
  if (patho.coord_unused_gib != null) addChip("Coord unused", `${fmt(patho.coord_unused_gib, 1)} GiB`, false);
  if (patho.wire_coalescing_ratio != null) addChip("Wire coalescing", `${fmt(patho.wire_coalescing_ratio, 2)}×`, patho.wire_coalescing_ratio > 2.5);
  if (patho.regression_pct != null) addChip("vs Baseline", `${patho.regression_pct >= 0 ? "+" : ""}${fmt(patho.regression_pct, 1)}%`, patho.regression_pct < -3.0);
  if (rf.empirical_floors?.wire_bf16_echo_us != null) {
    addChip("Wire echo", `${fmt(rf.empirical_floors.wire_bf16_echo_us, 0)} µs BF16 / ${fmt(rf.empirical_floors.wire_fp8_sim_echo_us, 0)} µs FP8`, false);
  }
  if (pStrip.childNodes.length) pan.append(pStrip);

  const waivers = rf.waivers || [];
  if (waivers.length) {
    const wBox = h("div", { style: "margin-top:10px;border:1px solid var(--line);background:var(--screen);padding:8px 12px;border-radius:var(--r)" },
      h("div", { class: "lab", style: "margin-bottom:6px", text: `Documented Waivers (${waivers.length})` }),
      ...waivers.map((w) =>
        h("div", { class: "mono", style: "font-size:11px;color:var(--ink-2);margin-bottom:3px" },
          h("span", { style: "color:var(--caution);font-weight:700", text: `[${w.check}] ` }),
          w.reason,
          w.evidence ? h("span", { style: "color:var(--ink-3)", text: ` (${w.evidence})` }) : null
        )
      )
    );
    pan.append(wBox);
  }

  return pan;
}
