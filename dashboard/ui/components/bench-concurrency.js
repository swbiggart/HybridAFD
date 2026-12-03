// Benchmarks Concurrency Scaling tile (aggregate tok/s vs concurrent streams).

import {
  h, s, fmt, lin, niceMax, polyline,
  Tip, panel, frame, buildColorMap, renderPinnedLegend,
} from "./core.js";

export function render(props = {}) {
  const runs = props.runs || [];
  const colorById = buildColorMap(runs, props.colorById);
  const cls = props.cls ?? "c6";

  const concRuns = runs.filter((r) => (r.metrics?.concurrency || []).length > 0);
  const pan = panel(cls, "Concurrency Scaling", "aggregate tok/s vs concurrent streams", []);

  if (!concRuns.length) {
    pan.append(h("div", { class: "note", text: "N/A — none of the pinned runs record multi-stream concurrency sweeps." }));
    return pan;
  }

  if (props.showLegend || props.exportMode) {
    pan.append(renderPinnedLegend(concRuns, colorById));
  }

  const allC = [...new Set(concRuns.flatMap((r) => r.metrics.concurrency.map((x) => x.concurrency)))].sort((a, b) => a - b);
  const maxC = Math.max(2, ...allC);
  const minC = Math.min(1, ...allC);
  const maxY = niceMax(Math.max(20, ...concRuns.flatMap((r) => r.metrics.concurrency.map((x) => x.agg_tok_s || 0))) * 1.12);

  const W = 740, H = 300;
  const f = frame(W, H, { l: 74, r: 68, t: 28, b: 42 });
  const { svg, box } = f;
  const Y = f.yAxis(maxY, "AGG TOK/S");
  const X = (c) => lin(Math.log2(minC), Math.log2(maxC), box.x0 + 20, box.x1 - 20)(Math.log2(Math.max(1, c)));

  allC.forEach((cv) =>
    svg.append(
      s("path", { d: `M${X(cv)} ${box.y1}v5`, stroke: "var(--grat-2)" }),
      f.M(X(cv), box.y1 + 19, "C=" + cv, { "text-anchor": "middle", fill: "var(--ink-3)" })
    )
  );

  const endLabels = [];
  concRuns.forEach((r) => {
    const pts = r.metrics.concurrency.filter((x) => x.agg_tok_s != null).sort((a, b) => a.concurrency - b.concurrency);
    const col = colorById[r.id];
    if (pts.length > 1) {
      svg.append(s("path", { d: polyline(pts.map((p) => [X(p.concurrency), Y(p.agg_tok_s)])), fill: "none", stroke: col, "stroke-width": 2.4 }));
    }
    pts.forEach((p) => {
      const d = s("circle", { cx: X(p.concurrency), cy: Y(p.agg_tok_s), r: 4.8, fill: col, stroke: "var(--screen)", "stroke-width": 1.8 });
      Tip.bind(d, () => ({
        title: `${r.title} · C=${p.concurrency}`,
        rows: [
          ["aggregate", fmt(p.agg_tok_s, 1) + " tok/s"],
          ...(p.per_user_tok_s ? [["per user", fmt(p.per_user_tok_s, 1) + " tok/s"]] : []),
        ],
        src: r.source?.file,
      }));
      svg.append(d);
    });
    if (pts.length) {
      const last = pts[pts.length - 1];
      endLabels.push({ x: X(last.concurrency) + 9, y: Y(last.agg_tok_s) + 4, text: fmt(last.agg_tok_s, 1), col });
    }
  });
  // Sort top-to-bottom so higher values stay visually above lower values when de-overlapping
  endLabels.sort((a, b) => a.y - b.y);
  let lastPlacedY = -1e9;
  endLabels.forEach((lb) => {
    const py = Math.max(lb.y, lastPlacedY + 14);
    lastPlacedY = py;
    svg.append(f.F(lb.x, py, lb.text, { fill: lb.col, "font-size": 11.5 }));
  });

  const scr = h("div", { class: "screen" });
  scr.append(svg);
  pan.append(scr);

  const b32Notes = runs.filter((r) => r.metrics?.b32?.agg_tok_s).map((r) => `${r.title}: B=${r.metrics.b32.batch} → ${fmt(r.metrics.b32.agg_tok_s, 1)} tok/s`);
  if (b32Notes.length) {
    pan.append(h("div", { class: "note", style: "margin-top:8px", text: "B=32 batch: " + b32Notes.join(" · ") }));
  }
  return pan;
}
