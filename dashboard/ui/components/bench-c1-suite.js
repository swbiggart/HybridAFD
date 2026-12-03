// Benchmarks C=1 Prompt Suite & Rewrite grouped decode comparison tile.

import {
  h, s, fmt, niceMax, Tip, panel, frame,
  buildColorMap, renderPinnedLegend,
} from "./core.js";

export function render(props = {}) {
  const runs = props.runs || [];
  const colorById = buildColorMap(runs, props.colorById);
  const cls = props.cls ?? "c12";

  const c1Runs = runs.filter(
    (r) => r.metrics?.c1?.code_tok_s != null || Object.keys(r.metrics?.c1?.prompts || {}).length > 0 || r.metrics?.c1?.rewrite
  );
  const pan = panel(cls, "C=1 Prompt Suite & Rewrite", "grouped decode tok/s across pinned runs", []);

  if (!c1Runs.length) {
    pan.append(h("div", { class: "note", text: "N/A — none of the pinned runs include C=1 prompt metrics." }));
    return pan;
  }

  if (props.showLegend || props.exportMode) {
    pan.append(renderPinnedLegend(runs, colorById));
  }

  const cats = [
    { k: "code", lbl: "C=1 Code", get: (r) => r.metrics?.c1?.code_tok_s },
    { k: "math", lbl: "C=1 Math", get: (r) => r.metrics?.c1?.math_tok_s },
    { k: "prose", lbl: "C=1 Prose", get: (r) => r.metrics?.c1?.prose_tok_s },
    { k: "pooled", lbl: "C=1 Pooled", get: (r) => r.metrics?.c1?.pooled_tok_s },
    { k: "rewrite", lbl: "C=1 Rewrite", get: (r) => r.metrics?.c1?.rewrite?.decode_tok_s },
  ].filter((c) => c1Runs.some((r) => c.get(r) != null));

  const maxV = niceMax(Math.max(10, ...cats.flatMap((c) => c1Runs.map((r) => c.get(r) || 0))) * 1.08);
  const W = 1400, H = 310;
  const f = frame(W, H, { l: 64, r: 24, t: 32, b: 48 });
  const { svg, box } = f;
  const Y = f.yAxis(maxV, "TOK/S");

  const gw = (box.x1 - box.x0) / Math.max(1, cats.length);
  const bw = Math.min(38, Math.max(14, Math.floor((gw - 36) / Math.max(1, runs.length)) - 5));

  cats.forEach((catObj, gi) => {
    const cx = box.x0 + gw * (gi + 0.5);
    const totW = runs.length * (bw + 5) - 5;
    runs.forEach((r, ri) => {
      const v = catObj.get(r);
      const x = cx - totW / 2 + ri * (bw + 5);
      if (v == null) {
        svg.append(f.M(x + bw / 2, box.y1 - 6, "—", { "text-anchor": "middle", fill: "var(--ink-4)" }));
        return;
      }
      const y = Y(v);
      const bar = s("rect", { x, y, width: bw, height: Math.max(2, box.y1 - y), fill: colorById[r.id], rx: 1.5 });
      Tip.bind(bar, () => ({
        title: `${catObj.lbl} · ${r.title}`,
        rows: [
          ["decode", fmt(v, 2) + " tok/s"],
          ["rig", r.rig?.short_name || ""],
          ["split", r.config?.split_label || ""],
        ],
        src: r.source?.file,
      }));
      svg.append(bar, f.F(x + bw / 2, y - 6, fmt(v, 1), { "text-anchor": "middle", "font-size": 11 }));
    });
    svg.append(f.T(cx, box.y1 + 24, catObj.lbl.toUpperCase(), { "text-anchor": "middle", fill: "var(--ink-2)" }));
  });

  const scr = h("div", { class: "screen" });
  scr.append(svg);
  pan.append(scr);
  return pan;
}
