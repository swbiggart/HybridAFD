// Benchmarks Overview Leaderboard tile (cross-model / cross-rig matrix).

import {
  h, fmt, panel, runPeakConc, runLcEntry, buildColorMap,
} from "./core.js";

export function render(props = {}) {
  const runs = props.runs || [];
  const selectedIds = props.selectedIds || [];
  const inspectedId = props.inspectedId || null;
  const colorById = buildColorMap(runs, props.colorById);
  const exportMode = Boolean(props.exportMode);
  const cls = props.cls ?? "c12";

  const shownRuns = exportMode && props.maxRows ? runs.slice(0, props.maxRows) : runs;
  const sub = exportMode
    ? `${shownRuns.length} verified configs across models & rigs`
    : "check 2–6 runs to compare side by side · click any row to inspect its Universal Fabric topology";
  const lbPan = panel(cls, "Overview Leaderboard", sub, []);

  const wrap = h("div", { class: "tbl-wrap" });
  const tbl = h("table", { class: "lb" });
  const headCells = [
    exportMode ? null : h("th", { text: "Pin" }),
    h("th", { text: "Model & Quant" }),
    h("th", { text: "Hardware Rig" }),
    h("th", { text: "Split Policy" }),
    h("th", { text: "Drafter" }),
    h("th", { class: "num", text: "C=1 Code" }),
    h("th", { class: "num", text: "C=1 Math" }),
    h("th", { class: "num", text: "C=1 Rewrite" }),
    h("th", { class: "num", text: "Peak Conc" }),
    h("th", { class: "num", text: "32K / 131K" }),
    h("th", { text: "Per-Node Memory" }),
    h("th", { text: "Swap / Parity" }),
    exportMode ? null : h("th", { text: "Fabric" }),
  ].filter(Boolean);
  tbl.append(h("thead", {}, h("tr", {}, ...headCells)));

  const tb = h("tbody");
  shownRuns.forEach((r) => {
    const m = r.topology?.model || {};
    const cfg = r.config || {};
    const rig = r.rig || {};
    const mt = r.metrics || {};
    const c1 = mt.c1 || {};
    const rw = c1.rewrite;
    const pk = runPeakConc(r);
    const lc32 = runLcEntry(r, 32);
    const lc131 = runLcEntry(r, 131);
    const isSel = selectedIds.includes(r.id);
    const isInsp = inspectedId === r.id;

    const tr = h("tr", {
      class: (!exportMode && isSel ? "sel " : "") + (!exportMode && isInsp ? "inspected" : ""),
      onclick: exportMode
        ? null
        : (e) => {
            if (e.target.tagName !== "INPUT" && e.target.tagName !== "BUTTON" && props.onInspect) {
              props.onInspect(r.id);
            }
          },
    });

    const memParts = (mt.memory?.nodes || []).map((mn) => {
      const raw = String(mn.label || mn.node_id || "");
      const tag = exportMode
        ? raw.replace(/2×\s*RTX PRO 6000/i, "2×RTX").replace(/RTX PRO 6000/i, "RTX").replace(/Mac Studio.*/i, "Mac").replace(/M5 Max.*/i, "M5").replace(/DGX Spark/i, "Spark").replace(/Spark\s*(\d)/i, "S$1").split(" ")[0]
        : raw.split(" ")[0];
      return `${tag}:${fmt(mn.used_gib, 0)}G`;
    });
    const par = mt.parity || {};
    const swapTxt = mt.memory?.swap_mb != null
      ? `swap ${fmt(mt.memory.swap_mb, 1)}M`
      : (mt.memory?.reserve_overflows === 0 ? "0 ovf" : "—");

    const compactSplit = (s) => {
      const raw = String(s || "—");
      if (!exportMode) return raw;
      const base = raw.split("(")[0].split("·")[0].trim();
      return base.length > 18 ? base.slice(0, 17).trim() + "…" : base;
    };
    const compactText = (s, maxLen) => {
      const raw = String(s || "—");
      if (!exportMode || raw.length <= maxLen) return raw;
      const base = raw.split("(")[0].trim();
      if (base.length <= maxLen) return base;
      return base.slice(0, maxLen - 1).trim() + "…";
    };
    const cells = [];
    if (!exportMode) {
      const cb = h("input", {
        type: "checkbox",
        checked: isSel,
        onchange: (e) => props.onTogglePin && props.onTogglePin(r.id, e.target.checked),
      });
      cells.push(h("td", {}, cb, isSel ? h("i", { class: "pin-dot", style: `background:${colorById[r.id]};margin-left:5px` }) : null));
    }
    cells.push(
      h("td", {},
        exportMode && colorById[r.id] ? h("i", { class: "pin-dot", style: `background:${colorById[r.id]}` }) : null,
        h("b", { text: m.name || r.title }),
        h("span", { class: "subtxt", text: `${compactText(m.quant, 18)} · ${m.layers || "?"}L · ${m.experts || "?"}E` })
      ),
      h("td", {},
        h("span", { text: rig.short_name || rig.name }),
        (rig.simulated || (r.topology?.nodes || []).some((n) => n.simulated))
          ? h("span", {
              class: "badge warn",
              style: "margin-left:6px",
              title: (rig.simulated || (r.topology?.nodes || []).find((n) => n.simulated)?.simulated)?.badge || "Simulated hardware cap",
              text: "SIM",
            })
          : null,
        h("span", { class: "subtxt", text: compactText((rig.interconnects || []).join(" + "), 26) })
      ),
      h("td", {}, h("span", { class: "badge", text: compactSplit(cfg.split_label || cfg.split_policy) }), h("span", { class: "subtxt", text: `${r.topology?.nodes?.length || 2} nodes · ${cfg.split_policy || ""}` })),
      h("td", {}, cfg.drafter_enabled && cfg.drafter_name ? h("span", { class: "badge accent", text: compactText(cfg.drafter_name, 14) }) : h("span", { class: "subtxt", text: "None" })),
      h("td", { class: "num" }, c1.code_tok_s != null ? fmt(c1.code_tok_s, 1) : "—", c1.code_ttft_s != null ? h("span", { class: "subtxt", text: `${fmt(c1.code_ttft_s * 1000, 0)} ms TTFT` }) : null),
      h("td", { class: "num", text: c1.math_tok_s != null ? fmt(c1.math_tok_s, 1) : "—" }),
      h("td", { class: "num" }, rw?.decode_tok_s != null ? fmt(rw.decode_tok_s, 1) : "—", rw?.ttft_s != null ? h("span", { class: "subtxt", text: `${fmt(rw.ttft_s, 2)} s TTFT` }) : null),
      h("td", { class: "num" }, pk ? `${fmt(pk.agg_tok_s, 1)}` : "—", pk ? h("span", { class: "subtxt", text: pk.isB32 ? `B=${pk.concurrency}` : `C=${pk.concurrency}` }) : null),
      h("td", { class: "num" },
        lc32 ? `32K: ${fmt(lc32.cold_decode_tok_s, 1)}` : (lc131 ? `131K: ${fmt(lc131.cold_decode_tok_s, 1)}` : "—"),
        lc131 && lc32
          ? h("span", { class: "subtxt", text: `131K: ${fmt(lc131.cold_decode_tok_s, 1)} (${fmt(lc131.cold_prefill_tok_s, 0)} pf)` })
          : (lc32?.cold_prefill_tok_s
              ? h("span", { class: "subtxt", text: `${fmt(lc32.cold_prefill_tok_s, 0)} tok/s pf` })
              : (lc131?.cold_prefill_tok_s ? h("span", { class: "subtxt", text: `${fmt(lc131.cold_prefill_tok_s, 0)} tok/s pf` }) : null))
      ),
      h("td", {}, h("span", { class: "mono", style: "font-size:11px", text: memParts.join(" · ") || "—" })),
      h("td", {},
        h("span", {
          class: "badge " + (par.status === "exact" ? "ok" : par.status === "verified" ? "accent" : par.status === "partial" ? "warn" : ""),
          text: par.status === "exact" ? `EXACT ${par.matched || ""}`.trim() : (par.status || "—"),
        }),
        h("span", { class: "subtxt", text: swapTxt })
      )
    );
    if (!exportMode) {
      cells.push(
        h("td", {}, h("button", { class: "tbtn", "aria-pressed": isInsp, text: "Inspect", onclick: () => props.onInspect && props.onInspect(r.id) }))
      );
    }
    tr.append(...cells);
    tb.append(tr);
  });

  tbl.append(tb);
  wrap.append(tbl);
  lbPan.append(wrap);
  return lbPan;
}
