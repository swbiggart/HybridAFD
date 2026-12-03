// Live Console Guards & Telemetry Planes panel (Studio-only; not exported as standalone tile).

import {
  h, fmt, panel, seal, activeNodes,
} from "./core.js";

export function render(props = {}) {
  const topo = props.topology || props.snapshot?.topology || null;
  const snap = props.snapshot || {};
  const S = props.sample || null;
  const pl = props.planes || {};
  const lim = snap.limits || { cuda_vram_safety_margin_gib: 2, metal_os_wired_guard_gib: 16 };
  const cls = props.cls ?? "c4";

  const swapMb = S?.host?.swap_mb;
  const wEntries = Object.entries(S?.workers || {});
  const hasWorkers = wEntries.length > 0;
  const ovf = hasWorkers ? wEntries.reduce((a, [, w]) => a + (w?.overflows || 0), 0) : null;
  const grw = hasWorkers ? wEntries.reduce((a, [, w]) => Math.max(a, w?.growth_bytes || 0), 0) : null;

  const items = [
    {
      name: "Host swap",
      val: swapMb != null ? fmt(swapMb, 2) + " MB" : "—",
      floor: swapMb != null ? "floor 0.00" : "unmonitored",
      state: swapMb == null ? "unmon" : (swapMb > 0 ? "trip" : "ok"),
    },
    {
      name: "Reserve overflows",
      val: ovf != null ? String(ovf) : "—",
      floor: ovf != null ? "must be 0" : "no worker health",
      state: ovf == null ? "unmon" : (ovf > 0 ? "trip" : "ok"),
    },
    {
      name: "Mid-pass growth",
      val: grw != null ? grw + " B" : "—",
      floor: grw != null ? "must be 0" : "no worker health",
      state: grw == null ? "unmon" : (grw > 0 ? "trip" : "ok"),
    },
  ];

  activeNodes(topo).forEach((n) => {
    const ns = snap.node_status?.[n.id] || {};
    const sw = S?.workers?.[n.id] || {};
    const used = sw.mem_active_gib ?? ns.used_gib ?? null;
    const cap = sw.mem_limit_gib || n.mem_limit_gib || n.mem_total_gib || 0;
    const margin = n.kind === "metal" ? (lim.metal_os_wired_guard_gib || 16) : (lim.cuda_vram_safety_margin_gib || 2);
    const head = (used != null && cap > 0) ? (cap - used) : null;
    items.push({
      name: `${n.label} headroom`,
      val: head != null ? fmt(head, 1) + " GiB" : "—",
      floor: `guard ${fmt(margin, 0)} GiB`,
      state: head == null ? "unmon" : (head < 0 ? "trip" : (head < margin ? "caut" : "ok")),
    });
  });

  const trips = items.filter((x) => x.state === "trip").length;
  const unmon = items.filter((x) => x.state === "unmon").length;
  const headerSeal = trips
    ? seal(`▲ ${trips} TRIPPED`, "fault")
    : (unmon === items.length
        ? seal("UNMONITORED", "na")
        : (unmon > 0 ? seal("PARTIAL", "na") : seal("ALL NOMINAL", "ok")));
  const pan = panel(cls, "Guards", "quiet when nominal", [headerSeal]);

  const gl = h("div", { class: "sent" });
  items.forEach((it) =>
    gl.append(
      h("i", {
        class: "l" + (it.state === "trip" ? " trip" : it.state === "caut" ? " caut" : ""),
        style: it.state === "unmon" ? "background:var(--ink-4)" : "",
      }),
      h("span", { class: "n", text: (it.state === "trip" ? "▲ " : "") + it.name }),
      h("span", { class: "v", style: it.state === "trip" ? "color:var(--fault)" : (it.state === "unmon" ? "color:var(--ink-3)" : ""), text: it.val }),
      h("span", { class: "mono", style: "color:var(--ink-3);font-size:10.5px", text: it.floor })
    )
  );
  pan.append(gl);

  const ageStr = (p) => (p && p.age_ms != null ? `${fmt(p.age_ms / 1000, 1)} s ago` : "standby");
  const coordTxt = pl.coordinator?.ok
    ? `${pl.coordinator.mode} · ${ageStr(pl.coordinator)}`
    : (pl.coordinator?.error || pl.coordinator?.mode || "standby");
  const apiTxt = pl.api?.ok
    ? `${pl.api.mode} · ${ageStr(pl.api)}`
    : (pl.api?.error || "standby");
  pan.append(h("div", { class: "lab", style: "margin:16px 0 8px" }, "Telemetry planes"));
  const dl = h("dl", { class: "kv" },
    h("dt", { text: "Coordinator /afd_stats" }),
    h("dd", { text: coordTxt }),
    h("dt", { text: "Coordinator /health + /metrics" }),
    h("dd", { text: apiTxt })
  );
  Object.entries(pl.workers || {}).forEach(([wid, wp]) => {
    dl.append(
      h("dt", { text: `Worker ${wid} (AFD_OP_HEALTH)` }),
      h("dd", { text: wp.ok ? `${wp.hz} Hz · ${ageStr(wp)}` : (wp.error || "offline") })
    );
  });
  pan.append(dl);
  return pan;
}
