// Benchmarks Topology Inspector tile (wraps universal fabric.js renderer).

import { h, panel, seal, coordNode, coordDevices, workerNodes } from "./core.js";
import { renderFabricSvg } from "./fabric.js";

let _cardBlobCache = { key: null, url: null };

export function render(props = {}) {
  const run = props.run || null;
  const cls = props.cls ?? "c12";
  if (!run || !run.topology) {
    return panel(cls, "Topology Inspector", "select a benchmark run to inspect its layer placement", []);
  }

  const iMem = {};
  (run.metrics?.memory?.nodes || []).forEach((mn) => { iMem[mn.node_id] = mn; });
  const cNode = coordNode(run.topology);
  const perGpuVram = iMem[cNode.id]?.per_gpu_peak_gib || null;
  const devCount = coordDevices(run.topology).length + workerNodes(run.topology).length;

  const right = [
    h("span", { class: "chip", text: `${devCount} devices · ${run.topology.placement?.policy || "prefix"}` }),
    run.metrics?.parity?.status === "exact"
      ? seal(run.metrics.parity.summary || "EXACT", "ok")
      : seal(run.metrics?.parity?.summary || "MEASURED", "na"),
  ];

  const iPan = panel(
    cls,
    `Topology Inspector · ${run.title}`,
    `${run.rig?.name || ""} · source: ${run.source?.relative_path || run.source?.file || ""}`,
    right
  );

  const scr = h("div", { class: "screen" });
  const { svg } = renderFabricSvg(run.topology, {
    memMap: iMem,
    perGpuVram,
    swapMb: run.metrics?.memory?.swap_mb,
    overflows: run.metrics?.memory?.reserve_overflows,
    growthBytes: run.metrics?.memory?.max_mid_pass_growth_bytes,
    footerNote: `Measured receipt · adapter=${run.source?.adapter || "v2"} · sha=${run.source?.sha256_12 || ""}`,
    patternSuffix: props.exportMode ? "bench-topo" : undefined,
  });
  scr.append(svg);
  iPan.append(scr);

  // Canonical Summary Card embed (/api/card/<run_id>.svg), fetched with Bearer auth when --allow-lan is active
  if (props.showSummaryCard && !props.exportMode) {
    const cardUrl = `/api/card/${encodeURIComponent(run.id)}.svg`;
    const imgEl = h("img", { alt: `${run.title} summary card`, loading: "lazy" });
    const openBtn = h("button", { class: "tbtn", type: "button", text: "Open SVG" });
    const readKey = () => {
      try { return (sessionStorage.getItem("hybridafd_dashboard_api_key") || "").trim(); } catch (_) { return ""; }
    };
    const cacheKey = () => `${cardUrl}|${readKey()}`;
    const loadCardSvg = async () => {
      try {
        const ck = cacheKey();
        if (_cardBlobCache.key === ck && _cardBlobCache.url) {
          imgEl.src = _cardBlobCache.url;
          return _cardBlobCache.url;
        }
        const headers = {};
        const key = readKey();
        if (key) headers.Authorization = `Bearer ${key}`;
        const resp = await fetch(cardUrl, { cache: "no-store", headers });
        if (!resp.ok) {
          imgEl.alt = resp.status === 401
            ? "Unauthorized (401) — click API Key in top bar to unlock summary cards"
            : `Failed to load summary card (${resp.status})`;
          return null;
        }
        const blob = await resp.blob();
        if (_cardBlobCache.url) URL.revokeObjectURL(_cardBlobCache.url);
        const nextUrl = URL.createObjectURL(blob);
        _cardBlobCache = { key: ck, url: nextUrl };
        imgEl.src = nextUrl;
        return nextUrl;
      } catch (_) {
        imgEl.alt = "Summary card unavailable";
        return null;
      }
    };
    openBtn.addEventListener("click", async () => {
      const url = (_cardBlobCache.key === cacheKey() && _cardBlobCache.url) || (await loadCardSvg());
      if (url) window.open(url, "_blank", "noopener");
    });
    loadCardSvg();
    iPan.append(
      h("div", { style: "margin-top:12px" },
        h("div", { class: "ph", style: "margin-bottom:8px" },
          h("h2", {}, "Canonical Summary Card", h("small", { text: `GET ${cardUrl} · shared with README` })),
          h("div", { class: "r" }, openBtn)
        ),
        h("div", { class: "card-preview" }, imgEl)
      )
    );
  }

  return iPan;
}
