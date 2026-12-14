# SPDX-License-Identifier: Apache-2.0
"""One normalized offline decision. IDs reference the existing candidate table."""
from __future__ import annotations

import math
from typing import Any

from cli.afd_adapter import PRIORS_VERSION, catalog_to_layer_graph, quality_tier_for_quant, select_offload_mode
from cli.catalog import (
    format_layer_mask_ranges,
    model_local_layer_bounds,
    model_moe_layer_indices,
    parse_layer_mask_spec,
    resolve_effective_local_layers,
)
from cli.download_cmd import needs_full_gpu_download
from cli.errors import HybridAFDError
from cli.plan_evidence import add_evidence
from cli.schemas import PLAN_DECISION_SCHEMA
from fabrictune.solver import TIER_ORDER, compute_inputs_sha256


def validate_request(args):
    """Check the Python entry point as well as parsed flags before arithmetic or file access."""
    for key in ("vram", "mac_ram", "host_ram", "min_tok_s", "iq_weight", "local_layers",
                "rank1_local_layers", "context", "slots", "kv_pool_tokens", "min_ctx", "mac_count", "gpus"):
        value = getattr(args, key, None)
        if value is None:
            continue
        fractional = key in ("vram", "mac_ram", "host_ram", "min_tok_s", "iq_weight")
        zero = key in ("local_layers", "rank1_local_layers", "min_tok_s", "iq_weight")
        if (type(value) is not int and not (type(value) is float and fractional)
                or not 0 <= value <= 2**53 or not zero and not value
                or key in ("mac_count", "gpus") and value not in (1, 2)):
            raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid --{key.replace('_', '-')} value.")
    for key in ("model", "preset", "goal", "gpu_arch", "gpu_sku", "mac_sku", "link_class", "link_topology",
                "min_quality", "iq_domain", "workload_profile", "floor_mode", "ple_offload", "engram_offload"):
        value = getattr(args, key, None)
        if value is not None and (not isinstance(value, str) or not value or not value.isprintable()):
            raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid --{key.replace('_', '-')} label.")
    if getattr(args, "min_quality", None) not in (None, *TIER_ORDER):
        raise HybridAFDError("ERR_INVALID_ARGS", "Invalid --min-quality.")
    report, deck = getattr(args, "fidelity_report", None), getattr(args, "finalists", None)
    if (report is not None and deck is not None or getattr(args, "list_presets", False)
            and (report is not None or deck is not None)):
        raise HybridAFDError("ERR_INVALID_ARGS", "Choose one of --fidelity-report, --finalists or --list-presets.")
    if getattr(args, "speed_metric", None) is not None and report is None:
        raise HybridAFDError("ERR_INVALID_ARGS", "--speed-metric requires --fidelity-report.")


def topology(split, hw, model, execution):
    """Backbone indices and routed expert ownership are different on hybrid backbones."""
    n, k, k1 = (split.get(key) for key in ("backbone_layers", "local_layers", "rank1_local_layers"))
    gpus, macs = hw.get("gpus"), hw.get("mac_count")
    if (type(n) is not int or not 0 < n <= 65536 or type(k) is not int or not 0 <= k <= n
            or type(gpus) is not int or type(macs) is not int):
        return None
    mask = split.get("local_layer_mask")
    if execution != "split":
        kinds = {"standalone_mac": (0, 1), "standalone_gpu": (1, 0)}
        if k != n or mask is not None or k1 is not None or kinds.get(execution) != (gpus, macs):
            return None
        policy, local = "standalone", set(range(n))
        links = []
    else:
        if gpus not in (1, 2) or macs not in (1, 2) or not hw.get("link_topology"):
            return None
        if k1 is not None and (type(k1) is not int or not k <= k1 <= n or gpus != 2 or mask is not None):
            return None
        if mask is not None:
            try:
                local = parse_layer_mask_spec(mask, n)
            except (AttributeError, TypeError, ValueError):
                return None
            if len(local) != k:
                return None
            policy = "mask"
        else:
            local = set(range(k if k1 is None else k1))
            policy = "asym" if k1 is not None and k1 > k else "prefix"
        links = ["coord-mac0"]
        if macs == 2:
            if hw.get("ep_transport") not in ("striped", "rdma", "tcp"):
                return None
            links.append("coord-mac1" if hw["ep_transport"] == "striped" else "mac0-mac1")
    remote = set(range(n)) - local
    moe = set(model_moe_layer_indices(model)) if "layers" in model else None
    return dict(policy=policy, backbone_layers=n, local=sorted(local), remote=sorted(remote),
                local_mask=format_layer_mask_ranges(local), remote_mask=format_layer_mask_ranges(remote),
                local_moe=sorted(local & moe) if moe is not None else None,
                remote_moe=sorted(remote & moe) if moe is not None else None,
                rank1_only=list(range(k, k1)) if k1 is not None else [],
                tp=gpus, mac_count=macs, ep_transport=hw.get("ep_transport"), links=links,
                link_topology=hw.get("link_topology"), mac_gib=[split.get("mac_total_gib")] * macs)


def _storage(row, model, execution):
    """Index-free estimates using the downloader's effective placement, in GiB per host."""
    if not row["fits"] or "total_gib" not in model:
        return None
    sp = row["split"]
    roles = {}

    def role(name, size, copies=1, prepared=0.0):
        roles[name] = dict(copies=copies, estimated_download_gib=round(size, 1),
                           estimated_staging_disk_gib=round(size + prepared, 1),
                           download_bytes=None, basis="catalog_estimate")

    if execution != "split":
        role("standalone", model["total_gib"])
    else:
        mask = sp.get("local_layer_mask")
        eff = resolve_effective_local_layers(model, None if mask else sp["local_layers"], mask,
                                             sp.get("rank1_local_layers"))
        local = model["base_coord_gib"] + eff["local_moe_gib"]
        remote = eff["remote_moe_gib"]
        count = row["hardware"]["mac_count"]
        cmds = row["commands"]
        role("mac", remote, count, remote / count if any(k.startswith("mac_prepare") for k in cmds) else 0)
        full = needs_full_gpu_download(model)
        prepared = local + (model.get("engram_gib") or 0) if "gpu_prepare" in cmds else 0
        role("gpu", model["total_gib"] if full else local, prepared=prepared)
        if "drafter_download" in cmds and (model.get("drafter") or {}).get("gib") is not None:
            role("drafter", model["drafter"]["gib"])
    return roles


def _headroom(sp, hw, model, execution):
    def spare(total, used):
        return round(total - used, 3) if total and used is not None else None

    gpu = spare(hw.get("usable_vram_gib"), sp.get("gpu_total_gib"))
    mac = spare(hw.get("mac_wired_cap_gib"), sp.get("mac_total_gib"))
    slots, pool = sp.get("slots"), sp.get("kv_pool_tokens")
    budget = mac if execution == "standalone_mac" else gpu
    rate = model.get("kv_gib_per_131k_slot")
    extra = None
    # An estimate for KV storage alone, never a promise about the model's context limit.
    if budget is not None and budget >= 0 and rate and slots and hw.get("gpus", 0) <= 1:
        extra = math.floor(budget * 131072 / rate)
    limit = (model.get("architecture") or {}).get("max_context_tokens")
    # A pooled cache may need to grow just to give every slot its current maximum.
    per_slot = None
    if extra is not None and limit and pool and sp.get("context_tokens"):
        per_slot = max(0, min(limit, (pool + extra) // slots) - sp["context_tokens"])
    return dict(gpu_gib=gpu, mac_gib_per_node=mac, extra_kv_tokens_estimate=extra,
                model_context_limit=limit, extra_context_tokens_per_slot_estimate=per_slot,
                pooled_tokens_per_slot=pool // slots if slots and pool else None,
                context_tokens=sp.get("context_tokens"), kv_pool_tokens=pool, slots=slots)


class PlanDecision:
    """Collect exclusions where the actual filters run. Never rank a second time."""

    def __init__(self, args, catalog):
        self.rows: list[dict[str, Any]] = []
        self.ranked: list[str] = []
        self.exclusions: dict[str, dict[str, Any]] = {}
        self.scores: dict[str, float] = {}
        self.pareto: dict[str, Any] = {}
        self.overlay: dict[str, Any] = {}
        self.quality_tiers = []
        self.catalog = catalog
        self.release = getattr(catalog, "release", {})
        self.models = {m["slug"]: m for m in catalog.public_models(include_lab=False)}
        self.request = {k: getattr(args, k, None) for k in (
            "preset", "vram", "mac_ram", "gpu_arch", "gpu_sku", "mac_sku", "mac_count", "link_class",
            "link_topology", "local_layers", "rank1_local_layers", "slots", "context", "kv_pool_tokens",
            "engram_offload", "ple_offload", "min_ctx", "min_tok_s", "min_quality", "iq_domain",
            "workload_profile", "iq_weight", "floor_mode",
        )}
        self.request.update(policy_version=1, release=self.release.get("version"), priors_version=PRIORS_VERSION,
                            goal=(getattr(args, "goal", None) or "balanced").strip().lower(),
                            all_quants=bool(getattr(args, "all_quants", False)),
                            allow_compressed=bool(getattr(args, "allow_compressed", False)),
                            vram_per_gpu=bool(getattr(args, "vram_per_gpu", False)), gpus=getattr(args, "gpus", None) or 1)
        self.wired_cap = None

    def resolve(self, execution, model, host_ram_gib, lock=None, wired_cap=None):
        self.execution = execution
        self.wired_cap = wired_cap
        self.request.update(execution_topology=execution, model=model, host_ram=host_ram_gib,
                            lock_sha256=compute_inputs_sha256(lock) if lock is not None else None)
        if model != "auto":
            m = self.catalog.get_model(model)
            self.models[m["slug"]] = m
        self.request["catalog_sha256"] = compute_inputs_sha256({
            "release": self.release, "models": list(self.models.values()),
            "cuda_targets": getattr(self.catalog, "cuda_targets", {}),
        })

    def reject(self, row, reason, **details):
        entry = self.exclusions.setdefault(row["model"], dict(reason=reason, constraints=[]))
        entry["constraints"].append(dict(reason=reason, **details))

    def context_floor(self, row, minimum):
        actual = row["split"]["context_tokens"]
        if minimum is not None and actual < minimum:
            self.reject(row, "context_floor", observed=actual, required=minimum)
            return True
        return False

    def _placement_failure(self, row, model, sp, hw):
        reason = row.get("placement_rejection")
        mac_limit = hw.get("mac_wired_cap_gib", self.wired_cap)
        if not reason and mac_limit and sp.get("mac_total_gib", 0) > mac_limit:
            reason = "memory_mac"
        info = dict(message=row.get("reason"))
        if reason in ("memory_gpu", "memory_mac"):
            is_mac = reason == "memory_mac"
            info.update(observed=sp.get("mac_total_gib" if is_mac else "gpu_total_gib"),
                        limit=mac_limit if is_mac else hw.get("usable_vram_gib"), unit="GiB",
                        minimum_capacity=row.get("memory_floor_gib"))
        elif reason == "unsupported_arch":
            info.update(observed=hw.get("gpu_arch"), allowed=model.get("cuda_targets"))
        elif reason == "layer_bounds":
            info.update(observed=sp.get("local_layers"), allowed=list(model_local_layer_bounds(model)))
        self.reject(row, reason or "unsupported", **info)

    def _describe(self, row):
        model = self.models[row["model"]]
        sp, hw = row.get("split", {}), row.get("hardware", {})
        if not row["fits"]:
            self._placement_failure(row, model, sp, hw)
        row.setdefault("quant", model.get("quant"))
        row.setdefault("quality_tier", quality_tier_for_quant(str(row["quant"]), str(model.get("quant_family", ""))))
        row["topology"] = topology(sp, hw, model, self.execution)
        row["headroom"] = _headroom(sp, hw, model, self.execution)
        row["storage"] = _storage(row, model, self.execution)
        offload = "none"
        if model.get("engram_gib") or model.get("ple_gib"):
            req = sp.get("engram_offload") or sp.get("ple_offload") or "auto"
            if self.execution != "split":
                offload = req
            elif row.get("resolved_offload") not in (None, "auto"):
                offload = row["resolved_offload"]
            else:
                tables = catalog_to_layer_graph(model)["extra_tables"]
                offload, warning = select_offload_mode(tables, self.request["host_ram"], 0, requested=req)
                if warning:
                    row["offload_warning"] = warning
                    offload = None
        row["resolved_offload"] = offload
        if self.execution != "split" and row["fits"]:
            draft = catalog_to_layer_graph(model).get("drafter") or {}
            row["resolved_drafter"] = draft.get("mode") if draft.get("active_speculative") else "off"
        add_evidence(row, model, self.request, self.release)
        perf = row.get("performance")
        if perf and self.execution != "split":
            perf["scope"] = "memory_only"
        elif perf and perf.get("receipt"):
            perf["scope"] = "preset_reference"
            perf["simulated"] = next((r["simulated"] for r in row.get("receipt_context", [])
                                      if r["path"] == perf["receipt"]), None)

    def finish(self, target, *, code=None):
        if code is not None and code not in ("ERR_VRAM_CAP", "ERR_MAC_MEMORY_CAP", "ERR_UNSUPPORTED_MODEL",
                                             "ERR_INVALID_ARGS", "ERR_NO_FEASIBLE_CANDIDATE"):
            return
        selected = None if code else target["selected"]["model"]
        if selected and not self.ranked:
            self.ranked = [selected]
        for row in self.rows:
            self._describe(row)
        unranked = {v["model_id"]: v["reason"] for v in self.pareto.get("unranked", [])}
        misses = [v.get("model", v.get("model_id")) for v in target.get("near_misses", [])]
        if self.pareto:
            basis = "user_intelligence"
            frontier = {c["model_id"] for c in self.pareto.get("frontier", [])}
            dominated = [name for name in self.ranked if name not in frontier]
            field = "effective_iq" if self.request["goal"] == "intelligence" else "u_balanced_iq"
            self.scores = {c["model_id"]: c[field] for c in self.pareto.get("ranked_candidates", [])}
        else:
            basis = "predicted_benchmark" if self.execution == "split" else "standalone_memory"
            dominated = []
        if self.request["model"] != "auto":
            basis = "explicit_model"
        self.request["placements_sha256"] = compute_inputs_sha256({"rows": self.rows})
        decision = dict(
            schema=PLAN_DECISION_SCHEMA, request=self.request, request_id=compute_inputs_sha256(self.request),
            execution_topology=self.execution, goal=self.request["goal"], selected_id=selected,
            ranked_ids=self.ranked, fallback_id=self.ranked[1] if len(self.ranked) > 1 else None,
            rejections={key: value["reason"] for key, value in self.exclusions.items()},
            exclusion_details=self.exclusions, unranked=list(unranked), unranked_reasons=unranked,
            near_misses=misses, dominated=dominated, scores=self.scores, basis=basis, code=code,
            recommendation=("none" if not selected else "pinned" if basis == "explicit_model" else
                            "memory_fit" if self.execution != "split" else "projected"),
        )
        target.update(plan_decision=decision, decision=decision, candidates=self.rows)
        if self.quality_tiers:
            target["quality_tiers"] = self.quality_tiers
        if code and self.pareto:
            target["pareto"] = self.pareto

    def report_only(self):
        decision = dict(schema=PLAN_DECISION_SCHEMA, request=self.request, request_id=compute_inputs_sha256(self.request),
                        goal=None, execution_topology=None, selected_id=None, ranked_ids=[], fallback_id=None,
                        rejections={}, exclusion_details={}, unranked=[], unranked_reasons={}, near_misses=[],
                        dominated=[], scores={}, recommendation="none", basis="report_only", code=None)
        return dict(ok=True, mode="offline_plan", plan_decision=decision, decision=decision, candidates=[])
