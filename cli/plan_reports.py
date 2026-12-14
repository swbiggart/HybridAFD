# SPDX-License-Identifier: Apache-2.0
"""Read local evaluation artifacts. No path following, rescoring, or inference of scientific verdicts."""
from __future__ import annotations

import re
import sys

from cli.catalog import REPO_ROOT, format_layer_mask_ranges, parse_layer_mask_spec
from cli.errors import HybridAFDError
from cli.eval_progress import verify_adjustment, verify_direction, verify_interval, verify_probability
from cli.plan_evidence import read_document, report_measurement
from cli.schemas import FIDELITY_PARETO_SCHEMA, FINALIST_DECK_SCHEMA, QUANT_QUALITY_REPORT_SCHEMA
from packages.eval_contracts.progress import binary_stats, count, digest, has, interval, num, require, text

_SRC = REPO_ROOT / "packages" / "fabrictune" / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fabrictune.evalstats import frontier_2d  # noqa: E402
from fabrictune.solver import compute_inputs_sha256  # noqa: E402

SPEED_AXES = ("c1_tok_s", "c8_agg_tok_s", "prefill_32k_tok_s")
_KL = "mean_kl_coarsened_lb"


def _id(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_+.@-]{0,159}", value), "bad ID")
    return value


def _label(value):
    text(value)
    require(len(value) <= 256 and value.isprintable() and not any(k in value for k in ("\\", "/", "~")), "bad label")
    return value


def _model(value):
    require(isinstance(value, str) and len(value.split("/")) in (1, 2), "invalid model")
    for part in value.split("/"):
        _id(part)
    return value


def _fields(row, keys):
    return {k: row[k] for k in keys.split() if k in row}


def _family(doc):
    f = doc["holm_family"]
    _id(f["id"])
    count(f["m"], 1000000)
    _label(f["scope"])
    count(f.get("eliminated_hypotheses", 0), f["m"])
    return _fields(f, "id m scope eliminated_hypotheses")


def _hardware(row):
    if row is None:
        return {}
    has(row, "")
    for k in ("gpu", "mac", "link", "precision"):
        if row.get(k) is not None:
            _label(row[k])
    for k in ("vram_gib", "mac_ram_gib"):
        num(row.get(k), optional=True)
    for k in ("gpu_count", "mac_count"):
        if row.get(k) is not None:
            count(row[k])
    require(type(row.get("simulated", False)) is bool, "invalid simulation flag")
    return _fields(row, "gpu mac link vram_gib mac_ram_gib gpu_count mac_count precision simulated")


def _profile(row):
    has(row, "quant_cuda quant_mac local_layers")
    result = _fields(row, "quant_cuda quant_mac local_layers local_mask twin_of role fidelity_status floor_verdict")
    for k in ("quant_cuda", "quant_mac", "twin_of", "role", "fidelity_status"):
        if row.get(k) is not None:
            _id(row[k])
    if row["local_layers"] is not None:
        count(row["local_layers"], 65536)
    mask = row.get("local_mask")
    if mask is not None:
        require(isinstance(mask, str) and len(mask) <= 4096, "bad mask")
        layers = parse_layer_mask_spec(mask, 65536)
        require(len(layers) == row["local_layers"], "mask differs from K")
        result["local_mask"] = format_layer_mask_ranges(layers)
    exercised = row.get("exercised", row.get("exercise")) or {}
    require(exercised.get("int8_prefill") is None or type(exercised["int8_prefill"]) is bool, "bad path flag")
    if exercised.get("max_chunk_rows") is not None:
        count(exercised["max_chunk_rows"])
    result["exercised"] = _fields(exercised, "int8_prefill max_chunk_rows")
    guards = row.get("guards", {})
    result["guards"] = {}
    for k in ("swap_status", "draft_sha_status"):
        status = guards.get(k, "NOT_VERIFIED")
        require(status in ("PASS", "FAIL", "NOT_VERIFIED", "N/A"), "invalid guard")
        result["guards"][k] = status
    require(row.get("floor_verdict") in (None, "inside_floor", "above_floor", "no_ci"), "invalid floor")
    if row.get("capture_sha256") is not None:
        digest(row["capture_sha256"])
        result["capture_sha256"] = row["capture_sha256"]
    overall = row.get("overall", {})
    for key in (_KL, "prompt_equal_mean_kl", "effective_prompt_clusters", "top1_agreement_pct"):
        value = overall.get(key)
        num(value, hi=100 if key == "top1_agreement_pct" else None, optional=True)
        result[key] = value
    ci = row.get("kl_bootstrap_95ci") or {}
    bounds = [ci.get("ci_lo"), ci.get("ci_hi")]
    if bounds != [None, None]:
        interval(bounds)
        require(result[_KL] is not None, "CI without KL")
        result["kl_ci95"] = bounds
    if result.get("twin_of") and exercised.get("int8_prefill") is not True:
        result["fidelity_status"] = "unmeasured"
    return result


def _pairs(doc, ids, family):
    pairs = []
    seen = set()
    raw = doc.get("pairwise_kl_tests", [])
    require(isinstance(raw, list) and len(raw) <= family["m"], "invalid family size")
    for p in raw:
        a, b = p["a"], p["b"]
        key = frozenset((a, b))
        require(len(key) == 2 and key <= ids and key not in seen, "invalid pair")
        seen.add(key)
        count(p.get("family_m", family["m"]))
        require(p.get("family_m", family["m"]) == family["m"] and
                p.get("family_id", family["id"]) == family["id"], "wrong family")
        for k in ("a_wins", "b_wins", "ties"):
            count(p[k])
        pair = _fields(p, "a b a_wins b_wins ties verdict")
        require(pair["verdict"] in ("clears_holm", "no_call", "identical_by_construction", "holm_pending"), "bad verdict")
        pair["p_raw"] = p.get("p_raw", p.get("sign_p_value"))
        pair["p_holm"] = p.get("p_holm", p.get("sign_p_holm"))
        num(pair["p_raw"], hi=1)
        num(pair["p_holm"], pair["p_raw"], 1, optional=pair["verdict"] == "holm_pending")
        require((pair["p_holm"] is None) == (pair["verdict"] == "holm_pending"), "conflicting Holm state")
        delta = p.get("delta_prompt_eq", p.get("prompt_equal_delta_kl"))
        bounds = p.get("delta_prompt_eq_ci95", [p.get("prompt_equal_ci_lo"), p.get("prompt_equal_ci_hi")])
        if delta is not None:
            num(delta, -sys.float_info.max)
            pair["delta_prompt_eq"] = delta
        if bounds not in (None, [None, None]):
            require(delta is not None, "CI without difference")
            interval(bounds, -sys.float_info.max)
            pair["delta_prompt_eq_ci95"] = bounds
        verify_probability(p["a_wins"], p["b_wins"], pair["p_raw"])
        if pair["verdict"] == "clears_holm":
            require(pair["p_holm"] < .05 and bounds and bounds[0] is not None
                    and ((bounds[1] < 0 and p["a_wins"] > p["b_wins"])
                         or (bounds[0] > 0 and p["b_wins"] > p["a_wins"])), "unsupported sign test")
        pairs.append(pair)
    adjusted = [(p["p_raw"], p["p_holm"]) for p in pairs if p["p_holm"] is not None]
    if adjusted:
        require(len(adjusted) == len(pairs), "partial adjustment")
        verify_adjustment(adjusted, family["m"])
    return pairs


def _speed(row, view, metric, catalog):
    speed = row.get("speed") or {}
    has(speed, "")
    rate = speed.get(metric)
    if rate is None:
        return None, "missing_speed"
    num(rate)
    require(rate > 0, "non-positive rate")
    meta = row.get("speed_evidence") or {}
    axis = meta.get(metric, meta)
    require(axis.get("synthetic", view["synthetic"]) is view["synthetic"], "mixed speed origins")
    source, basis = axis.get("source"), axis.get("basis")
    if source == "projected":
        _id(basis)
        require(axis.get("receipt_id") is None, "projection with receipt")
        band = axis.get("band_pct")
        num(band, optional=True)
        if not view["synthetic"] and (band is None or "synthetic" in basis.lower()):
            return None, "unverified_speed"
        point = dict(speed=rate, source=source, basis=basis, receipt_id=None)
        if band is not None:
            point["band_pct"] = band
        return point, None
    if not view["synthetic"] and source in ("measured", "sim"):
        match = report_measurement(catalog, view, row, axis, metric)
        if match and match["value"] == rate:
            return dict(speed=rate, basis="receipt", **{k: v for k, v in match.items() if k != "value"}), None
    return None, "unverified_speed"


def _fidelity(doc, metric, catalog):
    require(doc["kl_method"] == "coarsened_dpi_lower_bound_primary_with_imputed_diagnostic", "unsupported KL")
    family = _family(doc)
    base = _id(doc["base_slug"])
    floor = doc.get("floor_slug")
    model = _model(doc.get("model") or doc.get("model_id"))
    require(doc.get("model_id", model) == model, "conflicting model IDs")
    if doc.get("corpus_sha256") is not None:
        digest(doc["corpus_sha256"])
    if doc.get("model_revision") is not None:
        _id(doc["model_revision"])
    view = dict(schema=FIDELITY_PARETO_SCHEMA, model=model, model_revision=doc.get("model_revision"),
                corpus_sha256=doc.get("corpus_sha256"), base_slug=base, floor_slug=floor, speed_metric=metric,
                kl_metric=_KL, points=[], excluded={}, recommendation=None, conclusion="inconclusive",
                synthetic=doc.get("synthetic", False), publishable=False, profiles={}, holm_family=family,
                hardware=_hardware(doc.get("hardware")))
    rows = doc["candidates"]
    require(isinstance(rows, list) and 1 <= len(rows) <= 1024, "invalid candidates")
    profiles = view["profiles"]
    for row in rows:
        slug = _id(row["slug"])
        require(slug not in profiles, "duplicate configuration")
        require(row.get("synthetic", view["synthetic"]) is view["synthetic"], "mixed origins")
        for k in ("model", "model_id", "model_revision", "base_slug", "corpus_sha256"):
            if k in row:
                require(row[k] == (model if k == "model_id" else view[k]), "mixed evaluation identity")
        if row.get("hardware") is not None:
            require(_hardware(row["hardware"]) == view["hardware"], "mixed hardware")
        profile = profiles[slug] = _profile(row)
        if profile.get("role") in ("base", "floor"):
            require(slug == view[profile["role"] + "_slug"], "conflicting reference")
        if profile.get("fidelity_status") == "unmeasured":
            reason = "unexercised_twin" if profile.get("twin_of") else "unmeasured"
        elif profile[_KL] is None:
            reason = "missing_kl"
        elif not view["corpus_sha256"] or (not view["synthetic"] and not view["model_revision"]):
            reason = "incomplete_identity"
        else:
            point, reason = _speed(row, view, metric, catalog)
            if point:
                view["points"].append(dict(id=slug, kl=profile[_KL], **point))
        if reason:
            view["excluded"][slug] = reason
    require(base in profiles and profiles[base][_KL] in (None, 0), "invalid base")
    if floor is not None:
        require(floor in profiles and floor != base and all(profiles[floor][k] == profiles[base][k]
                for k in ("quant_cuda", "quant_mac")), "invalid same-quant floor")
    for slug, p in profiles.items():
        if p.get("twin_of"):
            require(p["twin_of"] in profiles and p["twin_of"] != slug, "invalid twin")
    view["pairwise_kl_tests"] = _pairs(doc, set(profiles) - {base}, family)
    frontier = [p["id"] for p in frontier_2d(view["points"], minimize="kl", maximize="speed")]
    view.update(frontier=frontier, dominated=[p["id"] for p in view["points"] if p["id"] not in frontier],
                fastest=frontier[-1] if frontier else None, highest_fidelity=frontier[0] if frontier else None)
    return view


def _paired_fields(row, family, complete):
    has(row, "family_id family_m n_paired score delta_pp delta_ci95_pp p_holm vs_base test_verdict conclusion")
    count(row["family_m"])
    require((row["family_id"], row["family_m"]) == (family["id"], family["m"]), "wrong family")
    require(row["conclusion"] in ("inconclusive", "higher", "lower", "regression", "improvement"), "bad outcome")
    require(row["test_verdict"] in ("no_call", "holm_pending", "clears_holm"), "bad test verdict")
    if row.get("inconclusive_reason") is not None:
        _id(row["inconclusive_reason"])
    result = _fields(row, "family_id family_m n_expected n_paired test_verdict conclusion inconclusive_reason")
    if "n_expected" in row:
        count(row["n_expected"])
    n = row["n_paired"]
    if row.get("mde_pp") is not None:
        mde = row["mde_pp"]
        for k in ("psi_10", "psi_15"):
            num(mde[k], hi=100, optional=True)
        for k in ("alpha", "power"):
            num(mde[k], hi=1)
            require(0 < mde[k] < 1, "invalid MDE assumption")
        count(mde["comparisons"])
        require(mde["comparisons"] > 0 and (n or row.get("n_expected")), "missing MDE design")
        result["mde_pp"] = _fields(mde, "psi_10 psi_15 comparisons alpha power")
    if n is None or row.get("id_mismatch") is True:
        require(not complete and (n is None or type(n) is int and n == 0) and row["conclusion"] == "inconclusive"
                and row["test_verdict"] != "clears_holm", "incomplete comparison")
        require(all(row.get(k) is None for k in ("p_holm", "delta_pp", "delta_ci95_pp", "vs_base")), "unpaired effects")
        return dict(result, score=None, wilson95=None, delta_pp=None, delta_ci95_pp=None, p_holm=None, vs_base=None)
    count(n)
    count(row["n"])
    require(n > 0 and n == row["n"] == row.get("n_expected", n) and row.get("id_mismatch", False) is False,
            "incomplete panel")
    digest(row["item_ids_sha256"])
    num(row["score"], hi=1)
    binary_stats(row, n)
    v = row["vs_base"]
    require(v is not None and abs(row["score"] - row["passes"] / n) <= 1e-6, "score mismatch")
    num(row["delta_pp"], -100, 100)
    require(abs(row["delta_pp"] - 100 * (v["cand_only"] - v["base_only"]) / n) <= 1e-6, "delta mismatch")
    interval(row["delta_ci95_pp"], -100, 100)
    num(row["p_holm"], v["mcnemar_p_raw"], 1, optional=not complete)
    verify_probability(v["base_only"], v["cand_only"], v["mcnemar_p_raw"])
    low, high = verify_interval(v["base_only"], v["cand_only"], n, row["delta_ci95_pp"])
    verify_direction(row["delta_pp"], row["delta_ci95_pp"], row["test_verdict"], row["p_holm"], row["conclusion"])
    if row["p_holm"] is None:
        require(row["test_verdict"] != "clears_holm" and row["conclusion"] == "inconclusive", "pending family")
    else:
        require(row["test_verdict"] != "holm_pending", "conflicting family state")
    if row["conclusion"] != "inconclusive":
        require(row["test_verdict"] == "clears_holm" and not row.get("inconclusive_reason"), "unsupported conclusion")
    for k in ("noninferiority", "interval_classification"):
        if k in row:
            require(row[k] in ("inconclusive", "inferior", "noninferior"), "invalid NI state")
    margin = row.get("margin_pp")
    num(margin, hi=100, optional=True)
    require(margin is None or margin < 100, "invalid non-inferiority margin")
    for key in ("interval_classification", "noninferiority"):
        outcome = row.get(key, "inconclusive")
        if outcome != "inconclusive":
            require(margin is not None and (low > -margin if outcome == "noninferior" else high < -margin),
                    "unsupported non-inferiority claim")
    if row.get("bootstrap_ci95_pp") is not None:
        interval(row["bootstrap_ci95_pp"], -100, 100)
        result["bootstrap_ci95_pp"] = row["bootstrap_ci95_pp"]
    result.update(_fields(row, "n passes score wilson95 delta_pp delta_ci95_pp p_holm item_ids_sha256 "
                               "noninferiority margin_pp interval_classification"))
    result["vs_base"] = _fields(v, "base_only cand_only mcnemar_p_raw")
    return result


def _control(row, panel, complete):
    if row is None or row.get("status") == "pending":
        require(not complete, "missing repeat")
        return None
    require(row["status"] in ("observed", "discordant_reference"), "bad repeat status")
    count(row["n"])
    n = row["n"]
    require(n > 0 and (not panel or (panel[0] == n and row.get("item_ids_sha256", panel[1]) == panel[1])),
            "repeat coverage mismatch")
    count(row["base_only"], n)
    count(row["repeat_only"], n - row["base_only"])
    if row.get("item_ids_sha256") is not None:
        digest(row["item_ids_sha256"])
    if panel:
        require(row["base_only"] <= panel[2] and row["repeat_only"] <= n - panel[2], "impossible repeat counts")
    num(row["mcnemar_p_raw"], hi=1)
    verify_probability(row["base_only"], row["repeat_only"], row["mcnemar_p_raw"])
    require((row["status"] == "observed") == (row["base_only"] == row["repeat_only"] == 0),
            "inconsistent reference repeat")
    num(row["delta_pp"], -100, 100)
    require(abs(row["delta_pp"] - 100 * (row["repeat_only"] - row["base_only"]) / n) <= 1e-6, "repeat mismatch")
    interval(row["delta_ci95_pp"], -100, 100)
    verify_interval(row["base_only"], row["repeat_only"], n, row["delta_ci95_pp"])
    return _fields(row, "status n item_ids_sha256 base_only repeat_only mcnemar_p_raw delta_pp delta_ci95_pp")


def _deck(doc, catalog):
    has(doc, "base_slug reference_repeat status finalists references conclusion recommendation run_id")
    require(doc["status"] in ("pending", "complete") and doc["test"] == "mcnemar_exact"
            and doc["method"] == "paired_discordant_cp_rectangle_95", "unsupported deck method")
    complete = doc["status"] == "complete"
    family = _family(doc)
    base = _id(doc["base_slug"])
    repeat = doc["reference_repeat"]
    if repeat is not None:
        require(_id(repeat) != base, "repeat must be distinct")
    require(not complete or repeat is not None, "missing repeat")
    _id(doc["run_id"])
    _id(doc["conclusion"])
    if doc.get("inconclusive_reason") is not None:
        _id(doc["inconclusive_reason"])
    if doc.get("plan_sha256") is not None:
        digest(doc["plan_sha256"])
    view = _fields(doc, "schema status run_id base_slug reference_repeat test method plan_sha256 inconclusive_reason")
    # Local files never grant publication or a recommendation. The producer owns every test and NI call.
    view.update(synthetic=doc.get("synthetic", False), publishable=False, holm_family=family, profiles={},
                hardware=_hardware(doc.get("hardware")), references={}, finalists={},
                conclusion="inconclusive", recommendation=None)
    if doc.get("floor_slug") is not None:
        view["floor_slug"] = _id(doc["floor_slug"])
        require(view["floor_slug"] not in (base, repeat), "invalid floor reference")
    if doc.get("model") is not None:
        view["model"] = _model(doc["model"])
    if doc.get("model_revision") is not None:
        view["model_revision"] = _id(doc["model_revision"])
    omitted = doc.get("eliminated", [])
    require(isinstance(omitted, list) and len(set(map(_id, omitted))) == len(omitted), "bad eliminations")
    view["eliminated"] = omitted
    finalists = doc["finalists"]
    require(isinstance(finalists, dict) and 0 < len(finalists) <= 1024 and not set(omitted) & finalists.keys(),
            "bad roster")
    ids = set(finalists) | set(omitted)
    require(base not in ids and repeat not in ids, "base included in correction family")
    suites = set(next(iter(finalists.values())))
    require(0 < len(suites) <= 1024 and isinstance(doc["references"], dict) and doc["references"].keys() <= suites,
            "invalid suite roster")
    missing = family.get("eliminated_hypotheses", len(omitted) * len(suites))
    require((not omitted or missing == len(omitted) * len(suites))
            and family["m"] == len(finalists) * len(suites) + missing, "wrong family size")
    panels, adjusted, margins = {}, set(), {}
    for slug, results in finalists.items():
        require(isinstance(results, dict) and results.keys() == suites, "suite roster mismatch")
        rows = view["finalists"][_id(slug)] = {}
        for suite, data in results.items():
            row = rows[_id(suite)] = _paired_fields(data, family, complete)
            adjusted.add(row["p_holm"] is not None)
            if row["n_paired"]:
                v = row["vs_base"]
                margin = row.get("margin_pp")
                require(margins.setdefault(suite, margin) == margin, "different margins for the same suite")
                panel = (row["n"], row["item_ids_sha256"], row["passes"] + v["base_only"] - v["cand_only"])
                require(panels.setdefault(suite, panel) == panel, "unmatched suite or base")
    require(len(adjusted) == 1, "partial Holm family")
    if True in adjusted:
        verify_adjustment([(r["vs_base"]["mcnemar_p_raw"], r["p_holm"])
                           for group in view["finalists"].values() for r in group.values()], family["m"])
    for suite in next(iter(finalists.values())):
        qc = _control(doc["references"].get(suite), panels.get(suite), complete)
        require(qc is None or repeat is not None, "unidentified repeat")
        view["references"][suite] = qc
        if not qc or qc["status"] != "observed":
            require(all(r[suite]["conclusion"] == "inconclusive"
                        and r[suite].get("noninferiority", "inconclusive") == "inconclusive"
                        for r in view["finalists"].values()),
                    "conclusion with unsafe repeat")
    for slug, p in doc.get("profiles", {}).items():
        require(slug in ids | {base, repeat, view.get("floor_slug")} and p.get("slug", slug) == slug, "bad profile")
        require(p.get("synthetic", view["synthetic"]) is view["synthetic"], "mixed origins")
        profile = view["profiles"][slug] = _profile(p)
        if profile.get("role") in ("base", "floor"):
            require(slug == view.get(profile["role"] + "_slug"), "conflicting reference")
        if p.get("hardware") is not None:
            require(_hardware(p["hardware"]) == view["hardware"], "mixed hardware")
        for key in ("model", "model_revision", "base_slug", "plan_sha256"):
            require(key not in p or p[key] == view.get(key), "mixed profile identity")
        if p.get("speed"):
            profile["speed"] = {metric: _speed(p, view, metric, catalog)[0] for metric in SPEED_AXES}
    profiles = view["profiles"]
    if base in profiles:
        require(profiles[base][_KL] in (0, None), "nonzero self distance")
    floor = profiles.get(view.get("floor_slug"))
    if floor:
        require(base in profiles and all(floor[k] == profiles[base][k] for k in ("quant_cuda", "quant_mac")),
                "invalid same-quant floor")
    for slug, profile in profiles.items():
        twin = profile.get("twin_of")
        require(not twin or twin != slug and (twin in ids or twin in profiles), "invalid twin")
    if doc.get("screen_family") is not None:
        view["screen_family"] = _family(dict(holm_family=doc["screen_family"]))
        view["pairwise_kl_tests"] = _pairs(doc, (ids | profiles.keys()) - {base, repeat}, view["screen_family"])
    view["completed_comparisons"] = sum(bool(r["n_paired"]) for rows in view["finalists"].values() for r in rows.values())
    if "completed_comparisons" in doc:
        count(doc["completed_comparisons"])
        require(doc["completed_comparisons"] == view["completed_comparisons"], "completion count mismatch")
    return view


def load_overlay(args, request, catalog):
    metric = getattr(args, "speed_metric", None)
    if metric is None:
        metric = SPEED_AXES[0]
    if metric not in SPEED_AXES:
        raise HybridAFDError("ERR_INVALID_ARGS", "Invalid --speed-metric.")
    quality = getattr(args, "fidelity_report", None) is not None
    flag = "--fidelity-report" if quality else "--finalists"
    doc = read_document(args.fidelity_report if quality else args.finalists, flag)
    try:
        expected = QUANT_QUALITY_REPORT_SCHEMA if quality else FINALIST_DECK_SCHEMA
        require(doc["schema"] == expected, "wrong schema")
        require(type(doc.get("synthetic", False)) is bool and type(doc.get("publishable", False)) is bool
                and not (doc.get("synthetic") and doc.get("publishable")), "invalid origin")
        key = "fidelity_pareto" if quality else "finalist_deck"
        view = _fidelity(doc, metric, catalog) if quality else _deck(doc, catalog)
        request[key + "_sha256"] = compute_inputs_sha256(doc)
        if quality:
            request["speed_metric"] = metric
        return {key: view}
    except (AttributeError, TypeError, KeyError, IndexError, ValueError, ArithmeticError, RecursionError) as exc:
        raise HybridAFDError("ERR_CONFIG_NOT_FOUND", f"Invalid {flag} artifact.",
                             fix=f"Check the {expected} schema, configuration IDs, paired coverage and family size.") from exc
