#!/usr/bin/env python3
"""Per-kernel fingerprinting and affected-benchmark scoping for HybridAFD.

Pure Python 3.9+ stdlib CLI backed by declarative `kernel_deps` in `models/catalog.json`.

Capabilities:
  - `--fingerprint <quant>`          : deterministic SHA-256 fingerprint for one quant family
  - `--fingerprints [--json]`        : deterministic SHA-256 fingerprints for all quant families
  - `--base <ref> [--files ...] [--json]` : map changed files -> affected quants, catalog models,
                                            and `benchmarks/receipts/*.json` receipts
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG = REPO_ROOT / "models" / "catalog.json"

QUANT_ALIASES: dict[str, str] = {
    "affine4": "affine4",
    "affine4_g64": "affine4",
    "mlx-q4": "affine4",
    "affine8": "affine8",
    "affine8_g64": "affine8",
    "mlx-q8": "affine8",
    "mxfp4": "mxfp4",
    "mxfp4_g32": "mxfp4",
    "nvfp4": "nvfp4",
    "nvfp4_g16": "nvfp4",
}


def normalize_quant(name: str) -> str:
    key = name.strip().lower()
    if key in QUANT_ALIASES:
        return QUANT_ALIASES[key]
    for prefix, canonical in (
        ("nvfp4", "nvfp4"),
        ("mxfp4", "mxfp4"),
        ("affine8", "affine8"),
        ("mlx-q8", "affine8"),
        ("affine4", "affine4"),
        ("mlx-q4", "affine4"),
    ):
        if key.startswith(prefix):
            return canonical
    raise ValueError(f"Unsupported quant family: {name!r}")


def _norm_relpath(path: str | Path, repo_root: Path) -> str:
    p = Path(path)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            return p.as_posix()
    return p.as_posix().lstrip("./")


def load_catalog_data(catalog_path: Path | None = None, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    p = catalog_path if catalog_path is not None else (repo_root / "models" / "catalog.json")
    return json.loads(p.read_text(encoding="utf-8"))


def get_kernel_deps(catalog_data: dict[str, Any]) -> tuple[list[str], dict[str, list[str]]]:
    kd = catalog_data.get("kernel_deps") or {}
    if not isinstance(kd, dict):
        raise ValueError("models/catalog.json missing valid 'kernel_deps' object")
    shared_wire = sorted(set(str(x) for x in (kd.get("shared_wire") or [])))
    per_quant: dict[str, list[str]] = {}
    for k, v in kd.items():
        if k == "shared_wire":
            continue
        per_quant[str(k)] = sorted(set(str(x) for x in (v or [])))
    return shared_wire, per_quant


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_kernel_fingerprint(
    quant: str,
    *,
    repo_root: Path = REPO_ROOT,
    catalog_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute deterministic SHA-256 fingerprint over shared_wire + quant kernel_deps."""
    q = normalize_quant(quant)
    data = catalog_data if catalog_data is not None else load_catalog_data(repo_root=repo_root)
    shared_wire, per_quant = get_kernel_deps(data)
    if q not in per_quant:
        raise ValueError(f"Quant family {q!r} not found in kernel_deps ({sorted(per_quant)})")

    dep_files = sorted(set(shared_wire) | set(per_quant[q]))
    h = hashlib.sha256()
    file_hashes: dict[str, str] = {}
    missing_files: list[str] = []
    for rel in dep_files:
        fp = repo_root / rel
        if fp.is_file():
            digest = _sha256_file(fp)
        else:
            digest = "MISSING"
            missing_files.append(rel)
        file_hashes[rel] = digest
        h.update(f"{rel}:{digest}\n".encode("utf-8"))

    full_hex = h.hexdigest()
    return {
        "quant": q,
        "fingerprint": full_hex,
        "short_fingerprint": full_hex[:16],
        "dep_count": len(dep_files),
        "missing_files": missing_files,
        "files": file_hashes,
    }


def compute_all_fingerprints(
    *,
    repo_root: Path = REPO_ROOT,
    catalog_data: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    data = catalog_data if catalog_data is not None else load_catalog_data(repo_root=repo_root)
    _, per_quant = get_kernel_deps(data)
    return {
        q: compute_kernel_fingerprint(q, repo_root=repo_root, catalog_data=data)
        for q in sorted(per_quant)
    }


def infer_receipt_quant_family(receipt_path: Path, catalog_models: Sequence[dict[str, Any]]) -> str | None:
    """Infer the canonical quant family for a benchmark receipt JSON, if applicable."""
    try:
        obj = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(obj, dict):
        return None

    name_lower = receipt_path.name.lower()
    if "net_probe" in name_lower:
        return None

    # 1. Explicit config/model quant or tags on v2 receipts
    candidates: list[str] = []
    rid = str(obj.get("id") or "").lower()
    title = str(obj.get("title") or "").lower()
    if rid:
        candidates.append(rid)
    if title:
        candidates.append(title)
    tags = obj.get("tags")
    if isinstance(tags, list):
        candidates.extend(str(t).lower() for t in tags)
    cfg = obj.get("config")
    if isinstance(cfg, dict):
        for k in ("quant", "quant_family", "model", "model_slug", "model_id"):
            val = cfg.get(k)
            if isinstance(val, str) and val:
                candidates.append(val.lower())
    candidates.append(name_lower)

    joined = " ".join(candidates)
    # Match explicit quant tokens first
    if "nvfp4" in joined:
        return "nvfp4"
    if "mxfp4" in joined:
        return "mxfp4"
    if "affine8" in joined or "mlx-q8" in joined or "_q8" in joined or "-q8" in joined or "122b-q8" in joined or "122b_q8" in joined:
        return "affine8"
    if "affine4" in joined or "mlx-q4" in joined or "_q4" in joined or "-q4" in joined:
        return "affine4"

    # Match catalog model slugs
    for m in catalog_models:
        slug = str(m.get("slug", "")).lower()
        if slug and (slug in joined or slug.replace("-", "_") in joined):
            qf = m.get("quant_family")
            if isinstance(qf, str) and qf:
                return qf

    # Legacy DeepSeek-V4.1 MXFP4 receipts (hybrid_afd_v1/v2_10gbe, opt_v3_exact)
    if any(tok in name_lower for tok in ("hybrid_afd_v1", "hybrid_afd_v2", "opt_v3_exact")):
        return "mxfp4"

    return None


def discover_changed_files_from_git(base_ref: str, repo_root: Path = REPO_ROOT) -> list[str]:
    """Return repo-relative files changed vs `base_ref` plus uncommitted working-tree changes."""
    changed: set[str] = set()
    cmds = (
        ["git", "-c", "core.quotepath=off", "diff", "-z", "--name-only", f"{base_ref}...HEAD"],
        ["git", "-c", "core.quotepath=off", "diff", "-z", "--name-only"],
        ["git", "-c", "core.quotepath=off", "diff", "-z", "--cached", "--name-only"],
        ["git", "-c", "core.quotepath=off", "ls-files", "-z", "--others", "--exclude-standard"],
    )
    for cmd in cmds:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            for raw in proc.stdout.split("\x00"):
                if raw:
                    changed.add(raw)
    return sorted(changed)


def compute_affected(
    changed_files: Sequence[str],
    *,
    repo_root: Path = REPO_ROOT,
    catalog_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Map changed files -> affected quant families, catalog models, and benchmark receipts."""
    data = catalog_data if catalog_data is not None else load_catalog_data(repo_root=repo_root)
    shared_wire, per_quant = get_kernel_deps(data)
    models = list(data.get("models") or [])

    norm_files = sorted(set(_norm_relpath(f, repo_root) for f in changed_files if str(f).strip()))
    shared_set = set(shared_wire)
    shared_hits = sorted(f for f in norm_files if f in shared_set)

    reasons: dict[str, list[str]] = {}
    all_quants = sorted(per_quant.keys())

    for q in all_quants:
        q_deps = set(per_quant[q])
        hits = sorted(set(shared_hits) | {f for f in norm_files if f in q_deps})
        if hits:
            reasons[q] = hits

    affected_quants = sorted(reasons.keys())
    affected_set = set(affected_quants)
    unaffected_quants = [q for q in all_quants if q not in affected_set]

    affected_models: list[str] = []
    for m in models:
        qf = m.get("quant_family")
        if not qf:
            try:
                qf = normalize_quant(str(m.get("quant", "")))
            except ValueError:
                qf = ""
        if qf in affected_set:
            affected_models.append(str(m["slug"]))

    affected_receipts: list[dict[str, str]] = []
    receipts_dir = repo_root / "benchmarks" / "receipts"
    if receipts_dir.is_dir() and affected_set:
        for rp in sorted(receipts_dir.glob("*.json")):
            rq = infer_receipt_quant_family(rp, models)
            if rq in affected_set:
                affected_receipts.append(
                    {
                        "path": _norm_relpath(rp, repo_root),
                        "quant": rq,
                    }
                )

    fingerprints = {
        q: compute_kernel_fingerprint(q, repo_root=repo_root, catalog_data=data)["short_fingerprint"]
        for q in affected_quants
    }

    return {
        "changed_files": norm_files,
        "shared_wire_touched": bool(shared_hits),
        "shared_wire_files": shared_hits,
        "affected_quants": affected_quants,
        "unaffected_quants": unaffected_quants,
        "affected_models": affected_models,
        "affected_receipts": affected_receipts,
        "reasons": reasons,
        "fingerprints": fingerprints,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="tools/affected_benchmarks.py",
        description="Per-kernel fingerprinting and affected-benchmark scoping for HybridAFD.",
    )
    ap.add_argument("--fingerprint", default="", help="Compute deterministic SHA-256 fingerprint for one quant family.")
    ap.add_argument("--fingerprints", action="store_true", help="Compute fingerprints for all quant families.")
    ap.add_argument("--base", default="", help="Git base ref to diff against (e.g. main or HEAD~1).")
    ap.add_argument("--files", nargs="+", action="extend", default=None, help="Explicit changed file path(s) to evaluate.")
    ap.add_argument("--catalog", default="", help="Optional override path to models/catalog.json.")
    ap.add_argument("--repo-root", default="", help="Optional override repository root.")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    root = Path(args.repo_root).resolve() if args.repo_root else REPO_ROOT
    cat_path = Path(args.catalog).resolve() if args.catalog else None
    cat_data = load_catalog_data(catalog_path=cat_path, repo_root=root)

    if args.fingerprint:
        res = compute_kernel_fingerprint(args.fingerprint, repo_root=root, catalog_data=cat_data)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"{res['quant']}: {res['fingerprint']} ({res['dep_count']} files)")
        return 0

    if args.fingerprints:
        res = compute_all_fingerprints(repo_root=root, catalog_data=cat_data)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            for q, info in res.items():
                print(f"{q:8s} {info['short_fingerprint']}  ({info['dep_count']} files)")
        return 0

    changed: list[str] = []
    if args.files:
        changed.extend(args.files)
    elif args.base:
        changed.extend(discover_changed_files_from_git(args.base, repo_root=root))
    else:
        ap.error("Specify one of --fingerprint <quant>, --fingerprints, --base <ref>, or --files <paths...>")

    res = compute_affected(changed, repo_root=root, catalog_data=cat_data)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"Changed files: {len(res['changed_files'])}")
        print(f"Affected quants: {', '.join(res['affected_quants']) or '(none)'}")
        print(f"Affected models: {', '.join(res['affected_models']) or '(none)'}")
        receipt_paths = [r["path"] for r in res["affected_receipts"]]
        print(f"Affected receipts: {', '.join(receipt_paths) or '(none)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
