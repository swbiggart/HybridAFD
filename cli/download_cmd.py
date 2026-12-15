# SPDX-License-Identifier: Apache-2.0
"""Index-driven role-specific checkpoint downloader & offline weights validator (`./hybridafd download`).

Resolves exact `model-000NN-of-000MM.safetensors` shard filenames from
`model.safetensors.index.json` using the proven layer/role classifier in
`slicer/slice.py`:
  - `--role gpu`: metadata + embeddings + lm_head + L0..K-1 full layers +
    L_K..L_end non-expert tensors (attention/Mamba/router/shared).
  - `--role mac`: metadata + ONLY L_K..L_end routed MoE expert shards.

Hard-fails (`rc != 0`, `ERR_WEIGHTS_MISMATCH`) if 0 weight shards match so an
empty download never succeeds silently. When `--weights <local-dir>` is passed,
performs offline validation with zero Hugging Face network calls.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from cli.catalog import (
    Catalog,
    model_backbone_layers,
    model_layer_stats,
    model_local_layer_bounds as model_local_layer_bounds,
    resolve_effective_local_layers,
)
from cli.errors import HybridAFDError
from slicer.slice import plan_role_shards

REQUIRED_META_INCLUDES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer*",
    "chat_template*",
    "hf_quant_config.json",
    "quantize_config.json",
    "special_tokens_map.json",
    "vocab.*",
    "merges.txt",
    "model.safetensors.index.json",
)

DEFAULT_EXCLUDES: tuple[str, ...] = (
    "*.md",
    ".gitattributes",
    "original/*",
)


def _find_hf_cli() -> list[str] | None:
    """Locate `hf` (huggingface_hub >= 0.30) or legacy `huggingface-cli`."""
    if shutil.which("hf"):
        return ["hf", "download"]
    if shutil.which("huggingface-cli"):
        return ["huggingface-cli", "download"]
    return None


def list_repo_safetensors(repo: str) -> list[str]:
    """Fallback for unindexed repos: query HF model API for `.safetensors` filenames."""
    url = f"https://huggingface.co/api/models/{repo}"
    headers = {"User-Agent": "HybridAFD-Downloader/0.1"}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = Request(url, headers=headers)
    with urlopen(req, timeout=20) as resp:
        meta = json.loads(resp.read().decode("utf-8"))
    siblings = meta.get("siblings") or []
    files = sorted(
        str(s.get("rfilename"))
        for s in siblings
        if isinstance(s, dict) and str(s.get("rfilename", "")).endswith(".safetensors")
    )
    return files


def needs_full_gpu_download(model: dict[str, Any]) -> bool:
    """Estimate staging for interleaved source shards until an index is available."""
    caps = model.get("capabilities") if isinstance(model.get("capabilities"), dict) else {}
    return str(caps.get("prepared_gpu_layout") or "") == "dsv41" or model["slug"] == "deepseek-v41-flash"


def resolve_role_shards_from_index(
    model: dict[str, Any],
    role: str,
    local_layers: int | None,
    index_data: dict[str, Any],
    local_layer_mask: str | None = None,
) -> dict[str, Any]:
    """Resolve exact minimal safetensors shard filenames from `model.safetensors.index.json`."""
    eff = resolve_effective_local_layers(model, local_layers, local_layer_mask)
    backbone_layers = eff["backbone_layers"]
    eff_local_layers = eff["local_layers"]
    eff_mask = eff["local_layer_mask"]
    local_set = set(eff["local_layer_indices"]) if eff_mask is not None else None
    slicer_role = "mac-moe" if role == "mac" else "rtx-coordinator"
    sp = plan_role_shards(
        index_data,
        role=slicer_role,
        local_layers=eff_local_layers,
        include_meta=True,
        local_layer_set=local_set,
    )
    shards = list(sp["shards"])
    if not shards:
        raise HybridAFDError(
            "ERR_WEIGHTS_MISMATCH",
            f"0 weight shards matched for {model['slug']} (role={role}, local_layers={eff_local_layers}, mask={eff_mask}).",
            fix="Check `--local-layers` / `--local-layer-mask` and `model.safetensors.index.json` tensor naming.",
            details={
                "model": model["slug"],
                "role": role,
                "local_layers": eff_local_layers,
                "local_layer_mask": eff_mask,
                "total_shards": sp["total_shards"],
                "matched_shards": 0,
            },
        )

    est_gib = sp["est_role_gib"]
    engram_gib = float(model.get("engram_gib") or 0.0)
    base_coord = float(model["base_coord_gib"])
    if role == "mac" and engram_gib > 0.0:
        # Engram shards (e.g. two 94.4 GiB shards on DeepSeek-V4.1-Flash) skew equal-shard-size ratios.
        # Compute Mac download from non-Engram bytes / catalog per-layer footprint when no Engram shards are selected.
        wm = index_data.get("weight_map") or {}
        selected_set = set(shards)
        has_engram = any("engram" in str(k).lower() and v in selected_set for k, v in wm.items())
        if not has_engram:
            est_gib = round(eff["remote_moe_gib"], 1)
    if est_gib is None:
        est_gib = round(
            eff["remote_moe_gib"]
            if role == "mac"
            else (base_coord + eff["local_moe_gib"]),
            1,
        )
    if role == "gpu" and needs_full_gpu_download(model):
        prepared_gib = base_coord + eff["local_moe_gib"] + engram_gib
        staging_gib = round(float(est_gib) + prepared_gib, 1)
    else:
        staging_gib = round(float(est_gib), 1)

    includes = list(REQUIRED_META_INCLUDES) + shards
    return {
        "repo": model["upstream_repo"],
        "role": role,
        "local_layers": eff_local_layers,
        "local_layer_mask": eff_mask,
        "backbone_layers": backbone_layers,
        "local_moe_layers": eff["local_moe_layers"],
        "remote_moe_layers": eff["remote_moe_layers"],
        "remote_layers": eff["remote_moe_layers"],
        "resolution": "index_weight_map",
        "total_shards": sp["total_shards"],
        "selected_shard_count": len(shards),
        "skipped_shard_count": sp["skipped_shard_count"],
        "shards": shards,
        "include": includes,
        "exclude": list(DEFAULT_EXCLUDES),
        "estimated_download_gib": round(float(est_gib), 1),
        "estimated_staging_disk_gib": staging_gib,
        "note": (
            f"Index-resolved role slice ({len(shards)}/{sp['total_shards']} shards): "
            + (
                f"remote routed experts for {eff['remote_moe_layers']} MoE layers"
                + (f" (complement of mask {eff_mask})." if eff_mask else f" (>= {eff_local_layers}).")
                if role == "mac"
                else f"metadata + backbone + {eff['local_moe_layers']} local MoE layers"
                + (f" (mask {eff_mask})" if eff_mask else f" (< {eff_local_layers})")
                + " + remote attention/router/shared."
            )
        ),
    }


def _resolve_unindexed_plan(
    model: dict[str, Any],
    role: str,
    local_layers: int,
    shards: list[str],
) -> dict[str, Any]:
    stats = model_layer_stats(model, local_layers)
    if not shards:
        raise HybridAFDError(
            "ERR_WEIGHTS_MISMATCH",
            f"0 .safetensors shards found in repository {model['upstream_repo']}.",
            details={"model": model["slug"], "role": role, "matched_shards": 0},
        )
    includes = list(REQUIRED_META_INCLUDES) + list(shards)
    return {
        "repo": model["upstream_repo"],
        "role": role,
        "local_layers": local_layers,
        "backbone_layers": stats["backbone_layers"],
        "local_moe_layers": stats["local_moe_layers"],
        "remote_moe_layers": stats["remote_moe_layers"],
        "remote_layers": stats["remote_moe_layers"],
        "resolution": "hf_api_fallback",
        "total_shards": len(shards),
        "selected_shard_count": len(shards),
        "skipped_shard_count": 0,
        "shards": list(shards),
        "include": includes,
        "exclude": list(DEFAULT_EXCLUDES),
        "estimated_download_gib": round(float(model["total_gib"]), 1),
        "note": f"Unindexed repo fallback: downloading {len(shards)} .safetensors file(s).",
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_optional_drafter(model: dict[str, Any], drafter_id: str | None = None) -> dict[str, Any]:
    """Select an opt-in drafter entry from `model['optional_drafters']`."""
    opt = model.get("optional_drafters") or []
    if not isinstance(opt, list) or not opt:
        raise HybridAFDError(
            "ERR_UNSUPPORTED_MODEL",
            f"Model '{model['slug']}' does not declare any opt-in optional_drafters in models/catalog.json.",
        )
    if drafter_id:
        want = drafter_id.strip().lower()
        for entry in opt:
            if str(entry.get("id", "")).strip().lower() == want:
                return entry
        avail = [str(e.get("id")) for e in opt]
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"Unknown --drafter-id '{drafter_id}' for {model['slug']} (available: {', '.join(avail)}).",
        )
    if len(opt) == 1:
        return opt[0]
    avail = [str(e.get("id")) for e in opt]
    raise HybridAFDError(
        "ERR_INVALID_ARGS",
        f"Multiple optional_drafters exist for {model['slug']}; specify --drafter-id ({', '.join(avail)}).",
    )


def validate_drafter_weights(
    drafter_dir: Path,
    model: dict[str, Any],
    *,
    drafter_entry: dict[str, Any] | None = None,
    verify_sha256: bool = False,
) -> dict[str, Any]:
    """Validate a local speculative drafter checkpoint directory offline."""
    if not drafter_dir.exists() or not drafter_dir.is_dir():
        raise HybridAFDError(
            "ERR_WEIGHTS_MISMATCH",
            f"Drafter directory does not exist: {drafter_dir}",
            details={"drafter_dir": str(drafter_dir), "model": model["slug"]},
        )
    cfg_path = drafter_dir / "config.json"
    st_path = drafter_dir / "model.safetensors"
    missing = [name for name, p in (("config.json", cfg_path), ("model.safetensors", st_path)) if not p.is_file()]
    if missing:
        raise HybridAFDError(
            "ERR_WEIGHTS_MISMATCH",
            f"Drafter directory {drafter_dir} is missing required file(s): {', '.join(missing)}.",
            fix=f"Download with `./hybridafd download --model {model['slug']} --role drafter --dir {drafter_dir}`.",
            details={"drafter_dir": str(drafter_dir), "missing": missing},
        )
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HybridAFDError("ERR_WEIGHTS_MISMATCH", f"Invalid drafter config.json in {drafter_dir}: {exc}") from exc

    sha_actual: str | None = None
    expected_sha = (drafter_entry or {}).get("safetensors_sha256")
    if verify_sha256 and expected_sha:
        sha_actual = _sha256_file(st_path)
        if sha_actual.lower() != str(expected_sha).lower():
            raise HybridAFDError(
                "ERR_WEIGHTS_MISMATCH",
                f"Drafter model.safetensors SHA-256 mismatch in {drafter_dir}: expected {expected_sha}, got {sha_actual}.",
                details={"drafter_dir": str(drafter_dir), "expected_sha256": expected_sha, "actual_sha256": sha_actual},
            )
    return {
        "ok": True,
        "mode": "offline_validate",
        "model": model["slug"],
        "role": "drafter",
        "weights_dir": str(drafter_dir),
        "shard_count": 1,
        "total_gib": round(st_path.stat().st_size / (1024 ** 3), 2),
        "model_type": cfg.get("model_type", "dflash2"),
        "sha256": sha_actual,
    }


def validate_local_weights(
    weights_dir: Path,
    model: dict[str, Any],
    role: str,
    *,
    engram_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate an existing local weights directory offline (zero network calls)."""
    if role == "drafter":
        entry = None
        try:
            entry = resolve_optional_drafter(model)
        except HybridAFDError:
            entry = None
        return validate_drafter_weights(weights_dir, model, drafter_entry=entry, verify_sha256=False)

    if not weights_dir.exists() or not weights_dir.is_dir():
        raise HybridAFDError(
            "ERR_WEIGHTS_MISMATCH",
            f"Weights directory does not exist: {weights_dir}",
            details={"weights_dir": str(weights_dir), "model": model["slug"], "role": role},
        )

    cfg_path = weights_dir / "config.json"
    if not cfg_path.exists():
        raise HybridAFDError(
            "ERR_WEIGHTS_MISMATCH",
            f"Missing config.json in {weights_dir}",
            details={"weights_dir": str(weights_dir), "missing": ["config.json"]},
        )

    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HybridAFDError(
            "ERR_WEIGHTS_MISMATCH",
            f"Invalid config.json in {weights_dir}: {exc}",
        ) from exc

    safetensors = sorted(weights_dir.glob("*.safetensors"))
    if not safetensors:
        raise HybridAFDError(
            "ERR_WEIGHTS_MISMATCH",
            f"No .safetensors shards found in {weights_dir}",
            details={"weights_dir": str(weights_dir), "missing_shards": True},
        )

    missing_indexed: list[str] = []
    idx_path = weights_dir / "model.safetensors.index.json"
    full_idx_path = weights_dir / "model.safetensors.index.full.json"
    present = {p.name for p in safetensors}

    if role == "standalone":
        if idx_path.exists():
            try:
                cur_idx = json.loads(idx_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise HybridAFDError("ERR_WEIGHTS_MISMATCH", f"Invalid model.safetensors.index.json in {weights_dir}: {exc}") from exc
            if (cur_idx.get("metadata") or {}).get("hybridafd_filtered_shards"):
                raise HybridAFDError(
                    "ERR_WEIGHTS_MISMATCH",
                    f"Weights directory {weights_dir} contains a role-sliced index (hybridafd_filtered_shards) and cannot be used for --standalone.",
                    fix=f"Download the complete unmodified checkpoint with `./hybridafd download --model {model['slug']} --role standalone --dir <dir>`.",
                    details={"weights_dir": str(weights_dir), "filtered_index": True},
                )
        ref_idx_path = full_idx_path if full_idx_path.is_file() else idx_path
        has_packed_engram = (
            (engram_dir is not None and (engram_dir / "engram-manifest.json").is_file())
            or (weights_dir / "engram-manifest.json").is_file()
        )
        if ref_idx_path.is_file():
            try:
                ref_idx = json.loads(ref_idx_path.read_text(encoding="utf-8"))
                wmap = ref_idx.get("weight_map") or {}
                referenced = sorted(set(wmap.values()))
                missing_indexed = [s for s in referenced if s not in present]
                if missing_indexed and has_packed_engram:
                    # External packed Engram binaries replace raw engram.embed.* safetensors shards.
                    non_engram_shards = {
                        v for k, v in wmap.items() if "engram" not in str(k).lower()
                    }
                    missing_indexed = [s for s in missing_indexed if s in non_engram_shards]
            except Exception as exc:
                raise HybridAFDError("ERR_WEIGHTS_MISMATCH", f"Invalid index {ref_idx_path.name} in {weights_dir}: {exc}") from exc
            if missing_indexed:
                raise HybridAFDError(
                    "ERR_WEIGHTS_MISMATCH",
                    f"Standalone weights directory {weights_dir} is missing {len(missing_indexed)} shard(s) from {ref_idx_path.name}: {', '.join(missing_indexed[:5])}{'...' if len(missing_indexed) > 5 else ''}.",
                    fix=f"Download all shards with `./hybridafd download --model {model['slug']} --role standalone --dir {weights_dir}`.",
                    details={"weights_dir": str(weights_dir), "missing_shards": missing_indexed},
                )
    elif idx_path.exists():
        try:
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            wmap = idx.get("weight_map") or {}
            referenced = sorted(set(wmap.values()))
            missing_indexed = [s for s in referenced if s not in present]
        except Exception:
            pass

    caps = model.get("capabilities") if isinstance(model.get("capabilities"), dict) else {}
    expected_tpl_sha = caps.get("expected_chat_template_sha256")
    expected_rev = model.get("upstream_revision")
    tpl_path = weights_dir / "chat_template.jinja"
    rev_marker = weights_dir / ".hybridafd_revision.json"

    rev_verified = False
    if isinstance(expected_rev, str) and expected_rev and rev_marker.is_file():
        try:
            rev_meta = json.loads(rev_marker.read_text(encoding="utf-8"))
        except Exception as exc:
            raise HybridAFDError(
                "ERR_WEIGHTS_MISMATCH",
                f"Corrupt .hybridafd_revision.json in {weights_dir}: {exc}",
            ) from exc
        actual_rev = rev_meta.get("upstream_revision")
        if isinstance(actual_rev, str) and actual_rev:
            if actual_rev != expected_rev:
                raise HybridAFDError(
                    "ERR_WEIGHTS_MISMATCH",
                    f"Checkpoint revision mismatch in {weights_dir} (got {actual_rev[:12]}, expected {expected_rev[:12]} for pinned {model['slug']}).",
                    fix=f"Re-download the pinned revision with `./hybridafd download --model {model['slug']} --role {role} --dir {weights_dir}`.",
                    details={
                        "weights_dir": str(weights_dir),
                        "expected_revision": expected_rev,
                        "actual_revision": actual_rev,
                    },
                )
            rev_verified = True

    if isinstance(expected_tpl_sha, str) and expected_tpl_sha:
        if tpl_path.is_file():
            actual_tpl_sha = hashlib.sha256(tpl_path.read_bytes()).hexdigest()
            if actual_tpl_sha != expected_tpl_sha:
                raise HybridAFDError(
                    "ERR_WEIGHTS_MISMATCH",
                    f"Checkpoint chat_template.jinja mismatch in {weights_dir} (got {actual_tpl_sha[:12]}, expected {expected_tpl_sha[:12]} for pinned {model['slug']}).",
                    fix=f"Re-download the pinned checkpoint revision with `./hybridafd download --model {model['slug']} --role {role} --dir {weights_dir}` (prevents stale revision mixing).",
                    details={
                        "weights_dir": str(weights_dir),
                        "expected_chat_template_sha256": expected_tpl_sha,
                        "actual_chat_template_sha256": actual_tpl_sha,
                    },
                )
        elif not rev_verified:
            raise HybridAFDError(
                "ERR_WEIGHTS_MISMATCH",
                f"Checkpoint directory {weights_dir} is missing required chat_template.jinja (expected SHA-256 {expected_tpl_sha[:12]} for pinned {model['slug']}).",
                fix=f"Re-download the pinned checkpoint revision with `./hybridafd download --model {model['slug']} --role {role} --dir {weights_dir}` (prevents stale revision mixing).",
                details={
                    "weights_dir": str(weights_dir),
                    "expected_chat_template_sha256": expected_tpl_sha,
                    "missing_file": "chat_template.jinja",
                },
            )

    total_bytes = sum(p.stat().st_size for p in safetensors)
    return {
        "ok": True,
        "mode": "offline_validate",
        "model": model["slug"],
        "role": role,
        "weights_dir": str(weights_dir),
        "shard_count": len(safetensors),
        "total_gib": round(total_bytes / (1024 ** 3), 2),
        "model_type": cfg.get("model_type", "unknown"),
        "missing_from_full_index": len(missing_indexed),
    }


def _write_revision_marker(target_dir: Path, model: dict[str, Any], role: str) -> None:
    """Stamp .hybridafd_revision.json after download so stale revisions cannot silently mix."""
    rev = model.get("upstream_revision")
    tpl_path = target_dir / "chat_template.jinja"
    tpl_sha = hashlib.sha256(tpl_path.read_bytes()).hexdigest() if tpl_path.is_file() else None
    if not rev and not tpl_sha:
        return
    marker: dict[str, Any] = {
        "model": model.get("slug"),
        "upstream_repo": model.get("upstream_repo"),
        "role": role,
    }
    if rev:
        marker["upstream_revision"] = str(rev)
    if tpl_sha:
        marker["chat_template_sha256"] = tpl_sha
    tmp = target_dir / ".hybridafd_revision.json.tmp"
    tmp.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, target_dir / ".hybridafd_revision.json")


def _dsv41_prepare_commands(target_dir: Path, local_layers: int) -> list[str]:
    prepared_dir = Path(f"{target_dir}-prepared")
    return [
        f"python3 slicer/prepare_dsv41_gpu.py --src {target_dir} --dst {prepared_dir} --local-layers {local_layers}",
        f".build/bin/tf-dsv41-engram-pack pack {target_dir} {prepared_dir}",
        f".build/bin/tf-dsv41-token-map --tokenizer {target_dir / 'tokenizer.json'} --config {target_dir / 'config.json'} --output {prepared_dir / 'engram-token-map.bin'}",
    ]


def write_filtered_index(
    target_dir: Path,
    selected_shards: set[str],
    *,
    full_index: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a filtered `model.safetensors.index.json` containing ONLY `selected_shards`.

    Saves the unfiltered index to `model.safetensors.index.full.json` so upstream
    `safetensors.zig` (which opens every shard listed in `index.json`) never fails
    with `FileNotFound` on intentionally skipped role-sliced shards.
    """
    idx_path = target_dir / "model.safetensors.index.json"
    full_path = target_dir / "model.safetensors.index.full.json"

    source_idx: dict[str, Any] | None = full_index
    if source_idx is None:
        if full_path.is_file():
            source_idx = json.loads(full_path.read_text(encoding="utf-8"))
        elif idx_path.is_file():
            source_idx = json.loads(idx_path.read_text(encoding="utf-8"))
    if not isinstance(source_idx, dict) or not isinstance(source_idx.get("weight_map"), dict):
        return {"filtered": False, "kept_tensors": 0, "dropped_tensors": 0}

    orig_wm: dict[str, str] = source_idx["weight_map"]
    src_is_filtered = bool((source_idx.get("metadata") or {}).get("hybridafd_filtered_shards"))
    if not full_path.is_file() and not src_is_filtered:
        full_path.write_text(json.dumps(source_idx, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    filtered_wm = {k: v for k, v in orig_wm.items() if v in selected_shards}
    meta = dict(source_idx.get("metadata") or {})
    meta["hybridafd_filtered_shards"] = len(selected_shards)
    filtered_idx = {
        "metadata": meta,
        "weight_map": filtered_wm,
    }
    tmp_path = target_dir / "model.safetensors.index.json.tmp"
    tmp_path.write_text(json.dumps(filtered_idx, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, idx_path)
    return {
        "filtered": True,
        "kept_tensors": len(filtered_wm),
        "dropped_tensors": len(orig_wm) - len(filtered_wm),
        "full_index_backup": str(full_path),
    }


def _build_hf_download_cmd(
    hf_base: list[str],
    repo: str,
    target_dir: Path,
    includes: list[str],
    excludes: list[str],
    *,
    revision: str | None = None,
) -> list[str]:
    cmd = list(hf_base) + [repo, "--local-dir", str(target_dir)]
    if revision:
        cmd.extend(["--revision", revision])
    for pat in includes:
        cmd.extend(["--include", pat])
    for pat in excludes:
        cmd.extend(["--exclude", pat])
    return cmd


def run_download_cmd(
    args: Any,
    *,
    catalog: Catalog | None = None,
    run_fn: Any = subprocess.run,
    index_data: dict[str, Any] | None = None,
    list_repo_files_fn: Any = list_repo_safetensors,
) -> dict[str, Any]:
    """Execute `./hybridafd download` using index-driven exact shard resolution."""
    cat = catalog or Catalog.load()
    model = cat.get_model(args.model)
    role = str(args.role).lower()
    if role not in ("mac", "gpu", "standalone", "drafter"):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--role must be 'mac', 'gpu', 'standalone', or 'drafter' (got '{role}').")

    if role == "drafter":
        if getattr(args, "local_layers", None) is not None:
            raise HybridAFDError("ERR_INVALID_ARGS", "--local-layers cannot be combined with --role drafter.")
        drafter_entry = resolve_optional_drafter(model, getattr(args, "drafter_id", None))
        if getattr(args, "weights", None):
            return validate_drafter_weights(Path(args.weights).expanduser(), model, drafter_entry=drafter_entry, verify_sha256=True)
        target_dir_raw = getattr(args, "dir", None)
        if not target_dir_raw:
            raise HybridAFDError("ERR_INVALID_ARGS", "Pass `--dir <path>` to download, or `--weights <local-dir>` for offline validation.")
        target_dir = Path(target_dir_raw).expanduser()
        dry_run = bool(getattr(args, "dry_run", False))
        hf_base = _find_hf_cli()
        cli_base = hf_base or ["hf", "download"]
        includes = list(drafter_entry["allow_patterns"])
        cli_cmd = _build_hf_download_cmd(
            cli_base,
            drafter_entry["hf_repo"],
            target_dir,
            includes,
            [],
            revision=drafter_entry["hf_revision"],
        )
        third_party_notice = (
            f"Opt-in third-party drafter checkpoint ({drafter_entry['hf_repo']} @ {drafter_entry['hf_revision'][:12]}, "
            f"license={drafter_entry.get('license', 'unspecified-upstream')}); default out-of-the-box serving uses official bundled MTP-1."
        )
        plan = {
            "repo": drafter_entry["hf_repo"],
            "revision": drafter_entry["hf_revision"],
            "drafter_id": drafter_entry["id"],
            "drafter_name": drafter_entry["name"],
            "third_party": bool(drafter_entry.get("third_party", False)),
            "license": drafter_entry.get("license", "unspecified-upstream"),
            "role": "drafter",
            "local_layers": model_backbone_layers(model),
            "resolution": "pinned_drafter_files",
            "shards": ["model.safetensors"],
            "total_shards": 1,
            "selected_shard_count": 1,
            "include": includes,
            "exclude": [],
            "estimated_download_gib": round(float(drafter_entry["vram_gib"]), 2),
            "note": third_party_notice,
        }
        if dry_run:
            return {
                "ok": True,
                "mode": "dry_run",
                "model": model["slug"],
                "role": "drafter",
                "dir": str(target_dir),
                "plan": plan,
                "third_party_notice": third_party_notice,
                "command": cli_cmd,
            }
        if hf_base is None and run_fn is subprocess.run:
            raise HybridAFDError("ERR_DOWNLOAD_FAILED", "Neither `hf` nor `huggingface-cli` was found in PATH.", details={"command": cli_cmd})
        target_dir.mkdir(parents=True, exist_ok=True)
        proc = run_fn(cli_cmd, check=False)
        if getattr(proc, "returncode", 1) != 0:
            raise HybridAFDError("ERR_DOWNLOAD_FAILED", f"Hugging Face drafter download failed with exit code {proc.returncode}.", details={"command": cli_cmd, "returncode": proc.returncode})
        val = validate_drafter_weights(target_dir, model, drafter_entry=drafter_entry, verify_sha256=True)
        return {
            "ok": True,
            "mode": "downloaded",
            "model": model["slug"],
            "role": "drafter",
            "dir": str(target_dir),
            "plan": plan,
            "validation": val,
            "third_party_notice": third_party_notice,
            "command": cli_cmd,
        }

    if role == "standalone":
        if not bool(model.get("standalone_supported", False)):
            raise HybridAFDError(
                "ERR_UNSUPPORTED_MODEL",
                f"Model '{model['slug']}' does not support single-machine --role standalone.",
            )
        if getattr(args, "local_layers", None) is not None:
            raise HybridAFDError("ERR_INVALID_ARGS", "--local-layers cannot be combined with --role standalone (standalone downloads the full unmodified checkpoint).")
        if getattr(args, "weights", None):
            return validate_local_weights(Path(args.weights).expanduser(), model, "standalone")
        target_dir_raw = getattr(args, "dir", None)
        if not target_dir_raw:
            raise HybridAFDError("ERR_INVALID_ARGS", "Pass `--dir <path>` to download, or `--weights <local-dir>` for offline validation.")
        target_dir = Path(target_dir_raw).expanduser()
        dry_run = bool(getattr(args, "dry_run", False))
        repo = model["upstream_repo"]
        revision = model.get("upstream_revision")
        hf_base = _find_hf_cli()
        cli_base = hf_base or ["hf", "download"]
        backbone_layers = model_backbone_layers(model)
        cli_cmd = _build_hf_download_cmd(cli_base, repo, target_dir, [], list(DEFAULT_EXCLUDES), revision=revision)
        plan = {
            "repo": repo,
            **({"revision": revision} if revision else {}),
            "role": "standalone",
            "local_layers": backbone_layers,
            "backbone_layers": backbone_layers,
            "local_moe_layers": backbone_layers,
            "remote_moe_layers": 0,
            "remote_layers": 0,
            "resolution": "standalone_full",
            "shards": [],
            "include": [],
            "exclude": list(DEFAULT_EXCLUDES),
            "estimated_download_gib": round(float(model["total_gib"]), 1),
            "estimated_staging_disk_gib": round(float(model["total_gib"]), 1),
            "note": "Full unmodified official checkpoint (all shards, zero slicing) for single-machine --standalone inference.",
        }
        if dry_run:
            return {
                "ok": True,
                "mode": "dry_run",
                "model": model["slug"],
                "role": "standalone",
                "dir": str(target_dir),
                "plan": plan,
                "command": cli_cmd,
            }
        if hf_base is None and run_fn is subprocess.run:
            raise HybridAFDError("ERR_DOWNLOAD_FAILED", "Neither `hf` nor `huggingface-cli` was found in PATH.", details={"command": cli_cmd})
        target_dir.mkdir(parents=True, exist_ok=True)
        proc = run_fn(cli_cmd, check=False)
        if getattr(proc, "returncode", 1) != 0:
            raise HybridAFDError("ERR_DOWNLOAD_FAILED", f"Hugging Face download failed with exit code {proc.returncode}.", details={"command": cli_cmd, "returncode": proc.returncode})
        val = validate_local_weights(target_dir, model, "standalone")
        _write_revision_marker(target_dir, model, "standalone")
        return {
            "ok": True,
            "mode": "downloaded",
            "model": model["slug"],
            "role": "standalone",
            "dir": str(target_dir),
            "plan": plan,
            "landed_shard_count": val["shard_count"],
            "validation": val,
            "command": cli_cmd,
        }

    eff = resolve_effective_local_layers(
        model,
        getattr(args, "local_layers", None),
        getattr(args, "local_layer_mask", None),
    )
    local_layers = eff["local_layers"]
    local_layer_mask = eff["local_layer_mask"]
    stats = eff

    # Offline validation path — zero HF calls!
    if getattr(args, "weights", None):
        return validate_local_weights(Path(args.weights).expanduser(), model, role)

    target_dir_raw = getattr(args, "dir", None)
    if not target_dir_raw:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            "Pass `--dir <path>` to download, or `--weights <local-dir>` for offline validation.",
        )
    target_dir = Path(target_dir_raw).expanduser()
    dry_run = bool(getattr(args, "dry_run", False))
    repo = model["upstream_repo"]
    revision = model.get("upstream_revision")
    hf_base = _find_hf_cli()
    cli_base = hf_base or ["hf", "download"]
    index_fetch_cmd = cli_base + [repo, "model.safetensors.index.json", "--local-dir", str(target_dir)]
    if revision:
        index_fetch_cmd.extend(["--revision", str(revision)])

    # 1. Load index from explicit override, --index file, or existing local file.
    #    Always prefer model.safetensors.index.full.json over the role-filtered index so
    #    repeated runs (or changing --local-layers in place) plan against the complete weight_map.
    loaded_index: dict[str, Any] | None = index_data
    explicit_idx = getattr(args, "index", None)
    if loaded_index is None and explicit_idx:
        idx_p = Path(explicit_idx).expanduser()
        if not idx_p.is_file():
            raise HybridAFDError("ERR_WEIGHTS_MISMATCH", f"Index file not found: {idx_p}")
        loaded_index = json.loads(idx_p.read_text(encoding="utf-8"))
    if loaded_index is None:
        full_idx_p = target_dir / "model.safetensors.index.full.json"
        local_idx_p = target_dir / "model.safetensors.index.json"
        if full_idx_p.is_file():
            loaded_index = json.loads(full_idx_p.read_text(encoding="utf-8"))
        elif local_idx_p.is_file():
            cand_idx = json.loads(local_idx_p.read_text(encoding="utf-8"))
            # If the backup was removed and only a filtered index remains, re-fetch the full index on live runs.
            if dry_run or not (cand_idx.get("metadata") or {}).get("hybridafd_filtered_shards"):
                loaded_index = cand_idx

    # 2. Dry-run with no local index: emit index-first 2-step plan (never broken *layer* globs!)
    if dry_run and loaded_index is None:
        # Reject invalid layer sizes even before a shard index is available.
        per_layer = float(model["per_layer_gib"])
        float(model.get("mac_per_layer_gib") or per_layer)
        base_coord = float(model["base_coord_gib"])
        total_gib = float(model["total_gib"])
        engram_gib = float(model.get("engram_gib") or 0.0)
        if role == "mac":
            est_gib = round(stats["remote_moe_gib"], 1)
            staging_gib = est_gib
        elif needs_full_gpu_download(model):
            # HF layer shards mix attention + routed experts, so GPU role pulls the full HF checkpoint
            # before slicer/prepare_dsv41_gpu.py extracts the K-layer GPU slice + 188.8 GiB Engram bins.
            est_gib = round(total_gib, 1)
            prepared_gib = base_coord + stats["local_moe_gib"] + engram_gib
            staging_gib = round(total_gib + prepared_gib, 1)
        else:
            est_gib = round(base_coord + stats["local_moe_gib"], 1)
            staging_gib = est_gib
        plan = {
            "repo": repo,
            **({"revision": revision} if revision else {}),
            "role": role,
            "local_layers": local_layers,
            "local_layer_mask": local_layer_mask,
            "backbone_layers": stats["backbone_layers"],
            "local_moe_layers": stats["local_moe_layers"],
            "remote_moe_layers": stats["remote_moe_layers"],
            "remote_layers": stats["remote_moe_layers"],
            "resolution": "index_first_pending",
            "shards": [],
            "include": list(REQUIRED_META_INCLUDES),
            "exclude": list(DEFAULT_EXCLUDES),
            "estimated_download_gib": est_gib,
            "estimated_staging_disk_gib": staging_gib,
            "note": (
                "Step 1 fetches model.safetensors.index.json; Step 2 parses weight_map via slicer/slice.py "
                "to fetch exact model-000NN-of-000MM.safetensors shards for this role (pass --index <file> to preview exact shard filenames offline)."
            ),
        }
        res: dict[str, Any] = {
            "ok": True,
            "mode": "dry_run",
            "model": model["slug"],
            "role": role,
            "dir": str(target_dir),
            "plan": plan,
            "index_command": index_fetch_cmd,
            "command": index_fetch_cmd,
        }
        if needs_full_gpu_download(model) and role == "gpu":
            res["prepare_commands"] = _dsv41_prepare_commands(target_dir, local_layers)
        return res

    # 3. Live download: fetch model.safetensors.index.json first if not already present
    plan: dict[str, Any]
    if loaded_index is None:
        if hf_base is None and run_fn is subprocess.run:
            raise HybridAFDError(
                "ERR_DOWNLOAD_FAILED",
                "Neither `hf` nor `huggingface-cli` was found in PATH.",
                details={"command": index_fetch_cmd},
            )
        target_dir.mkdir(parents=True, exist_ok=True)
        idx_proc = run_fn(index_fetch_cmd, check=False)
        local_idx_file = target_dir / "model.safetensors.index.json"
        if getattr(idx_proc, "returncode", 1) == 0 and local_idx_file.is_file():
            loaded_index = json.loads(local_idx_file.read_text(encoding="utf-8"))
        else:
            # Repo may be single-file / unindexed: fall back to HF API file listing
            try:
                fallback_shards = list_repo_files_fn(repo)
            except Exception as exc:
                raise HybridAFDError(
                    "ERR_DOWNLOAD_FAILED",
                    f"Failed to fetch model.safetensors.index.json or list repo files for {repo}: {exc}",
                    details={"command": index_fetch_cmd},
                ) from exc
            plan = _resolve_unindexed_plan(model, role, local_layers, fallback_shards)
            if revision:
                plan["revision"] = revision
            cli_cmd = _build_hf_download_cmd(cli_base, repo, target_dir, plan["include"], plan["exclude"], revision=revision)
            return _execute_shard_download(
                model=model,
                role=role,
                target_dir=target_dir,
                plan=plan,
                cli_cmd=cli_cmd,
                index_fetch_cmd=index_fetch_cmd,
                hf_base=hf_base,
                dry_run=dry_run,
                run_fn=run_fn,
            )

    # 4. Resolve exact shards from weight_map (hard errors on 0 matching shards!)
    plan = resolve_role_shards_from_index(
        model, role, getattr(args, "local_layers", None), loaded_index, local_layer_mask=local_layer_mask
    )
    if revision:
        plan["revision"] = revision
    cli_cmd = _build_hf_download_cmd(cli_base, repo, target_dir, plan["include"], plan["exclude"], revision=revision)

    if dry_run:
        res_dry: dict[str, Any] = {
            "ok": True,
            "mode": "dry_run",
            "model": model["slug"],
            "role": role,
            "dir": str(target_dir),
            "plan": plan,
            "index_command": index_fetch_cmd,
            "command": cli_cmd,
        }
        if needs_full_gpu_download(model) and role == "gpu":
            res_dry["prepare_commands"] = _dsv41_prepare_commands(target_dir, local_layers)
        elif model["slug"].startswith("inkling2-"):
            mask_flag = f"--local-layer-mask {local_layer_mask}" if local_layer_mask else f"--local-layers {local_layers}"
            res_dry["prepare_commands"] = [
                f"python3 slicer/prepare_inkling2.py --src {target_dir} --dst {target_dir}-prepared --role {role} {mask_flag}"
            ]
        return res_dry

    return _execute_shard_download(
        model=model,
        role=role,
        target_dir=target_dir,
        plan=plan,
        cli_cmd=cli_cmd,
        index_fetch_cmd=index_fetch_cmd,
        hf_base=hf_base,
        dry_run=dry_run,
        run_fn=run_fn,
        full_index=loaded_index,
    )


def check_disk_space_gib(
    target_dir: Path,
    required_gib: float,
    *,
    margin: float = 1.10,
    disk_usage_fn: Any = shutil.disk_usage,
) -> float:
    """Verify target volume has at least `margin * required_gib` free GiB (raises `ERR_DISK_SPACE` exit 24)."""
    if required_gib <= 0.0:
        return 0.0
    probe_dir = target_dir
    while not probe_dir.exists() and probe_dir.parent != probe_dir:
        probe_dir = probe_dir.parent
    usage = disk_usage_fn(str(probe_dir))
    free_gib = float(usage.free) / (1024.0 ** 3)
    needed_gib = float(required_gib) * float(margin)
    if free_gib < needed_gib:
        raise HybridAFDError(
            "ERR_DISK_SPACE",
            f"Insufficient free disk space at {probe_dir}: {free_gib:.1f} GiB free < {needed_gib:.1f} GiB required ({margin:.2f}x of {required_gib:.1f} GiB).",
            details={
                "path": str(probe_dir),
                "free_gib": round(free_gib, 2),
                "required_gib": round(float(required_gib), 2),
                "needed_with_margin_gib": round(needed_gib, 2),
            },
        )
    return free_gib


def _execute_shard_download(
    *,
    model: dict[str, Any],
    role: str,
    target_dir: Path,
    plan: dict[str, Any],
    cli_cmd: list[str],
    index_fetch_cmd: list[str],
    hf_base: list[str] | None,
    dry_run: bool,
    run_fn: Any,
    full_index: dict[str, Any] | None = None,
    disk_usage_fn: Any = shutil.disk_usage,
) -> dict[str, Any]:
    if hf_base is None and run_fn is subprocess.run:
        raise HybridAFDError(
            "ERR_DOWNLOAD_FAILED",
            "Neither `hf` nor `huggingface-cli` was found in PATH.",
            details={"command": cli_cmd},
        )
    est_gib = float(plan.get("estimated_staging_gib") or plan.get("estimated_download_gib") or 0.0)
    if est_gib > 0.0 and not dry_run and run_fn is subprocess.run:
        check_disk_space_gib(target_dir, est_gib, disk_usage_fn=disk_usage_fn)
    target_dir.mkdir(parents=True, exist_ok=True)
    proc = run_fn(cli_cmd, check=False)
    if getattr(proc, "returncode", 1) != 0:
        raise HybridAFDError(
            "ERR_DOWNLOAD_FAILED",
            f"Hugging Face download failed with exit code {proc.returncode}.",
            details={"command": cli_cmd, "returncode": proc.returncode},
        )

    # Verify every planned .safetensors shard actually landed on disk!
    landed = sorted(p.name for p in target_dir.glob("*.safetensors"))
    landed_set = set(landed)
    planned_shards = list(plan.get("shards") or [])
    missing_planned = [s for s in planned_shards if s not in landed_set]
    if not landed or missing_planned:
        msg = (
            f"Download completed but {len(missing_planned)}/{len(planned_shards)} planned shard(s) are missing in {target_dir}: "
            f"{', '.join(missing_planned[:5])}{'...' if len(missing_planned) > 5 else ''}."
            if missing_planned
            else f"Download completed but 0 .safetensors weight shards exist in {target_dir}."
        )
        raise HybridAFDError(
            "ERR_WEIGHTS_MISMATCH",
            msg,
            fix="Verify repository permissions, `--local-layers`, and `model.safetensors.index.json`.",
            details={
                "dir": str(target_dir),
                "expected_shards": planned_shards,
                "missing_shards": missing_planned,
                "landed_shards": len(landed),
            },
        )

    # When a strict subset of shards was downloaded, write (or re-apply) a filtered
    # model.safetensors.index.json referencing ONLY the selected shards for this role/split
    # (preserving the unfiltered index in model.safetensors.index.full.json) so upstream
    # safetensors.zig never fails with FileNotFound on skipped shards, even after `hf`
    # re-downloads the full index on a repeat invocation. Conversely, when a subsequent run
    # changes --local-layers to require ALL shards, restore the full index if a stale
    # filtered index is still on disk.
    index_filter_info: dict[str, Any] | None = None
    total_shards = int(plan.get("total_shards") or len(planned_shards))
    selected_set = set(planned_shards)
    if selected_set and len(selected_set) < total_shards:
        active_shards = selected_set & landed_set
        if active_shards:
            index_filter_info = write_filtered_index(target_dir, active_shards, full_index=full_index)
    elif selected_set and len(selected_set) >= total_shards:
        idx_path = target_dir / "model.safetensors.index.json"
        full_path = target_dir / "model.safetensors.index.full.json"
        restore_src: dict[str, Any] | None = None
        if full_path.is_file():
            restore_src = json.loads(full_path.read_text(encoding="utf-8"))
        elif isinstance(full_index, dict) and isinstance(full_index.get("weight_map"), dict):
            restore_src = full_index
        if restore_src is not None:
            needs_restore = not idx_path.is_file()
            if not needs_restore:
                try:
                    cur_idx = json.loads(idx_path.read_text(encoding="utf-8"))
                    cur_meta = cur_idx.get("metadata") or {}
                    needs_restore = bool(cur_meta.get("hybridafd_filtered_shards")) or (
                        len(cur_idx.get("weight_map") or {}) < len(restore_src.get("weight_map") or {})
                    )
                except Exception:
                    needs_restore = True
            if needs_restore:
                tmp_path = target_dir / "model.safetensors.index.json.tmp"
                tmp_path.write_text(json.dumps(restore_src, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                os.replace(tmp_path, idx_path)

    _write_revision_marker(target_dir, model, role)
    res: dict[str, Any] = {
        "ok": True,
        "mode": "downloaded",
        "model": model["slug"],
        "role": role,
        "dir": str(target_dir),
        "plan": plan,
        "landed_shard_count": len(landed),
        "index_command": index_fetch_cmd,
        "command": cli_cmd,
    }
    if index_filter_info and index_filter_info.get("filtered"):
        res["index_filtered"] = True
        res["index_filter"] = index_filter_info
    if needs_full_gpu_download(model) and role == "gpu":
        res["prepare_commands"] = _dsv41_prepare_commands(target_dir, int(plan["local_layers"]))
    return res


def format_download_human(payload: dict[str, Any]) -> str:
    if payload.get("mode") == "offline_validate":
        return (
            f"Offline Weights Validated — {payload['model']} ({payload['role']})\n"
            f"  Dir    : {payload['weights_dir']}\n"
            f"  Shards : {payload['shard_count']} ({payload['total_gib']:.2f} GiB, model_type={payload['model_type']})"
        )
    plan = payload["plan"]
    cmd_str = " ".join(payload["command"])
    prefix = "[dry-run] " if payload.get("mode") == "dry_run" else ""
    shard_str = (
        f"{plan.get('selected_shard_count', len(plan.get('shards', [])))}/{plan.get('total_shards', '?')} shards"
        if plan.get("shards")
        else "resolved from model.safetensors.index.json"
    )
    lines = [
        f"{prefix}HybridAFD Download — {payload['model']} (role={payload['role']}, K={plan['local_layers']})",
        f"  Repo   : {plan['repo']}",
        f"  Dir    : {payload['dir']}",
        f"  Shards : {shard_str} (~{plan['estimated_download_gib']:.1f} GiB — {plan['note']})",
        f"  Cmd    : {cmd_str}",
    ]
    if payload.get("index_filtered"):
        fi = payload["index_filter"]
        lines.append(
            f"  Index  : filtered model.safetensors.index.json ({fi['kept_tensors']} tensors kept, "
            f"{fi['dropped_tensors']} skipped; original backed up to model.safetensors.index.full.json)"
        )
    if payload.get("prepare_commands"):
        lines.append("  Next (DeepSeek-V4.1 GPU layout + Engram host-RAM pack):")
        for pcmd in payload["prepare_commands"]:
            lines.append(f"    {pcmd}")
    return "\n".join(lines)
