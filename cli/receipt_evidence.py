# SPDX-License-Identifier: Apache-2.0
"""Lossless storage for the detailed measurements in a public benchmark.

Run python3 -m cli.receipt_evidence FILE to inspect the expanded JSON.
"""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
from pathlib import Path
import zlib

_FORMAT = "hybridafd.receipt_evidence.v1"
_FIELD = "packed_evidence"
_LIMIT = 2 << 20
_STREAM = ("finish_reason", "framed_sha256", "request_sha256", "stream_precision", "verified_stream")


def _json(value) -> bytes:
    return json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _sections(metrics):
    """A block can only supply these fields. Paths never come from a compressed input."""
    for run in (metrics, metrics.get("opt_in_drafter")):
        if run is None:
            continue
        yield run, ("controls", "evidence", "concurrency_stats", "telemetry", "afd_stats", "afd_stats_c1")
        # Leave the decision, warnings, rates, memory and timing breakdown visible.
        # Only the detailed probes, snapshots and model outputs need expansion.
        for key, fields in (("roofline", ("empirical_floors", "dag_bound", "shadow_v3")),
                            ("breakdown", ("afd_stats", "afd_stats_c1"))):
            if isinstance(run.get(key), dict):
                yield run[key], fields
        for _, prompt in sorted(run.get("c1", {}).get("prompts", {}).items()):
            yield prompt, _STREAM
        for level in run.get("concurrency", []):
            yield level, ("stream_evidence",)
        for _, window in sorted(run.get("context", {}).items()):
            yield window, ("stream_evidence",)


def _hash(doc) -> str:
    return hashlib.sha256(_json(doc)).hexdigest()


def pack(doc: dict) -> dict:
    """Project a full receipt without mutating its source or dropping measurements."""
    if _FIELD in doc:
        raise ValueError("already packed")
    if doc.get("fingerprint_schema") != 2:
        return doc
    out = copy.deepcopy(doc)
    blocks = [{k: row.pop(k) for k in keys if k in row} for row, keys in _sections(out["metrics"])]
    if not any(blocks):
        return doc
    raw = _json(blocks)
    if len(raw) > _LIMIT:
        raise ValueError("receipt evidence exceeds the expansion limit")
    out[_FIELD] = dict(schema=_FORMAT, sha256=_hash(doc),
                       zlib_base64=base64.b64encode(zlib.compress(raw, 9)).decode("ascii"))
    return out


def _expand(doc: dict) -> dict:
    out = copy.deepcopy(doc)
    block = out.pop(_FIELD)
    if (out.get("fingerprint_schema") != 2 or not isinstance(block, dict)
            or set(block) != {"schema", "sha256", "zlib_base64"} or block["schema"] != _FORMAT):
        raise ValueError("unsupported receipt evidence")
    encoded = block["zlib_base64"]
    if not isinstance(encoded, str) or len(encoded) > 2 * _LIMIT:
        raise ValueError("invalid encoded length")
    reader = zlib.decompressobj()
    raw = reader.decompress(base64.b64decode(encoded, validate=True), _LIMIT + 1)
    if len(raw) > _LIMIT or reader.unused_data or reader.unconsumed_tail or not reader.eof:
        raise ValueError("overlong or incomplete receipt evidence")
    blocks = json.loads(raw)
    sections = list(_sections(out["metrics"]))
    if not isinstance(blocks, list) or len(blocks) != len(sections) or not any(blocks) or raw != _json(blocks):
        raise ValueError("invalid receipt evidence layout")
    for (row, keys), values in zip(sections, blocks):
        if not isinstance(row, dict) or not isinstance(values, dict) or not set(values) <= set(keys) or row.keys() & values.keys():
            raise ValueError("unexpected or duplicate evidence field")
        row.update(values)
    if _hash(out) != block["sha256"]:
        raise ValueError("receipt digest mismatch")
    return out


def loads(text: str):
    """Read the same unambiguous document for current and historical receipts."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate receipt field")
        return obj

    return unpack(json.loads(text, object_pairs_hook=unique))


def unpack(doc):
    """Expand a compact receipt. Invalid evidence is never treated as an older format."""
    if not isinstance(doc, dict) or _FIELD not in doc:
        return doc
    try:
        return _expand(doc)
    except (AttributeError, KeyError, RecursionError, TypeError, ValueError, OverflowError, zlib.error) as exc:
        raise ValueError(f"invalid packed receipt evidence: {exc}") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    print(json.dumps(loads(parser.parse_args().file.read_text(encoding="utf-8")), indent=2, ensure_ascii=False))
