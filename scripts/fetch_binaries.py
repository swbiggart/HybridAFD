#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Checksum-verified prebuilt binary fetcher for HybridAFD releases.

Pure Python 3.9+ stdlib. Downloads the matching platform tarball and
SHA256SUMS.txt from a GitHub Release (or local directory via --local-dir),
strictly verifies the SHA-256 digest before extracting anything, and installs
binaries into `.build/bin/` and `.build/lib/`.

Users on Apple Silicon Macs or Linux Blackwell hosts can run HybridAFD with
zero compiler toolchains installed (no Xcode, no Zig, no nvcc).
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import platform
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "swbiggart/HybridAFD"


def _repo_version() -> str:
    try:
        v = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip().lstrip("v")
        if v:
            return v
    except OSError:
        pass
    return "0.2.0"


USER_AGENT = f"hybridafd-fetch-binaries/{_repo_version()}"
ERR_INVALID_ARGS_EXIT = 2
ERR_BINARY_CHECKSUM_EXIT = 17
ERR_NETWORK_EXIT = 18

# Optional checksum-verified fabrictune native prober binaries bundled per platform target.
PROBER_BINARIES_BY_TARGET: dict[str, tuple[str, ...]] = {
    "darwin-arm64": ("fabrictune-tcp-probe", "fabrictune-metal-probe"),
    "linux-x86_64-sm120": ("fabrictune-tcp-probe", "fabrictune-cuda-probe"),
    "linux-aarch64-sm121": ("fabrictune-tcp-probe", "fabrictune-cuda-probe"),
}


def expected_prober_binaries(target: str | None = None) -> tuple[str, ...]:
    """Return the checksummed fabrictune prober binary names expected for `target`."""
    tgt = target or detect_platform_target()
    return PROBER_BINARIES_BY_TARGET.get(tgt, ("fabrictune-tcp-probe",))


def verify_prober_binary(
    binary_name: str,
    *,
    checksums: dict[str, str],
    build_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify an installed checksummed fabrictune prober binary inside `.build/bin/`."""
    if binary_name not in ("fabrictune-tcp-probe", "fabrictune-metal-probe", "fabrictune-cuda-probe"):
        raise ValueError(f"Unknown prober binary: {binary_name!r}")
    dest = (build_dir or (REPO_ROOT / ".build")).resolve()
    bin_path = dest / "bin" / binary_name
    if not bin_path.is_file():
        return {"ok": False, "binary": binary_name, "reason": "missing", "path": str(bin_path)}
    expected = checksums.get(binary_name) or checksums.get(f"bin/{binary_name}")
    if not expected:
        return {"ok": False, "binary": binary_name, "reason": "missing_checksum", "path": str(bin_path)}
    actual = sha256_file(bin_path)
    if not hmac.compare_digest(actual, expected.lower()):
        return {
            "ok": False,
            "binary": binary_name,
            "reason": "checksum_mismatch",
            "expected": expected.lower(),
            "actual": actual,
            "path": str(bin_path),
        }
    return {"ok": True, "binary": binary_name, "sha256": actual, "path": str(bin_path)}


class NetworkDownloadError(RuntimeError):
    """Raised when downloading release artifacts or SHA256SUMS.txt fails over the network."""


def detect_platform_target() -> str:
    sys_name = platform.system()
    mach = platform.machine().lower()
    if sys_name == "Darwin" and mach in ("arm64", "aarch64"):
        return "darwin-arm64"
    if sys_name == "Linux" and mach in ("x86_64", "amd64"):
        return "linux-x86_64-sm120"
    if sys_name == "Linux" and mach in ("aarch64", "arm64"):
        return "linux-aarch64-sm121"
    raise RuntimeError(f"Unsupported platform {sys_name}/{mach} (expected darwin-arm64, linux-x86_64, or linux-aarch64).")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def parse_sha256sums(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, fname = parts[0].lower(), parts[1].lstrip("*").strip()
        if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
            out[Path(fname).name] = digest
    return out


def _download_bytes(url: str, timeout: float = 60.0) -> bytes:
    req = Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
        raise NetworkDownloadError(f"Failed to download {url}: {exc}") from exc


def _download_to_file(url: str, dst: Path, timeout: float = 300.0) -> None:
    req = Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(req, timeout=timeout) as resp, dst.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
        raise NetworkDownloadError(f"Failed to download {url}: {exc}") from exc


def _validate_url_base(url_base: str, *, allow_http: bool = False) -> str:
    base = url_base.strip().rstrip("/")
    parsed = urllib.parse.urlparse(base)
    scheme = parsed.scheme.lower()
    if scheme == "http" and not allow_http:
        raise ValueError(
            f"Refusing insecure http:// --url-base {base!r} without explicit --allow-http (use https://)."
        )
    if scheme not in ("https", "http") or not parsed.netloc:
        raise ValueError(f"Invalid --url-base {base!r}: expected an https:// URL.")
    return base


def _safe_extract_tar(tar_path: Path, build_dir: Path) -> list[str]:
    installed: list[str] = []
    allowed_roots = {"bin", "lib"}
    attribution_roots = {"LICENSES", "licenses"}
    build_root = build_dir.resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        members = tf.getmembers()
        # Pass 1: validate every member before writing anything to build_dir
        to_extract: list[tuple[tarfile.TarInfo, str, tuple[str, ...]]] = []
        for m in members:
            norm = Path(m.name).as_posix().lstrip("./")
            if not norm or norm == ".":
                continue
            parts = Path(norm).parts
            if ".." in parts or norm.startswith("/") or m.issym() or m.islnk():
                raise ValueError(f"Refusing unsafe archive member: {m.name!r}")
            if (
                norm in ("LICENSE", "NOTICE")
                or parts[0].startswith("THIRD_PARTY_NOTICES")
                or parts[0] in attribution_roots
                or parts[0] not in allowed_roots
            ):
                continue
            if any(p.startswith("._") for p in parts):
                continue
            if not m.isdir() and not m.isfile():
                raise ValueError(f"Refusing non-regular archive member: {m.name!r}")
            dst = (build_root / norm).resolve()
            if not str(dst).startswith(str(build_root) + os.sep):
                raise ValueError(f"Path traversal blocked: {m.name!r}")
            to_extract.append((m, norm, parts))
        # Pass 2: atomic per-file install
        for m, norm, parts in to_extract:
            dst = (build_root / norm).resolve()
            if m.isdir():
                dst.mkdir(parents=True, exist_ok=True)
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst.with_suffix(dst.suffix + ".part")
            src_f = tf.extractfile(m)
            if src_f is None:
                continue
            with src_f, tmp_dst.open("wb") as out_f:
                shutil.copyfileobj(src_f, out_f, length=1 << 20)
            os.chmod(tmp_dst, 0o755 if parts[0] == "bin" else 0o644)
            os.replace(tmp_dst, dst)
            installed.append(norm)
    return sorted(installed)


def fetch_binaries(
    *,
    version: str = "v0.3.0",
    repo: str = DEFAULT_REPO,
    url_base: str = "",
    allow_http: bool = False,
    local_dir: str | None = None,
    target: str | None = None,
    build_dir: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    ver = "v" + version.strip().lstrip("v")
    tgt = target or detect_platform_target()
    dest = (build_dir or (REPO_ROOT / ".build")).resolve()
    tar_name = f"hybridafd-{ver}-{tgt}.tar.gz"

    if local_dir:
        src_root = Path(local_dir).expanduser().resolve()
        sums_source = str(src_root / "SHA256SUMS.txt")
        tar_source = str(src_root / tar_name)
    else:
        if url_base.strip():
            base = _validate_url_base(url_base, allow_http=allow_http)
        else:
            if not repo:
                raise ValueError("Pass --repo <owner/repo>, --url-base <https://...>, or --local-dir <path>.")
            base = f"https://github.com/{repo.strip('/')}/releases/download/{ver}"
        sums_source = f"{base}/SHA256SUMS.txt"
        tar_source = f"{base}/{tar_name}"

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "version": ver,
            "target": tgt,
            "tarball": tar_name,
            "tar_source": tar_source,
            "checksums_source": sums_source,
            "install_dir": str(dest),
        }

    with tempfile.TemporaryDirectory(prefix="hybridafd_fetch_") as td:
        tmp = Path(td)
        if local_dir:
            sums_path = Path(sums_source)
            tar_path = Path(tar_source)
            if not sums_path.is_file():
                raise FileNotFoundError(f"Missing SHA256SUMS.txt at {sums_path}")
            if not tar_path.is_file():
                raise FileNotFoundError(f"Missing release tarball at {tar_path}")
            sums_text = sums_path.read_text(encoding="utf-8")
        else:
            try:
                sums_text = _download_bytes(sums_source).decode("utf-8")
                tar_path = tmp / tar_name
                _download_to_file(tar_source, tar_path)
            except NetworkDownloadError as exc:
                return {
                    "ok": False,
                    "code": "ERR_NETWORK",
                    "exit_code": ERR_NETWORK_EXIT,
                    "message": str(exc),
                    "fix": "Check network connectivity, release tag, or --url-base, or build locally from source.",
                }

        sums = parse_sha256sums(sums_text)
        expected = sums.get(tar_name)
        if not expected:
            return {
                "ok": False,
                "code": "ERR_BINARY_CHECKSUM",
                "exit_code": ERR_BINARY_CHECKSUM_EXIT,
                "message": f"SHA256SUMS.txt does not list {tar_name}.",
                "fix": "Verify the release version/target or build from source with scripts/build_mac.sh / scripts/build_cuda.sh.",
            }
        actual = sha256_file(tar_path)
        if not hmac.compare_digest(actual, expected):
            return {
                "ok": False,
                "code": "ERR_BINARY_CHECKSUM",
                "exit_code": ERR_BINARY_CHECKSUM_EXIT,
                "message": f"SHA-256 mismatch for {tar_name}: expected {expected}, got {actual}.",
                "fix": "Refused to extract tampered/corrupt archive. Re-download or build locally from source.",
            }

        dest.mkdir(parents=True, exist_ok=True)
        installed = _safe_extract_tar(tar_path, dest)
        return {
            "ok": True,
            "dry_run": False,
            "version": ver,
            "target": tgt,
            "tarball": tar_name,
            "sha256": actual,
            "install_dir": str(dest),
            "installed": installed,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download and SHA-256 verify prebuilt HybridAFD release binaries.")
    ap.add_argument("--version", default="v0.3.0", help="Release tag (default: v0.3.0).")
    ap.add_argument("--repo", default=DEFAULT_REPO, help=f"GitHub repository slug (default: {DEFAULT_REPO}).")
    ap.add_argument("--url-base", default="", help="Explicit HTTPS base URL hosting tarballs and SHA256SUMS.txt.")
    ap.add_argument("--allow-http", action="store_true", help="Explicitly allow insecure http:// in --url-base (unsafe; default HTTPS-only).")
    ap.add_argument("--local-dir", default=None, help="Offline directory containing tarballs and SHA256SUMS.txt.")
    ap.add_argument("--target", default=None, choices=("darwin-arm64", "linux-x86_64-sm120", "linux-aarch64-sm121"))
    ap.add_argument("--build-dir", default=None, help="Destination .build directory (default: <repo>/.build).")
    ap.add_argument("--dry-run", action="store_true", help="Print planned download URLs without fetching.")
    ap.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = ap.parse_args(argv)

    try:
        res = fetch_binaries(
            version=args.version,
            repo=args.repo,
            url_base=args.url_base,
            allow_http=args.allow_http,
            local_dir=args.local_dir,
            target=args.target,
            build_dir=Path(args.build_dir) if args.build_dir else None,
            dry_run=args.dry_run,
        )
    except NetworkDownloadError as exc:
        err = {"ok": False, "code": "ERR_NETWORK", "exit_code": ERR_NETWORK_EXIT, "message": str(exc)}
        if args.json:
            print(json.dumps(err, indent=2))
        else:
            print(f"ERROR [ERR_NETWORK]: {exc}", file=sys.stderr)
        return ERR_NETWORK_EXIT
    except ValueError as exc:
        err = {"ok": False, "code": "ERR_INVALID_ARGS", "exit_code": ERR_INVALID_ARGS_EXIT, "message": str(exc)}
        if args.json:
            print(json.dumps(err, indent=2))
        else:
            print(f"ERROR [ERR_INVALID_ARGS]: {exc}", file=sys.stderr)
        return ERR_INVALID_ARGS_EXIT
    except Exception as exc:
        err = {"ok": False, "code": "ERR_BINARY_CHECKSUM", "exit_code": ERR_BINARY_CHECKSUM_EXIT, "message": str(exc)}
        if args.json:
            print(json.dumps(err, indent=2))
        else:
            print(f"ERROR [ERR_BINARY_CHECKSUM]: {exc}", file=sys.stderr)
        return ERR_BINARY_CHECKSUM_EXIT

    if args.json:
        print(json.dumps(res, indent=2))
    elif not res.get("ok"):
        print(f"ERROR [{res.get('code')}]: {res.get('message')}", file=sys.stderr)
        if res.get("fix"):
            print(f"  Fix: {res['fix']}", file=sys.stderr)
    elif res.get("dry_run"):
        print(f"[dry-run] Would fetch {res['tar_source']} (verified via {res['checksums_source']}) -> {res['install_dir']}")
    else:
        print(f"Verified SHA-256 ({res['sha256'][:16]}...) and installed {len(res['installed'])} file(s) into {res['install_dir']}:")
        for f in res["installed"]:
            print(f"  - {f}")
    return 0 if res.get("ok") else int(res.get("exit_code", ERR_BINARY_CHECKSUM_EXIT))


if __name__ == "__main__":
    raise SystemExit(main())
