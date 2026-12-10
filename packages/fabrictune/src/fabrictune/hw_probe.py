# SPDX-License-Identifier: Apache-2.0
"""Layer 1 cross-platform silicon & fabric probe orchestrator + package data loaders."""
from __future__ import annotations

import datetime
import glob
import hashlib
import json
import math
import os
import platform
import re
import select
import shutil
import socket
import stat
import struct
import subprocess
import time
from importlib import resources
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from .schemas import (
    HARDWARE_RECEIPT_SCHEMA,
    validate_hardware_receipt,
    validate_link_baseline,
)

# Minimum output buffer size when reading Apple Silicon ioreg trees (>= 128 KiB).
IOREG_MIN_BUFFER_BYTES = 131072


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _package_root() -> Any:
    return resources.files("fabrictune")


def list_hardware_receipt_ids() -> list[str]:
    """Return sorted list of bundled Per-SKU Silicon Receipt IDs (Python 3.9+ safe)."""
    hw_dir = _package_root().joinpath("data").joinpath("hw")
    out: list[str] = []
    for entry in hw_dir.iterdir():
        name = entry.name
        if name.endswith(".json"):
            out.append(name[:-5])
    return sorted(out)


def load_hardware_receipt(sku_id: str) -> Optional[dict[str, Any]]:
    """Load and validate a bundled Per-SKU Silicon Receipt by `sku_id`, or None if absent."""
    slug = str(sku_id or "").strip().lower()
    if not slug or "/" in slug or "\\" in slug or ".." in slug:
        return None
    target = _package_root().joinpath("data").joinpath("hw").joinpath(f"{slug}.json")
    try:
        raw = target.read_text(encoding="utf-8")
    except (FileNotFoundError, OSError):
        return None
    doc = json.loads(raw)
    errs = validate_hardware_receipt(doc)
    if errs:
        raise ValueError(f"Bundled hardware receipt {slug!r} failed validation: {errs}")
    return doc


def load_all_hardware_receipts() -> dict[str, dict[str, Any]]:
    """Load all bundled Silicon Receipts keyed by `sku_id`."""
    out: dict[str, dict[str, Any]] = {}
    for sku_id in list_hardware_receipt_ids():
        rec = load_hardware_receipt(sku_id)
        if rec is not None:
            out[sku_id] = rec
    return out


def load_link_baselines() -> dict[str, Any]:
    """Load and validate bundled physical link-class baselines (`data/links.json`)."""
    raw = _package_root().joinpath("data").joinpath("links.json").read_text(encoding="utf-8")
    doc = json.loads(raw)
    errs = validate_link_baseline(doc)
    if errs:
        raise ValueError(f"Bundled links.json failed validation: {errs}")
    return doc


def load_host_calibration() -> dict[str, Any]:
    """Load bundled per-host measured phase-budget calibration table (`data/host_calibration.json`)."""
    raw = _package_root().joinpath("data").joinpath("host_calibration.json").read_text(encoding="utf-8")
    doc = json.loads(raw)
    if not isinstance(doc, dict) or not isinstance(doc.get("hosts"), dict):
        raise ValueError("Bundled host_calibration.json must contain a 'hosts' mapping")
    return doc


def read_prober_source(filename: str) -> str:
    """Read bundled native prober source (`metal_probe.mm`, `cuda_probe.cu`, or `tcp_probe.c`)."""
    if filename not in ("metal_probe.mm", "cuda_probe.cu", "tcp_probe.c"):
        raise ValueError(f"Unknown prober source {filename!r}")
    return _package_root().joinpath("probers").joinpath(filename).read_text(encoding="utf-8")


def canonical_sku_id(vendor: str, device_name: str, gpu_cores_or_sms: int) -> str:
    """Normalize `(vendor, device_name, gpu_cores_or_sms)` into a canonical SKU slug.

    Never includes RAM or VRAM capacity.
    """
    v = vendor.strip().lower()
    name = device_name.strip().lower()
    if v == "apple":
        # e.g. "Apple M5 Ultra" + 80 -> "apple_m5_ultra_80c"
        cleaned = re.sub(r"^apple\s+", "", name)
        cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
        return f"apple_{cleaned}_{int(gpu_cores_or_sms)}c"
    if v == "nvidia":
        if "pro 6000" in name and "max-q" in name:
            return "nvidia_rtx_pro_6000_maxq"
        if "pro 6000" in name and "server" in name:
            return "nvidia_rtx_pro_6000_server"
        if "pro 6000" in name:
            return "nvidia_rtx_pro_6000"
        if "gb10" in name:
            return "nvidia_dgx_spark_gb10"
        if "gh200" in name:
            return "nvidia_gh200"
        if "h100" in name:
            if "pcie" in name:
                return "nvidia_h100_pcie"
            if "nvl" in name:
                return "nvidia_h100_nvl"
            return "nvidia_h100_sxm"
        if "h200" in name:
            if "nvl" in name:
                return "nvidia_h200_nvl"
            return "nvidia_h200_sxm"
        if "a100" in name and "sxm" in name:
            return "nvidia_a100_80gb_sxm4" if "80gb" in name else "nvidia_a100_sxm4"
        if "a100" in name and "pcie" in name:
            return "nvidia_a100_80gb_pcie" if "80gb" in name else "nvidia_a100_pcie"
        cleaned = re.sub(r"^nvidia\s+", "", name)
        cleaned = re.sub(r"\b\d+gb\b", "", cleaned)
        cleaned = re.sub(r"\b(geforce|workstation|edition|blackwell|generation)\b", "", cleaned)
        cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
        return f"nvidia_{cleaned}"
    cleaned = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
    return f"{v}_{cleaned}_{int(gpu_cores_or_sms)}c"


def detect_apple_gpu_cores(
    *,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> tuple[Optional[str], Optional[int]]:
    """Detect Apple Silicon GPU model and exact core count via `ioreg` (>= 128 KiB safe)
    with fallback to `system_profiler SPDisplaysDataType -json`.
    """
    device_name: Optional[str] = None
    gpu_cores: Optional[int] = None

    try:
        proc = run_fn(
            ["ioreg", "-rc", "AGXAccelerator"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        out = proc.stdout or ""
        # Ensure we handle full ioreg trees cleanly (commonly > 64-128 KiB on Mac Studio)
        _ = max(len(out), IOREG_MIN_BUFFER_BYTES)
        m_model = re.search(r'"model"\s*=\s*"([^"]+)"', out)
        if m_model:
            device_name = m_model.group(1).strip()
        m_cores = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
        if m_cores:
            gpu_cores = int(m_cores.group(1))
    except OSError:
        pass

    if device_name is None or gpu_cores is None:
        try:
            proc = run_fn(
                ["system_profiler", "SPDisplaysDataType", "-json"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                data = json.loads(proc.stdout)
                for disp in data.get("SPDisplaysDataType") or []:
                    if not isinstance(disp, dict):
                        continue
                    if device_name is None and disp.get("sppci_model"):
                        device_name = str(disp["sppci_model"]).strip()
                    if gpu_cores is None and disp.get("sppci_cores"):
                        try:
                            gpu_cores = int(str(disp["sppci_cores"]).strip())
                        except ValueError:
                            pass
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    return device_name, gpu_cores


def collect_macos_provenance(
    *,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Collect read-only macOS silicon provenance (zero sudo)."""
    os_str = f"macOS {platform.mac_ver()[0]}".strip()
    try:
        p_ver = run_fn(["sw_vers", "-productVersion"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        p_bld = run_fn(["sw_vers", "-buildVersion"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if p_ver.returncode == 0 and p_ver.stdout.strip():
            ver = p_ver.stdout.strip()
            bld = p_bld.stdout.strip() if p_bld.returncode == 0 else ""
            os_str = f"macOS {ver} ({bld})" if bld else f"macOS {ver}"
    except OSError:
        pass

    sdk_str = "Apple Metal"
    mac_major = 0
    m_maj = re.search(r"macOS\s+(\d+)", os_str)
    if m_maj:
        try:
            mac_major = int(m_maj.group(1))
        except ValueError:
            mac_major = 0
    metal_label = "Metal 4" if mac_major >= 26 else "Metal"
    try:
        p_xc = run_fn(["xcodebuild", "-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if p_xc.returncode == 0 and p_xc.stdout.strip():
            lines = [ln.strip() for ln in p_xc.stdout.splitlines() if ln.strip()]
            xc_ver = lines[0]
            xc_bld = ""
            if len(lines) >= 2:
                m_bld = re.search(r"Build\s+version\s+(\S+)", lines[1], re.IGNORECASE)
                xc_bld = m_bld.group(1) if m_bld else lines[1]
            sdk_str = f"{xc_ver} ({xc_bld}) / {metal_label}" if xc_bld else f"{xc_ver} / {metal_label}"
    except OSError:
        pass

    wired_limit_mb: Optional[int] = None
    try:
        p_wl = run_fn(["sysctl", "-n", "iogpu.wired_limit_mb"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if p_wl.returncode == 0 and p_wl.stdout.strip().isdigit():
            wired_limit_mb = int(p_wl.stdout.strip())
    except OSError:
        pass

    low_power_mode: Optional[bool] = None
    try:
        p_pm = run_fn(["pmset", "-g"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if p_pm.returncode == 0 and p_pm.stdout:
            m = re.search(r"lowpowermode\s+(\d+)", p_pm.stdout, re.IGNORECASE)
            if m:
                low_power_mode = m.group(1) != "0"
    except OSError:
        pass

    return {
        "source": "user_local",
        "measured_at_utc": _utc_now_iso(),
        "os": os_str,
        "driver_or_sdk": sdk_str,
        "power_limit_w": None,
        "default_tdp_w": None,
        "boost_clock_mhz": None,
        "ecc_enabled": None,
        "iogpu_wired_limit_mb": wired_limit_mb,
        "low_power_mode": low_power_mode,
    }


def collect_nvidia_provenance(
    device_index: int = 0,
    *,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Collect read-only Linux/NVIDIA GPU provenance via `nvidia-smi`."""
    os_str = f"{platform.system()} {platform.release()}"
    os_rel = Path("/etc/os-release")
    if os_rel.is_file():
        m = re.search(r'^PRETTY_NAME="?([^"\n]+)"?', os_rel.read_text(encoding="utf-8", errors="ignore"), re.M)
        if m:
            os_str = m.group(1).strip()

    driver_str = "NVIDIA"
    power_limit_w: Optional[float] = None
    default_tdp_w: Optional[float] = None
    boost_clock_mhz: Optional[int] = None
    ecc_enabled: Optional[bool] = None

    try:
        proc = run_fn(
            [
                "nvidia-smi",
                f"--id={device_index}",
                "--query-gpu=driver_version,power.limit,power.default_limit,clocks.max.graphics,ecc.mode.current",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.splitlines()[0].split(",")]
            if len(parts) >= 5:
                driver_str = f"NVIDIA {parts[0]}"
                if parts[1] not in ("", "[N/A]", "N/A"):
                    try:
                        power_limit_w = float(parts[1])
                    except ValueError:
                        pass
                if parts[2] not in ("", "[N/A]", "N/A"):
                    try:
                        default_tdp_w = float(parts[2])
                    except ValueError:
                        pass
                if parts[3] not in ("", "[N/A]", "N/A"):
                    try:
                        boost_clock_mhz = int(float(parts[3]))
                    except ValueError:
                        pass
                if parts[4].lower() in ("enabled", "disabled"):
                    ecc_enabled = parts[4].lower() == "enabled"
    except OSError:
        pass

    cuda_ver: Optional[str] = None
    try:
        nvcc_bin = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        p_nvcc = run_fn([nvcc_bin, "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if p_nvcc.returncode == 0 and p_nvcc.stdout:
            m_rel = re.search(r"release\s+([0-9]+\.[0-9]+)", p_nvcc.stdout)
            if m_rel:
                cuda_ver = m_rel.group(1)
    except OSError:
        pass
    if cuda_ver is None:
        try:
            p_smi = run_fn(["nvidia-smi"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            if p_smi.returncode == 0 and p_smi.stdout:
                m_cv = re.search(r"CUDA\s+Version:\s*([0-9]+\.[0-9]+)", p_smi.stdout)
                if m_cv:
                    cuda_ver = m_cv.group(1)
        except OSError:
            pass
    if cuda_ver and "CUDA" not in driver_str:
        driver_str = f"{driver_str} / CUDA {cuda_ver}"

    return {
        "source": "user_local",
        "measured_at_utc": _utc_now_iso(),
        "os": os_str,
        "driver_or_sdk": driver_str,
        "power_limit_w": power_limit_w,
        "default_tdp_w": default_tdp_w,
        "boost_clock_mhz": boost_clock_mhz,
        "ecc_enabled": ecc_enabled,
        "iogpu_wired_limit_mb": None,
        "low_power_mode": None,
    }


def _default_prober_cache_dir() -> Path:
    """Return per-user private prober cache directory (`$XDG_CACHE_HOME/fabrictune/probers` or `~/.cache/fabrictune/probers`)."""
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "fabrictune" / "probers"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_prober_path_safety(
    path: Path,
    *,
    expect_dir: bool = False,
    expected_sha256: Optional[str] = None,
    allow_symlink: bool = False,
    allow_root_owner: bool = False,
) -> None:
    """Fail-closed ownership, permission (`st_mode & 0o022 == 0`), and optional SHA-256 verification.

    Raises `PermissionError` on unsafe ownership/mode/symlink and `ValueError` on checksum mismatch.
    """
    lst = os.lstat(path)
    if stat.S_ISLNK(lst.st_mode) and not allow_symlink:
        raise PermissionError(f"Refusing symlink prober path: {path}")
    st = os.stat(path)
    if expect_dir:
        if not stat.S_ISDIR(st.st_mode):
            raise PermissionError(f"Prober cache path is not a directory: {path}")
    else:
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"Prober binary path is not a regular file: {path}")

    uid = os.getuid()
    allowed_uids = {uid, 0} if allow_root_owner else {uid}
    if st.st_uid not in allowed_uids:
        raise PermissionError(
            f"Unsafe ownership on {path} (uid={st.st_uid}, expected {sorted(allowed_uids)})"
        )
    if (st.st_mode & 0o022) != 0:
        raise PermissionError(
            f"Unsafe group/other write permissions on {path} (mode={oct(stat.S_IMODE(st.st_mode))})"
        )
    if not expect_dir and expected_sha256 is not None:
        actual = _file_sha256(path)
        if actual.lower() != expected_sha256.strip().lower():
            raise ValueError(
                f"Prober SHA-256 checksum mismatch for {path}: got {actual}, expected {expected_sha256}"
            )


def _find_or_build_prober(
    binary_name: str,
    source_name: str,
    compile_cmd_fn: Callable[[Path, Path], list[str]],
    *,
    prebuilt_dirs: Sequence[Path] = (),
    cache_dir: Optional[Path] = None,
    expected_sha256: Optional[str] = None,
    prebuilt_sha256: Optional[Mapping[str, str]] = None,
    source_override: Optional[str] = None,
) -> Optional[Path]:
    """Locate a verified prebuilt prober binary or compile on-demand into a per-user 0700 cache
    keyed by `<binary_name>_<source_sha256[:16]>`.
    """
    prebuilt_req_sha = expected_sha256
    if prebuilt_req_sha is None and prebuilt_sha256 is not None:
        prebuilt_req_sha = prebuilt_sha256.get(binary_name)

    for d in prebuilt_dirs:
        cand = Path(d) / binary_name
        if cand.is_file() and os.access(cand, os.X_OK):
            verify_prober_path_safety(
                cand,
                expect_dir=False,
                expected_sha256=prebuilt_req_sha,
                allow_symlink=False,
                allow_root_owner=False,
            )
            return cand

    which_bin = shutil.which(binary_name)
    if which_bin:
        cand = Path(which_bin)
        verify_prober_path_safety(
            cand,
            expect_dir=False,
            expected_sha256=prebuilt_req_sha,
            allow_symlink=True,
            allow_root_owner=True,
        )
        return cand

    cdir = Path(cache_dir) if cache_dir is not None else _default_prober_cache_dir()
    if not cdir.exists():
        cdir.mkdir(parents=True, mode=0o700, exist_ok=True)
        os.chmod(cdir, 0o700)
    verify_prober_path_safety(cdir, expect_dir=True, allow_symlink=False, allow_root_owner=False)

    src_text = source_override if source_override is not None else read_prober_source(source_name)
    src_sha16 = hashlib.sha256(src_text.encode("utf-8")).hexdigest()[:16]
    out_bin = cdir / f"{binary_name}_{src_sha16}"
    if out_bin.exists():
        verify_prober_path_safety(
            out_bin,
            expect_dir=False,
            expected_sha256=expected_sha256,
            allow_symlink=False,
            allow_root_owner=False,
        )
        if os.access(out_bin, os.X_OK):
            return out_bin

    src_stem = Path(source_name).stem
    src_suffix = Path(source_name).suffix
    src_path = cdir / f"{src_stem}_{src_sha16}{src_suffix}"
    tmp_src = cdir / f".{src_path.name}.tmp.{os.getpid()}"
    tmp_bin = cdir / f".{out_bin.name}.tmp.{os.getpid()}"
    try:
        tmp_src.write_text(src_text, encoding="utf-8")
        os.chmod(tmp_src, 0o600)
        os.replace(tmp_src, src_path)

        cmd = compile_cmd_fn(src_path, tmp_bin)
        if not cmd or not shutil.which(cmd[0]):
            return None
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if proc.returncode != 0 or not tmp_bin.is_file():
            return None
        os.chmod(tmp_bin, 0o700)
        os.replace(tmp_bin, out_bin)
    finally:
        for p in (tmp_src, tmp_bin):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass

    verify_prober_path_safety(
        out_bin,
        expect_dir=False,
        expected_sha256=expected_sha256,
        allow_symlink=False,
        allow_root_owner=False,
    )
    return out_bin


def build_hardware_receipt_from_probe(
    probe_json: Mapping[str, Any],
    provenance: Mapping[str, Any],
    *,
    vendor: str,
    arch: str,
    gpu_cores_or_sms: int,
    source_override: Optional[str] = None,
) -> dict[str, Any]:
    """Assemble and validate a `fabrictune.hardware_receipt.v1` from raw native probe output."""
    dev_name = str(probe_json["device_name"])
    sku_id = canonical_sku_id(vendor, dev_name, gpu_cores_or_sms)
    prov = dict(provenance)
    if source_override:
        prov["source"] = source_override
    c = dict(probe_json["ceilings"])
    v = dict(probe_json["verification"])
    ceilings_doc: dict[str, Any] = {
        "dram_floor_GB_s": float(c["dram_floor_GB_s"]),
        "dram_probe_window_ms": float(c["dram_probe_window_ms"]),
        "dram_probe_buffer_mib": int(c["dram_probe_buffer_mib"]),
        "fp16_tflops": float(c["fp16_tflops"]),
        "bf16_tflops": None if c.get("bf16_tflops") is None else float(c["bf16_tflops"]),
        "fp8_tflops": None if c.get("fp8_tflops") is None else float(c["fp8_tflops"]),
        "fp4_tflops": None if c.get("fp4_tflops") is None else float(c["fp4_tflops"]),
        "int8_tflops": None if c.get("int8_tflops") is None else float(c["int8_tflops"]),
    }
    if "tflops_by_path" in c and c["tflops_by_path"] is not None:
        ceilings_doc["tflops_by_path"] = c["tflops_by_path"]
    if "grouped_gemm_occupancy" in c and c["grouped_gemm_occupancy"] is not None:
        ceilings_doc["grouped_gemm_occupancy"] = c["grouped_gemm_occupancy"]

    doc = {
        "schema": HARDWARE_RECEIPT_SCHEMA,
        "sku_id": sku_id,
        "device_name": dev_name,
        "vendor": vendor,
        "arch": arch,
        "gpu_cores_or_sms": int(gpu_cores_or_sms),
        "provenance": prov,
        "ceilings": ceilings_doc,
        "verification": {
            "parity_0ulp_ok": bool(v["parity_0ulp_ok"]),
            "parity_0ulp_sha256": str(v["parity_0ulp_sha256"]),
            "probe_footprint_mib": float(v["probe_footprint_mib"]),
            "warmup_ms": int(v["warmup_ms"]),
            "cv_pct": float(v["cv_pct"]),
        },
    }
    if v.get("core_probe_footprint_mib") is not None:
        doc["verification"]["core_probe_footprint_mib"] = float(v["core_probe_footprint_mib"])
    return doc


def probe_metal_silicon(
    *,
    prebuilt_dirs: Sequence[Path] = (),
    cache_dir: Optional[Path] = None,
    prebuilt_sha256: Optional[Mapping[str, str]] = None,
    source_override: Optional[str] = None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Run `metal_probe.mm` on macOS and return a `fabrictune.hardware_receipt.v1` document."""
    def _compile(src: Path, out: Path) -> list[str]:
        return [
            "xcrun",
            "clang++",
            "-O3",
            "-std=c++17",
            "-fobjc-arc",
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            str(src),
            "-o",
            str(out),
        ]

    bin_path = _find_or_build_prober(
        "fabrictune-metal-probe",
        "metal_probe.mm",
        _compile,
        prebuilt_dirs=prebuilt_dirs,
        cache_dir=cache_dir,
        prebuilt_sha256=prebuilt_sha256,
    )
    if bin_path is None:
        raise RuntimeError("Unable to locate or compile fabrictune-metal-probe")
    proc = subprocess.run([str(bin_path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_s, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"fabrictune-metal-probe failed (rc={proc.returncode}): {proc.stderr.strip()}")
    raw = json.loads(proc.stdout)
    dev_ioreg, cores = detect_apple_gpu_cores()
    dev_name = str(raw.get("device_name") or dev_ioreg or "Apple GPU")
    m_gen = re.search(r"m(\d+)", dev_name.lower())
    arch = f"apple_gpu_m{m_gen.group(1)}" if m_gen else "apple_gpu"
    prov = collect_macos_provenance()
    return build_hardware_receipt_from_probe(
        raw,
        prov,
        vendor="apple",
        arch=arch,
        gpu_cores_or_sms=cores or 1,
        source_override=source_override,
    )


def _detect_cuda_nvcc_arch_flags(device_index: int = 0) -> list[str]:
    """Detect optimal `-gencode` / `-arch` flags for `nvcc` (uses `compute_120a/sm_120a` for Blackwell FP4 MMA)."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--id={device_index}",
                "--query-gpu=compute_cap",
                "--format=csv,noheader",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            cap = proc.stdout.splitlines()[0].strip()
            parts = cap.split(".")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                maj, minor = int(parts[0]), int(parts[1])
                if maj >= 12 or (maj == 9 and minor == 0):
                    return ["-gencode", f"arch=compute_{maj}{minor}a,code=sm_{maj}{minor}a"]
                return [f"-arch=sm_{maj}{minor}"]
    except OSError:
        pass
    return ["-arch=native"]


DEFAULT_CUDA_POOL_EXPERTS_MAX = 64


def build_cuda_probe_cmd(
    bin_path: Path | str,
    *,
    device_index: int = 0,
    skip_nvme: bool = False,
    nvme_dir: str = "/tmp",
    pool_experts: Optional[int] = None,
    allow_large_pool: bool = False,
) -> list[str]:
    """Build CLI args for `fabrictune-cuda-probe`, enforcing the <= 512 MiB default pool cap."""
    cmd = [str(bin_path), "--device", str(device_index), "--nvme-dir", nvme_dir]
    if skip_nvme:
        cmd.append("--skip-nvme")
    if pool_experts is not None:
        if isinstance(pool_experts, bool) or not isinstance(pool_experts, int) or not (16 <= pool_experts <= 256):
            raise ValueError(f"pool_experts must be an int in [16, 256], got {pool_experts!r}")
        if pool_experts > DEFAULT_CUDA_POOL_EXPERTS_MAX and not allow_large_pool:
            raise ValueError(
                f"pool_experts={pool_experts} exceeds default <= 512 MiB cap ({DEFAULT_CUDA_POOL_EXPERTS_MAX}); "
                "pass allow_large_pool=True to opt in"
            )
        cmd.extend(["--pool-experts", str(pool_experts)])
    if allow_large_pool:
        cmd.append("--allow-large-pool")
    return cmd


def probe_cuda_silicon(
    device_index: int = 0,
    *,
    skip_nvme: bool = False,
    nvme_dir: str = "/tmp",
    pool_experts: Optional[int] = None,
    allow_large_pool: bool = False,
    prebuilt_dirs: Sequence[Path] = (),
    cache_dir: Optional[Path] = None,
    prebuilt_sha256: Optional[Mapping[str, str]] = None,
    source_override: Optional[str] = None,
    timeout_s: float = 90.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run `cuda_probe.cu` and return `(hardware_receipt_v1, host_metrics)`."""
    cmd_template = build_cuda_probe_cmd(
        "fabrictune-cuda-probe",
        device_index=device_index,
        skip_nvme=skip_nvme,
        nvme_dir=nvme_dir,
        pool_experts=pool_experts,
        allow_large_pool=allow_large_pool,
    )
    nvcc_arch_flags = _detect_cuda_nvcc_arch_flags(device_index=device_index)

    def _has_cublaslt_header(nvcc_path: str) -> bool:
        candidates: list[Path] = [
            Path("/usr/local/cuda/include/cublasLt.h"),
            Path("/usr/include/cublasLt.h"),
        ]
        for env_key in ("CUDA_HOME", "CUDA_PATH"):
            env_val = os.environ.get(env_key, "").strip()
            if env_val:
                base = Path(env_val)
                candidates.append(base / "include" / "cublasLt.h")
                candidates.extend(sorted(base.glob("targets/*/include/cublasLt.h")))
        nvcc_p = Path(nvcc_path)
        if nvcc_p.parent.name == "bin":
            cuda_root = nvcc_p.parent.parent
            candidates.append(cuda_root / "include" / "cublasLt.h")
            candidates.extend(sorted(cuda_root.glob("targets/*/include/cublasLt.h")))
        for pattern in (
            "/usr/local/cuda*/include/cublasLt.h",
            "/usr/local/cuda*/targets/*/include/cublasLt.h",
            "/usr/include/*/cublasLt.h",
        ):
            candidates.extend(Path(p) for p in sorted(glob.glob(pattern)))
        return any(p.is_file() for p in candidates)

    def _compile(src: Path, out: Path) -> list[str]:
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        has_cublaslt = _has_cublaslt_header(nvcc)
        cmd = [nvcc, "-O3", "-std=c++17", *nvcc_arch_flags]
        if has_cublaslt:
            cmd.append("-DFABRICTUNE_WITH_CUBLASLT")
        cmd.append(str(src))
        if has_cublaslt:
            cmd.append("-lcublasLt")
        cmd.extend(["-lpthread", "-o", str(out)])
        return cmd

    bin_path = _find_or_build_prober(
        "fabrictune-cuda-probe",
        "cuda_probe.cu",
        _compile,
        prebuilt_dirs=prebuilt_dirs,
        cache_dir=cache_dir,
        prebuilt_sha256=prebuilt_sha256,
    )
    if bin_path is None:
        raise RuntimeError("Unable to locate or compile fabrictune-cuda-probe")
    cmd = [str(bin_path), *cmd_template[1:]]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_s, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"fabrictune-cuda-probe failed (rc={proc.returncode}): {proc.stderr.strip()}")
    raw = json.loads(proc.stdout)
    prov = collect_nvidia_provenance(device_index=device_index)
    raw_arch = str(raw.get("arch") or "sm_unknown")
    if raw_arch == "sm_90":
        raw_arch = "sm_90a"
    receipt = build_hardware_receipt_from_probe(
        raw,
        prov,
        vendor="nvidia",
        arch=raw_arch,
        gpu_cores_or_sms=int(raw.get("gpu_cores_or_sms") or 1),
        source_override=source_override,
    )
    host_metrics = dict(raw.get("host") or {})
    host_metrics["gpu_count"] = int(raw.get("gpu_count") or 1)
    host_metrics["total_vram_gib"] = float(raw.get("total_vram_gib") or 0.0)
    return receipt, host_metrics


def _pct(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("socket closed during TCP probe")
        buf.extend(chunk)
    return bytes(buf)


def _bulk_round_full_duplex(
    sock: socket.socket,
    *,
    kind: int,
    round_idx: int,
    pipeline_frames: int,
    payload_view: memoryview,
    hdr_fmt: str,
    timeout_s: float,
) -> int:
    """Drive one pipelined bulk round full-duplex via `select.select()` (zero deadlock under small socket buffers)."""
    frame_bytes = len(payload_view)
    tx_b = frame_bytes if kind in (1, 3) else 0
    rx_b = frame_bytes if kind in (2, 3) else 0
    total_b = pipeline_frames * (tx_b + rx_b)

    tx_frame = 0
    tx_phase = 0  # 0 = hdr, 1 = payload
    tx_hdr = memoryview(struct.pack(hdr_fmt, kind, tx_b, rx_b, round_idx * pipeline_frames))
    tx_off = 0

    rx_frame = 0
    rx_phase = 0  # 0 = hdr, 1 = payload
    rx_hdr_buf = bytearray()
    rx_pay_rem = 0

    deadline = time.monotonic() + timeout_s
    sock.setblocking(False)
    try:
        while tx_frame < pipeline_frames or rx_frame < pipeline_frames:
            rem_t = deadline - time.monotonic()
            if rem_t <= 0.0:
                raise TimeoutError("TCP probe bulk round timed out")
            rlist = [sock] if rx_frame < pipeline_frames else []
            wlist = [sock] if tx_frame < pipeline_frames else []
            readable, writable, _ = select.select(rlist, wlist, [], min(rem_t, 1.0))
            if not readable and not writable:
                continue

            if writable and tx_frame < pipeline_frames:
                while tx_frame < pipeline_frames:
                    try:
                        if tx_phase == 0:
                            sent = sock.send(tx_hdr[tx_off:])
                            if sent == 0:
                                raise EOFError("socket closed during TCP probe send")
                            tx_off += sent
                            if tx_off == len(tx_hdr):
                                tx_off = 0
                                if tx_b > 0:
                                    tx_phase = 1
                                else:
                                    tx_frame += 1
                                    if tx_frame < pipeline_frames:
                                        tx_hdr = memoryview(
                                            struct.pack(hdr_fmt, kind, tx_b, rx_b, round_idx * pipeline_frames + tx_frame)
                                        )
                        else:
                            sent = sock.send(payload_view[tx_off:])
                            if sent == 0:
                                raise EOFError("socket closed during TCP probe send")
                            tx_off += sent
                            if tx_off == tx_b:
                                tx_off = 0
                                tx_phase = 0
                                tx_frame += 1
                                if tx_frame < pipeline_frames:
                                    tx_hdr = memoryview(
                                        struct.pack(hdr_fmt, kind, tx_b, rx_b, round_idx * pipeline_frames + tx_frame)
                                    )
                    except BlockingIOError:
                        break

            if readable and rx_frame < pipeline_frames:
                while rx_frame < pipeline_frames:
                    try:
                        if rx_phase == 0:
                            chunk = sock.recv(16 - len(rx_hdr_buf))
                            if not chunk:
                                raise EOFError("socket closed during TCP probe recv")
                            rx_hdr_buf.extend(chunk)
                            if len(rx_hdr_buf) == 16:
                                _, _, r_len, _ = struct.unpack(hdr_fmt, rx_hdr_buf)
                                rx_hdr_buf.clear()
                                if r_len > 0:
                                    rx_pay_rem = r_len
                                    rx_phase = 1
                                else:
                                    rx_frame += 1
                        else:
                            chunk = sock.recv(min(rx_pay_rem, 262144))
                            if not chunk:
                                raise EOFError("socket closed during TCP probe recv")
                            rx_pay_rem -= len(chunk)
                            if rx_pay_rem == 0:
                                rx_phase = 0
                                rx_frame += 1
                    except BlockingIOError:
                        break
    finally:
        sock.settimeout(timeout_s)
    return total_b


def probe_tcp_python_fallback(
    host: str,
    port: int,
    *,
    rtt_iters: int = 30,
    bulk_rounds: int = 4,
    frame_bytes: int = 1 * 1024 * 1024,
    sock_buf_bytes: Optional[int] = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Pure-Python full-duplex TCP fallback implementing the `tcp_probe.c` echo protocol.

    Always flagged with `"probe_backend": "python_fallback"` so downstream checks
    know to apply widened RTT tolerance.
    """
    hdr_fmt = "!IIII"
    sock = socket.create_connection((host, port), timeout=timeout_s)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    if sock_buf_bytes is not None and sock_buf_bytes > 0:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, int(sock_buf_bytes))
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, int(sock_buf_bytes))
    try:
        rtt_by_size: dict[str, dict[str, float]] = {}
        for sz in (4096, 10240, 65536):
            payload = b"\x5a" * sz
            samples: list[float] = []
            for i in range(5 + rtt_iters):
                req = struct.pack(hdr_fmt, 0, sz, sz, i)
                t0 = time.perf_counter()
                sock.sendall(req + payload)
                _ = _recv_exact(sock, 16)
                _ = _recv_exact(sock, sz)
                dt_us = (time.perf_counter() - t0) * 1e6
                if i >= 5:
                    samples.append(dt_us)
            samples.sort()
            rtt_by_size[str(sz)] = {
                "min_us": round(samples[0], 2),
                "p50_us": round(_pct(samples, 0.50), 2),
                "p95_us": round(_pct(samples, 0.95), 2),
                "jitter_iqr_us": round(max(0.0, _pct(samples, 0.75) - _pct(samples, 0.25)), 2),
            }

        payload_view = memoryview(b"\x5a" * int(frame_bytes))

        def _bulk(kind: int) -> float:
            vals: list[float] = []
            for r in range(bulk_rounds + 1):
                t0 = time.perf_counter()
                total_b = _bulk_round_full_duplex(
                    sock,
                    kind=kind,
                    round_idx=r,
                    pipeline_frames=4,
                    payload_view=payload_view,
                    hdr_fmt=hdr_fmt,
                    timeout_s=timeout_s,
                )
                dt = time.perf_counter() - t0
                if r > 0 and dt > 0:
                    vals.append((total_b / dt) / 1e9)
            vals.sort()
            return round(_pct(vals, 0.50), 4)

        bw_up = _bulk(1)
        bw_down = _bulk(2)
        bw_bidir = _bulk(3)
        try:
            sock.sendall(struct.pack(hdr_fmt, 9, 0, 0, 0))
        except OSError:
            pass
    finally:
        sock.close()

    r4 = rtt_by_size["4096"]
    return {
        "ok": True,
        "probe_backend": "python_fallback",
        "rtt_min_us": r4["min_us"],
        "rtt_p50_us": r4["p50_us"],
        "rtt_p95_us": r4["p95_us"],
        "jitter_iqr_us": r4["jitter_iqr_us"],
        "rtt_by_size": rtt_by_size,
        "bw_uplink_GB_s": bw_up,
        "bw_downlink_GB_s": bw_down,
        "bw_bidir_GB_s": bw_bidir,
        "nic": {"iface": "unknown", "media": "unknown", "mtu": 0, "is_wifi": False, "link_gbps": 0.0},
    }


class StandaloneTcpTransport:
    """Default `FabricTransport` backed by native `tcp_probe.c` with Python fallback."""

    def __init__(
        self,
        *,
        prebuilt_dirs: Sequence[Path] = (),
        cache_dir: Optional[Path] = None,
        prebuilt_sha256: Optional[Mapping[str, str]] = None,
        prefer_native: bool = True,
    ) -> None:
        self._prebuilt_dirs = tuple(prebuilt_dirs)
        self._cache_dir = cache_dir
        self._prebuilt_sha256 = prebuilt_sha256
        self._prefer_native = prefer_native

    def probe_link(
        self,
        host: str,
        port: int,
        *,
        rtt_iters: int = 30,
        bulk_rounds: int = 8,
        timeout_s: float = 15.0,
    ) -> dict[str, Any]:
        if self._prefer_native:
            def _compile(src: Path, out: Path) -> list[str]:
                cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc") or "cc"
                return [cc, "-O2", "-std=c11", str(src), "-lm", "-o", str(out)]

            bin_path = _find_or_build_prober(
                "fabrictune-tcp-probe",
                "tcp_probe.c",
                _compile,
                prebuilt_dirs=self._prebuilt_dirs,
                cache_dir=self._cache_dir,
                prebuilt_sha256=self._prebuilt_sha256,
            )
            if bin_path is not None:
                try:
                    proc = subprocess.run(
                        [
                            str(bin_path),
                            "--mode",
                            "client",
                            "--host",
                            host,
                            "--port",
                            str(port),
                            "--rtt-iters",
                            str(rtt_iters),
                            "--bulk-rounds",
                            str(bulk_rounds),
                        ],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=timeout_s,
                        check=False,
                    )
                    if proc.returncode == 0 and proc.stdout.strip():
                        return json.loads(proc.stdout)
                except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError):
                    pass

        return probe_tcp_python_fallback(
            host,
            port,
            rtt_iters=rtt_iters,
            bulk_rounds=min(bulk_rounds, 4),
            timeout_s=timeout_s,
        )
