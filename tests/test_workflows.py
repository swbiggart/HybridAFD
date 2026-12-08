# SPDX-License-Identifier: Apache-2.0
"""Unit tests validating GitHub Actions CI/Release workflows and portable build scripts.

Pure Python 3.9+ stdlib (no PyYAML required; cross-checks with PyYAML when installed).
Validates:
  - YAML structure & syntax for all `.github/workflows/*.yml` (forbidding anchors/aliases)
  - Full 40-char commit-SHA action pinning (both step-level and job-level `uses:`),
    `persist-credentials: false`, least-privilege `permissions`, and zero `${{ }}` script injection in `run:`
  - `ci-gate` exact coverage and behavioral verification across upstream result permutations
  - Path-filtered `macos-build` (`macos-26`, `--cpu apple_m1`) and `cuda-sm120-compile` (`ubuntu-24.04`, `--cpu baseline`),
    including submodule bumps, renames, `planner/`, and non-ASCII paths
  - Unified `release.yml` (published-release immutability in `validate`, strict SemVer + `pyproject.toml` + `CHANGELOG.md`
    + preflight validation, 3-platform binary matrix, hermetic multi-arch GHCR merge holding `:latest`,
    fail-closed `draft-release` gating + SLSA provenance attestation, and monotonic `:latest` promotion + live fetch smoke check)
  - Exact tarball & `SHA256SUMS.txt` parity with `scripts/fetch_binaries.py`
  - `preflight.py` empty/deletion-only PR diff safety (never falls through to `kernel` lane)
  - `bash -n` syntax and portable `--cpu` flag support across build scripts
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.fetch_binaries import fetch_binaries, parse_sha256sums  # noqa: E402
from tools.preflight import check_tensorfold_pin, detect_lane, discover_target_files, run_preflight  # noqa: E402

WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
ANCHOR_OR_ALIAS_RE = re.compile(r"^[&*][A-Za-z0-9_-]+(?:\s|$)")


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for i, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            if i == 0 or line[i - 1] != "\\":
                in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if i == 0 or line[i - 1].isspace():
                return line[:i].rstrip()
    return line.rstrip()


def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return None
    if ANCHOR_OR_ALIAS_RE.match(s):
        raise ValueError(f"YAML anchors/aliases are forbidden in workflows: {s!r}")
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        if len(s) >= 2:
            return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for part in inner.split(","):
            k, v = part.split(":", 1)
            out[k.strip()] = _parse_scalar(v)
        return out
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "~"):
        return None
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    return s


def _split_key_value(text: str) -> tuple[str, str] | None:
    in_single = False
    in_double = False
    for i, ch in enumerate(text):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            if i == 0 or text[i - 1] != "\\":
                in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            if i + 1 == len(text) or text[i + 1].isspace():
                key = text[:i].strip().strip('"').strip("'")
                val = text[i + 1 :].strip()
                return key, val
    return None


def parse_workflow_yaml(text: str) -> dict[str, Any]:
    """Deterministic stdlib YAML parser covering GitHub Actions workflow syntax."""
    raw_lines = text.splitlines()
    for lineno, raw in enumerate(raw_lines, 1):
        if "\t" in raw:
            leading = raw[: len(raw) - len(raw.lstrip(" \t"))]
            if "\t" in leading:
                raise ValueError(f"Tab indentation on line {lineno}")

    def parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        n = len(raw_lines)
        while idx < n:
            cleaned = _strip_yaml_comment(raw_lines[idx])
            if cleaned.strip():
                break
            idx += 1
        if idx >= n:
            return None, idx
        first_line = _strip_yaml_comment(raw_lines[idx])
        first_indent = len(first_line) - len(first_line.lstrip(" "))
        if first_indent < min_indent:
            return None, idx

        if first_line.lstrip(" ").startswith("- ") or first_line.lstrip(" ") == "-":
            items: list[Any] = []
            while idx < n:
                cleaned = _strip_yaml_comment(raw_lines[idx])
                if not cleaned.strip():
                    idx += 1
                    continue
                ind = len(cleaned) - len(cleaned.lstrip(" "))
                if ind < first_indent:
                    break
                if ind != first_indent:
                    raise ValueError(f"Unexpected list indentation at line {idx + 1}: {raw_lines[idx]!r}")
                stripped = cleaned.lstrip(" ")
                if not (stripped.startswith("- ") or stripped == "-"):
                    break
                rest = stripped[2:].strip() if stripped.startswith("- ") else ""
                idx += 1
                if not rest:
                    child, idx = parse_block(idx, first_indent + 1)
                    items.append(child)
                    continue
                kv = _split_key_value(rest)
                if kv is not None:
                    k, v = kv
                    entry: dict[str, Any] = {}
                    entry_indent = first_indent + 2
                    if v in ("|", "|-", "|+", ">", ">-", ">+"):
                        entry[k], idx = parse_block_scalar(idx, entry_indent)
                    elif v == "":
                        entry[k], idx = parse_block(idx, entry_indent + 1)
                    else:
                        entry[k] = _parse_scalar(v)
                    while idx < n:
                        c2 = _strip_yaml_comment(raw_lines[idx])
                        if not c2.strip():
                            idx += 1
                            continue
                        ind2 = len(c2) - len(c2.lstrip(" "))
                        if ind2 < entry_indent:
                            break
                        if ind2 != entry_indent:
                            raise ValueError(f"Bad mapping indent inside list item at line {idx + 1}: {raw_lines[idx]!r}")
                        kv2 = _split_key_value(c2.lstrip(" "))
                        if kv2 is None:
                            raise ValueError(f"Expected key: value at line {idx + 1}: {raw_lines[idx]!r}")
                        k2, v2 = kv2
                        idx += 1
                        if v2 in ("|", "|-", "|+", ">", ">-", ">+"):
                            entry[k2], idx = parse_block_scalar(idx, entry_indent)
                        elif v2 == "":
                            entry[k2], idx = parse_block(idx, entry_indent + 1)
                        else:
                            entry[k2] = _parse_scalar(v2)
                    items.append(entry)
                else:
                    items.append(_parse_scalar(rest))
            return items, idx

        mapping: dict[str, Any] = {}
        while idx < n:
            cleaned = _strip_yaml_comment(raw_lines[idx])
            if not cleaned.strip():
                idx += 1
                continue
            ind = len(cleaned) - len(cleaned.lstrip(" "))
            if ind < first_indent:
                break
            if ind != first_indent:
                raise ValueError(f"Unexpected mapping indentation at line {idx + 1}: {raw_lines[idx]!r}")
            kv = _split_key_value(cleaned.lstrip(" "))
            if kv is None:
                raise ValueError(f"Expected key: value at line {idx + 1}: {raw_lines[idx]!r}")
            k, v = kv
            idx += 1
            if v in ("|", "|-", "|+", ">", ">-", ">+"):
                mapping[k], idx = parse_block_scalar(idx, first_indent)
            elif v == "":
                mapping[k], idx = parse_block(idx, first_indent + 1)
            else:
                mapping[k] = _parse_scalar(v)
        return mapping, idx

    def parse_block_scalar(idx: int, parent_indent: int) -> tuple[str, int]:
        n = len(raw_lines)
        buf: list[str] = []
        scalar_indent: int | None = None
        while idx < n:
            raw = raw_lines[idx]
            if not raw.strip():
                buf.append("")
                idx += 1
                continue
            ind = len(raw) - len(raw.lstrip(" "))
            if ind <= parent_indent:
                break
            if scalar_indent is None:
                scalar_indent = ind
            buf.append(raw[min(scalar_indent, ind) :])
            idx += 1
        while buf and buf[-1] == "":
            buf.pop()
        return "\n".join(buf), idx

    doc, end_idx = parse_block(0, 0)
    while end_idx < len(raw_lines):
        if _strip_yaml_comment(raw_lines[end_idx]).strip():
            raise ValueError(f"Unparsed trailing YAML at line {end_idx + 1}: {raw_lines[end_idx]!r}")
        end_idx += 1
    if not isinstance(doc, dict):
        raise ValueError("Workflow YAML root must be a mapping")
    try:
        import yaml  # type: ignore

        pyyaml_doc = yaml.safe_load(text)
        if not isinstance(pyyaml_doc, dict):
            raise ValueError("PyYAML parsed non-dict root")
        if set((pyyaml_doc.get("jobs") or {}).keys()) != set((doc.get("jobs") or {}).keys()):
            raise ValueError("Stdlib YAML parser jobs diverged from PyYAML")
    except ModuleNotFoundError:
        pass
    return doc


def _iter_all_steps(wf: dict[str, Any]):
    jobs = wf.get("jobs") or {}
    for job_id, job in jobs.items():
        if not isinstance(job, dict):
            continue
        steps = job.get("steps")
        if steps is None:
            continue
        if not isinstance(steps, list):
            raise AssertionError(f"Job {job_id!r} steps must be a list (got {type(steps).__name__})")
        for step in steps:
            if isinstance(step, dict):
                yield job_id, step


class TestWorkflowsAndBuildScripts(unittest.TestCase):
    def setUp(self) -> None:
        self.ci_path = WORKFLOWS_DIR / "ci.yml"
        self.release_path = WORKFLOWS_DIR / "release.yml"
        self.legacy_docker_path = WORKFLOWS_DIR / "docker-publish.yml"

    def test_workflow_files_exist_and_parse_cleanly(self) -> None:
        self.assertTrue(self.ci_path.is_file(), "Missing .github/workflows/ci.yml")
        self.assertTrue(self.release_path.is_file(), "Missing .github/workflows/release.yml")
        self.assertFalse(
            self.legacy_docker_path.exists(),
            "Superseded .github/workflows/docker-publish.yml should be removed in favor of release.yml",
        )
        for wf_path in sorted(WORKFLOWS_DIR.glob("*.yml")):
            doc = parse_workflow_yaml(wf_path.read_text(encoding="utf-8"))
            self.assertIn("name", doc, f"{wf_path.name} missing 'name'")
            self.assertIn("on", doc, f"{wf_path.name} missing 'on'")
            self.assertIn("permissions", doc, f"{wf_path.name} missing top-level 'permissions'")
            self.assertIn("jobs", doc, f"{wf_path.name} missing 'jobs'")
            self.assertIsInstance(doc["jobs"], dict)
            self.assertGreater(len(doc["jobs"]), 0)

    def test_all_actions_pinned_hardened_and_zero_run_injection(self) -> None:
        for wf_path in sorted(WORKFLOWS_DIR.glob("*.yml")):
            doc = parse_workflow_yaml(wf_path.read_text(encoding="utf-8"))
            perms = doc.get("permissions")
            self.assertEqual(
                perms,
                {"contents": "read"},
                f"{wf_path.name} must restrict top-level permissions to contents: read (got {perms!r})",
            )

            seen_uses = 0
            for job_id, job in (doc.get("jobs") or {}).items():
                if not isinstance(job, dict):
                    continue
                job_perms = job.get("permissions")
                if job_perms is not None:
                    self.assertIsInstance(
                        job_perms,
                        dict,
                        f"{wf_path.name}:{job_id} job permissions must be an explicit mapping (forbid write-all)",
                    )
                # Job-level reusable workflow pinning check
                job_uses = job.get("uses")
                if job_uses:
                    seen_uses += 1
                    self.assertIsInstance(job_uses, str)
                    if not job_uses.startswith("./"):
                        self.assertIn("@", job_uses)
                        _, ref = job_uses.split("@", 1)
                        self.assertRegex(ref, SHA40_RE, f"{wf_path.name}:{job_id} reusable workflow must be SHA-pinned")

            for job_id, step in _iter_all_steps(doc):
                run_body = step.get("run")
                if isinstance(run_body, str):
                    self.assertNotIn(
                        "${{",
                        run_body,
                        f"{wf_path.name}:{job_id} step {step.get('name')!r} must pass expressions via env:, never inline in run:",
                    )
                uses = step.get("uses")
                if not uses:
                    continue
                seen_uses += 1
                self.assertIsInstance(uses, str)
                if uses.startswith("./"):
                    continue
                self.assertIn("@", uses, f"{wf_path.name}:{job_id} action missing @ref: {uses!r}")
                action_repo, ref = uses.split("@", 1)
                self.assertRegex(
                    ref,
                    SHA40_RE,
                    f"{wf_path.name}:{job_id} action {action_repo!r} must be pinned to a full 40-char commit SHA (got {ref!r})",
                )
                if action_repo == "actions/checkout":
                    with_map = step.get("with") or {}
                    self.assertIs(
                        with_map.get("persist-credentials"),
                        False,
                        f"{wf_path.name}:{job_id} actions/checkout must set persist-credentials: false",
                    )
            self.assertGreater(seen_uses, 0, f"{wf_path.name} expected at least one pinned action")

    def test_ci_workflow_path_filters_and_ci_gate_behavior(self) -> None:
        ci_text = self.ci_path.read_text(encoding="utf-8")
        doc = parse_workflow_yaml(ci_text)
        jobs = doc["jobs"]

        # Main pushes must not cancel each other; stacked PRs and merge_group are enabled
        self.assertEqual(
            (doc.get("concurrency") or {}).get("cancel-in-progress"),
            "${{ github.event_name == 'pull_request' }}",
        )
        self.assertIn("pull_request", doc["on"])
        self.assertIn("merge_group", doc["on"])

        required_jobs = {
            "changes",
            "zig-and-patch",
            "python-tests",
            "preflight-hygiene",
            "macos-build",
            "cuda-sm120-compile",
            "ci-gate",
        }
        self.assertTrue(required_jobs.issubset(set(jobs.keys())), f"Missing CI jobs: {required_jobs - set(jobs.keys())}")

        # ci-gate must run always() and depend on EVERY other job in ci.yml
        gate = jobs["ci-gate"]
        self.assertEqual(gate.get("if"), "always()")
        gate_needs = gate.get("needs")
        if isinstance(gate_needs, str):
            gate_needs = [gate_needs]
        self.assertEqual(
            set(gate_needs or []),
            set(jobs.keys()) - {"ci-gate"},
            "ci-gate must depend on every upstream job in ci.yml so Rulesets never miss or hang on a job",
        )

        # Execute the real ci-gate shell script across pass/skip/fail/cancel permutations
        gate_script = gate["steps"][0]["run"]
        permutations = [
            # (changes, zig, python, preflight, macos, cuda, expect_pass)
            ("success", "success", "success", "success", "skipped", "skipped", True),
            ("success", "success", "success", "success", "success", "skipped", True),
            ("success", "success", "success", "success", "skipped", "success", True),
            ("success", "success", "success", "success", "success", "success", True),
            ("success", "failure", "success", "success", "skipped", "skipped", False),
            ("success", "success", "success", "cancelled", "skipped", "skipped", False),
            ("success", "success", "success", "success", "failure", "skipped", False),
            ("success", "success", "success", "success", "skipped", "cancelled", False),
            ("skipped", "success", "success", "success", "skipped", "skipped", False),
        ]
        for ch, zg, py, pf, mc, cu, expect_pass in permutations:
            env = {
                **os.environ,
                "RES_CHANGES": ch,
                "RES_ZIG": zg,
                "RES_PYTHON": py,
                "RES_PREFLIGHT": pf,
                "RES_MACOS": mc,
                "RES_CUDA": cu,
            }
            res = subprocess.run(["bash", "-c", gate_script], env=env, capture_output=True, text=True)
            if expect_pass:
                self.assertEqual(res.returncode, 0, f"ci-gate unexpectedly failed for {(ch, zg, py, pf, mc, cu)}: {res.stderr}")
            else:
                self.assertNotEqual(res.returncode, 0, f"ci-gate falsely passed for {(ch, zg, py, pf, mc, cu)}")

        # Execute path filter regexes extracted directly from changes job on synthetic diffs
        changes_script = jobs["changes"]["steps"][1]["run"]
        self.assertIn("--no-renames", changes_script)
        self.assertIn("core.quotepath=off", changes_script)
        mac_rx_m = re.search(r"grep -Eq '([^']+)' <<< \"\$\{CHANGED\}\"\s*;\s*then\s*\n\s*MACOS_BUILD=\"true\"", changes_script)
        cuda_rx_m = re.search(r"grep -Eq '([^']+)' <<< \"\$\{CHANGED\}\"\s*;\s*then\s*\n\s*CUDA_BUILD=\"true\"", changes_script)
        self.assertIsNotNone(mac_rx_m, "Could not locate MACOS_BUILD regex in changes job")
        self.assertIsNotNone(cuda_rx_m, "Could not locate CUDA_BUILD regex in changes job")
        mac_rx = re.compile(mac_rx_m.group(1), re.M)
        cuda_rx = re.compile(cuda_rx_m.group(1), re.M)

        filter_cases = [
            ("docs/README.md", False, False),
            ("metal/afd_moe_worker.zig", True, False),
            ("metal/café.metal", True, False),
            ("cuda/hybrid_afd_engine.cu", False, True),
            ("planner/p2p_probe.cu", False, True),
            ("docker/Dockerfile", False, True),
            ("proto/afd_protocol.h", True, True),
            ("patches/0001-tensorfold-afd-core.patch", True, True),
            ("third_party/TENSORFOLD_PIN", True, True),
            ("third_party/tensorfold", True, True),
            (".gitmodules", True, True),
            ("scripts/build_mac.sh", True, False),
            ("scripts/build_cuda.sh", False, True),
            ("scripts/build_release.sh", True, True),
            ("scripts/bootstrap.sh", True, True),
            (".github/workflows/ci.yml", True, True),
        ]
        for path_str, exp_mac, exp_cuda in filter_cases:
            self.assertEqual(bool(mac_rx.search(path_str)), exp_mac, f"macos_build filter mismatch for {path_str!r}")
            self.assertEqual(bool(cuda_rx.search(path_str)), exp_cuda, f"cuda_build filter mismatch for {path_str!r}")

        # Verify macos-build & cuda-sm120-compile runner, CPU flags, and packaging smoke checks
        mac_job = jobs["macos-build"]
        self.assertEqual(mac_job.get("runs-on"), "macos-26")
        mac_runs = "\n".join(str(s.get("run", "")) for s in mac_job.get("steps") or [])
        self.assertIn("scripts/build_mac.sh --cpu apple_m1", mac_runs)
        self.assertIn("xcrun metal --version", mac_runs)
        self.assertIn("scripts/build_release.sh", mac_runs)

        cuda_job = jobs["cuda-sm120-compile"]
        self.assertEqual(cuda_job.get("runs-on"), "ubuntu-24.04")
        cuda_runs = "\n".join(str(s.get("run", "")) for s in cuda_job.get("steps") or [])
        self.assertIn("scripts/build_cuda.sh", cuda_runs)
        self.assertIn("--cpu baseline", cuda_runs)
        self.assertIn("scripts/build_release.sh", cuda_runs)
        cuda_img = str((doc.get("env") or {}).get("CUDA_DEVEL_IMAGE") or "")
        self.assertRegex(
            cuda_img,
            r"^nvidia/cuda:13\.3\.1-devel-ubuntu24\.04@sha256:[0-9a-f]{64}$",
        )

        preflight_runs = "\n".join(str(s.get("run", "")) for s in jobs["preflight-hygiene"].get("steps") or [])
        self.assertIn("tools/preflight.py", preflight_runs)

    def test_release_workflow_matrix_draft_attestation_and_fetch_parity(self) -> None:
        rel_text = self.release_path.read_text(encoding="utf-8")
        doc = parse_workflow_yaml(rel_text)

        on_cfg = doc["on"]
        self.assertIn("v*", (on_cfg.get("push") or {}).get("tags") or [])
        self.assertIn("workflow_dispatch", on_cfg)
        self.assertIn("published", (on_cfg.get("release") or {}).get("types") or [])

        # Concurrency must be keyed on tag, not raw github.ref
        conc_group = str((doc.get("concurrency") or {}).get("group", ""))
        self.assertIn("inputs.tag", conc_group)
        self.assertIn("github.event.release.tag_name", conc_group)

        jobs = doc["jobs"]
        for expected_job in (
            "validate",
            "build-binaries",
            "build-docker-arch",
            "merge-docker-manifest",
            "draft-release",
            "promote-published-release",
        ):
            self.assertIn(expected_job, jobs, f"Missing release.yml job: {expected_job}")

        # validate must fail-closed on already-published releases BEFORE Docker/attestation jobs run
        val_runs = "\n".join(str(s.get("run", "")) for s in jobs["validate"].get("steps") or [])
        self.assertIn("gh api", val_runs)
        self.assertIn("already published", val_runs)
        self.assertIn("fail-closed", val_runs)
        self.assertIn("pyproject.toml", val_runs)
        self.assertIn("models/catalog.json", val_runs)
        self.assertIn("CHANGELOG.md", val_runs)
        self.assertIn("tools/preflight.py", val_runs)
        self.assertIn("bench/validate_receipts.py", val_runs)
        self.assertIn("unittest discover", val_runs)
        rel_cuda_img = str((doc.get("env") or {}).get("CUDA_DEVEL_IMAGE") or "")
        self.assertRegex(
            rel_cuda_img,
            r"^nvidia/cuda:13\.3\.1-devel-ubuntu24\.04@sha256:[0-9a-f]{64}$",
        )

        # Binary matrix must match all 3 fetch_binaries.py targets & runners
        matrix_entries = ((jobs["build-binaries"].get("strategy") or {}).get("matrix") or {}).get("include") or []
        by_target = {entry["target"]: entry for entry in matrix_entries}
        self.assertEqual(
            set(by_target.keys()),
            {"darwin-arm64", "linux-x86_64-sm120", "linux-aarch64-sm121"},
        )
        self.assertEqual(by_target["darwin-arm64"]["runner"], "macos-26")
        self.assertEqual(by_target["darwin-arm64"]["cpu"], "apple_m1")
        self.assertEqual(by_target["linux-x86_64-sm120"]["runner"], "ubuntu-24.04")
        self.assertEqual(by_target["linux-x86_64-sm120"]["cpu"], "baseline")
        self.assertEqual(by_target["linux-aarch64-sm121"]["runner"], "ubuntu-24.04-arm")

        # Exact tarball naming parity with scripts/fetch_binaries.py
        sample_tag = "v0.2.0"
        sample_sums_lines: list[str] = []
        for idx, tgt in enumerate(("darwin-arm64", "linux-x86_64-sm120", "linux-aarch64-sm121")):
            planned = fetch_binaries(version=sample_tag, target=tgt, dry_run=True)
            expected_name = f"hybridafd-{sample_tag}-{tgt}.tar.gz"
            self.assertEqual(planned["tarball"], expected_name)
            self.assertTrue(planned["checksums_source"].endswith("/SHA256SUMS.txt"))
            self.assertIn(f"hybridafd-${{TAG}}-{tgt}.tar.gz", rel_text)
            sample_sums_lines.append(f"{str(idx) * 64}  {expected_name}")
        parsed = parse_sha256sums("\n".join(sample_sums_lines))
        self.assertEqual(len(parsed), 3)

        # Verify both docker/build-push-action blocks in release.yml pass TENSORFOLD_SHA
        docker_steps = [
            s for s in (jobs["build-docker-arch"].get("steps") or [])
            if str(s.get("uses", "")).startswith("docker/build-push-action@")
        ]
        self.assertEqual(len(docker_steps), 2, "Expected 2 docker/build-push-action steps in build-docker-arch")
        for ds in docker_steps:
            bargs = str((ds.get("with") or {}).get("build-args") or "")
            self.assertIn("TENSORFOLD_SHA=", bargs, f"Step {ds.get('name')!r} missing TENSORFOLD_SHA build-arg")

        # docker/docker-compose.yml must pass TENSORFOLD_SHA via ${TENSORFOLD_SHA:-} and NEVER use :?
        compose_txt = (REPO_ROOT / "docker" / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("TENSORFOLD_SHA", compose_txt)
        self.assertNotIn(":?", compose_txt, "docker/docker-compose.yml must not use :? interpolation (breaks prebuilt up/run/pull)")

        # merge-docker-manifest must wait on build-binaries and must NOT push :latest (held until release: [published])
        merge_needs = set(jobs["merge-docker-manifest"].get("needs") or [])
        self.assertIn("build-binaries", merge_needs)
        merge_runs = "\n".join(str(s.get("run", "")) for s in jobs["merge-docker-manifest"].get("steps") or [])
        self.assertIn(":v${VER}", merge_runs)
        self.assertIn(":${VER}", merge_runs)
        self.assertNotIn('-t "${REPO}:latest"', merge_runs)

        # draft-release must fail closed if build-docker-arch fails, use !cancelled(), and only allow skipped merge on dry_run
        draft_job = jobs["draft-release"]
        draft_needs = set(draft_job.get("needs") or [])
        self.assertTrue(
            {"validate", "build-binaries", "build-docker-arch", "merge-docker-manifest"}.issubset(draft_needs),
            f"draft-release needs must include build-docker-arch (got {draft_needs})",
        )
        draft_if = str(draft_job.get("if", ""))
        self.assertIn("!cancelled()", draft_if)
        self.assertNotIn("always()", draft_if)
        self.assertIn("needs.build-docker-arch.result == 'success'", draft_if)
        self.assertIn("needs.validate.outputs.dry_run == 'true'", draft_if)

        draft_perms = draft_job.get("permissions") or {}
        self.assertEqual(draft_perms.get("contents"), "write")
        self.assertEqual(draft_perms.get("id-token"), "write")
        self.assertEqual(draft_perms.get("attestations"), "write")
        draft_uses = [str(s.get("uses", "")) for s in draft_job.get("steps") or []]
        self.assertTrue(
            any(u.startswith("actions/attest-build-provenance@") for u in draft_uses),
            "draft-release must attach SLSA build provenance attestations",
        )
        draft_runs = "\n".join(str(s.get("run", "")) for s in draft_job.get("steps") or [])
        self.assertIn("--draft", draft_runs)
        self.assertIn("--verify-tag", draft_runs)
        self.assertIn("SHA256SUMS.txt", draft_runs)
        self.assertIn("CHANGELOG.md", draft_runs)

        # promote-published-release must use protected `release` environment, check monotonic SemVer, and smoke-check fetch_binaries.py
        promo_job = jobs["promote-published-release"]
        self.assertEqual(promo_job.get("environment"), "release")
        self.assertIn("github.event_name == 'release'", str(promo_job.get("if", "")))
        self.assertIn("published", str(promo_job.get("if", "")))
        promo_runs = "\n".join(str(s.get("run", "")) for s in promo_job.get("steps") or [])
        self.assertIn("gh release list", promo_runs)
        self.assertIn(":latest", promo_runs)
        self.assertIn("scripts/fetch_binaries.py", promo_runs)
        self.assertIn("--dry-run", promo_runs)

    def test_preflight_empty_pr_diff_stays_in_code_lane(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hybridafd_empty_diff_") as td:
            root = Path(td)
            subprocess.run(["git", "init", "-q"], cwd=str(root), check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=str(root), check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(root), check=True)
            (root / "obsolete.txt").write_text("bye\n", encoding="utf-8")
            subprocess.run(["git", "add", "obsolete.txt"], cwd=str(root), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(root), check=True)
            base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(root), text=True).strip()
            # Deletion-only commit
            subprocess.run(["git", "rm", "-q", "obsolete.txt"], cwd=str(root), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "delete file"], cwd=str(root), check=True)
            # Even if a kernel file exists in the repo, empty ACMR diff must NOT trigger kernel lane
            (root / "metal" / "kernels").mkdir(parents=True)
            (root / "metal" / "kernels" / "dummy.metal").write_text("// ok\n", encoding="utf-8")

            targets = discover_target_files(root, base_ref=base_sha)
            self.assertEqual(targets, [])
            self.assertEqual(detect_lane(targets, root), "code")

            # Non-ASCII filenames must still be discovered (core.quotepath=off -z)
            non_ascii = root / "notes_café.txt"
            non_ascii.write_text("clean note\n", encoding="utf-8")
            subprocess.run(["git", "add", "notes_café.txt"], cwd=str(root), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "add non-ascii file"], cwd=str(root), check=True)
            targets2 = discover_target_files(root, base_ref=base_sha)
            self.assertEqual([p.name for p in targets2], ["notes_café.txt"])

    def test_preflight_profile_lane_passes_catalog_plan_dry_run(self) -> None:
        import json as _json

        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "tools" / "preflight.py"),
                "--lane",
                "profile",
                "--files",
                "models/catalog.json",
                "--skip-tests",
                "--json",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"Profile-lane preflight failed:\n{proc.stdout}\n{proc.stderr}")
        data = _json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        check_map = {c["id"]: c["status"] for c in data["checks"]}
        self.assertEqual(check_map.get("catalog_schema"), "pass")
        self.assertEqual(check_map.get("catalog_plan_dry_run"), "pass")

    def test_build_scripts_bash_syntax_and_portable_cpu_flags(self) -> None:
        required_scripts = [
            REPO_ROOT / "scripts" / "bootstrap.sh",
            REPO_ROOT / "scripts" / "build_mac.sh",
            REPO_ROOT / "scripts" / "build_cuda.sh",
            REPO_ROOT / "scripts" / "build_release.sh",
        ]
        for sp in required_scripts:
            self.assertTrue(sp.is_file(), f"Missing script: {sp}")
        for sp in sorted((REPO_ROOT / "scripts").glob("*.sh")):
            proc = subprocess.run(["bash", "-n", str(sp)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"bash -n failed for {sp.name}:\n{proc.stderr}")

        mac_txt = (REPO_ROOT / "scripts" / "build_mac.sh").read_text(encoding="utf-8")
        self.assertIn("--cpu)", mac_txt)
        self.assertIn("HYBRIDAFD_RELEASE_BUILD", mac_txt)
        self.assertIn('CPU_MODEL="apple_m1"', mac_txt)
        self.assertIn("-Dcpu=${CPU_MODEL}", mac_txt)

        cuda_txt = (REPO_ROOT / "scripts" / "build_cuda.sh").read_text(encoding="utf-8")
        self.assertIn("--cpu)", cuda_txt)
        self.assertIn("HYBRIDAFD_RELEASE_BUILD", cuda_txt)
        self.assertIn('CPU_MODEL="baseline"', cuda_txt)
        self.assertIn("-Dcpu=${CPU_MODEL}", cuda_txt)
        self.assertIn("sm_120a|sm_121a", cuda_txt)
        # Verify unsupported --arch sm_89 is rejected fail-closed
        sm89_res = subprocess.run(
            ["bash", str(REPO_ROOT / "scripts" / "build_cuda.sh"), "--arch", "sm_89"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(sm89_res.returncode, 0, "build_cuda.sh must reject unsupported --arch sm_89")
        self.assertIn("unsupported --arch", sm89_res.stderr)

    def test_preflight_shared_wire_lane_routing_staleness_and_tensorfold_pin(self) -> None:
        # 1. Non-shader shared_wire / kernel_deps files MUST route to kernel lane
        self.assertEqual(
            detect_lane([REPO_ROOT / "third_party" / "TENSORFOLD_PIN"], REPO_ROOT),
            "kernel",
        )
        self.assertEqual(
            detect_lane([REPO_ROOT / "patches" / "0001-tensorfold-afd-core.patch"], REPO_ROOT),
            "kernel",
        )
        self.assertFalse((REPO_ROOT / "patches" / "0002-tensorfold-qwen4-moe-afd.patch").exists())
        self.assertFalse((REPO_ROOT / "patches" / "0099-lab-afd-families.patch").exists())

        # 2. Diff-scoped run touching shared_wire enforces kernel_receipt_staleness even with --lane profile
        res_unwaived = run_preflight(
            lane="profile",
            files=["third_party/TENSORFOLD_PIN"],
            skip_tests=True,
            allow_stale_receipts=False,
            repo_root=REPO_ROOT,
        )
        chk_ids = {c["id"]: c["status"] for c in res_unwaived["checks"]}
        self.assertIn("kernel_receipt_staleness", chk_ids)
        self.assertIn("affected_benchmarks_scope", chk_ids)

        # 3. check_tensorfold_pin passes on live repo and fails closed on invalid/missing/mismatched PIN
        live_pin = check_tensorfold_pin(REPO_ROOT)
        self.assertEqual(live_pin["status"], "pass", live_pin)

        with tempfile.TemporaryDirectory(prefix="hybridafd_pin_test_") as td:
            root = Path(td)
            subprocess.run(["git", "init", "-q"], cwd=str(root), check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=str(root), check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(root), check=True)
            (root / ".gitmodules").write_text('[submodule "third_party/tensorfold"]\n\tpath = third_party/tensorfold\n', encoding="utf-8")
            (root / "third_party").mkdir()
            # Missing TENSORFOLD_PIN while .gitmodules tracks tensorfold -> FAIL
            self.assertEqual(check_tensorfold_pin(root)["status"], "fail")
            # Malformed SHA -> FAIL
            (root / "third_party" / "TENSORFOLD_PIN").write_text("not-a-sha\n", encoding="utf-8")
            self.assertEqual(check_tensorfold_pin(root)["status"], "fail")
            # Valid 40-hex SHA but missing gitlink in HEAD -> FAIL
            (root / "third_party" / "TENSORFOLD_PIN").write_text("a" * 40 + "\n", encoding="utf-8")
            subprocess.run(["git", "add", ".gitmodules", "third_party/TENSORFOLD_PIN"], cwd=str(root), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(root), check=True)
            missing_gl = check_tensorfold_pin(root)
            self.assertEqual(missing_gl["status"], "fail")
            self.assertIn("missing gitlink", missing_gl["message"])

    def test_preflight_detect_lane_test_zig_vs_kernel_and_traversal(self) -> None:
        # Pure-CPU Zig unit tests under tests/ stay in code lane
        self.assertEqual(
            detect_lane([REPO_ROOT / "tests" / "lab" / "test_synthetic_hf_loader.zig"], REPO_ROOT),
            "code",
        )
        # Shared Metal Zig sources, GPU/ObjC++ invariance tests, and traversal paths MUST route to kernel lane
        self.assertEqual(
            detect_lane([REPO_ROOT / "metal" / "common" / "wire.zig"], REPO_ROOT),
            "kernel",
        )
        self.assertEqual(
            detect_lane([REPO_ROOT / "tests" / "test_qwen4_prefill_gemm_invariance.mm"], REPO_ROOT),
            "kernel",
        )
        self.assertEqual(
            detect_lane([REPO_ROOT / "tests" / ".." / "metal" / "foo.zig"], REPO_ROOT),
            "kernel",
        )
        self.assertEqual(
            detect_lane([Path("tests/../metal/foo.zig")], REPO_ROOT),
            "kernel",
        )

    def test_publish_public_roadmap_gate_and_version_decoupling(self) -> None:
        import json

        # Root VERSION and metal/common/version.zig must exist and stay excluded from kernel fingerprints
        ver_file = REPO_ROOT / "VERSION"
        self.assertTrue(ver_file.is_file(), "Missing root VERSION file")
        ver = ver_file.read_text(encoding="utf-8").strip()
        self.assertRegex(ver, r"^\d+\.\d+\.\d+$")

        vz_file = REPO_ROOT / "metal" / "common" / "version.zig"
        self.assertTrue(vz_file.is_file(), "Missing metal/common/version.zig")
        self.assertIn(f'"{ver}"', vz_file.read_text(encoding="utf-8"))

        ab_proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "affected_benchmarks.py"), "--fingerprints", "--json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        fps = json.loads(ab_proc.stdout)
        for qname, qinfo in fps.items():
            files = qinfo.get("files") or {}
            self.assertNotIn("VERSION", files, f"VERSION must not be in {qname} kernel fingerprint")
            self.assertNotIn("metal/common/version.zig", files, f"metal/common/version.zig must not be in {qname} kernel fingerprint")

        pub = REPO_ROOT / "scripts" / "publish_public.sh"
        if pub.is_file():
            ptxt = pub.read_text(encoding="utf-8")
            self.assertIn('"ROADMAP.md"', ptxt)
            self.assertIn('"docs/ROADMAP.md"', ptxt)
            self.assertIn("ROADMAP_LINK_RX", ptxt)
            self.assertIn("qwen4", ptxt)


if __name__ == "__main__":
    unittest.main()
