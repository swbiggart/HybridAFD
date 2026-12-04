# SPDX-License-Identifier: Apache-2.0
"""Unit tests for scripts/fetch_binaries.py (SHA-256 verification & safe extraction)."""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.fetch_binaries import (
    ERR_BINARY_CHECKSUM_EXIT,
    ERR_INVALID_ARGS_EXIT,
    ERR_NETWORK_EXIT,
    fetch_binaries,
    main as fetch_main,
    parse_sha256sums,
    sha256_file,
)


def _make_release_tarball(dst_tar: Path, files: dict[str, bytes]) -> str:
    with tarfile.open(dst_tar, "w:gz") as tf:
        with tempfile.TemporaryDirectory() as src_td:
            for rel, content in files.items():
                fp = Path(src_td) / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(content)
                tf.add(fp, arcname=rel)
    return sha256_file(dst_tar)


class TestFetchBinaries(unittest.TestCase):
    def test_parse_sha256sums_and_verified_local_install(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rel_dir = Path(td) / "dist"
            rel_dir.mkdir()
            build_dir = Path(td) / ".build"
            tar_name = "hybridafd-v0.1.0-darwin-arm64.tar.gz"
            digest = _make_release_tarball(
                rel_dir / tar_name,
                {
                    "bin/hybridafd-mac-worker": b"#!/bin/sh\necho worker\n",
                    "bin/hybridafd-tune-metal": b"#!/bin/sh\necho tune\n",
                    "LICENSE": b"Apache-2.0\n",
                    "NOTICE": b"HybridAFD Notice\n",
                    "THIRD_PARTY_NOTICES.md": b"Third-party notices\n",
                    "licenses/tensorfold/THIRD_PARTY_NOTICES.md": b"TensorFold notices\n",
                    "licenses/tensorfold/LICENSES/MIT.txt": b"MIT\n",
                },
            )
            (rel_dir / "SHA256SUMS.txt").write_text(f"{digest}  {tar_name}\n", encoding="utf-8")
            self.assertEqual(parse_sha256sums(f"{digest}  {tar_name}\n"), {tar_name: digest})

            res = fetch_binaries(
                version="v0.1.0",
                local_dir=str(rel_dir),
                target="darwin-arm64",
                build_dir=build_dir,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["sha256"], digest)
            self.assertEqual(res["installed"], ["bin/hybridafd-mac-worker", "bin/hybridafd-tune-metal"])
            self.assertTrue((build_dir / "bin/hybridafd-mac-worker").is_file())
            self.assertFalse((build_dir / "LICENSE").exists())
            self.assertFalse((build_dir / "NOTICE").exists())
            self.assertFalse((build_dir / "THIRD_PARTY_NOTICES.md").exists())
            self.assertFalse((build_dir / "licenses").exists())

    def test_tampered_tarball_fails_closed_with_err_binary_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rel_dir = Path(td) / "dist"
            rel_dir.mkdir()
            build_dir = Path(td) / ".build"
            tar_name = "hybridafd-v0.1.0-linux-x86_64-sm120.tar.gz"
            _make_release_tarball(rel_dir / tar_name, {"bin/hybridafd-dsv41-server": b"good"})
            bad_digest = hashlib.sha256(b"different").hexdigest()
            (rel_dir / "SHA256SUMS.txt").write_text(f"{bad_digest}  {tar_name}\n", encoding="utf-8")

            res = fetch_binaries(
                version="v0.1.0",
                local_dir=str(rel_dir),
                target="linux-x86_64-sm120",
                build_dir=build_dir,
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["code"], "ERR_BINARY_CHECKSUM")
            self.assertEqual(res["exit_code"], 17)
            self.assertFalse((build_dir / "bin/hybridafd-dsv41-server").exists())

    def test_dry_run_emits_release_urls(self) -> None:
        res = fetch_binaries(
            version="0.1.0",
            target="darwin-arm64",
            dry_run=True,
        )
        self.assertTrue(res["ok"])
        self.assertTrue(res["dry_run"])
        self.assertEqual(
            res["tar_source"],
            "https://github.com/swbiggart/HybridAFD/releases/download/v0.1.0/hybridafd-v0.1.0-darwin-arm64.tar.gz",
        )

    def test_url_base_rejects_http_unless_allow_http_is_passed(self) -> None:
        with self.assertRaises(ValueError):
            fetch_binaries(
                version="v0.1.0",
                url_base="http://mirror.example.org/releases/v0.1.0",
                target="darwin-arm64",
                dry_run=True,
            )

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = fetch_main([
                "--version", "v0.1.0",
                "--url-base", "http://mirror.example.org/releases/v0.1.0",
                "--target", "darwin-arm64",
                "--dry-run", "--json",
            ])
        self.assertEqual(rc, ERR_INVALID_ARGS_EXIT)
        self.assertEqual(json.loads(buf.getvalue())["code"], "ERR_INVALID_ARGS")

        res_ok = fetch_binaries(
            version="v0.1.0",
            url_base="http://mirror.example.org/releases/v0.1.0",
            allow_http=True,
            target="darwin-arm64",
            dry_run=True,
        )
        self.assertTrue(res_ok["ok"])
        self.assertTrue(res_ok["tar_source"].startswith("http://mirror.example.org/releases/v0.1.0/"))

    def test_network_error_returns_err_network_distinct_from_checksum(self) -> None:
        with patch("scripts.fetch_binaries.urlopen", side_effect=urllib.error.URLError("connection refused")):
            res = fetch_binaries(
                version="v0.1.0",
                url_base="https://mirror.example.org/releases/v0.1.0",
                target="darwin-arm64",
                dry_run=False,
            )
        self.assertFalse(res["ok"])
        self.assertEqual(res["code"], "ERR_NETWORK")
        self.assertEqual(res["exit_code"], ERR_NETWORK_EXIT)
        self.assertNotEqual(res["exit_code"], ERR_BINARY_CHECKSUM_EXIT)

        buf = io.StringIO()
        with patch("scripts.fetch_binaries.urlopen", side_effect=urllib.error.URLError("timed out")):
            with redirect_stdout(buf):
                rc = fetch_main([
                    "--version", "v0.1.0",
                    "--url-base", "https://mirror.example.org/releases/v0.1.0",
                    "--target", "darwin-arm64",
                    "--json",
                ])
        self.assertEqual(rc, ERR_NETWORK_EXIT)
        self.assertEqual(json.loads(buf.getvalue())["code"], "ERR_NETWORK")


if __name__ == "__main__":
    unittest.main()
