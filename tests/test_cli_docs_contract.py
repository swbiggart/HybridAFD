"""Anti-drift contract gate between cli/main.py argparse tree and documentation.

Introspects the real `cli.main.build_parser()` subcommand/flag tree and verifies:
  1. Every public `./hybridafd` subcommand is documented in `AGENTS.md`, `llms.txt`, and `README.md`.
  2. Every `./hybridafd ...` command inside fenced code blocks across `README.md`, `docs/**`,
     `AGENTS.md`, `llms.txt`, and `CONTRIBUTING.md` parses cleanly against `build_parser()`
     after deterministic placeholder substitution.

Runs in <50 ms with stdlib-only Python. Also invoked directly by `tools/preflight.py`.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import re
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cli.main import build_parser  # noqa: E402

REQUIRED_SUBCOMMAND_DOCS = ("AGENTS.md", "llms.txt", "README.md")
DOC_ROOT_FILES = ("README.md", "AGENTS.md", "llms.txt", "CONTRIBUTING.md")

RE_FENCE = re.compile(r"^\s*```")
RE_PLACEHOLDER = re.compile(r"^<[^>]+>$")
RE_OPT_BRACKET = re.compile(r"^\[[^\]]+\]$")


def get_public_subcommands(parser: argparse.ArgumentParser | None = None) -> set[str]:
    """Introspect the real argparse subparsers tree to return all public subcommand names."""
    p = parser if parser is not None else build_parser()
    subcommands: set[str] = set()
    for action in p._actions:
        if isinstance(action, argparse._SubParsersAction) and isinstance(action.choices, dict):
            subcommands.update(str(k) for k in action.choices.keys())
    return subcommands


def discover_doc_markdown_files(repo_root: Path) -> list[Path]:
    """Return all top-level and docs/** Markdown/text docs checked for CLI examples."""
    files: list[Path] = []
    for rel in DOC_ROOT_FILES:
        fp = repo_root / rel
        if fp.is_file():
            files.append(fp)
    docs_dir = repo_root / "docs"
    if docs_dir.is_dir():
        for fp in sorted(docs_dir.rglob("*.md")):
            if fp.is_file():
                files.append(fp)
    return files


def _strip_shell_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def extract_fenced_cli_commands(doc_path: Path) -> list[tuple[int, str]]:
    """Extract all `./hybridafd ...` invocations from fenced code blocks, joining `\\` continuations."""
    lines = doc_path.read_text(encoding="utf-8").splitlines()
    commands: list[tuple[int, str]] = []
    in_fence = False
    buf = ""
    buf_start = 0

    def _flush() -> None:
        nonlocal buf, buf_start
        raw = buf.strip()
        buf = ""
        if not raw:
            return
        # Handle simple `&&` chained commands on one line
        for part in re.split(r"\s*&&\s*", raw):
            seg = part.strip()
            if seg.startswith("./hybridafd") and (len(seg) == len("./hybridafd") or seg[len("./hybridafd")].isspace()):
                commands.append((buf_start, seg))

    for lineno, raw_line in enumerate(lines, 1):
        if RE_FENCE.match(raw_line):
            if in_fence:
                _flush()
            in_fence = not in_fence
            continue
        if not in_fence:
            continue

        cleaned = _strip_shell_comment(raw_line).rstrip()
        if not cleaned.strip():
            _flush()
            continue

        if not buf:
            buf_start = lineno
        if cleaned.endswith("\\"):
            buf += cleaned[:-1].rstrip() + " "
        else:
            buf += cleaned
            _flush()

    if in_fence:
        _flush()
    return commands


def substitute_cli_placeholders(tokens: list[str]) -> list[str]:
    """Replace documentation placeholder tokens like `<slug>`, `<GiB>`, `[RECEIPT_JSON]` cleanly."""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "...":
            i += 1
            continue
        if RE_OPT_BRACKET.match(tok):
            inner = tok[1:-1].strip()
            if inner.startswith("--"):
                out.append(inner.split()[0])
            else:
                out.append("benchmarks/receipts/placeholder.json")
            i += 1
            continue
        if RE_PLACEHOLDER.match(tok):
            inner = tok[1:-1].strip().lower()
            prev = out[-1] if out else ""
            if any(k in inner for k in ("gib", "gbps", "float")):
                out.append("32")
            elif any(k in inner for k in ("int", "gpus", "warmup", "iters")):
                out.append("2")
            elif "|" in inner:
                out.append(inner.split("|", 1)[0])
            elif "user@" in inner or "host" in inner:
                out.append("user@rtx-host.example")
            elif "slug" in inner or "model" in inner or prev == "--model":
                out.append("qwen35-122b-q8")
            elif "ref" in inner:
                out.append("main")
            else:
                out.append("placeholder.json")
            i += 1
            continue
        if "|" in tok and not tok.startswith("-"):
            out.append(tok.split("|", 1)[0])
            i += 1
            continue
        if "<" in tok and ">" in tok:
            out.append(re.sub(r"<[^>]+>", "placeholder", tok))
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def dry_run_parse_cli_command(cmd: str, parser: argparse.ArgumentParser | None = None) -> str | None:
    """Parse one `./hybridafd ...` command string against `build_parser()`. Returns error or None."""
    try:
        tokens = shlex.split(cmd)
    except ValueError as exc:
        return f"shell tokenization error: {exc}"
    if not tokens or tokens[0] != "./hybridafd":
        return None
    argv = substitute_cli_placeholders(tokens[1:])
    p = parser if parser is not None else build_parser()
    err_buf = io.StringIO()
    out_buf = io.StringIO()
    try:
        with contextlib.redirect_stderr(err_buf), contextlib.redirect_stdout(out_buf):
            p.parse_args(argv)
        return None
    except SystemExit as exc:
        if exc.code == 0:
            return None
        msg = err_buf.getvalue().strip().splitlines()
        detail = msg[-1] if msg else f"exit code {exc.code}"
        return f"{detail} (argv={argv})"


def verify_cli_docs_contract(repo_root: Path = REPO_ROOT) -> list[str]:
    """Verify CLI subcommand coverage and dry-run parse all fenced `./hybridafd` doc examples."""
    violations: list[str] = []
    parser = build_parser()
    subcommands = get_public_subcommands(parser)
    if not subcommands:
        return ["cli.main.build_parser() exposed zero subcommands."]

    # 1. Every public subcommand must be documented in README.md (and in AGENTS.md / llms.txt when present)
    for rel_doc in REQUIRED_SUBCOMMAND_DOCS:
        doc_path = repo_root / rel_doc
        if not doc_path.is_file():
            if rel_doc == "README.md":
                violations.append(f"Missing required CLI documentation file: {rel_doc}")
            continue
        text = doc_path.read_text(encoding="utf-8")
        for sub in sorted(subcommands):
            pat = re.compile(rf"(?:\./hybridafd\s+{re.escape(sub)}\b|`{re.escape(sub)}`)")
            if not pat.search(text):
                violations.append(
                    f"{rel_doc}: public CLI subcommand `{sub}` is not documented."
                )

    # 2. Every fenced `./hybridafd ...` example across all docs must parse cleanly
    for doc_path in discover_doc_markdown_files(repo_root):
        try:
            rel = doc_path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            rel = str(doc_path)
        for lineno, cmd in extract_fenced_cli_commands(doc_path):
            err = dry_run_parse_cli_command(cmd, parser=parser)
            if err is not None:
                violations.append(f"{rel}:{lineno}: invalid CLI command `{cmd}` -> {err}")

    return violations


class TestCliDocsContract(unittest.TestCase):
    """Prevent CLI <-> documentation drift for subcommands and flags."""

    def test_all_public_subcommands_documented_and_all_doc_examples_parse(self) -> None:
        subcommands = get_public_subcommands()
        self.assertGreaterEqual(len(subcommands), 6, f"Expected >= 6 subcommands, got {sorted(subcommands)}")
        violations = verify_cli_docs_contract(REPO_ROOT)
        self.assertEqual(violations, [], "\n".join(violations))

    def test_contract_catches_invalid_flag_and_missing_subcommand_doc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in REQUIRED_SUBCOMMAND_DOCS:
                (root / name).write_text(
                    "```bash\n./hybridafd plan --json\n```\n",
                    encoding="utf-8",
                )
            (root / "README.md").write_text(
                "```bash\n"
                "./hybridafd plan --nonexistent-flag-xyz\n"
                "./hybridafd start --config hybridafd.toml\n"
                "```\n",
                encoding="utf-8",
            )
            violations = verify_cli_docs_contract(root)
            self.assertTrue(any("--nonexistent-flag-xyz" in v for v in violations), violations)
            self.assertTrue(any("./hybridafd start" in v for v in violations), violations)
            self.assertTrue(any("not documented" in v for v in violations), violations)


if __name__ == "__main__":
    unittest.main()
