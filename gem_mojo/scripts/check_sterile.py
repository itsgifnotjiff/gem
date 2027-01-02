#!/usr/bin/env python3
"""Pre-push sterility scanner for GEM-Mojo code and published reports.

Scans specified files/directories and/or git diff hunks for accidental leakage of:
- Local absolute filesystem paths (/home/..., /fs/..., /space/..., /ssm/..., C:\\Users\\...)
- IPv4 and IPv6 addresses
- Internal hostnames / FQDN patterns
- Runtime username ($USER) and hostname ($HOSTNAME), read dynamically at scan time
- Optional site-specific patterns provided via STERILE_DENY_REGEX (never hardcoded here)

Zero third-party dependencies (Python 3.10+ stdlib only).
"""

from __future__ import annotations

import argparse
import os
import re
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

# Built-in generic rules (intentionally free of any site-specific names).
BUILTIN_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "unix_abs_path",
        re.compile(
            r"(?<![A-Za-z0-9_])/(?:home|users|fs|space|ssm|gpfs|scratch|lustre|work)/[A-Za-z0-9._/@-]+",
            re.IGNORECASE,
        ),
    ),
    (
        "win_user_path",
        re.compile(r"[A-Za-z]:\\(?:Users|Documents and Settings)\\[^\s\"'`]+", re.IGNORECASE),
    ),
    (
        "ipv4_addr",
        re.compile(
            r"(?<![0-9.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![0-9.])"
        ),
    ),
    (
        "ipv6_addr",
        re.compile(r"(?<![0-9a-fA-F:])(?:[0-9a-fA-F]{1,4}:){3,7}[0-9a-fA-F]{1,4}(?![0-9a-fA-F:])"),
    ),
    (
        "internal_fqdn",
        re.compile(
            r"\b[a-z0-9][a-z0-9-]{1,62}\.(?:internal|local|lan|corp|intranet|science\.[a-z0-9.-]+)\b",
            re.IGNORECASE,
        ),
    ),
)

# Binary / non-text extensions skipped during directory traversal.
SKIP_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".so",
        ".o",
        ".a",
        ".pyc",
        ".pyo",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".pdf",
        ".npz",
        ".npy",
        ".bin",
        ".gz",
        ".tar",
        ".zip",
        ".whl",
    }
)

SKIP_DIRS: frozenset[str] = frozenset({".git", ".pixi", "__pycache__", ".pytest_cache", "build"})


@dataclass(frozen=True)
class Finding:
    source: str
    line_no: int
    rule: str
    excerpt: str


def build_runtime_rules(
    include_env_identity: bool = True,
    extra_deny_regex: str | None = None,
) -> list[tuple[str, re.Pattern[str]]]:
    """Build the full rule list, optionally adding dynamic runtime USER/HOSTNAME checks."""
    rules: list[tuple[str, re.Pattern[str]]] = list(BUILTIN_RULES)

    if include_env_identity:
        user = os.environ.get("USER") or os.environ.get("USERNAME") or ""
        if len(user) >= 3 and user.lower() not in {"root", "user", "runner", "admin"}:
            rules.append(("runtime_user", re.compile(rf"(?<![A-Za-z0-9_]){re.escape(user)}(?![A-Za-z0-9_])")))

        raw_hosts = {
            os.environ.get("HOSTNAME", "").strip(),
            socket.gethostname().strip(),
        }
        for host in sorted(h for h in raw_hosts if h):
            short = host.split(".")[0]
            for token in {host, short}:
                if len(token) >= 4 and token.lower() not in {"localhost", "linux", "runner"}:
                    rules.append(
                        (
                            "runtime_host",
                            re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(token)}(?![A-Za-z0-9_-])", re.IGNORECASE),
                        )
                    )

    deny_expr = extra_deny_regex if extra_deny_regex is not None else os.environ.get("STERILE_DENY_REGEX", "").strip()
    if deny_expr:
        rules.append(("custom_deny", re.compile(deny_expr, re.IGNORECASE)))

    return rules


def scan_text(
    text: str,
    source: str,
    rules: Sequence[tuple[str, re.Pattern[str]]],
) -> list[Finding]:
    """Scan lines of text against all sterility rules."""
    findings: list[Finding] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if "sterile-ignore" in line:
            continue
        for rule_name, pattern in rules:
            m = pattern.search(line)
            if m is not None:
                # Redact matched token in the printed excerpt so logs themselves stay sterile.
                redacted = f"<{rule_name}:len={len(m.group(0))}>"
                findings.append(Finding(source=source, line_no=line_no, rule=rule_name, excerpt=redacted))
    return findings


def iter_files(paths: Iterable[Path]) -> Iterable[Path]:
    for root in paths:
        if not root.exists():
            continue
        if root.is_file():
            if root.suffix.lower() not in SKIP_EXTENSIONS:
                yield root
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                if fpath.suffix.lower() not in SKIP_EXTENSIONS:
                    yield fpath


def scan_paths(paths: Sequence[Path], rules: Sequence[tuple[str, re.Pattern[str]]]) -> list[Finding]:
    findings: list[Finding] = []
    for fpath in iter_files(paths):
        # Skip self (contains regex definitions mentioning path prefixes).
        if fpath.name == "check_sterile.py" or fpath.name == "test_check_sterile.py":
            continue
        try:
            text = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        findings.extend(scan_text(text, fpath.as_posix(), rules))
    return findings


def scan_git_diff(repo_root: Path, base_ref: str | None, rules: Sequence[tuple[str, re.Pattern[str]]]) -> list[Finding]:
    """Scan added lines in git diff (staged + unstaged, or against base_ref)."""
    cmd = ["git", "-C", str(repo_root), "diff", "--unified=0"]
    if base_ref:
        cmd.append(base_ref)
    else:
        cmd.append("HEAD")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return []

    findings: list[Finding] = []
    current_file = "<git-diff>"
    line_no = 0
    for raw_line in proc.stdout.splitlines():
        if raw_line.startswith("+++ b/"):
            current_file = raw_line[6:]
            continue
        if raw_line.startswith("@@ "):
            m = re.search(r"\+(\d+)", raw_line)
            line_no = int(m.group(1)) - 1 if m else 0
            continue
        if raw_line.startswith("+") and not raw_line.startswith("+++"):
            line_no += 1
            if Path(current_file).name in {"check_sterile.py", "test_check_sterile.py"}:
                continue
            added = raw_line[1:]
            for f in scan_text(added, current_file, rules):
                findings.append(Finding(source=current_file, line_no=line_no, rule=f.rule, excerpt=f.excerpt))
    return findings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify files and reports contain no internal paths, hosts, or IPs.")
    parser.add_argument("--paths", nargs="*", type=Path, default=[], help="files or directories to scan")
    parser.add_argument("--git-diff", action="store_true", help="scan added lines in git diff")
    parser.add_argument("--base-ref", default=None, help="optional git base ref for --git-diff (default: HEAD)")
    parser.add_argument(
        "--no-env-identity",
        action="store_true",
        help="disable dynamic runtime USER/HOSTNAME checks (for hermetic unit tests)",
    )
    parser.add_argument("--deny-regex", default=None, help="optional extra regex (overrides STERILE_DENY_REGEX)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rules = build_runtime_rules(
        include_env_identity=not args.no_env_identity,
        extra_deny_regex=args.deny_regex,
    )

    findings: list[Finding] = []
    if args.paths:
        findings.extend(scan_paths(args.paths, rules))
    if args.git_diff:
        repo_root = Path(__file__).resolve().parents[2]
        findings.extend(scan_git_diff(repo_root, args.base_ref, rules))

    if findings:
        print(f"STERILE CHECK FAILED: {len(findings)} finding(s):", file=sys.stderr)
        for f in findings:
            print(f"  - {f.source}:{f.line_no} [{f.rule}] {f.excerpt}", file=sys.stderr)
        return 1

    print("STERILE CHECK PASSED: 0 findings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
