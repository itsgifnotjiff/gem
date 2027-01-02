"""Unit tests for gem_mojo/scripts/check_sterile.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "check_sterile.py"
_SPEC = importlib.util.spec_from_file_location("check_sterile", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
check_sterile = importlib.util.module_from_spec(_SPEC)
sys.modules["check_sterile"] = check_sterile
_SPEC.loader.exec_module(check_sterile)


def test_clean_report_passes() -> None:
    rules = check_sterile.build_runtime_rules(include_env_identity=False, extra_deny_regex="")
    clean = (
        "# GEM-Mojo full-suite thread-scaling benchmark\n"
        "- Grid: `medium` (nk=40, nj=64, ni=128)\n"
        "- Platform: linux-x86_64\n"
        "- Speedup: 14.25x\n"
    )
    assert check_sterile.scan_text(clean, "bench_report.md", rules) == []


def test_detects_unix_abs_path() -> None:
    rules = check_sterile.build_runtime_rules(include_env_identity=False, extra_deny_regex="")
    findings = check_sterile.scan_text("Repo: /home/alice/src/gem\n", "log.txt", rules)
    assert any(f.rule == "unix_abs_path" for f in findings)


def test_detects_ipv4_and_custom_deny() -> None:
    rules = check_sterile.build_runtime_rules(include_env_identity=False, extra_deny_regex=r"\bcluster99\b")
    text = "endpoint=10.20.30.40\nnode=cluster99\n"
    findings = check_sterile.scan_text(text, "meta.json", rules)
    rule_names = {f.rule for f in findings}
    assert "ipv4_addr" in rule_names
    assert "custom_deny" in rule_names


def test_cli_on_temp_dir(tmp_path: Path) -> None:
    ok_file = tmp_path / "ok.md"
    ok_file.write_text("Platform: linux-x86_64\nStatus: PASS\n", encoding="utf-8")
    assert check_sterile.main(["--no-env-identity", "--paths", str(tmp_path)]) == 0

    bad_file = tmp_path / "bad.md"
    bad_file.write_text("Path: /space/org/project/run\n", encoding="utf-8")
    assert check_sterile.main(["--no-env-identity", "--paths", str(tmp_path)]) == 1
