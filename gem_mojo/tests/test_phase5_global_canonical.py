"""Tests for Phase 5.3 global Yin-Yang & canonical validation suite."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_global_canonical.py"
_SPEC = importlib.util.spec_from_file_location("run_global_canonical", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["run_global_canonical"] = _MOD
_SPEC.loader.exec_module(_MOD)


def test_global_canonical_suite_passes_and_writes_scorecards(tmp_path: Path) -> None:
    payload = _MOD.run_global_canonical(out_dir=tmp_path)
    assert payload["meta"]["overall_passed"] is True
    assert (tmp_path / "scorecard.md").is_file()
    assert (tmp_path / "scorecard.json").is_file()
