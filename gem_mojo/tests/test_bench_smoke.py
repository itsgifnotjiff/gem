"""Smoke test for the Phase 1-6 HPC thread-scaling benchmark suite.

Imports `scripts/bench_full_suite.py` directly so this gate does not depend on
Batch 3 Step 2 Pixi task registration (`bench-full` / `hpc-validate`).
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType

GEM_MOJO = Path(__file__).resolve().parents[1]
REPO = GEM_MOJO.parent
BENCH_PATH = GEM_MOJO / "scripts" / "bench_full_suite.py"

for _path in (str(GEM_MOJO / "src"), str(REPO / "validation"), str(GEM_MOJO / "scripts")):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _load_bench() -> ModuleType:
    spec = importlib.util.spec_from_file_location("bench_full_suite", BENCH_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load benchmark script from {BENCH_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _assert_positive_finite(value: object, label: str) -> None:
    number = float(value)  # type: ignore[arg-type]
    assert math.isfinite(number), f"{label} is not finite: {value}"
    assert number > 0.0, f"{label} is not positive: {value}"


def test_bench_full_suite_smoke_writes_scoreboard(tmp_path: Path) -> None:
    bench = _load_bench()
    rc = bench.main(["--grid", "small", "--iters", "1", "--out", str(tmp_path)])
    assert rc == 0

    report = tmp_path / "bench_report.md"
    results = tmp_path / "bench_results.json"
    assert report.is_file(), "bench_report.md was not generated"
    assert results.is_file(), "bench_results.json was not generated"

    markdown = report.read_text(encoding="utf-8")
    payload = json.loads(results.read_text(encoding="utf-8"))
    assert "GEM-Mojo full-suite thread-scaling benchmark" in markdown
    assert payload["meta"]["grid"] == "small"
    assert payload["meta"]["iters"] == 1
    assert payload["meta"]["threads"] == [1, 4, 8, 16, 32]

    rows = payload["results"]
    expected = set(bench.KERNEL_NAMES)
    seen = {row["kernel"] for row in rows}
    assert seen == expected
    assert len(rows) == len(expected) * 5

    for row in rows:
        kernel = row["kernel"]
        _assert_positive_finite(row["ms"], f"{kernel} ms")
        _assert_positive_finite(row["mcells_per_s"], f"{kernel} Mcells/s")
        _assert_positive_finite(row["numpy_ms"], f"{kernel} numpy_ms")
        _assert_positive_finite(row["speedup_vs_numpy"], f"{kernel} speedup")
        assert f"`{kernel}`" in markdown
