"""Structured profiling, gtmg timers, and blocstat telemetry.

Imports gem_mojo.profiling directly (Batch 3 Step 2 registers package exports).
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pytest

from gem_mojo.profiling import (
    CANONICAL_STAGES,
    NonFiniteFieldError,
    StageTimer,
    StepProfiler,
    blocstat_summary,
    configure_gem_logger,
    field_snapshot,
)
from gem_mojo.state import DynState


def _busy_wait(seconds: float) -> None:
    deadline = time.perf_counter() + float(seconds)
    while time.perf_counter() < deadline:
        pass


def test_nested_stage_timing_aggregation():
    prof = StepProfiler(nk=4, nj=8, ni=16)
    with prof.stage("DYNSTEP"):
        with prof.stage("RHS"):
            _busy_wait(0.008)
        with prof.stage("RHS"):
            _busy_wait(0.008)
        with StageTimer(prof, "PRE"):
            _busy_wait(0.004)
        with prof.stage("NLI"):
            _busy_wait(0.003)
            with prof.stage("SOL"):
                _busy_wait(0.005)

    dyn = prof.stages["DYNSTEP"]
    rhs = prof.stages["RHS"]
    pre = prof.stages["PRE"]
    nli = prof.stages["NLI"]
    sol = prof.stages["SOL"]

    assert dyn.call_count == 1
    assert rhs.call_count == 2
    assert pre.call_count == 1
    assert nli.call_count == 1
    assert sol.call_count == 1

    assert rhs.inclusive_ms > 0.0
    assert pre.inclusive_ms > 0.0
    assert dyn.inclusive_ms >= rhs.inclusive_ms + pre.inclusive_ms
    assert nli.inclusive_ms >= sol.inclusive_ms
    assert dyn.exclusive_ms <= dyn.inclusive_ms
    assert nli.exclusive_ms <= nli.inclusive_ms
    child_sum = rhs.inclusive_ms + pre.inclusive_ms + nli.inclusive_ms
    assert dyn.exclusive_ms == pytest.approx(dyn.inclusive_ms - child_sum, rel=0.05, abs=0.5)
    assert nli.exclusive_ms == pytest.approx(
        nli.inclusive_ms - sol.inclusive_ms, rel=0.05, abs=0.5
    )


def test_throughput_and_bandwidth_calculation():
    n_cells = 4 * 8 * 16
    nbytes = n_cells * 8 * 3
    prof = StepProfiler(n_cells=n_cells)
    with prof.stage("SOL", n_cells=n_cells, bytes_moved=nbytes):
        _busy_wait(0.01)

    rec = prof.stages["SOL"]
    assert rec.call_count == 1
    assert rec.cells_processed == n_cells
    assert rec.bytes_moved == nbytes
    elapsed_s = rec.inclusive_ms / 1000.0
    assert elapsed_s > 0.0
    assert rec.cells_per_sec == pytest.approx(n_cells / elapsed_s, rel=1e-12)
    assert rec.gb_per_sec == pytest.approx(nbytes / elapsed_s / 1.0e9, rel=1e-12)
    assert rec.cells_per_sec > 0.0
    assert rec.gb_per_sec is not None and rec.gb_per_sec > 0.0


def test_gtmg_start_stop_nested():
    prof = StepProfiler(n_cells=128)
    prof.gtmg_start(10, "DYNSTEP", 1)
    prof.gtmg_start(21, "RHS", 20)
    _busy_wait(0.004)
    prof.gtmg_stop(21)
    prof.gtmg_stop(10)
    assert prof.stages["DYNSTEP"].call_count == 1
    assert prof.stages["RHS"].call_count == 1
    assert prof.stages["DYNSTEP"].inclusive_ms >= prof.stages["RHS"].inclusive_ms


def test_blocstat_finite_moments_match_numpy():
    u = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    snap = field_snapshot("u", u, step=7)
    assert snap.finite
    assert snap.min == 0.0
    assert snap.max == 23.0
    assert snap.mean == pytest.approx(float(np.mean(u)))
    assert snap.std == pytest.approx(float(np.std(u, ddof=0)))
    assert snap.l2 == pytest.approx(float(np.sqrt(np.sum(u * u))))
    assert snap.nan_count == 0
    assert snap.inf_count == 0
    assert snap.min_ijk == (0, 0, 0)
    assert snap.max_ijk == (3, 2, 1)


def test_blocstat_summary_nan_inf_detection():
    t = np.ones((2, 3, 4), dtype=np.float64)
    t[0, 1, 2] = np.nan
    t[1, 0, 3] = np.inf
    u = np.zeros((2, 3, 4), dtype=np.float64)
    state = {"u": u, "t": t}

    flagged = blocstat_summary(state, step=3, raise_on_nonfinite=False)
    assert flagged.has_nonfinite
    assert flagged.fields["t"].nan_count == 1
    assert flagged.fields["t"].inf_count == 1
    assert flagged.fields["t"].finite is False
    assert flagged.fields["u"].finite is True
    assert flagged.fields["u"].nan_count == 0

    with pytest.raises(NonFiniteFieldError, match="non-finite"):
        blocstat_summary(state, step=3, raise_on_nonfinite=True)


def test_blocstat_dynstate_prognostic_fields():
    st = DynState.zeros(nk=3, nj=4, ni=5, tstr=240.0)
    st.u[1, 2, 3] = 1.5
    summary = blocstat_summary(st, step=0)
    for name in ("u", "v", "w", "t", "zd", "s", "sl", "q", "fis0"):
        assert name in summary.fields
        assert summary.fields[name].finite
    assert summary.fields["t"].mean == pytest.approx(240.0)
    assert summary.fields["u"].max == pytest.approx(1.5)
    assert not summary.has_nonfinite


def test_json_and_markdown_export():
    prof = StepProfiler(nk=2, nj=3, ni=4)
    with prof.stage("DYNSTEP"):
        with prof.stage("RHS"):
            _busy_wait(0.003)
        with prof.stage("BAC"):
            _busy_wait(0.002)
    st = DynState.zeros(nk=2, nj=3, ni=4)
    prof.snapshot(st, step=1)

    payload = json.loads(prof.to_json())
    assert payload["n_cells"] == 24
    names = [row["name"] for row in payload["stages"]]
    assert "DYNSTEP" in names
    assert "RHS" in names
    assert "BAC" in names
    rhs = next(row for row in payload["stages"] if row["name"] == "RHS")
    assert rhs["call_count"] == 1
    assert rhs["inclusive_ms"] > 0.0
    assert rhs["cells_per_sec"] > 0.0
    assert payload["snapshots"][0]["fields"]["t"]["mean"] == pytest.approx(240.0)

    md = prof.to_markdown_table()
    assert "| Stage |" in md
    assert "DYNSTEP" in md
    assert "RHS" in md
    assert "BLOCSTAT step 1" in md
    assert "Mean" in md
    for stage in ("DYNSTEP", "RHS", "ADZ", "PRE", "NLI", "SOL", "BAC"):
        assert stage in CANONICAL_STAGES


def test_chrome_trace_export(tmp_path: Path):
    prof = StepProfiler(n_cells=64, process_name="gem_mojo_test")
    with prof.stage("DYNSTEP"):
        with prof.stage("HZD"):
            _busy_wait(0.003)
        with prof.stage("YYG"):
            _busy_wait(0.002)
        with prof.stage("PSADJ"):
            _busy_wait(0.002)

    out = tmp_path / "gem_trace.json"
    written = prof.export_chrome_trace(out)
    assert written == out
    assert out.is_file()

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert "traceEvents" in payload
    events = payload["traceEvents"]
    assert isinstance(events, list) and events
    phases = {ev.get("ph") for ev in events}
    assert "B" in phases and "E" in phases
    names = {ev.get("name") for ev in events if ev.get("ph") in ("B", "E")}
    assert {"DYNSTEP", "HZD", "YYG", "PSADJ"} <= names
    for ev in events:
        assert "pid" in ev and "tid" in ev
        if ev.get("ph") in ("B", "E"):
            assert "ts" in ev
            assert ev["ts"] >= 0.0
            assert ev.get("name")
    meta = [ev for ev in events if ev.get("ph") == "M"]
    assert any(ev.get("name") == "process_name" for ev in meta)


def test_configure_gem_logger_json_lines(tmp_path: Path):
    log_path = tmp_path / "pbs" / "gem.jsonl"
    stream_path = tmp_path / "stderr.txt"
    with stream_path.open("w", encoding="utf-8") as stream:
        logger = configure_gem_logger(
            logging.INFO, json_lines_path=log_path, stream=stream
        )
        logger.info("dynstep complete", extra={"step": 4, "stage": "DYNSTEP"})
        for handler in logger.handlers:
            handler.flush()

    assert log_path.is_file()
    lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln]
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["level"] == "INFO"
    assert record["msg"] == "dynstep complete"
    assert record["step"] == 4
    assert record["stage"] == "DYNSTEP"
    text = stream_path.read_text(encoding="utf-8")
    assert "dynstep complete" in text
    assert "INFO" in text


def test_canonical_stage_aliases():
    prof = StepProfiler(n_cells=8)
    with prof.stage("ADZ_MAIN"):
        _busy_wait(0.002)
    with prof.stage("HZD_main"):
        _busy_wait(0.002)
    assert "ADZ" in prof.stages
    assert "HZD" in prof.stages
    assert prof.stages["ADZ"].call_count == 1
