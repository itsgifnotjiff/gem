"""GEM-grade structured profiling, ``gtmg`` timers, and ``blocstat`` telemetry.

Matches the Fortran instrumentation in ``gtmg.F90`` (nested wall-clock
timers with call counts) and ``statfld.F90`` / ``blocstat.F90`` (float64
min, max, mean, population std). Adds L2 norms, NaN/Inf flags, throughput,
and Chrome Trace / Perfetto export for the Mojo driver.

Zero global singletons: construct an explicit ``StepProfiler`` and pass it
into ``StageTimer``. Sibling modules import this file directly; package
``__init__.py`` registration is deferred to Batch 3 Step 2.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

import numpy as np

CANONICAL_STAGES: tuple[str, ...] = (
    "DYNSTEP",
    "RHS",
    "ADZ",
    "PRE",
    "NLI",
    "SOL",
    "BAC",
    "HZD",
    "YYG",
    "PSADJ",
    "PHY_BUS",
    "MACH_BUS",
)

# Fortran gtmg timer ids / parents from dynstep.F90, tstpdyn.F90, hzd_main.F90.
GTMG_IDS: dict[str, tuple[int, int]] = {
    "DYNSTEP": (10, 1),
    "TSTPDYN": (20, 10),
    "RHS": (21, 20),
    "ADZ": (22, 20),
    "PRE": (23, 20),
    "NLI": (24, 20),
    "SOL": (25, 20),
    "BAC": (26, 20),
    "PSADJ": (32, 10),
    "HZD": (60, 1),
    "YYG": (70, 1),
    "PHY_BUS": (80, 1),
    "MACH_BUS": (81, 1),
    "BLOCSTAT": (99, 1),
}

_STAGE_ALIASES: dict[str, str] = {
    "ADZ_MAIN": "ADZ",
    "HZD_MAIN": "HZD",
    "HZD_MOMENTUM": "HZD",
    "YYG_EXCHANGE": "YYG",
    "YYG_BLEND": "YYG",
    "PSADJ_INIT": "PSADJ",
    "PSADJ_HLT": "PSADJ",
    "PHY": "PHY_BUS",
    "MACH": "MACH_BUS",
}

PROGNOSTIC_FIELDS: tuple[str, ...] = (
    "u",
    "v",
    "w",
    "t",
    "zd",
    "s",
    "sl",
    "q",
    "fis0",
)

_BYTES_PER_GB = 1.0e9
_NS_PER_MS = 1.0e6
_NS_PER_US = 1.0e3
_LOGGER_NAME = "gem_mojo"


class NonFiniteFieldError(ValueError):
    """Raised when a prognostic field contains NaN or Inf values."""


def normalize_stage_name(name: str) -> str:
    key = str(name).strip().upper()
    return _STAGE_ALIASES.get(key, key)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, set):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj)!r} is not JSON serializable")


def _finite_or_none(value: float) -> Optional[float]:
    x = float(value)
    if math.isfinite(x):
        return x
    return None


def _c64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _is_array_like(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return True
    if isinstance(value, (str, bytes, Mapping)):
        return False
    return hasattr(value, "__array__") or (
        isinstance(value, Sequence) and not isinstance(value, (str, bytes))
    )


def _as_field_map(state: Any) -> dict[str, np.ndarray]:
    """Accept a dict, DynState, FISLPState, or any object with prognostic attrs."""
    if isinstance(state, Mapping):
        out: dict[str, np.ndarray] = {}
        for key, value in state.items():
            if key == "tracers" and isinstance(value, Mapping):
                for tname, tval in value.items():
                    out[f"TR/{tname}"] = _c64(tval)
                continue
            if _is_array_like(value):
                out[str(key)] = _c64(value)
        return out

    out = {}
    for name in PROGNOSTIC_FIELDS:
        if hasattr(state, name):
            out[name] = _c64(getattr(state, name))
    tracers = getattr(state, "tracers", None)
    if isinstance(tracers, Mapping):
        for tname, tval in tracers.items():
            out[f"TR/{tname}"] = _c64(tval)
    if not out:
        raise TypeError(
            "state_dict must be a mapping of field arrays or an object with "
            "prognostic attributes (u, v, w, t, zd, s, sl, q, fis0)"
        )
    return out


def _unravel_c(index: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    return tuple(int(i) for i in np.unravel_index(int(index), shape))


def _ijk_from_c_index(c_index: tuple[int, ...], ndim: int) -> tuple[int, int, int]:
    """Map C-order (k, j, i) / (j, i) / (i,) indices to GEM-style (i, j, k)."""
    if ndim >= 3:
        k, j, i = c_index[-3], c_index[-2], c_index[-1]
        return int(i), int(j), int(k)
    if ndim == 2:
        j, i = c_index[-2], c_index[-1]
        return int(i), int(j), 0
    if ndim == 1:
        return int(c_index[-1]), 0, 0
    return 0, 0, 0


@dataclass(frozen=True)
class FieldSnapshot:
    """Float64 blocstat / statfld diagnostics for one prognostic field."""

    name: str
    step: int
    shape: tuple[int, ...]
    n_total: int
    n_finite: int
    min: float
    max: float
    mean: float
    std: float
    l2: float
    nan_count: int
    inf_count: int
    min_ijk: tuple[int, int, int]
    max_ijk: tuple[int, int, int]
    finite: bool

    @property
    def nonfinite_count(self) -> int:
        return int(self.nan_count) + int(self.inf_count)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["shape"] = list(self.shape)
        payload["min_ijk"] = list(self.min_ijk)
        payload["max_ijk"] = list(self.max_ijk)
        for key in ("min", "max", "mean", "std", "l2"):
            payload[key] = _finite_or_none(payload[key])
        return payload


@dataclass
class BlocstatSummary:
    """Per-step collection of ``FieldSnapshot`` records (GEM ``blocstat``)."""

    step: int
    fields: dict[str, FieldSnapshot]
    has_nonfinite: bool
    timestamp_utc: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "has_nonfinite": bool(self.has_nonfinite),
            "timestamp_utc": self.timestamp_utc,
            "fields": {name: snap.to_dict() for name, snap in self.fields.items()},
        }

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(
            self.to_dict(), indent=indent, default=_json_default, allow_nan=False
        )

    def to_markdown_table(self) -> str:
        header = (
            "| Field | Min | Max | Mean | Std | L2 | NaN | Inf | Finite |\n"
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
        )
        rows = [header]
        for name, snap in self.fields.items():
            rows.append(
                "| {name} | {mn} | {mx} | {mean} | {std} | {l2} | {nan} | {inf} | {ok} |".format(
                    name=name,
                    mn=_fmt_sci(snap.min),
                    mx=_fmt_sci(snap.max),
                    mean=_fmt_sci(snap.mean),
                    std=_fmt_sci(snap.std),
                    l2=_fmt_sci(snap.l2),
                    nan=snap.nan_count,
                    inf=snap.inf_count,
                    ok="yes" if snap.finite else "NO",
                )
            )
        title = f"### BLOCSTAT step {self.step}"
        flag = "non-finite values detected" if self.has_nonfinite else "all fields finite"
        return f"{title}\n\n_{flag}_\n\n" + "\n".join(rows) + "\n"


def _fmt_sci(value: float) -> str:
    if not math.isfinite(float(value)):
        return "nan" if math.isnan(float(value)) else ("+inf" if value > 0 else "-inf")
    return f"{float(value):.6e}"


def field_snapshot(name: str, values: Any, step: int = 0) -> FieldSnapshot:
    """Compute GEM ``statfld`` moments plus L2 and NaN/Inf counts in float64."""
    arr = _c64(values)
    flat = arr.reshape(-1)
    n_total = int(flat.size)
    nan_mask = np.isnan(flat)
    inf_mask = np.isinf(flat)
    nan_count = int(nan_mask.sum())
    inf_count = int(inf_mask.sum())
    finite_mask = np.isfinite(flat)
    n_finite = int(finite_mask.sum())
    finite_ok = nan_count == 0 and inf_count == 0

    if n_finite == 0:
        nan = float("nan")
        return FieldSnapshot(
            name=str(name),
            step=int(step),
            shape=tuple(int(s) for s in arr.shape),
            n_total=n_total,
            n_finite=0,
            min=nan,
            max=nan,
            mean=nan,
            std=nan,
            l2=nan,
            nan_count=nan_count,
            inf_count=inf_count,
            min_ijk=(0, 0, 0),
            max_ijk=(0, 0, 0),
            finite=False,
        )

    finite_vals = flat[finite_mask]
    # Population moments matching statfld.F90 (divide by npt, ddof=0).
    mean = float(np.mean(finite_vals, dtype=np.float64))
    # Two-pass std avoids catastrophic cancellation on large atmospheric offsets.
    centered = finite_vals - mean
    var = float(np.dot(centered, centered) / float(n_finite))
    std = float(math.sqrt(max(0.0, var)))
    l2 = float(math.sqrt(float(np.dot(finite_vals, finite_vals))))

    finite_for_minmax = np.where(finite_mask, flat, np.nan)
    imin = int(np.nanargmin(finite_for_minmax))
    imax = int(np.nanargmax(finite_for_minmax))
    min_c = _unravel_c(imin, arr.shape)
    max_c = _unravel_c(imax, arr.shape)
    return FieldSnapshot(
        name=str(name),
        step=int(step),
        shape=tuple(int(s) for s in arr.shape),
        n_total=n_total,
        n_finite=n_finite,
        min=float(flat[imin]),
        max=float(flat[imax]),
        mean=mean,
        std=std,
        l2=l2,
        nan_count=nan_count,
        inf_count=inf_count,
        min_ijk=_ijk_from_c_index(min_c, arr.ndim),
        max_ijk=_ijk_from_c_index(max_c, arr.ndim),
        finite=finite_ok,
    )


def blocstat_summary(
    state_dict: Any,
    step: int,
    *,
    raise_on_nonfinite: bool = True,
    fields: Optional[Iterable[str]] = None,
) -> BlocstatSummary:
    """GEM ``blocstat`` analogue: min/max/mean/std/L2/NaN for every field.

    Statistics accumulate in float64. Non-finite values are always counted
    and flagged on the returned summary; ``raise_on_nonfinite`` (default)
    raises ``NonFiniteFieldError`` after the scan so a forecast can abort.
    """
    field_map = _as_field_map(state_dict)
    if fields is not None:
        wanted = [str(name) for name in fields]
        missing = [name for name in wanted if name not in field_map]
        if missing:
            raise KeyError(f"blocstat fields not present: {missing}")
        field_map = {name: field_map[name] for name in wanted}

    snapshots: dict[str, FieldSnapshot] = {}
    bad: list[str] = []
    for name, arr in field_map.items():
        snap = field_snapshot(name, arr, step=int(step))
        snapshots[name] = snap
        if not snap.finite:
            bad.append(
                f"{name}(nan={snap.nan_count}, inf={snap.inf_count}, shape={snap.shape})"
            )

    summary = BlocstatSummary(
        step=int(step),
        fields=snapshots,
        has_nonfinite=bool(bad),
    )
    if bad and raise_on_nonfinite:
        raise NonFiniteFieldError(
            f"non-finite prognostic values at step {int(step)}: " + ", ".join(bad)
        )
    return summary


@dataclass
class StageRecord:
    """Aggregated ``gtmg`` timer for one named stage."""

    name: str
    call_count: int = 0
    inclusive_ns: int = 0
    exclusive_ns: int = 0
    cells_processed: int = 0
    bytes_moved: int = 0
    last_n_cells: int = 0
    last_bytes_moved: int = 0

    @property
    def inclusive_ms(self) -> float:
        return float(self.inclusive_ns) / _NS_PER_MS

    @property
    def exclusive_ms(self) -> float:
        return float(self.exclusive_ns) / _NS_PER_MS

    @property
    def cells_per_sec(self) -> float:
        elapsed_s = float(self.inclusive_ns) * 1.0e-9
        if elapsed_s <= 0.0:
            return float("inf") if self.cells_processed > 0 else 0.0
        return float(self.cells_processed) / elapsed_s

    @property
    def gb_per_sec(self) -> Optional[float]:
        if self.bytes_moved <= 0:
            return None
        elapsed_s = float(self.inclusive_ns) * 1.0e-9
        if elapsed_s <= 0.0:
            return float("inf")
        return float(self.bytes_moved) / elapsed_s / _BYTES_PER_GB

    def to_dict(self) -> dict[str, Any]:
        gbps = self.gb_per_sec
        cps = self.cells_per_sec
        return {
            "name": self.name,
            "call_count": int(self.call_count),
            "inclusive_ms": float(self.inclusive_ms),
            "exclusive_ms": float(self.exclusive_ms),
            "cells_processed": int(self.cells_processed),
            "bytes_moved": int(self.bytes_moved),
            "cells_per_sec": None if not math.isfinite(cps) else float(cps),
            "gb_per_sec": None if gbps is None or not math.isfinite(gbps) else float(gbps),
            "gtmg_id": GTMG_IDS.get(self.name, (None, None))[0],
            "gtmg_parent": GTMG_IDS.get(self.name, (None, None))[1],
        }


@dataclass
class _StageFrame:
    name: str
    t0_ns: int
    n_cells: int
    bytes_moved: int
    children_inclusive_ns: int = 0
    call_index: int = 0


class StepProfiler:
    """Nested stage profiler matching GEM ``gtmg_start`` / ``gtmg_stop``.

    Records inclusive and exclusive wall-clock latency, call counts,
    cells/sec throughput, optional bytes-moved GB/s, blocstat snapshots,
    and Chrome Trace events.
    """

    def __init__(
        self,
        *,
        nk: Optional[int] = None,
        nj: Optional[int] = None,
        ni: Optional[int] = None,
        n_cells: Optional[int] = None,
        pid: int = 1,
        tid: int = 1,
        process_name: str = "gem_mojo",
        thread_name: str = "main",
    ) -> None:
        self.nk = None if nk is None else int(nk)
        self.nj = None if nj is None else int(nj)
        self.ni = None if ni is None else int(ni)
        if n_cells is not None:
            self.n_cells = int(n_cells)
        elif self.nk is not None and self.nj is not None and self.ni is not None:
            self.n_cells = int(self.nk) * int(self.nj) * int(self.ni)
        else:
            self.n_cells = 0
        self.pid = int(pid)
        self.tid = int(tid)
        self.process_name = str(process_name)
        self.thread_name = str(thread_name)
        self.stages: dict[str, StageRecord] = {}
        self.snapshots: list[BlocstatSummary] = []
        self._stack: list[_StageFrame] = []
        self._gtmg_open: dict[int, str] = {}
        self._events: list[dict[str, Any]] = []
        self._t0_ns = time.perf_counter_ns()
        self._started_utc = _utc_now_iso()

    def _default_n_cells(self, n_cells: Optional[int]) -> int:
        if n_cells is not None:
            return int(n_cells)
        return int(self.n_cells)

    def stage(
        self,
        name: str,
        *,
        n_cells: Optional[int] = None,
        bytes_moved: Optional[int] = None,
    ) -> "StageTimer":
        return StageTimer(
            self,
            name,
            n_cells=n_cells,
            bytes_moved=bytes_moved,
        )

    def _enter_stage(
        self,
        name: str,
        *,
        n_cells: Optional[int],
        bytes_moved: Optional[int],
    ) -> _StageFrame:
        stage = normalize_stage_name(name)
        rec = self.stages.get(stage)
        if rec is None:
            rec = StageRecord(name=stage)
            self.stages[stage] = rec
        rec.call_count += 1
        cells = self._default_n_cells(n_cells)
        nbytes = 0 if bytes_moved is None else int(bytes_moved)
        rec.cells_processed += cells
        rec.bytes_moved += nbytes
        rec.last_n_cells = cells
        rec.last_bytes_moved = nbytes
        frame = _StageFrame(
            name=stage,
            t0_ns=time.perf_counter_ns(),
            n_cells=cells,
            bytes_moved=nbytes,
            call_index=rec.call_count,
        )
        self._stack.append(frame)
        self._events.append(
            {
                "name": stage,
                "cat": "gem.stage",
                "ph": "B",
                "ts": self._rel_us(frame.t0_ns),
                "pid": self.pid,
                "tid": self.tid,
                "args": {
                    "call": rec.call_count,
                    "n_cells": cells,
                    "bytes_moved": nbytes,
                    "gtmg_id": GTMG_IDS.get(stage, (None, None))[0],
                },
            }
        )
        return frame

    def _exit_stage(self, frame: _StageFrame) -> StageRecord:
        t1_ns = time.perf_counter_ns()
        if not self._stack or self._stack[-1] is not frame:
            # Recover from mismatched exits without dropping the measurement.
            if frame in self._stack:
                while self._stack and self._stack[-1] is not frame:
                    self._stack.pop()
            if self._stack and self._stack[-1] is frame:
                self._stack.pop()
        else:
            self._stack.pop()

        elapsed_ns = max(0, t1_ns - frame.t0_ns)
        exclusive_ns = max(0, elapsed_ns - frame.children_inclusive_ns)
        rec = self.stages[frame.name]
        rec.inclusive_ns += elapsed_ns
        rec.exclusive_ns += exclusive_ns
        if self._stack:
            self._stack[-1].children_inclusive_ns += elapsed_ns

        cells_per_sec = (
            float(frame.n_cells) / (float(elapsed_ns) * 1.0e-9) if elapsed_ns > 0 else 0.0
        )
        gb_per_sec = None
        if frame.bytes_moved > 0 and elapsed_ns > 0:
            gb_per_sec = float(frame.bytes_moved) / (float(elapsed_ns) * 1.0e-9) / _BYTES_PER_GB
        self._events.append(
            {
                "name": frame.name,
                "cat": "gem.stage",
                "ph": "E",
                "ts": self._rel_us(t1_ns),
                "pid": self.pid,
                "tid": self.tid,
                "args": {
                    "call": frame.call_index,
                    "inclusive_ms": float(elapsed_ns) / _NS_PER_MS,
                    "exclusive_ms": float(exclusive_ns) / _NS_PER_MS,
                    "cells_per_sec": cells_per_sec,
                    "gb_per_sec": gb_per_sec,
                },
            }
        )
        return rec

    def _rel_us(self, t_ns: int) -> float:
        return float(t_ns - self._t0_ns) / _NS_PER_US

    def snapshot(
        self,
        state: Any,
        step: int,
        *,
        raise_on_nonfinite: bool = True,
    ) -> BlocstatSummary:
        summary = blocstat_summary(
            state, step, raise_on_nonfinite=raise_on_nonfinite
        )
        self.snapshots.append(summary)
        return summary

    def gtmg_start(self, mynum: int, myname_S: str, mylevel: int = 1) -> None:
        """Fortran-compatible ``gtmg_start(mynum, myname, mylevel)``."""
        del mylevel  # parent id is recorded in GTMG_IDS; nesting uses the stack
        name = normalize_stage_name(myname_S)
        self._gtmg_open[int(mynum)] = name
        self._enter_stage(name, n_cells=None, bytes_moved=None)

    def gtmg_stop(self, mynum: int) -> None:
        """Fortran-compatible ``gtmg_stop(mynum)``."""
        key = int(mynum)
        name = self._gtmg_open.pop(key, None)
        if name is None:
            raise KeyError(f"gtmg_stop({key}) without matching gtmg_start")
        if not self._stack or self._stack[-1].name != name:
            raise RuntimeError(
                f"gtmg_stop({key}) expected stage {name!r} on top of the timer stack"
            )
        self._exit_stage(self._stack[-1])

    def total_inclusive_ms(self) -> float:
        roots = [
            rec.inclusive_ms
            for rec in self.stages.values()
            if rec.name in ("DYNSTEP",) or GTMG_IDS.get(rec.name, (None, 1))[1] == 1
        ]
        if roots:
            return float(sum(roots))
        if not self.stages:
            return 0.0
        return float(max(rec.inclusive_ms for rec in self.stages.values()))

    def to_dict(self) -> dict[str, Any]:
        total_ms = self.total_inclusive_ms()
        stages = []
        for name in list(CANONICAL_STAGES) + [
            n for n in self.stages if n not in CANONICAL_STAGES
        ]:
            rec = self.stages.get(name)
            if rec is None:
                continue
            payload = rec.to_dict()
            payload["pct_of_total"] = (
                100.0 * rec.inclusive_ms / total_ms if total_ms > 0.0 else 0.0
            )
            stages.append(payload)
        return {
            "process_name": self.process_name,
            "started_utc": self._started_utc,
            "nk": self.nk,
            "nj": self.nj,
            "ni": self.ni,
            "n_cells": int(self.n_cells),
            "total_inclusive_ms": float(total_ms),
            "stages": stages,
            "snapshots": [snap.to_dict() for snap in self.snapshots],
        }

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(
            self.to_dict(), indent=indent, default=_json_default, allow_nan=False
        )

    def to_markdown_table(self) -> str:
        total_ms = self.total_inclusive_ms()
        lines = [
            "### GEM stage timings (`gtmg`)",
            "",
            "| Stage | Calls | Inclusive ms | Exclusive ms | Cells/s | GB/s | % |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        payload = self.to_dict()
        for rec in payload["stages"]:
            gbps = rec["gb_per_sec"]
            cps = rec["cells_per_sec"]
            lines.append(
                "| {name} | {calls} | {inc:.4f} | {exc:.4f} | {cps} | {gbps} | {pct:.2f} |".format(
                    name=rec["name"],
                    calls=rec["call_count"],
                    inc=rec["inclusive_ms"],
                    exc=rec["exclusive_ms"],
                    cps="—" if cps is None else f"{cps:.4e}",
                    gbps="—" if gbps is None else f"{gbps:.4f}",
                    pct=rec["pct_of_total"] if total_ms > 0.0 else 0.0,
                )
            )
        text = "\n".join(lines) + "\n"
        for snap in self.snapshots:
            text += "\n" + snap.to_markdown_table()
        return text

    def chrome_trace_dict(self) -> dict[str, Any]:
        metadata = [
            {
                "name": "process_name",
                "ph": "M",
                "pid": self.pid,
                "tid": self.tid,
                "args": {"name": self.process_name},
            },
            {
                "name": "thread_name",
                "ph": "M",
                "pid": self.pid,
                "tid": self.tid,
                "args": {"name": self.thread_name},
            },
        ]
        return {
            "traceEvents": metadata + list(self._events),
            "displayTimeUnit": "ms",
            "otherData": {
                "producer": "gem_mojo.profiling",
                "started_utc": self._started_utc,
                "n_cells": int(self.n_cells),
            },
        }

    def export_chrome_trace(self, path: Union[str, os.PathLike[str]]) -> Path:
        """Write Chrome Trace Event JSON (Perfetto / ``chrome://tracing``)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = self.chrome_trace_dict()
        out.write_text(
            json.dumps(payload, indent=2, default=_json_default, allow_nan=False),
            encoding="utf-8",
        )
        return out

    def reset(self) -> None:
        self.stages.clear()
        self.snapshots.clear()
        self._stack.clear()
        self._gtmg_open.clear()
        self._events.clear()
        self._t0_ns = time.perf_counter_ns()
        self._started_utc = _utc_now_iso()


class StageTimer:
    """Context manager recording one nested ``gtmg`` stage on a ``StepProfiler``."""

    def __init__(
        self,
        profiler: StepProfiler,
        name: str,
        *,
        n_cells: Optional[int] = None,
        bytes_moved: Optional[int] = None,
    ) -> None:
        self.profiler = profiler
        self.name = normalize_stage_name(name)
        self.n_cells = n_cells
        self.bytes_moved = bytes_moved
        self.record: Optional[StageRecord] = None
        self._frame: Optional[_StageFrame] = None

    def __enter__(self) -> "StageTimer":
        self._frame = self.profiler._enter_stage(
            self.name, n_cells=self.n_cells, bytes_moved=self.bytes_moved
        )
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._frame is None:
            return None
        self.record = self.profiler._exit_stage(self._frame)
        self._frame = None
        return None


class _GemJsonFormatter(logging.Formatter):
    """One JSON object per line for PBS / Lustre log harvesting."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "pid": os.getpid(),
        }
        rank = os.environ.get("PMI_RANK") or os.environ.get("OMPI_COMM_WORLD_RANK")
        if rank is not None:
            payload["rank"] = rank
        reserved = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__)
        reserved.update({"message", "asctime"})
        for key, value in record.__dict__.items():
            if key in reserved or key.startswith("_"):
                continue
            try:
                json.dumps(value, default=_json_default)
            except TypeError:
                payload[key] = repr(value)
            else:
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=_json_default, allow_nan=False)


class _GemTextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.%f"
        )[:-3] + "Z"
        rank = os.environ.get("PMI_RANK") or os.environ.get("OMPI_COMM_WORLD_RANK")
        rank_s = f" rank={rank}" if rank is not None else ""
        return (
            f"{ts} [{record.levelname}] {record.name} pid={os.getpid()}{rank_s} "
            f"{record.getMessage()}"
        )


def configure_gem_logger(
    level: Union[int, str] = logging.INFO,
    json_lines_path: Optional[Union[str, os.PathLike[str]]] = None,
    *,
    name: str = _LOGGER_NAME,
    stream: Any = None,
) -> logging.Logger:
    """Configure a structured HPC logger for PBS stdout/stderr capture.

    Replaces handlers on ``name`` so repeated calls (driver restart, pytest)
    do not duplicate lines. Optional ``json_lines_path`` writes one JSON
    object per log record.
    """
    logger = logging.getLogger(name)
    if isinstance(level, str):
        level_no = getattr(logging, level.upper(), None)
        if not isinstance(level_no, int):
            raise ValueError(f"unknown log level {level!r}")
        level = level_no
    logger.setLevel(int(level))
    logger.propagate = False
    logger.handlers.clear()

    stream_handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    stream_handler.setLevel(int(level))
    stream_handler.setFormatter(_GemTextFormatter())
    logger.addHandler(stream_handler)

    if json_lines_path is not None:
        path = Path(json_lines_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
        file_handler.setLevel(int(level))
        file_handler.setFormatter(_GemJsonFormatter())
        logger.addHandler(file_handler)

    return logger


__all__ = [
    "CANONICAL_STAGES",
    "GTMG_IDS",
    "PROGNOSTIC_FIELDS",
    "BlocstatSummary",
    "FieldSnapshot",
    "NonFiniteFieldError",
    "StageRecord",
    "StageTimer",
    "StepProfiler",
    "blocstat_summary",
    "configure_gem_logger",
    "field_snapshot",
    "normalize_stage_name",
]
