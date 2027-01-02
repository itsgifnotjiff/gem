#!/usr/bin/env python3
"""Stage 2 Fortran GEM 5.2 vs. gem_mojo parity verification driver.

Reads a Fortran golden fixture directory produced by `gem_val_dump.F90`
(via `-DGEM_VAL_DUMP=ON` and `GEM_VAL_DUMP_DIR=<dir>`) and compares against a
candidate `gem_mojo` fixture directory using `validation/gem_val`, emitting
sterile Markdown and JSON parity scorecards.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence


def _ensure_paths() -> None:
    repo = Path(__file__).resolve().parents[2]
    for p in (repo / "gem_mojo" / "src", repo / "validation"):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def _discover_stage_pairs(golden: Path, candidate: Path) -> list[tuple[Path, Path]]:
    """Support either a single fixture dir (with manifest.json) or multi-stage subdirs."""
    if (golden / "manifest.json").is_file():
        return [(golden, candidate)]
    pairs: list[tuple[Path, Path]] = []
    for sub in sorted(p for p in golden.iterdir() if p.is_dir() and (p / "manifest.json").is_file()):
        cand_sub = candidate / sub.name
        if cand_sub.is_dir():
            pairs.append((sub, cand_sub))
    return pairs


def compare_fixtures(golden_dir: Path, candidate_dir: Path, out_dir: Path) -> dict[str, Any]:
    _ensure_paths()
    from gem_val.gates import evaluate_stage
    from gem_val.report import ValidationRunSummary, render_markdown_scorecard
    from gem_val.schema import auto_load_fixture

    pairs = _discover_stage_pairs(golden_dir, candidate_dir)
    if not pairs:
        raise FileNotFoundError("No manifest.json fixtures found in golden/candidate directories")

    stage_reports = []
    first_meta = None
    for g_path, c_path in pairs:
        g_fix = auto_load_fixture(g_path)
        c_fix = auto_load_fixture(c_path)
        if first_meta is None:
            first_meta = (g_fix.manifest, c_fix.manifest)
        area_mask = g_fix.arrays.get("geomh_area_mask_8")
        stage_reports.append(
            evaluate_stage(
                g_fix.manifest.stage,
                c_fix.arrays,
                g_fix.arrays,
                area_mask=area_mask,
            )
        )

    assert first_meta is not None
    g_man, c_man = first_meta
    summary = ValidationRunSummary(
        title="GEM 5.2 Fortran Golden vs. gem_mojo Parity Report",
        reference_label=g_man.backend,
        candidate_label=c_man.backend,
        gem_commit=g_man.gem_commit,
        kernel=g_man.kernel,
        precision_mode=c_man.precision_mode,
        stage_reports=tuple(stage_reports),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    md_text = render_markdown_scorecard(summary)
    (out_dir / "parity_report.md").write_text(md_text, encoding="utf-8")

    json_payload: dict[str, Any] = {
        "title": summary.title,
        "passed": summary.passed,
        "timestamp_utc": summary.timestamp_utc,
        "reference_label": summary.reference_label,
        "candidate_label": summary.candidate_label,
        "gem_commit": summary.gem_commit,
        "kernel": summary.kernel,
        "precision_mode": summary.precision_mode,
        "stages": [
            {
                "stage": sr.stage,
                "passed": sr.passed,
                "outcomes": [
                    {
                        "field": o.metrics.name,
                        "passed": o.passed,
                        "l1_rel": o.metrics.l1_rel,
                        "l2_rel": o.metrics.l2_rel,
                        "linf_rel": o.metrics.linf_rel,
                        "l2_tol": o.l2_tol,
                        "reasons": list(o.reasons),
                    }
                    for o in sr.outcomes
                ],
                "missing_in_candidate": list(sr.missing_in_candidate),
            }
            for sr in summary.stage_reports
        ],
    }
    (out_dir / "parity_results.json").write_text(json.dumps(json_payload, indent=2) + "\n", encoding="utf-8")
    return json_payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compare Fortran GEM golden dumps against gem_mojo candidate outputs.")
    p.add_argument("--golden", type=Path, required=True, help="Fortran golden dump directory")
    p.add_argument("--candidate", type=Path, required=True, help="gem_mojo candidate dump directory")
    p.add_argument("--out", type=Path, required=True, help="output directory for sterile parity reports")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = compare_fixtures(args.golden, args.candidate, args.out)
    print(f"Parity status: {'PASS' if payload['passed'] else 'FAIL'} ({len(payload['stages'])} stage(s))")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
