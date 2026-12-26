"""Colleague-ready Markdown and standalone HTML scientific validation scorecards."""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .column_bus import ColumnBusAuditReport
from .gates import StageGateReport
from .metrics import ConservationMetrics


@dataclass(frozen=True)
class ValidationRunSummary:
    """Complete result of a regression-validation run."""

    title: str
    reference_label: str
    candidate_label: str
    gem_commit: str
    kernel: str
    precision_mode: str
    stage_reports: tuple[StageGateReport, ...]
    conservation: Optional[ConservationMetrics] = None
    column_bus_audit: Optional[ColumnBusAuditReport] = None
    integrity_errors: tuple[str, ...] = field(default_factory=tuple)
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    )

    @property
    def passed(self) -> bool:
        stages_ok = all(s.passed for s in self.stage_reports)
        bus_ok = self.column_bus_audit.passed if self.column_bus_audit is not None else True
        return len(self.integrity_errors) == 0 and stages_ok and bus_ok


def render_markdown_scorecard(summary: ValidationRunSummary) -> str:
    """Render a concise, quantitative Markdown scorecard for PRs/CI/colleagues."""
    status = "PASS — NO REGRESSIONS DETECTED" if summary.passed else "FAIL — REGRESSION DETECTED"
    lines: list[str] = [
        f"# {summary.title}",
        "",
        f"**Overall Status:** `{status}`  ",
        f"**Timestamp:** {summary.timestamp_utc}  ",
        f"**Reference Oracle:** `{summary.reference_label}` (GEM `{summary.gem_commit}`, `{summary.kernel}`)  ",
        f"**Candidate Backend:** `{summary.candidate_label}` (`{summary.precision_mode}`)",
        "",
    ]

    if summary.integrity_errors:
        lines.append("## Fixture Integrity Errors")
        for err in summary.integrity_errors:
            lines.append(f"- {err}")
        lines.append("")

    lines.append("## Stage-by-Stage Parity Summary")
    lines.append("")
    lines.append(
        "| Stage | Status | Field | Dtype | L1_rel | L2_rel | L2_tol | Linf_rel | Worst k | Notes |"
    )
    lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")

    for sr in summary.stage_reports:
        for o in sr.outcomes:
            m = o.metrics
            st = "PASS" if o.passed else "FAIL"
            wk = str(m.worst_level_k) if m.worst_level_k is not None else "-"
            notes = "; ".join(o.reasons) if o.reasons else "ok"
            lines.append(
                f"| `{sr.stage}` | **{st}** | `{m.name}` | `{m.cand_dtype}` "
                f"| `{m.l1_rel:.2e}` | `{m.l2_rel:.2e}` | `{o.l2_tol:.1e}` "
                f"| `{m.linf_rel:.2e}` | `{wk}` | {notes} |"
            )
        for missing in sr.missing_in_candidate:
            lines.append(
                f"| `{sr.stage}` | **FAIL** | `{missing}` | - | - | - | - | - | - | Missing in candidate |"
            )
    lines.append("")

    if summary.conservation is not None:
        c = summary.conservation
        lines.extend(
            [
                "## Conservation Ledger",
                "",
                f"- **Dry-air mass relative drift:** `{c.dry_air_mass_rel_drift:.3e}` "
                f"(initial `{c.dry_air_mass_initial:.6e}`, final `{c.dry_air_mass_final:.6e}`)",
            ]
        )
        for tr, drift in sorted(c.tracer_mass_rel_drifts.items()):
            neg = c.tracer_negativity_violations.get(tr, 0)
            lines.append(
                f"- **Tracer `{tr}`:** relative mass drift `{drift:.3e}`, negativity violations `{neg}`"
            )
        lines.append("")

    if summary.column_bus_audit is not None:
        b = summary.column_bus_audit
        lines.extend(
            [
                "## Column Physics / GEM-MACH Bus Contract",
                "",
                f"- **Status:** `{'PASS' if b.passed else 'FAIL'}`",
                f"- **Column-permutation max diff:** `{b.column_independence_max_diff:.3e}`",
            ]
        )
        if b.water_mass_rel_error is not None:
            lines.append(f"- **Column total water mass rel error:** `{b.water_mass_rel_error:.3e}`")
        for fam, err in sorted(b.tracer_mass_rel_errors.items()):
            lines.append(f"- **Tracer family `{fam}` mass rel error:** `{err:.3e}`")
        if b.reasons:
            for r in b.reasons:
                lines.append(f"- **Violation:** {r}")
        lines.append("")

    return "\n".join(lines)


def render_html_scorecard(summary: ValidationRunSummary) -> str:
    """Render a self-contained HTML scorecard suitable for sharing with colleagues."""
    badge_bg = "#14532d" if summary.passed else "#7f1d1d"
    badge_fg = "#dcfce7" if summary.passed else "#fee2e2"
    badge_txt = "PASS — NO REGRESSIONS" if summary.passed else "FAIL — REGRESSION DETECTED"

    rows_html: list[str] = []
    for sr in summary.stage_reports:
        for o in sr.outcomes:
            m = o.metrics
            cls = "pass" if o.passed else "fail"
            wk = str(m.worst_level_k) if m.worst_level_k is not None else "—"
            notes = html.escape("; ".join(o.reasons) if o.reasons else "within tolerance")
            rows_html.append(
                f"<tr class='{cls}'>"
                f"<td><code>{html.escape(sr.stage)}</code></td>"
                f"<td><span class='pill {cls}'>{'PASS' if o.passed else 'FAIL'}</span></td>"
                f"<td><code>{html.escape(m.name)}</code></td>"
                f"<td><code>{html.escape(m.cand_dtype)}</code></td>"
                f"<td class='num'>{m.l1_rel:.2e}</td>"
                f"<td class='num'>{m.l2_rel:.2e}</td>"
                f"<td class='num'>{o.l2_tol:.1e}</td>"
                f"<td class='num'>{m.linf_rel:.2e}</td>"
                f"<td class='num'>{wk}</td>"
                f"<td>{notes}</td>"
                f"</tr>"
            )
        for missing in sr.missing_in_candidate:
            rows_html.append(
                f"<tr class='fail'><td><code>{html.escape(sr.stage)}</code></td>"
                f"<td><span class='pill fail'>FAIL</span></td>"
                f"<td><code>{html.escape(missing)}</code></td>"
                f"<td colspan='7'>Missing in candidate output</td></tr>"
            )

    extra_blocks: list[str] = []
    if summary.conservation is not None:
        c = summary.conservation
        tr_items = "".join(
            f"<li><strong>{html.escape(k)}</strong>: rel mass drift <code>{v:.3e}</code>, "
            f"negativity violations <code>{c.tracer_negativity_violations.get(k, 0)}</code></li>"
            for k, v in sorted(c.tracer_mass_rel_drifts.items())
        )
        extra_blocks.append(
            "<section class='card'><h2>Conservation Ledger</h2>"
            f"<p>Dry-air mass relative drift: <code>{c.dry_air_mass_rel_drift:.3e}</code></p>"
            f"<ul>{tr_items}</ul></section>"
        )

    if summary.column_bus_audit is not None:
        b = summary.column_bus_audit
        b_cls = "pass" if b.passed else "fail"
        extra_blocks.append(
            "<section class='card'><h2>Column Physics / GEM-MACH Bus Audit</h2>"
            f"<p><span class='pill {b_cls}'>{'PASS' if b.passed else 'FAIL'}</span> "
            f"Column-permutation max diff: <code>{b.column_independence_max_diff:.3e}</code></p>"
            "</section>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(summary.title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: #0f172a; color: #e2e8f0; margin: 0; padding: 2rem; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: center;
            border-bottom: 1px solid #334155; padding-bottom: 1rem; margin-bottom: 1.5rem; }}
  h1 {{ margin: 0; font-size: 1.5rem; }}
  h2 {{ font-size: 1.1rem; margin-top: 0; color: #93c5fd; }}
  .badge {{ background: {badge_bg}; color: {badge_fg}; padding: 0.5rem 1rem;
            border-radius: 999px; font-weight: 700; font-size: 0.9rem; }}
  .meta {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
           gap: 0.75rem; margin-bottom: 1.5rem; }}
  .meta div, .card {{ background: #1e293b; border: 1px solid #334155;
                      border-radius: 8px; padding: 0.85rem 1rem; }}
  .card {{ margin-top: 1.25rem; }}
  table {{ width: 100%; border-collapse: collapse; background: #1e293b;
           border-radius: 8px; overflow: hidden; font-size: 0.88rem; }}
  th, td {{ padding: 0.55rem 0.7rem; border-bottom: 1px solid #334155; text-align: left; }}
  th {{ background: #0b1220; color: #94a3b8; font-weight: 600; }}
  td.num {{ font-family: ui-monospace, SFMono-Regular, monospace; text-align: right; }}
  tr.fail {{ background: rgba(127, 29, 29, 0.28); }}
  .pill {{ padding: 0.15rem 0.55rem; border-radius: 999px; font-size: 0.75rem; font-weight: 700; }}
  .pill.pass {{ background: #14532d; color: #bbf7d0; }}
  .pill.fail {{ background: #7f1d1d; color: #fecaca; }}
  code {{ font-family: ui-monospace, SFMono-Regular, monospace; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>{html.escape(summary.title)}</h1>
      <div style="color:#94a3b8;font-size:0.85rem;margin-top:0.25rem;">{html.escape(summary.timestamp_utc)}</div>
    </div>
    <div class="badge">{badge_txt}</div>
  </header>
  <div class="meta">
    <div><small style="color:#94a3b8">Reference Oracle</small><br/><code>{html.escape(summary.reference_label)}</code></div>
    <div><small style="color:#94a3b8">Candidate Backend</small><br/><code>{html.escape(summary.candidate_label)}</code></div>
    <div><small style="color:#94a3b8">GEM Commit / Kernel</small><br/><code>{html.escape(summary.gem_commit)} / {html.escape(summary.kernel)}</code></div>
    <div><small style="color:#94a3b8">Precision Mode</small><br/><code>{html.escape(summary.precision_mode)}</code></div>
  </div>
  <table>
    <thead>
      <tr>
        <th>Stage</th><th>Status</th><th>Field</th><th>Dtype</th>
        <th style="text-align:right">L1_rel</th><th style="text-align:right">L2_rel</th>
        <th style="text-align:right">L2_tol</th><th style="text-align:right">Linf_rel</th>
        <th style="text-align:right">Worst k</th><th>Notes</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>
  {''.join(extra_blocks)}
</div>
</body>
</html>
"""


def write_scorecards(summary: ValidationRunSummary, out_dir: Path | str) -> tuple[Path, Path]:
    """Write both scorecard.md and scorecard.html into out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / "scorecard.md"
    html_path = out / "scorecard.html"
    md_path.write_text(render_markdown_scorecard(summary), encoding="utf-8")
    html_path.write_text(render_html_scorecard(summary), encoding="utf-8")
    return md_path, html_path
