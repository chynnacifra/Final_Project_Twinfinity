"""Generate an auditable calculation report PDF from one model analysis run.

The generator deliberately accepts optional post-processing schedules instead
of manufacturing member, story, wind, or seismic results.  A report can
therefore be generated for an incomplete run, but the missing data and model
limitations are shown explicitly rather than presented as verified results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Optional, Sequence
from uuid import uuid4

import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    Image as ReportImage,
    KeepTogether,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    PageBreak,
)
from reportlab.platypus.tableofcontents import TableOfContents

from petronas_solver.core.model import StructuralModel
from petronas_solver.core.solver import LoadCaseResult, SolverResult


_CAPACITY_TEXT = re.compile(r"(capacity|demand\s*/\s*capacity|demand-to-capacity)", re.I)
_ILLUSTRATIVE_RESULT_STATUS = "Illustrative Results"


def _display_combination_status(status: Any) -> Any:
    if status == "UNVERIFIED":
        return _ILLUSTRATIVE_RESULT_STATUS
    return status


@dataclass(frozen=True)
class CalculationReportRun:
    """Optional run metadata and schedules used by :func:`generate_report`."""

    run_id: str = field(default_factory=lambda: uuid4().hex[:12])
    run_date: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    units: str = "SI: m, N, Pa; report tables use kN and kN*m where stated"
    solver_result: Optional[SolverResult] = None
    load_calculations: Mapping[str, Any] = field(default_factory=dict)
    wind_tables: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    seismic_tables: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    combinations: Sequence[Any] = ()
    member_forces: Mapping[Any, Any] = field(default_factory=dict)
    story_results: Mapping[Any, Any] = field(default_factory=dict)
    governing_results: Sequence[Any] = ()
    validation_evidence: Sequence[Any] = ()
    warnings: Sequence[str] = ()
    code_references: Sequence[str] = ()
    skybridge_study: Optional[Mapping[str, Any]] = None


class _ReportDocTemplate(BaseDocTemplate):
    """Platypus document with a table of contents and page callbacks."""

    def __init__(self, filename: str, stale: bool, **kwargs: Any) -> None:
        super().__init__(filename, **kwargs)
        frame = Frame(
            self.leftMargin,
            self.bottomMargin,
            self.width,
            self.height,
            id="normal",
        )
        self.addPageTemplates([PageTemplate(id="normal", frames=frame, onPage=self._on_page)])
        self.stale = stale

    def afterFlowable(self, flowable: Flowable) -> None:
        if isinstance(flowable, Paragraph) and flowable.style.name == "ReportHeading1":
            key = f"h1-{self.seq.nextf('heading')}"
            flowable._bookmarkName = key
            self.canv.bookmarkPage(key)
            self.notify("TOCEntry", (0, flowable.getPlainText(), self.page, key))

    def _on_page(self, canvas: Any, document: Any) -> None:
        canvas.saveState()
        if self.stale:
            canvas.setFillColor(colors.Color(0.8, 0.1, 0.1, alpha=0.16))
            canvas.setFont("Helvetica-Bold", 34)
            canvas.translate(105 * mm, 145 * mm)
            canvas.rotate(35)
            canvas.drawCentredString(0, 0, "STALE RESULTS")
            canvas.restoreState()
            canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#aaaaaa"))
        canvas.line(document.leftMargin, 14 * mm, A4[0] - document.rightMargin, 14 * mm)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.setFont("Helvetica", 8)
        canvas.drawString(document.leftMargin, 9 * mm, "Conceptual analysis model — not construction-ready")
        canvas.drawRightString(A4[0] - document.rightMargin, 9 * mm, f"Page {document.page}")
        canvas.restoreState()


def _value(source: Any, name: str, default: Any = None) -> Any:
    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


def _safe_text(value: Any) -> str:
    text = "" if value is None else str(value)
    return _CAPACITY_TEXT.sub("[redacted design metric]", text)


def _fmt(value: Any, digits: int = 6) -> str:
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "—"
        return f"{float(value):.{digits}g}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return _safe_text(value)


def _table(rows: Sequence[Sequence[Any]], widths: Optional[Sequence[float]] = None) -> Table:
    data = [[_safe_text(cell) for cell in row] for row in rows]
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#b7c9d6")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("LEADING", (0, 0), (-1, -1), 9),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf3f8")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]
    )
    return table


def _section(styles: Mapping[str, ParagraphStyle], title: str) -> Paragraph:
    return Paragraph(_safe_text(title), styles["ReportHeading1"])


def _result_cases(run: CalculationReportRun) -> Mapping[str, Any]:
    if run.solver_result is None:
        return {}
    return run.solver_result.load_cases


def _result_summary(run: CalculationReportRun) -> list[list[str]]:
    rows = [["Case", "Max |U| (m)", "Max |R| (N)", "Residual norm", "Free residual norm"]]
    for name, result in _result_cases(run).items():
        displacement = np.asarray(result.displacements, dtype=float)
        reactions = np.asarray(result.reactions, dtype=float)
        rows.append(
            [
                _fmt(name),
                _fmt(np.max(np.abs(displacement)) if displacement.size else 0.0),
                _fmt(np.max(np.abs(reactions)) if reactions.size else 0.0),
                _fmt(result.residual_norm),
                _fmt(result.free_residual_norm),
            ]
        )
    return rows


def _iter_rows(values: Any) -> Iterable[Sequence[Any]]:
    if values is None:
        return ()
    if isinstance(values, Mapping):
        return ((key, value) for key, value in values.items())
    return ((item,) for item in values)


def _schedule_table(title: str, schedules: Mapping[str, Sequence[Any]]) -> list[list[str]]:
    rows = [["Source", "Rows", "First-row values"]]
    for name, schedule in schedules.items():
        items = list(schedule)
        first = items[0] if items else "no rows"
        if hasattr(first, "__dict__"):
            first = ", ".join(f"{key}={_fmt(value)}" for key, value in vars(first).items())
        rows.append([name, str(len(items)), _safe_text(first)])
    if len(rows) == 1:
        rows.append(["None supplied", "0", "The current run supplied no schedule"])
    return rows


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "Title": ParagraphStyle("ReportTitle", parent=base["Title"], alignment=TA_CENTER, fontSize=20, leading=24),
        "Subtitle": ParagraphStyle("ReportSubtitle", parent=base["Normal"], alignment=TA_CENTER, fontSize=9, leading=12),
        "ReportHeading1": ParagraphStyle("ReportHeading1", parent=base["Heading1"], fontSize=13, leading=16, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1f4e79")),
        "Heading2": ParagraphStyle("ReportHeading2", parent=base["Heading2"], fontSize=10, leading=12, spaceBefore=6, spaceAfter=4),
        "Body": ParagraphStyle("ReportBody", parent=base["BodyText"], fontSize=8.5, leading=11, spaceAfter=5),
        "Small": ParagraphStyle("ReportSmall", parent=base["BodyText"], fontSize=7.5, leading=9),
    }


def _build_story(model: StructuralModel, run: CalculationReportRun) -> list[Flowable]:
    styles = _styles()
    story: list[Flowable] = [
        Paragraph("Structural Analysis Calculation Report", styles["Title"]),
        Spacer(1, 5 * mm),
        Paragraph(
            f"{_safe_text(model.project_name)}<br/>Run ID: {_safe_text(run.run_id)}<br/>"
            f"Run date: {_safe_text(run.run_date)}<br/>{_safe_text(run.units)}",
            styles["Subtitle"],
        ),
        Spacer(1, 8 * mm),
        Paragraph("Table of Contents", styles["ReportHeading1"]),
    ]
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("TOCLevel1", fontSize=9, leftIndent=12, firstLineIndent=-8, leading=12)]
    story.extend([toc, PageBreak()])

    story.append(_section(styles, "1. Project, model, and run identity"))
    story.append(Paragraph(
        f"Project: {_safe_text(model.project_name)}. The report is generated from the supplied "
        f"model and this run object; it does not contain typed analysis results. Units: {_safe_text(run.units)}.",
        styles["Body"],
    ))
    story.append(_table([
        ["Property", "Value"],
        ["Nodes", _fmt(len(model.nodes))],
        ["Members", _fmt(len(model.members))],
        ["Supports", _fmt(len(model.supports))],
        ["Diaphragms", _fmt(len(model.diaphragms))],
        ["Results state", "STALE — solve required" if model.results_stale else "Current"],
    ], [55 * mm, 110 * mm]))

    story.append(_section(styles, "2. Assumptions and idealization"))
    story.append(Paragraph(
        "This is a conceptual steel model, not a design or construction-ready model. "
        "The report records pinned braces, a pinned skybridge where that is the current model setting, "
        "and rigid diaphragms where they are present. Material and section assignments remain trial "
        "assignments unless the model data provides a verified source. No member design metrics "
        "are reported.",
        styles["Body"],
    ))
    story.append(_table([
        ["Item", "Current model evidence"],
        ["Member releases", f"{sum(bool(any(m.releases_start) or any(m.releases_end)) for m in model.members.values())} members have release flags"],
        ["Rigid diaphragms", _fmt(len(model.diaphragms))],
        ["Result freshness", "STALE" if model.results_stale else "Current"],
    ], [55 * mm, 110 * mm]))

    story.append(_section(styles, "3. Model properties"))
    member_rows = [["Member type", "Count", "Sections", "Materials", "Release flags"]]
    grouped: dict[str, list[Any]] = {}
    for member in model.members.values():
        grouped.setdefault(member.member_type, []).append(member)
    for member_type, members in sorted(grouped.items()):
        sections = sorted({member.section_label or "UNASSIGNED" for member in members})
        materials = sorted({member.material_label or "UNASSIGNED" for member in members})
        release_count = sum(bool(any(member.releases_start) or any(member.releases_end)) for member in members)
        member_rows.append([member_type, str(len(members)), ", ".join(sections), ", ".join(materials), str(release_count)])
    story.append(_table(member_rows, [32 * mm, 18 * mm, 42 * mm, 35 * mm, 28 * mm]))

    story.append(_section(styles, "4. Load calculations and code references"))
    if run.code_references:
        story.append(Paragraph("User-supplied references (not inferred by the software):", styles["Body"]))
        story.append(_table([["Reference"]] + [[_safe_text(reference)] for reference in run.code_references], [165 * mm]))
    else:
        story.append(Paragraph("No code references were supplied in this run. Code-dependent values remain UNVERIFIED.", styles["Body"]))
    story.append(_table(_schedule_table("load", run.load_calculations), [35 * mm, 20 * mm, 110 * mm]))
    story.append(Paragraph("Wind schedules", styles["Heading2"]))
    story.append(_table(_schedule_table("wind", run.wind_tables), [35 * mm, 20 * mm, 110 * mm]))
    story.append(Paragraph("Seismic schedules", styles["Heading2"]))
    story.append(_table(_schedule_table("seismic", run.seismic_tables), [35 * mm, 20 * mm, 110 * mm]))

    story.append(_section(styles, "5. Cases and combinations"))
    combination_rows = [["Combination", "Category", "Status", "Factors"]]
    for combination in run.combinations:
        factors = _value(combination, "factors", "")
        combination_rows.append([
            _value(combination, "id", _value(combination, "name", "unnamed")),
            _value(combination, "category", ""),
            _display_combination_status(
                _value(combination, "status", "UNVERIFIED")
            ),
            _safe_text(factors),
        ])
    if len(combination_rows) == 1:
        combination_rows.append([
            "None supplied",
            "—",
            _ILLUSTRATIVE_RESULT_STATUS,
            "No combination definitions supplied",
        ])
    story.append(_table(combination_rows, [30 * mm, 28 * mm, 25 * mm, 82 * mm]))

    story.append(_section(styles, "6. Solution method"))
    story.append(Paragraph(
        "The solver uses sparse global stiffness assembly, linear-elastic frame-element behavior, "
        "the declared support and diaphragm constraints, and one shared stiffness factorization for "
        "the supplied basic load cases. Combination results use linear superposition only when "
        "stiffness, supports, releases, and boundary conditions are unchanged.",
        styles["Body"],
    ))
    story.append(_table(_result_summary(run), [28 * mm, 32 * mm, 32 * mm, 32 * mm, 41 * mm]))

    story.append(_section(styles, "7. Results and governing values"))
    story.append(Paragraph("Only values supplied by the current run are shown below.", styles["Body"]))
    if run.governing_results:
        governing_rows = [["Quantity", "Entity", "Value", "Combination", "Location"]]
        for result in run.governing_results:
            governing_rows.append([
                _value(result, "quantity", ""),
                _value(result, "entity_id", _value(result, "entity", "")),
                _fmt(_value(result, "value", "")),
                _value(result, "combination_id", ""),
                _value(result, "location", ""),
            ])
        story.append(_table(governing_rows, [35 * mm, 25 * mm, 30 * mm, 35 * mm, 40 * mm]))
    else:
        story.append(Paragraph("No governing post-processing schedule was supplied.", styles["Body"]))
    if run.member_forces:
        story.append(Paragraph(f"Member-force records supplied: {_fmt(len(run.member_forces))}.", styles["Body"]))
    if run.story_results:
        story.append(Paragraph(f"Story-result records supplied: {_fmt(len(run.story_results))}.", styles["Body"]))

    skybridge_study = _value(run, "skybridge_study", None)
    if skybridge_study:
        study = skybridge_study
        story.append(_section(styles, "7.1 Skybridge Lab scenario study"))
        story.append(
            Paragraph(
                f"Load combination: {_safe_text(study.get('combination_name', 'not supplied'))}. "
                "The three scenarios were solved independently on copied models; "
                "unstable scenarios are identified rather than treated as valid results.",
                styles["Body"],
            )
        )
        scenario_definitions = (
            ("A - No bridge", "Selected bridge and strut members are removed."),
            (
                "B - Pinned bridge",
                "At selected-member ends shared with tower members, local RY/RZ bending rotations are released; local RX torsion remains connected.",
            ),
            (
                "C - Rigid bridge",
                "At tower-connection ends, member end releases are cleared to form the rigid-reference scenario.",
            ),
        )
        story.append(
            Paragraph(
                "<b>Scenario definitions</b><br/>"
                + "<br/>".join(
                    f"<b>{_safe_text(name)}:</b> {_safe_text(description)}"
                    for name, description in scenario_definitions
                )
                + "<br/>Comparison percentages use (A or B - C) / |C| x 100. "
                "Positive values are higher than the rigid-reference result; N/A means "
                "the reference is zero or unavailable, or the metric is not meaningfully comparable.",
                styles["Body"],
            )
        )
        scenario_rows = [[
            "Scenario",
            "Status",
            "Max roof resultant disp. (mm)",
            "Max resultant drift (%)",
            "Peak selected bridge/strut moment (kN*m)",
            "Solve and recovery (s)",
        ]]
        for outcome in study.get("outcomes", ()):
            scenario = getattr(outcome, "scenario", None)
            metrics = getattr(outcome, "metrics", None)
            scenario_id = getattr(scenario, "scenario_id", "")
            label = getattr(scenario, "label", scenario_id)
            error = getattr(outcome, "error", None)
            if metrics is None:
                scenario_rows.append(
                    [
                        f"{scenario_id} - {label}",
                        f"Unstable: {error or 'not solved'}",
                        "N/A",
                        "N/A",
                        "N/A",
                        f"{getattr(outcome, 'solve_time_s', 0.0):.4g}",
                    ]
                )
                continue
            roof = max(
                (
                    float(np.hypot(*metrics.roof_displacement_m[tower]))
                    for tower in ("Tower A", "Tower B")
                ),
                default=0.0,
            )
            peak_moment = max(
                metrics.peak_bridge_forces.get("moment") or 0.0,
                metrics.peak_strut_forces.get("moment") or 0.0,
            )
            scenario_rows.append(
                [
                    f"{scenario_id} - {label}",
                    "Stable",
                    f"{roof * 1000.0:.5g}",
                    f"{metrics.max_drift_ratio * 100.0:.5g}",
                    f"{peak_moment / 1000.0:.5g}",
                    f"{metrics.solve_time_s:.4g}",
                ]
            )
        story.append(
            _table(
                scenario_rows,
                [28 * mm, 21 * mm, 30 * mm, 25 * mm, 38 * mm, 23 * mm],
            )
        )
        metric_rows = study.get("metric_rows", ())
        if metric_rows:
            story.append(Spacer(1, 2 * mm))
            story.append(
                Paragraph(
                    "<b>Detailed metric comparison</b>. Values use the units shown. "
                    "Displacement/drift quantify response; reaction and member-force "
                    "values are demands and are not capacity checks. Equilibrium residuals "
                    "should be considered relative to the applied actions.",
                    styles["Body"],
                )
            )
            detailed_rows = [[
                "Metric",
                "Unit",
                "A - No bridge",
                "B - Pinned bridge",
                "C - Rigid bridge",
                "A vs C (%)",
                "B vs C (%)",
            ]]
            for row in metric_rows:
                values = row.get("values", {})
                changes = row.get("changes", {})
                detailed_rows.append(
                    [
                        row.get("metric", ""),
                        row.get("unit", ""),
                        _fmt(values.get("A")) if values.get("A") is not None else "N/A",
                        _fmt(values.get("B")) if values.get("B") is not None else "N/A",
                        _fmt(values.get("C")) if values.get("C") is not None else "N/A",
                        (
                            f"{changes['A']:+.2f}%"
                            if changes.get("A") is not None
                            else "N/A"
                        ),
                        (
                            f"{changes['B']:+.2f}%"
                            if changes.get("B") is not None
                            else "N/A"
                        ),
                    ]
                )
            story.append(
                _table(
                    detailed_rows,
                    [42 * mm, 12 * mm, 24 * mm, 24 * mm, 24 * mm, 18 * mm, 18 * mm],
                )
            )
            definition_rows = [["Metric", "Meaning and interpretation"]]
            definition_rows.extend(
                [
                    [row.get("metric", ""), row.get("description", "")]
                    for row in metric_rows
                ]
            )
            story.append(Spacer(1, 2 * mm))
            story.append(Paragraph("<b>Metric definitions</b>", styles["Body"]))
            story.append(_table(definition_rows, [50 * mm, 115 * mm]))
        findings = str(study.get("findings", "")).strip()
        if findings:
            story.append(Spacer(1, 2 * mm))
            story.append(
                Paragraph(
                    "<b>Automatically generated findings</b><br/>"
                    + _safe_text(findings).replace("\n", "<br/>"),
                    styles["Body"],
                )
            )
        for chart_path in study.get("chart_paths", ()):
            image_path = Path(chart_path)
            if image_path.is_file():
                image = ReportImage(str(image_path))
                scale = min(
                    160 * mm / image.imageWidth,
                    95 * mm / image.imageHeight,
                )
                image.drawWidth = image.imageWidth * scale
                image.drawHeight = image.imageHeight * scale
                story.extend((Spacer(1, 3 * mm), image))

    story.append(_section(styles, "8. Validation evidence and warnings"))
    if run.validation_evidence:
        validation_rows = [["Evidence", "Result"]]
        for evidence in run.validation_evidence:
            validation_rows.append([
                _value(evidence, "name", _value(evidence, "quantity", "validation")),
                _safe_text(_value(evidence, "result", evidence)),
            ])
        story.append(_table(validation_rows, [60 * mm, 105 * mm]))
    else:
        story.append(Paragraph("No validation schedule was supplied in this run.", styles["Body"]))
    warnings = list(run.warnings)
    if model.results_stale:
        warnings.insert(0, "Results are stale because the model changed after the last analysis run.")
    if not warnings:
        warnings.append("No additional warnings supplied by the run.")
    story.append(_table([["Warning"]] + [[_safe_text(warning)] for warning in warnings], [165 * mm]))

    story.append(_section(styles, "9. Limits and engineering interpretation"))
    story.append(Paragraph(
        "This report documents a conceptual analysis workflow and is not an engineering design "
        "certification. Trial section assignments, unverified code inputs, idealized connections, "
        "and simplified load procedures must be checked by the project team against the approved "
        "source documents. A 264 m building requires dynamic analysis in real design; the equivalent "
        "static seismic procedure documented here is a project limitation. The report intentionally "
        "does not report member design metrics.",
        styles["Body"],
    ))
    return story


def generate_calculation_report(
    model: StructuralModel,
    output_path: str | Path,
    run: Optional[CalculationReportRun] = None,
    *,
    run_id: Optional[str] = None,
    **run_data: Any,
) -> Path:
    """Generate one calculation report from ``model`` and the current run.

    ``run`` is preferred for typed callers.  ``run_data`` is provided for
    exporters that already hold schedules as keyword arguments; it is merged
    into :class:`CalculationReportRun` and never used to invent missing values.
    """
    if not isinstance(model, StructuralModel):
        raise TypeError("model must be a StructuralModel")
    if run is not None and run_data:
        raise ValueError("pass either run or run_data, not both")
    if run is None:
        if run_id is not None:
            run_data["run_id"] = run_id
        run = CalculationReportRun(**run_data)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    document = _ReportDocTemplate(
        str(destination),
        stale=model.results_stale,
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=20 * mm,
        title=f"{model.project_name} calculation report",
        author="Petronas Solver",
    )
    document.multiBuild(_build_story(model, run))
    return destination


write_calculation_report = generate_calculation_report


__all__ = ["CalculationReportRun", "generate_calculation_report", "write_calculation_report"]
