"""Generate a PDF record of benchmark and equilibrium validation evidence."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Mapping, Optional, Sequence

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
)

from petronas_solver.validation.benchmarks_common import (
    BENCHMARK_DATA_PATH,
    RESULTS_PATH,
)


_RESULT_HEADER = re.compile(
    r"^(?P<quantity>.+?)\s+\|\s+(?P<reference>[-+0-9.eE]+)\s+\|\s+"
    r"(?P<solver>[-+0-9.eE]+)\s+\|\s+(?P<absolute>[-+0-9.eE]+)\s+\|\s+"
    r"(?P<relative>.+?)\s+\|\s+(?P<status>PASS|FAIL)$"
)


@dataclass(frozen=True)
class ValidationReportRun:
    """Source artifacts and optional extra validation evidence."""

    run_id: str = "VALIDATION-UNSET"
    run_date: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    benchmark_data_path: Path = BENCHMARK_DATA_PATH
    benchmark_results_path: Path = RESULTS_PATH
    invalid_model_tests: Sequence[Any] = ()
    equilibrium_checks: Sequence[Any] = ()
    refinement_checks: Sequence[Any] = ()
    warnings: Sequence[str] = ()


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("ValidationTitle", parent=base["Title"], alignment=TA_CENTER, fontSize=19, leading=23),
        "heading": ParagraphStyle("ValidationHeading", parent=base["Heading1"], fontSize=13, leading=16, textColor=colors.HexColor("#1f4e79"), spaceBefore=9, spaceAfter=5),
        "subheading": ParagraphStyle("ValidationSubheading", parent=base["Heading2"], fontSize=10, leading=12, spaceBefore=5, spaceAfter=3),
        "body": ParagraphStyle("ValidationBody", parent=base["BodyText"], fontSize=8.5, leading=11, spaceAfter=5),
        "small": ParagraphStyle("ValidationSmall", parent=base["BodyText"], fontSize=7.5, leading=9),
    }


def _table(rows: Sequence[Sequence[Any]], widths: Optional[Sequence[float]] = None) -> Table:
    table = Table([[str(value) for value in row] for row in rows], colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#b7c9d6")),
        ("FONTSIZE", (0, 0), (-1, -1), 7.3),
        ("LEADING", (0, 0), (-1, -1), 8.5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf3f8")]),
    ])
    return table


def _parse_comparisons(text: str) -> Mapping[str, list[list[str]]]:
    sections: dict[str, list[list[str]]] = {}
    current: Optional[str] = None
    current_rows: Optional[list[list[str]]] = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("=") or stripped.startswith("-"):
            continue
        if stripped.startswith("Quantity |"):
            current_rows = [
                ["Quantity", "Reference", "Solver", "Absolute error", "Relative error", "Pass/fail"]
            ]
            continue
        match = _RESULT_HEADER.match(stripped)
        if match and current is not None and current_rows is not None:
            current_rows.append([
                match.group("quantity"),
                match.group("reference"),
                match.group("solver"),
                match.group("absolute"),
                match.group("relative"),
                match.group("status"),
            ])
            continue
        if (
            stripped
            and not stripped.startswith(("Reference comparison", "Elements/member", "Top-end local"))
            and not stripped.startswith(("Simply supported", "Cantilever", "Symmetric pinned", "Petronas full-model"))
            and "=" not in stripped
            and "|" not in stripped
            and current is not None
        ):
            continue
        if (
            stripped.endswith("benchmark")
            or "portal idealization" in stripped
            or "uniform load" in stripped
            or "tip load" in stripped
        ):
            if current is not None and current_rows is not None:
                sections[current] = current_rows
            current = stripped
            current_rows = None
    if current is not None and current_rows is not None:
        sections[current] = current_rows
    return sections


def _benchmark_sections(data: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return list(data.get("benchmarks", ()))


class _ValidationDoc(BaseDocTemplate):
    def __init__(self, filename: str, **kwargs: Any) -> None:
        super().__init__(filename, **kwargs)
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="normal")
        self.addPageTemplates([PageTemplate(id="normal", frames=frame, onPage=self._on_page)])

    def _on_page(self, canvas: Any, document: Any) -> None:
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#aaaaaa"))
        canvas.line(self.leftMargin, 14 * mm, A4[0] - self.rightMargin, 14 * mm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawString(self.leftMargin, 9 * mm, "Educational validation evidence — conceptual solver")
        canvas.drawRightString(A4[0] - self.rightMargin, 9 * mm, f"Page {document.page}")
        canvas.restoreState()


def generate_validation_report(
    output_path: str | Path,
    run: Optional[ValidationReportRun] = None,
    *,
    run_id: Optional[str] = None,
    **run_data: Any,
) -> Path:
    """Generate a PDF validation report from benchmark artifacts."""
    if run is not None and run_data:
        raise ValueError("pass either run or run_data, not both")
    if run is None:
        if run_id is not None:
            run_data["run_id"] = run_id
        run = ValidationReportRun(**run_data)
    with run.benchmark_data_path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    results_text = run.benchmark_results_path.read_text(encoding="utf-8")
    styles = _styles()
    story: list[Any] = [
        Paragraph("Solver Validation Report", styles["title"]),
        Spacer(1, 5 * mm),
        Paragraph(
            f"Run ID: {run.run_id}<br/>Run date: {run.run_date}<br/>"
            "Scope: linear-elastic educational benchmarks; not design verification.",
            styles["body"],
        ),
        Paragraph("1. Validation scope and comparison rule", styles["heading"]),
        Paragraph(
            "This report records comparisons against independently fixed benchmark references, "
            "equilibrium evidence, invalid-model checks, and mesh refinement. The comparison rule "
            "is <b>absolute error ≤ max(absolute tolerance, relative tolerance × |reference|)</b>. "
            "The tolerances are marked "
            f"{data.get('comparison_tolerance', {}).get('status', 'UNSPECIFIED')} in the source data "
            "and apply only to these educational benchmark comparisons, not to NSCP design "
            "or construction acceptance.",
            styles["body"],
        ),
    ]
    tolerance = data.get("comparison_tolerance", {})
    tolerance_rows = [["Quantity", "Absolute tolerance", "Relative tolerance", "Units"]]
    for quantity in ("force", "moment", "displacement"):
        values = tolerance.get(quantity, {})
        tolerance_rows.append([quantity, values.get("absolute", "—"), values.get("relative", "—"), values.get("units", "—")])
    story.append(_table(tolerance_rows, [42 * mm, 38 * mm, 38 * mm, 35 * mm]))

    story.append(Paragraph("2. Benchmark assumptions and results", styles["heading"]))
    parsed = _parse_comparisons(results_text)
    for benchmark in _benchmark_sections(data):
        story.append(Paragraph(str(benchmark.get("name", benchmark.get("id", "Benchmark"))), styles["subheading"]))
        assumptions = benchmark.get("assumptions", ())
        if assumptions:
            story.append(Paragraph("<b>Assumptions:</b> " + "<br/>".join(f"• {item}" for item in assumptions), styles["small"]))
        rows = parsed.get(str(benchmark.get("name", "")), [])
        if not rows:
            benchmark_id = str(benchmark.get("id", ""))
            rows = next((value for key, value in parsed.items() if benchmark_id in key), [])
        if rows:
            story.append(_table(rows, [48 * mm, 24 * mm, 24 * mm, 25 * mm, 25 * mm, 20 * mm]))
        else:
            story.append(Paragraph("No matching comparison table was found in the supplied benchmark output.", styles["body"]))
        hand = benchmark.get("hand_calculation", ())
        if hand:
            story.append(Paragraph(
                "<b>Reference method:</b> " + "<br/>".join(
                    f"{item.get('quantity', 'quantity')}: {item.get('formula', '')}; {item.get('substitution', '')}"
                    for item in hand[:4]
                ),
                styles["small"],
            ))

    story.append(Paragraph("3. Refinement and equilibrium evidence", styles["heading"]))
    refinement_lines = [
        line.strip()
        for line in results_text.splitlines()
        if "refinement" in line.lower() or "Elements/member" in line or "Change from previous" in line
    ]
    if refinement_lines:
        story.append(Paragraph("<b>Supplied refinement evidence:</b><br/>" + "<br/>".join(refinement_lines), styles["small"]))
    else:
        story.append(Paragraph("No refinement schedule was supplied.", styles["body"]))
    equilibrium_lines = [
        line.strip()
        for line in results_text.splitlines()
        if "equilibrium" in line.lower() or "reaction" in line.lower() or "BLOCKED" in line
    ]
    story.append(Paragraph(
        "<b>Equilibrium evidence:</b><br/>" + "<br/>".join(equilibrium_lines or ["No equilibrium evidence supplied."]),
        styles["small"],
    ))
    if run.equilibrium_checks:
        story.append(_table(
            [["Check", "Result"]] + [[_value(item, "name", "check"), _value(item, "result", item)] for item in run.equilibrium_checks],
            [60 * mm, 105 * mm],
        ))

    story.append(Paragraph("4. Invalid-model tests and warnings", styles["heading"]))
    invalid_rows = [["Test", "Result"]]
    for item in run.invalid_model_tests:
        invalid_rows.append([_value(item, "name", "invalid-model test"), _value(item, "result", item)])
    if len(invalid_rows) == 1:
        invalid_rows.append(["Source artifact", "No additional invalid-model test schedule supplied"])
    story.append(_table(invalid_rows, [60 * mm, 105 * mm]))
    warnings = list(run.warnings)
    if "BLOCKED" in results_text:
        warnings.append("The Petronas full-model equilibrium check is blocked by a singular solve; no equilibrium pass is claimed.")
    if warnings:
        story.append(Paragraph("<b>Warnings:</b><br/>" + "<br/>".join(warnings), styles["body"]))

    story.append(Paragraph("5. Conclusion and interpretation", styles["heading"]))
    story.append(Paragraph(
        "The benchmark tables demonstrate agreement with the stated reference formulas for the "
        "tested simply supported beam, cantilever, and portal idealizations, subject to the listed "
        "assumptions and project-defined benchmark tolerances. Mesh refinement provides evidence for these test "
        "models. These checks do not prove accuracy for the full Petronas-inspired frame, do not "
        "validate trial member assignments or code inputs, and do not replace independent engineering "
        "review. The report intentionally contains no member design metrics and makes no "
        "construction-ready claim.",
        styles["body"],
    ))
    story.append(Paragraph(
        "<b>Equilibrium alone does not prove accuracy.</b>",
        styles["body"],
    ))
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    document = _ValidationDoc(
        str(destination),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=20 * mm,
        title="Solver validation report",
        author="Petronas Solver",
    )
    document.build(story)
    return destination


write_validation_report = generate_validation_report


def _value(source: Any, name: str, default: Any = "") -> Any:
    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


__all__ = ["ValidationReportRun", "generate_validation_report", "write_validation_report"]
