"""Generate a traceable PDF for the AISC unity-check screening results."""

from pathlib import Path
from io import BytesIO
from typing import Mapping, Optional
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    Image as ReportImage,
    PageBreak,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from petronas_solver.core.model import StructuralModel
from petronas_solver.core.unity_check import MemberDesignInput, UnityCheckReport


def _text(value: object) -> str:
    return escape(str(value)).replace("\n", "<br/>")


def _table(rows: list[list[str]], widths: Optional[list[float]] = None) -> Table:
    cell_style = ParagraphStyle(
        "UnityTableCell",
        fontName="Helvetica",
        fontSize=6.5,
        leading=8,
    )
    header_style = ParagraphStyle(
        "UnityTableHeader",
        parent=cell_style,
        textColor=colors.white,
        fontName="Helvetica-Bold",
    )
    data = [
        [
            Paragraph(str(value), header_style if row_index == 0 else cell_style)
            for value in row
        ]
        for row_index, row in enumerate(rows)
    ]
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#153b73")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#9aaec3")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("FONTSIZE", (0, 0), (-1, -1), 6.5),
                ("LEADING", (0, 0), (-1, -1), 8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf3f8")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def generate_unity_check_report(
    model: StructuralModel,
    report: UnityCheckReport,
    destination: str | Path,
    design_inputs: Optional[Mapping[int, MemberDesignInput]] = None,
    diagram_png: Optional[bytes] = None,
) -> Path:
    """Write all member rows, calculation basis, and explicit limitations."""
    path = Path(destination)
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "UnityReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#153b73"),
    )
    body = ParagraphStyle("UnityReportBody", parent=styles["BodyText"], fontSize=8, leading=10)
    small = ParagraphStyle("UnityReportSmall", parent=body, fontSize=6.5, leading=8)
    document = SimpleDocTemplate(
        str(path),
        pagesize=landscape(A4),
        leftMargin=12 * mm,
        rightMargin=12 * mm,
        topMargin=12 * mm,
        bottomMargin=15 * mm,
        title=f"{report.code} {report.format} Unity Check",
        author="Twinfinity Structural Solver",
    )
    story = [
        Paragraph("AISC 360-22 LRFD Unity Check — Screening Report", title),
        Spacer(1, 3 * mm),
        Paragraph(
            f"<b>Project:</b> {_text(model.project_name)} &nbsp;&nbsp; "
            f"<b>Members:</b> {len(model.members):,} &nbsp;&nbsp; "
            f"<b>Results:</b> {'current' if not model.results_stale else 'STALE'}",
            body,
        ),
        Spacer(1, 2 * mm),
        Paragraph(
            "<b>Scope:</b> AISC 360-22 LRFD screening for assigned doubly symmetric "
            "W-shapes. The member checks use AISC E3/E4 compression, F2/F3 major-axis "
            "flexure, F6 minor-axis flexure, G2 web shear, H1 compression-flexure "
            "interaction, and D2/H2 tension-flexure where effective net area is supplied.",
            body,
        ),
        Spacer(1, 2 * mm),
        Paragraph(
            "<b>Interpretation:</b> A numerical ratio is a screening demand/capacity "
            "ratio, not a certified code pass. The current solver is linear-elastic "
            "and first-order; AISC Chapter C second-order/stability requirements, "
            "connections, torsional strength, fatigue, fire, and seismic detailing "
            "are outside this report. Incomplete rows have no pass/fail conclusion.",
            body,
        ),
        Spacer(1, 2 * mm),
        Paragraph(
            "<b>Inputs:</b> Kx, Ky and Kz are required effective-length factors; "
            "Lb is the unbraced length in metres; Ae is the effective net area in "
            "square metres for tensile rupture. The user must verify these values and "
            "the member-to-section mapping. Only source-verified LRFD combinations "
            "are evaluated.",
            body,
        ),
        Spacer(1, 3 * mm),
    ]
    for warning in report.warnings:
        story.append(Paragraph(f"- {_text(warning)}", small))
    story.append(Spacer(1, 3 * mm))
    if diagram_png:
        story.extend(
            (
                PageBreak(),
                Paragraph("3D Model Unity-Ratio Diagram", styles["Heading2"]),
                ReportImage(BytesIO(diagram_png), width=248 * mm, height=165 * mm),
                PageBreak(),
            )
        )

    rows = [[
        "Member",
        "Status",
        "Combination",
        "UC",
        "Station (m)",
        "Kx",
        "Ky",
        "Kz",
        "Lb (m)",
        "Ae (m2)",
        "Axial",
        "Major flexure",
        "Minor flexure",
        "Shear",
        "Notes",
    ]]
    for member_id, result in sorted(report.results.items()):
        design = (design_inputs or {}).get(member_id)
        notes = list(result.reasons)
        if design is not None:
            notes.append(
                f"Design inputs {design.status}: "
                f"{design.source or 'no source citation'}"
            )
        rows.append(
            [
                str(member_id),
                _text(result.status),
                _text(result.governing_combination or "—"),
                "—" if result.unity_ratio is None else f"{result.unity_ratio:.5g}",
                "—" if result.governing_station_m is None else f"{result.governing_station_m:.5g}",
                "—" if design is None or design.Kx is None else f"{design.Kx:.5g}",
                "—" if design is None or design.Ky is None else f"{design.Ky:.5g}",
                "—" if design is None or design.Kz is None else f"{design.Kz:.5g}",
                "—" if design is None or design.Lb_m is None else f"{design.Lb_m:.5g}",
                "—" if design is None or design.Ae_m2 is None else f"{design.Ae_m2:.5g}",
                "—" if result.axial_ratio is None else f"{result.axial_ratio:.5g}",
                "—" if result.major_flexure_ratio is None else f"{result.major_flexure_ratio:.5g}",
                "—" if result.minor_flexure_ratio is None else f"{result.minor_flexure_ratio:.5g}",
                "—" if result.shear_ratio is None else f"{result.shear_ratio:.5g}",
                _text("; ".join(notes)),
            ]
        )
    story.append(
        _table(
            rows,
            [
                14 * mm,
                23 * mm,
                22 * mm,
                13 * mm,
                18 * mm,
                7 * mm,
                7 * mm,
                7 * mm,
                12 * mm,
                12 * mm,
                16 * mm,
                19 * mm,
                19 * mm,
                15 * mm,
                65 * mm,
            ],
        )
    )
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("Calculation detail for evaluated members", styles["Heading2"]))
    detail_rows = [["Member", "Combination", "Calculation steps"]]
    for member_id, result in sorted(report.results.items()):
        if result.calculation:
            detail_rows.append(
                [
                    str(member_id),
                    _text(result.governing_combination),
                    _text("; ".join(result.calculation)),
                ]
            )
    if len(detail_rows) == 1:
        detail_rows.append(["—", "—", "No member has a complete numerical check."])
    story.append(_table(detail_rows, [18 * mm, 28 * mm, 216 * mm]))
    try:
        document.build(story)
    except OSError as error:
        raise OSError(f"Cannot write unity-check report '{path}': {error}") from error
    return path
