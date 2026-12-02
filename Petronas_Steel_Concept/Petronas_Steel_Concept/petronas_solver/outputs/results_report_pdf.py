"""Generate selectable, data-driven model and analysis result reports."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Flowable,
    Image as ReportImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from petronas_solver.core.model import StructuralModel
from petronas_solver.core.solver import LoadCaseResult, SolverResult
from petronas_solver.loads.combinations import CombinedResult, CombinationDefinition
from petronas_solver.views.structural import (
    StructuralViewError,
    plot_axial_force,
    plot_deformed_shape,
    plot_force_diagrams,
    plot_result_contour,
    recover_selected_member_forces,
)

REPORT_SECTIONS = {
    "overview": "Project overview and assumptions",
    "nodes": "Nodes",
    "members": "Members",
    "supports": "Supports",
    "load_cases": "Load cases",
    "combinations": "Load combinations",
    "summary": "Analysis summary",
    "displacements": "Displacements",
    "reactions": "Reactions",
    "envelopes": "Member and story envelopes",
    "member_forces": "Member force results",
    "diagrams": "Response diagrams",
}

_FORCE_NAMES = ("FX", "FY", "FZ", "MX", "MY", "MZ")
_RELEASE_NAMES = ("UX", "UY", "UZ", "RX", "RY", "RZ")
_ILLUSTRATIVE_RESULT_STATUS = "Illustrative Results"
_MEMBER_FORCE_COMPONENTS = (
    ("N", "axial", "ux", "Forces"),
    ("Vy", "shear_y", "uy", "Forces"),
    ("Vz", "shear_z", "uz", "Forces"),
    ("T", "torsion", "rx", "Moment"),
    ("My", "moment_y", "ry", "Moment"),
    ("Mz", "moment_z", "rz", "Moment"),
)


class _UnitSpec(Protocol):
    symbol: str


class ReportUnitProfile(Protocol):
    def unit(self, category: str) -> _UnitSpec: ...

    def from_si(self, value: float, category: str) -> float: ...


@dataclass(frozen=True)
class _ReportUnit:
    symbol: str


class _SIUnitProfile:
    _UNITS = {
        "Length": "m",
        "Deflections": "m",
        "Forces": "N",
        "Moment": "N·m",
    }

    def unit(self, category: str) -> _ReportUnit:
        return _ReportUnit(self._UNITS[category])

    @staticmethod
    def from_si(value: float, _category: str) -> float:
        return value


def _format(value: object, digits: int = 6) -> str:
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "—"
        return f"{float(value):.{digits}g}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def _result_vectors(
    result: SolverResult | CombinedResult, case_id: str
) -> tuple[np.ndarray, np.ndarray, LoadCaseResult | None]:
    if isinstance(result, CombinedResult):
        return (
            np.asarray(result.displacements, dtype=float),
            np.asarray(result.reactions, dtype=float),
            None,
        )
    case = result.load_cases.get(case_id)
    if case is None:
        raise ValueError(f"solver results do not contain load case {case_id!r}")
    return (
        np.asarray(case.displacements, dtype=float),
        np.asarray(case.reactions, dtype=float),
        case,
    )


def _report_table(
    rows: Sequence[Sequence[object]],
    *,
    col_widths: Sequence[float] | None = None,
    font_size: float = 7,
) -> Table:
    cell_style = ParagraphStyle(
        "ResultsReportTableCell",
        parent=getSampleStyleSheet()["BodyText"],
        fontSize=font_size,
        leading=font_size + 2,
    )
    table = Table(
        [
            [Paragraph(escape(_format(value)), cell_style) for value in row]
            for row in rows
        ],
        colWidths=col_widths,
        repeatRows=1,
        hAlign="LEFT",
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17466b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bac7d1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf3f7")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("LEADING", (0, 0), (-1, -1), font_size + 2),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _section(
    story: list[Flowable],
    styles: Mapping[str, ParagraphStyle],
    title: str,
    explanation: str,
) -> None:
    story.append(Paragraph(escape(title), styles["Heading1"]))
    story.append(Paragraph(escape(explanation), styles["BodyText"]))
    story.append(Spacer(1, 2 * mm))


def _release_text(releases: Sequence[bool]) -> str:
    return ", ".join(
        name for name, released in zip(_RELEASE_NAMES, releases) if released
    ) or "None"


def _append_diagrams(
    story: list[Flowable],
    model: StructuralModel,
    results: Mapping[str, SolverResult | CombinedResult],
    case_id: str,
) -> list[BytesIO]:
    if case_id not in results:
        story.append(Paragraph("No solved case is available for the selected diagram.", getSampleStyleSheet()["BodyText"]))
        return []
    if not model.members:
        story.append(Paragraph("The model has no members to plot.", getSampleStyleSheet()["BodyText"]))
        return []

    chart_buffers: list[BytesIO] = []
    styles = getSampleStyleSheet()
    def append_diagram(
        title: str, build_figure: Callable[[], Figure]
    ) -> None:
        story.append(Paragraph(escape(title), styles["Heading3"]))
        figure = None
        try:
            figure = build_figure()
            buffer = BytesIO()
            figure.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
            buffer.seek(0)
            chart_buffers.append(buffer)
            image = ReportImage(buffer)
            scale = min(170 * mm / image.imageWidth, 100 * mm / image.imageHeight)
            image.drawWidth = image.imageWidth * scale
            image.drawHeight = image.imageHeight * scale
            story.append(image)
            story.append(Spacer(1, 3 * mm))
        except (StructuralViewError, ValueError, RuntimeError) as error:
            story.append(
                Paragraph(
                    escape(f"Diagram unavailable for {case_id}: {_format(error)}"),
                    styles["BodyText"],
                )
            )
        finally:
            if figure is not None:
                plt.close(figure)

    displacements, reactions, _ = _result_vectors(results[case_id], case_id)
    append_diagram(
        "Deformed shape (50× visual exaggeration)",
        lambda: plot_deformed_shape(
            model,
            displacements,
            case_id=case_id,
            scale_factor=50.0,
        )[0],
    )
    append_diagram(
        "Reaction contour",
        lambda: plot_result_contour(
            model,
            reactions,
            result_type="reaction",
            case_id=case_id,
        )[0],
    )
    try:
        recovery = recover_selected_member_forces(
            model, results, case_id, model.members, max_members=None
        )
    except (StructuralViewError, ValueError, RuntimeError) as error:
        story.append(
            Paragraph(
                escape(
                    f"Member response diagrams unavailable for {case_id}: {_format(error)}"
                ),
                styles["BodyText"],
            )
        )
        return chart_buffers
    append_diagram(
        "Axial force diagram",
        lambda: plot_axial_force(model, recovery, model.members, case_id=case_id)[0],
    )
    append_diagram(
        "Shear force diagram",
        lambda: plot_force_diagrams(
            model, recovery, model.members, "shear_y", case_id=case_id
        )[0],
    )
    append_diagram(
        "Bending moment diagram",
        lambda: plot_force_diagrams(
            model, recovery, model.members, "moment_y", case_id=case_id
        )[0],
    )
    return chart_buffers


def _append_member_force_details(
    story: list[Flowable],
    model: StructuralModel,
    results: Mapping[str, SolverResult | CombinedResult],
    case_id: str,
    unit_profile: ReportUnitProfile,
) -> None:
    styles = getSampleStyleSheet()
    try:
        recovery = recover_selected_member_forces(
            model,
            results,
            case_id,
            model.members,
            max_members=None,
        )
    except (StructuralViewError, ValueError, RuntimeError) as error:
        story.append(
            Paragraph(
                escape(f"Member force recovery unavailable: {_format(error)}"),
                styles["BodyText"],
            )
        )
        return

    force_unit = unit_profile.unit("Forces").symbol
    moment_unit = unit_profile.unit("Moment").symbol
    length_unit = unit_profile.unit("Length").symbol
    component_headers = []
    for label, _quantity, _dof, category in _MEMBER_FORCE_COMPONENTS:
        unit = force_unit if category == "Forces" else moment_unit
        component_headers.extend(
            (
                f"{label} start ({unit})",
                f"{label} end ({unit})",
            )
        )
    end_rows: list[list[object]] = [
        ["Case / combination", "Member", *component_headers]
    ]
    for member_id, end_forces in sorted(recovery.end_forces.items()):
        start = end_forces.at_end("start")
        end = end_forces.at_end("end")
        values: list[object] = [case_id, member_id]
        for _label, _quantity, dof, category in _MEMBER_FORCE_COMPONENTS:
            values.extend(
                (
                    unit_profile.from_si(start[dof], category),
                    unit_profile.from_si(end[dof], category),
                )
            )
        end_rows.append(values)
    if len(end_rows) == 1:
        end_rows.append(["No member end-force results"] + ["—"] * 13)
    story.append(Paragraph("Local member end actions", styles["Heading3"]))
    story.append(
        Paragraph(
            "End actions are reported in local member axes at the start and end "
            "nodes. Sign follows the resisting nodal-action convention.",
            styles["BodyText"],
        )
    )
    force_column_widths = [34 * mm, 12 * mm] + [10.8 * mm] * 12
    story.append(
        _report_table(
            end_rows,
            col_widths=force_column_widths,
            font_size=5.5,
        )
    )
    story.append(Spacer(1, 3 * mm))

    extrema_headers = ["Case / combination", "Member"]
    for label, _quantity, _dof, category in _MEMBER_FORCE_COMPONENTS:
        unit = force_unit if category == "Forces" else moment_unit
        extrema_headers.extend(
            (
                f"{label} min ({unit}) @ x ({length_unit})",
                f"{label} max ({unit}) @ x ({length_unit})",
            )
        )
    extrema_rows: list[list[object]] = [extrema_headers]
    for member_id in sorted(recovery.stations):
        values = [case_id, member_id]
        for _label, quantity, _dof, category in _MEMBER_FORCE_COMPONENTS:
            minimum, maximum = recovery.extrema_for(member_id, quantity)
            values.extend(
                (
                    f"{_format(unit_profile.from_si(minimum.value, category))} "
                    f"@ {_format(unit_profile.from_si(minimum.position_m, 'Length'))}",
                    f"{_format(unit_profile.from_si(maximum.value, category))} "
                    f"@ {_format(unit_profile.from_si(maximum.position_m, 'Length'))}",
                )
            )
        extrema_rows.append(values)
    if len(extrema_rows) == 1:
        extrema_rows.append(["No station-extrema results"] + ["—"] * 13)
    story.append(Paragraph("Member internal-force extrema", styles["Heading3"]))
    story.append(
        Paragraph(
            "Minimum and maximum values are sampled at 11 member stations; "
            "x is measured from each member's start node.",
            styles["BodyText"],
        )
    )
    story.append(
        _report_table(
            extrema_rows,
            col_widths=force_column_widths,
            font_size=5.5,
        )
    )


def generate_results_report(
    model: StructuralModel,
    results: Mapping[str, SolverResult | CombinedResult],
    output_path: str | Path,
    *,
    sections: Sequence[str] = tuple(REPORT_SECTIONS),
    combination_definitions: Sequence[CombinationDefinition] = (),
    diagram_case_id: str = "",
    unit_profile: ReportUnitProfile | None = None,
) -> Path:
    """Write the selected model and analysis sections to one PDF file."""
    if not isinstance(model, StructuralModel):
        raise TypeError("model must be a StructuralModel")
    unknown_sections = set(sections) - set(REPORT_SECTIONS)
    if unknown_sections:
        raise ValueError(f"unknown report sections: {sorted(unknown_sections)}")
    if not sections:
        raise ValueError("select at least one report section")
    if unit_profile is None:
        unit_profile = _SIUnitProfile()

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sample = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle(
            "ResultsReportTitle",
            parent=sample["Title"],
            fontSize=19,
            leading=23,
            textColor=colors.HexColor("#17466b"),
        ),
        "Heading1": ParagraphStyle(
            "ResultsReportHeading1",
            parent=sample["Heading1"],
            fontSize=13,
            leading=16,
            textColor=colors.HexColor("#17466b"),
            spaceBefore=9,
            spaceAfter=5,
        ),
        "Heading2": sample["Heading2"],
        "BodyText": ParagraphStyle(
            "ResultsReportBody",
            parent=sample["BodyText"],
            fontSize=8.5,
            leading=11,
            spaceAfter=5,
        ),
    }
    story: list[Flowable] = [
        Paragraph("Structural Model and Results Report", styles["Title"]),
        Paragraph(
            f"{escape(_format(model.project_name))}<br/>"
            f"Generated {datetime.now(timezone.utc).isoformat(timespec='minutes')}<br/>"
            f"Units: {unit_profile.unit('Length').symbol}, "
            f"{unit_profile.unit('Forces').symbol}, "
            f"{unit_profile.unit('Moment').symbol}",
            styles["BodyText"],
        ),
        Spacer(1, 5 * mm),
    ]

    if "overview" in sections:
        _section(
            story,
            styles,
            REPORT_SECTIONS["overview"],
            "This report reflects the current model data and solved results supplied to the report builder. "
            "Results marked stale must not be used; solve again after model changes.",
        )
        story.append(
            _report_table(
                [
                    ["Item", "Value"],
                    ["Project", model.project_name],
                    ["Result freshness", "STALE — solve again" if model.results_stale else "Current"],
                    ["Nodes", len(model.nodes)],
                    ["Members", len(model.members)],
                    ["Supports", len(model.supports)],
                    ["Diaphragms", len(model.diaphragms)],
                    ["Load cases", len(model.load_cases)],
                    ["Solved cases and combinations", len(results)],
                    ["Unit system", model.unit_system_name],
                    *[
                        [f"Assumption: {name}", value]
                        for name, value in sorted(model.analysis_assumptions.items())
                    ],
                    *[
                        [f"Analysis limit: {name}", value]
                        for name, value in sorted(model.analysis_limits.items())
                    ],
                    *[
                        [
                            f"Diaphragm {item.id}: {item.name}",
                            f"{item.tower}, floor {item.floor}; master node "
                            f"{item.master_node}; linked nodes {len(item.node_ids)}; "
                            f"DOFs {', '.join(item.dofs)}",
                        ]
                        for item in sorted(
                            model.diaphragms.values(), key=lambda diaphragm: diaphragm.id
                        )
                    ],
                ]
            )
        )
        story.append(
            Paragraph(
                "Model geometry is reported in the selected display units. Solver load vectors are stored in SI; "
                "the report converts values for display. Load-combination verification status and source are "
                "shown as entered and are not independently validated by this report.",
                styles["BodyText"],
            )
        )

    if "nodes" in sections:
        _section(
            story,
            styles,
            REPORT_SECTIONS["nodes"],
            "Node IDs are sorted; coordinates are the model geometry in the selected display units.",
        )
        rows: list[list[object]] = [["Node", "X", "Y", "Z", "Story", "Grid"]]
        length_unit = unit_profile.unit("Length").symbol
        rows[0][1:4] = [f"X ({length_unit})", f"Y ({length_unit})", f"Z ({length_unit})"]
        rows.extend(
            [
                node.id,
                unit_profile.from_si(node.x, "Length"),
                unit_profile.from_si(node.y, "Length"),
                unit_profile.from_si(node.z, "Length"),
                node.story if node.story is not None else "—",
                node.grid or "—",
            ]
            for node in sorted(model.nodes.values(), key=lambda item: item.id)
        )
        if len(rows) == 1:
            rows.append(["No nodes", "—", "—", "—", "—", "—"])
        story.append(_report_table(rows))

    if "members" in sections:
        _section(
            story,
            styles,
            REPORT_SECTIONS["members"],
            "Assignments and end-release flags are listed directly from the current model; unassigned properties remain explicit.",
        )
        rows = [[
            "Member", "Type", "Start node", "End node", "Section", "Material",
            "Beta (deg)", "Released DOFs (start / end)",
        ]]
        for member in sorted(model.members.values(), key=lambda item: item.id):
            rows.append(
                [
                    member.id,
                    member.member_type,
                    member.start,
                    member.end,
                    member.section_label or "UNASSIGNED",
                    member.material_label or "UNASSIGNED",
                    member.beta_deg,
                    f"{_release_text(member.releases_start)} / {_release_text(member.releases_end)}",
                ]
            )
        if len(rows) == 1:
            rows.append(["No members"] + ["—"] * 7)
        story.append(_report_table(rows))

    if "supports" in sections:
        _section(
            story,
            styles,
            REPORT_SECTIONS["supports"],
            "Restraint order is UX, UY, UZ, RX, RY, RZ; fixed and free DOFs are shown for each supported node.",
        )
        rows = [["Node", "UX", "UY", "UZ", "RX", "RY", "RZ"]]
        rows.extend(
            [support.node_id] + ["Fixed" if fixed else "Free" for fixed in support.restraints]
            for support in sorted(model.supports.values(), key=lambda item: item.node_id)
        )
        if len(rows) == 1:
            rows.append(["No supports"] + ["—"] * 6)
        story.append(_report_table(rows))

    if "load_cases" in sections:
        _section(
            story,
            styles,
            REPORT_SECTIONS["load_cases"],
            "Applied nodal loads are listed by load case and node. Force and moment components use the selected force and moment units.",
        )
        force_unit = unit_profile.unit("Forces").symbol
        moment_unit = unit_profile.unit("Moment").symbol
        rows = [["Load case", "Node", "FX", "FY", "FZ", "MX", "MY", "MZ"]]
        rows[0][2:5] = [f"{name} ({force_unit})" for name in _FORCE_NAMES[:3]]
        rows[0][5:8] = [f"{name} ({moment_unit})" for name in _FORCE_NAMES[3:]]
        for case_name, nodal_loads in sorted(model.load_cases.items()):
            if not nodal_loads:
                rows.append([case_name, "No applied nodal loads"] + ["—"] * 6)
            for node_id, components in sorted(nodal_loads.items()):
                values = [
                    unit_profile.from_si(float(value), "Forces" if index < 3 else "Moment")
                    for index, value in enumerate(components)
                ]
                rows.append([case_name, node_id] + values)
        if len(rows) == 1:
            rows.append(["No load cases", "—"] + ["—"] * 6)
        story.append(_report_table(rows))

    if "combinations" in sections:
        _section(
            story,
            styles,
            REPORT_SECTIONS["combinations"],
            "Combination factors, category, verification status, and source are included exactly as configured. "
            "Illustrative Results are based on demonstration assumptions and are not validated engineering results.",
        )
        rows = [["ID", "Name", "Category", "Status", "Factors", "Source"]]
        for definition in sorted(combination_definitions, key=lambda item: item.id):
            factors = ", ".join(
                f"{case}: {term.direction:+d} × "
                f"{'UNSET' if term.factor is None else _format(term.factor)}"
                for case, term in sorted(definition.factors.items())
            )
            rows.append(
                [
                    definition.id,
                    definition.name,
                    definition.category,
                    (
                        _ILLUSTRATIVE_RESULT_STATUS
                        if definition.status == "UNVERIFIED"
                        else definition.status
                    ),
                    factors,
                    definition.source or "No source supplied",
                ]
            )
        if len(rows) == 1:
            rows.append(["No combinations", "—", "—", "—", "—", "—"])
        story.append(_report_table(rows))

    if "summary" in sections:
        _section(
            story,
            styles,
            REPORT_SECTIONS["summary"],
            "Displacement maxima use the resultant translational movement at each node. "
            "Reaction maxima use the largest absolute support-force component. "
            "Residual norms describe numerical equilibrium, not design adequacy. "
            "Compare movements and forces with project-specific acceptance criteria; "
            "this report does not apply design limits or certify capacity.",
        )
        rows = [[
            "Case / combination", "Max translation", "Max support reaction",
            "Residual norm", "Free residual norm",
        ]]
        rows[0][1] = f"Max translation ({unit_profile.unit('Deflections').symbol})"
        rows[0][2] = f"Max support reaction ({unit_profile.unit('Forces').symbol})"
        for case_id, result in sorted(results.items()):
            displacement, reactions, solver_case = _result_vectors(result, case_id)
            expected = 6 * len(model.nodes)
            if displacement.shape != (expected,) or reactions.shape != (expected,):
                raise ValueError(f"result vectors for {case_id!r} do not match model nodes")
            translations = displacement.reshape((-1, 6))[:, :3]
            max_translation = (
                float(np.max(np.linalg.norm(translations, axis=1)))
                if translations.size
                else 0.0
            )
            node_positions = {node_id: index for index, node_id in enumerate(sorted(model.nodes))}
            support_values = [
                abs(float(reactions[node_positions[node_id] * 6 + dof]))
                for node_id in model.supports
                for dof in range(3)
            ]
            max_reaction = max(support_values, default=0.0)
            rows.append(
                [
                    case_id,
                    unit_profile.from_si(max_translation, "Deflections"),
                    unit_profile.from_si(max_reaction, "Forces"),
                    _format(solver_case.residual_norm) if solver_case is not None else "—",
                    _format(solver_case.free_residual_norm) if solver_case is not None else "—",
                ]
            )
        if len(rows) == 1:
            rows.append(["No solved results"] + ["—"] * 4)
        story.append(_report_table(rows))

    if "displacements" in sections:
        _section(
            story,
            styles,
            REPORT_SECTIONS["displacements"],
            "All available solved cases and combinations are included. Translational and rotational components are shown separately.",
        )
        deflection_unit = unit_profile.unit("Deflections").symbol
        rows = [[
            "Case / combination", "Node", f"UX ({deflection_unit})",
            f"UY ({deflection_unit})", f"UZ ({deflection_unit})",
            "RX (rad)", "RY (rad)", "RZ (rad)",
        ]]
        node_ids = sorted(model.nodes)
        for case_id, result in sorted(results.items()):
            displacement, _, _ = _result_vectors(result, case_id)
            if displacement.shape != (6 * len(node_ids),):
                raise ValueError(f"displacement result for {case_id!r} does not match model nodes")
            for index, node_id in enumerate(node_ids):
                values = displacement[index * 6 : index * 6 + 6]
                converted = [
                    unit_profile.from_si(float(value), "Deflections") if dof < 3 else float(value)
                    for dof, value in enumerate(values)
                ]
                rows.append([case_id, node_id] + converted)
        if len(rows) == 1:
            rows.append(["No solved results"] + ["—"] * 7)
        story.append(_report_table(rows))

    if "reactions" in sections:
        _section(
            story,
            styles,
            REPORT_SECTIONS["reactions"],
            "Support reactions are listed for every available solved case and combination at restrained nodes.",
        )
        force_unit = unit_profile.unit("Forces").symbol
        moment_unit = unit_profile.unit("Moment").symbol
        rows = [[
            "Case / combination", "Support node",
            f"FX ({force_unit})", f"FY ({force_unit})", f"FZ ({force_unit})",
            f"MX ({moment_unit})", f"MY ({moment_unit})", f"MZ ({moment_unit})",
        ]]
        node_positions = {node_id: index for index, node_id in enumerate(sorted(model.nodes))}
        for case_id, result in sorted(results.items()):
            _, reactions, _ = _result_vectors(result, case_id)
            if reactions.shape != (6 * len(model.nodes),):
                raise ValueError(f"reaction result for {case_id!r} does not match model nodes")
            for node_id in sorted(model.supports):
                values = reactions[node_positions[node_id] * 6 : node_positions[node_id] * 6 + 6]
                converted = [
                    unit_profile.from_si(float(value), "Forces" if dof < 3 else "Moment")
                    for dof, value in enumerate(values)
                ]
                rows.append([case_id, node_id] + converted)
        if len(rows) == 1:
            rows.append(["No solved results"] + ["—"] * 7)
        story.append(_report_table(rows))

    if "envelopes" in sections:
        _section(
            story,
            styles,
            REPORT_SECTIONS["envelopes"],
            "Envelope values are reported only when supplied in solved combinations; member and story response values are not inferred.",
        )
        rows = [["Combination", "Kind", "Entity", "Quantity", "Location", "Value"]]
        for case_id, result in sorted(results.items()):
            if not isinstance(result, CombinedResult):
                continue
            for kind, responses in (
                ("Member", result.member_responses),
                ("Story", result.story_responses),
                ("Support", result.support_responses),
            ):
                for key, value in sorted(
                    responses.items(),
                    key=lambda item: (
                        item[0].entity_id,
                        item[0].quantity,
                        item[0].location,
                    ),
                ):
                    rows.append(
                        [
                            case_id,
                            kind,
                            key.entity_id,
                            key.quantity,
                            key.location or "—",
                            value,
                        ]
                    )
        if len(rows) == 1:
            rows.append(["No envelope data supplied"] + ["—"] * 5)
        story.append(_report_table(rows))

    if "member_forces" in sections:
        _section(
            story,
            styles,
            REPORT_SECTIONS["member_forces"],
            "All solved cases and combinations are included. End actions are local "
            "member-axis resisting actions. Station extrema are sampled along each "
            "member; their signs follow the local-axis convention. These are "
            "analysis results, not member-capacity or code-compliance checks.",
        )
        if not results:
            story.append(
                Paragraph(
                    "No solved cases or combinations are available.",
                    styles["BodyText"],
                )
            )
        elif not model.members:
            story.append(
                Paragraph(
                    "The model has no members for member-force recovery.",
                    styles["BodyText"],
                )
            )
        else:
            for case_id in sorted(results):
                story.append(
                    Paragraph(
                        f"Case / combination: {escape(case_id)}",
                        styles["Heading2"],
                    )
                )
                _append_member_force_details(
                    story,
                    model,
                    results,
                    case_id,
                    unit_profile,
                )

    chart_buffers: list[BytesIO] = []
    if "diagrams" in sections:
        _section(
            story,
            styles,
            REPORT_SECTIONS["diagrams"],
            "Every solved case and combination receives a deformed-shape plot "
            "(50× visual exaggeration), reaction contour, axial-force, shear-Y, "
            "and bending-moment-Y plots. The selected case is ordered first. "
            "Member force plots use local axes; plot axes use solver units.",
        )
        if not results or not model.members:
            story.append(
                Paragraph(
                    "Solved cases and at least one member are required to plot results.",
                    styles["BodyText"],
                )
            )
        else:
            case_ids = sorted(results)
            if diagram_case_id in case_ids:
                case_ids.remove(diagram_case_id)
                case_ids.insert(0, diagram_case_id)
            for case_id in case_ids:
                story.append(
                    Paragraph(
                        f"Case / combination: {escape(case_id)}",
                        styles["Heading2"],
                    )
                )
                chart_buffers.extend(
                    _append_diagrams(story, model, results, case_id)
                )

    document = SimpleDocTemplate(
        str(destination),
        pagesize=A4,
        rightMargin=17 * mm,
        leftMargin=17 * mm,
        topMargin=17 * mm,
        bottomMargin=18 * mm,
        title=f"{model.project_name} results report",
        author="Petronas Solver",
    )

    def draw_footer(canvas: Any, _document: Any) -> None:
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#bac7d1"))
        canvas.line(17 * mm, 13 * mm, A4[0] - 17 * mm, 13 * mm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#586570"))
        footer = (
            "STALE RESULTS — solve again before use"
            if model.results_stale
            else "Structural analysis report — verify inputs and result freshness"
        )
        canvas.drawString(17 * mm, 8 * mm, footer)
        canvas.drawRightString(A4[0] - 17 * mm, 8 * mm, f"Page {canvas.getPageNumber()}")
        canvas.restoreState()

    document.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)
    chart_buffers.clear()
    return destination


__all__ = ["REPORT_SECTIONS", "generate_results_report"]
