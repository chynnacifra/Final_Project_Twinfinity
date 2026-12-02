"""Generate a data-driven A1 landscape project poster."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

from petronas_solver.core.model import StructuralModel
from petronas_solver.outputs.calc_report_pdf import CalculationReportRun


_A1_LANDSCAPE_IN = (841 / 25.4, 594 / 25.4)
_WARNING = "CONCEPTUAL ANALYSIS MODEL — NOT CONSTRUCTION-READY"


@dataclass(frozen=True)
class PosterOptions:
    """Poster presentation metadata."""

    team_members: Sequence[str] = ()
    output_png: Optional[str | Path] = None
    dpi: int = 150
    drawn_by: str = "Petronas Solver"


def _value(source: Any, name: str, default: Any = "") -> Any:
    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


def _fmt(value: Any) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.5g}"
    return str(value)


def _box(ax: Any, title: str) -> None:
    ax.set_facecolor("#f5f8fa")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#9fb3c1")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color="#174a6e", pad=6)


def _draw_model(ax: Any, model: StructuralModel, projection: str = "xy", color_by_type: bool = False) -> None:
    colors = {"BRIDGE": "#c0392b", "BRACE": "#2980b9", "COLUMN": "#222222"}
    for member in model.members.values():
        start, end = model.nodes[member.start], model.nodes[member.end]
        if projection == "xy":
            x, y = (start.x, end.x), (start.y, end.y)
        elif projection == "xz":
            x, y = (start.x, end.x), (start.z, end.z)
        else:
            x, y = (start.y, end.y), (start.z, end.z)
        label = member.member_type.upper()
        color = next((value for key, value in colors.items() if key in label), "#6c7a89") if color_by_type else "#38698a"
        ax.plot(x, y, color=color, linewidth=0.35 if projection != "xy" else 0.55, alpha=0.75)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, color="#dce3e8", linewidth=0.35)
    ax.set_xlabel("Global X (m)" if projection != "yz" else "Global Y (m)", fontsize=8)
    ax.set_ylabel("Global Y (m)" if projection == "xy" else "Global Z (m)", fontsize=8)


def _draw_deformed(ax: Any, model: StructuralModel, run: CalculationReportRun) -> str:
    if run.solver_result is None or not run.solver_result.load_cases:
        _draw_model(ax, model, "xz")
        return "No solved displacement vector supplied"
    case_id, result = next(iter(sorted(run.solver_result.load_cases.items())))
    values = np.asarray(result.displacements, dtype=float)
    if values.size != 6 * len(model.nodes):
        _draw_model(ax, model, "xz")
        return f"{case_id}: invalid displacement vector"
    scale = 50.0
    nodes = sorted(model.nodes)
    displacement = {
        node_id: values[index * 6 : index * 6 + 3] * scale
        for index, node_id in enumerate(nodes)
    }
    for member in model.members.values():
        start, end = model.nodes[member.start], model.nodes[member.end]
        ds, de = displacement[member.start], displacement[member.end]
        ax.plot((start.x, end.x), (start.z, end.z), color="#b9c3c9", linewidth=0.3)
        ax.plot((start.x + ds[0], end.x + de[0]), (start.z + ds[2], end.z + de[2]), color="#c0392b", linewidth=0.4)
    ax.set_xlabel("Global X (m)", fontsize=8)
    ax.set_ylabel("Global Z (m)", fontsize=8)
    ax.grid(True, color="#dce3e8", linewidth=0.35)
    ax.set_aspect("equal", adjustable="datalim")
    return f"{case_id}; visual scale factor {scale:g}"


def _summary_rows(model: StructuralModel, run: CalculationReportRun) -> list[str]:
    rows = [
        f"Nodes: {len(model.nodes):,} | Members: {len(model.members):,} | Supports: {len(model.supports):,}",
        f"Run ID: {run.run_id}",
        f"Run date: {run.run_date}",
        f"Units: {run.units}",
    ]
    if run.solver_result:
        rows.append(f"Solved cases: {', '.join(sorted(run.solver_result.load_cases))}")
    else:
        rows.append("Solved cases: none supplied")
    return rows


def _text_panel(ax: Any, title: str, lines: Sequence[str], fontsize: float = 9) -> None:
    _box(ax, title)
    ax.text(0.02, 0.96, "\n".join(lines), transform=ax.transAxes, va="top", ha="left",
            fontsize=fontsize, linespacing=1.35, wrap=True)


def generate_poster_a1(
    model: StructuralModel,
    output_pdf: str | Path,
    run: Optional[CalculationReportRun] = None,
    options: Optional[PosterOptions] = None,
) -> tuple[Path, Path]:
    """Write an A1 landscape PDF and PNG from the same model/run data."""
    if not isinstance(model, StructuralModel):
        raise TypeError("model must be a StructuralModel")
    if not model.nodes:
        raise ValueError("cannot generate a poster without model nodes")
    analysis = run or CalculationReportRun()
    settings = options or PosterOptions()
    pdf_path = Path(output_pdf)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path = Path(settings.output_png) if settings.output_png else pdf_path.with_suffix(".png")
    figure = plt.figure(figsize=_A1_LANDSCAPE_IN, dpi=settings.dpi)
    figure.patch.set_facecolor("white")
    grid = figure.add_gridspec(12, 24, left=0.025, right=0.975, top=0.92, bottom=0.045, wspace=0.55, hspace=0.8)

    title = figure.add_subplot(grid[0:2, :])
    title.axis("off")
    title.text(0.0, 0.75, "PETRONAS-INSPIRED TWIN TOWERS", fontsize=28, fontweight="bold", color="#174a6e")
    title.text(0.0, 0.32, "Conceptual steel frame solver | Structural Software Final Project", fontsize=15, color="#38698a")
    title.text(1.0, 0.72, "Topic assigned by the course professor.", ha="right", fontsize=11, fontweight="bold")
    title.text(1.0, 0.35, "Team: " + (", ".join(settings.team_members) or "Not supplied"), ha="right", fontsize=10)
    title.axhline(0.08, color="#174a6e", linewidth=2)

    architectural = figure.add_subplot(grid[2:6, 0:6])
    _box(architectural, "Architectural render | actual model projection")
    _draw_model(architectural, model, "xz", color_by_type=True)
    architectural.legend(handles=[Line2D([], [], color="#222222", label="primary"),
                                  Line2D([], [], color="#c0392b", label="skybridge"),
                                  Line2D([], [], color="#2980b9", label="braces")], fontsize=7, loc="upper right")

    structural = figure.add_subplot(grid[2:6, 6:12])
    _box(structural, "Structural render | analytical members")
    _draw_model(structural, model, "xy")

    plan = figure.add_subplot(grid[6:9, 0:6])
    _box(plan, "Annotated plan")
    _draw_model(plan, model, "xy")
    plan.text(0.02, 0.02, "Grid: model node/member coordinates | X = tower-to-tower", transform=plan.transAxes, fontsize=7)

    elevation = figure.add_subplot(grid[6:9, 6:12])
    _box(elevation, "Annotated elevation")
    _draw_model(elevation, model, "xz")
    elevation.text(0.02, 0.02, "Levels: Z-up; floor height input = 3.0 m", transform=elevation.transAxes, fontsize=7)

    workflow = figure.add_subplot(grid[2:6, 12:18])
    _text_panel(workflow, "Workflow", [
        "1  Import CSV / model data",
        "2  Check IDs, properties, supports, releases",
        "3  Generate declared load cases",
        "4  Assemble sparse linear stiffness",
        "5  Solve basic cases",
        "6  Recover forces, drift, reactions",
        "7  Export report, drawings, CSVs",
    ])
    method = figure.add_subplot(grid[2:6, 18:24])
    _text_panel(method, "Numerical method", [
        "3D frame elements, 6 DOF/node",
        "Global axes: X, Y, Z-up",
        "Sparse CSC assembly and factorization",
        "Rigid diaphragm transformation where enabled",
        "Linear elastic superposition only",
        "Results are conceptual and not design approval",
    ])

    loads = figure.add_subplot(grid[6:9, 12:18])
    load_lines = ["Basic load cases: D, SD, L, WX, WY, EX, EY"]
    for name, value in analysis.load_calculations.items():
        load_lines.append(f"{name}: {_fmt(value)}")
    if not analysis.load_calculations:
        load_lines.append("No load summary supplied by this run")
    _text_panel(loads, "Loads summary", load_lines, fontsize=8)

    findings = figure.add_subplot(grid[6:9, 18:24])
    _text_panel(findings, "Key findings / limitations", [
        "Conceptual steel model; trial sections remain subject to review.",
        "No member design metrics are reported.",
        "NSCP-dependent inputs must be source-checked and marked verified.",
        "A 264 m building requires dynamic analysis in real design.",
        "Full-model singularity or stale results must be shown as warnings.",
    ], fontsize=8)

    force_ax = figure.add_subplot(grid[9:12, 0:8])
    _box(force_ax, "Force diagram | supplied run data")
    if analysis.member_forces:
        case_id, recovery = next(iter(sorted(analysis.member_forces.items())))
        member_id, stations = next(iter(sorted(recovery.stations.items())))
        x = [station.position_m for station in stations]
        y = [station.axial_n / 1000.0 for station in stations]
        force_ax.plot(x, y, color="#c0392b", linewidth=1.5)
        force_ax.set_xlabel("Member position (m)", fontsize=8)
        force_ax.set_ylabel("Axial force (kN)", fontsize=8)
        force_ax.set_title(f"{case_id} | member {member_id}", fontsize=8, loc="right")
    else:
        force_ax.text(0.05, 0.85, "No member-force recovery supplied by this run.", transform=force_ax.transAxes, fontsize=9)

    deformed_ax = figure.add_subplot(grid[9:12, 8:16])
    _box(deformed_ax, "Deformed shape | supplied run data")
    deformed_label = _draw_deformed(deformed_ax, model, analysis)
    deformed_ax.text(0.02, 0.02, deformed_label, transform=deformed_ax.transAxes, fontsize=7)

    evidence = figure.add_subplot(grid[9:12, 16:24])
    evidence_lines = ["Validation evidence"]
    if analysis.validation_evidence:
        evidence_lines.extend(
            str(_value(item, "result", item))
            for item in analysis.validation_evidence[:8]
        )
    else:
        evidence_lines.append("No benchmark schedule supplied by this run.")
    evidence_lines.extend(["", "Run summary", *_summary_rows(model, analysis)])
    _text_panel(evidence, "Benchmarks and run identity", evidence_lines, fontsize=7.5)

    figure.text(0.025, 0.012, _WARNING, color="#9b1c1c", fontsize=9, fontweight="bold")
    figure.text(0.975, 0.012, f"Generated by {settings.drawn_by} | {analysis.run_id}", ha="right", fontsize=8, color="#555555")
    if model.results_stale:
        figure.text(0.5, 0.5, "STALE RESULTS", transform=figure.transFigure, ha="center", va="center",
                    rotation=30, fontsize=44, color="#b00000", alpha=0.12, fontweight="bold")
    figure.savefig(pdf_path, format="pdf", dpi=settings.dpi, metadata={"Title": "Petronas A1 poster", "Author": settings.drawn_by})
    figure.savefig(png_path, format="png", dpi=settings.dpi)
    plt.close(figure)
    return pdf_path, png_path


write_poster_a1 = generate_poster_a1

__all__ = ["PosterOptions", "generate_poster_a1", "write_poster_a1"]
