"""Generate coordinated vector drawing sheets from the actual frame model."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable, Optional, Sequence

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

from petronas_solver.core.model import Member, StructuralModel


_NOTE = "Conceptual analysis model, not construction-ready."
_ZONES = (("F1-48", 1, 48), ("F49-68", 49, 68), ("F69-80", 69, 80), ("F81-88", 81, 88))
_SHEETS = (
    ("S-101", "Typical floor plans by setback zone"),
    ("S-102", "Skybridge plans — floors 41 and 42"),
    ("S-103", "Roof plan"),
    ("S-201", "Front elevation"),
    ("S-202", "Side elevation"),
    ("S-301", "Representative section through skybridge"),
)


@dataclass(frozen=True)
class DrawingOptions:
    """Presentation metadata for an automatically generated drawing set."""

    drawn_by: str = "Petronas Solver"
    project_name: Optional[str] = None
    drawing_date: str = ""
    plan_scale: str = "NTS (model coordinates in metres)"
    elevation_scale: str = "NTS (model coordinates in metres)"
    label_limit: int = 80


def _drawing_date(options: DrawingOptions) -> str:
    return options.drawing_date or date.today().isoformat()


def _node_level(model: StructuralModel, node_id: int) -> int:
    return int(round(model.nodes[node_id].z / 3.0))


def _floor_members(model: StructuralModel, floor: int) -> list[Member]:
    members = []
    for member in model.members.values():
        if _node_level(model, member.start) == floor and _node_level(model, member.end) == floor:
            members.append(member)
    return members


def _members_between_floors(model: StructuralModel, first: int, last: int) -> Iterable[Member]:
    for member in model.members.values():
        start = _node_level(model, member.start)
        end = _node_level(model, member.end)
        if first <= start <= last or first <= end <= last:
            yield member


def _section_label(member: Member) -> str:
    return member.section_label or "UNASSIGNED"


def _member_color(member: Member) -> str:
    if member.member_type.startswith("BRIDGE_"):
        return "#c0392b"
    if "BRACE" in member.member_type.upper():
        return "#2980b9"
    if "COLUMN" in member.member_type.upper():
        return "#222222"
    return "#6c7a89"


def _new_figure(title: str) -> tuple[plt.Figure, plt.Axes]:
    figure, axes = plt.subplots(figsize=(11.69, 8.27))
    figure.subplots_adjust(left=0.07, right=0.97, bottom=0.13, top=0.91)
    axes.set_title(title, loc="left", fontsize=15, fontweight="bold")
    axes.set_aspect("equal", adjustable="datalim")
    axes.grid(True, color="#dce3e8", linewidth=0.45)
    return figure, axes


def _title_block(
    figure: plt.Figure,
    axes: plt.Axes,
    *,
    model: StructuralModel,
    sheet: str,
    title: str,
    options: DrawingOptions,
    scale: str,
) -> None:
    project = options.project_name or model.project_name
    figure.text(0.07, 0.055, _NOTE, fontsize=8, color="#9b1c1c")
    figure.text(
        0.97,
        0.035,
        f"{project} | {sheet} | {title}\nScale: {scale} | Date: {_drawing_date(options)} | Drawn by: {options.drawn_by}",
        ha="right",
        va="bottom",
        fontsize=8,
        bbox={"boxstyle": "square,pad=0.35", "facecolor": "white", "edgecolor": "#333333"},
    )
    figure.text(0.07, 0.035, "PETRONAS-INSPIRED TWIN TOWERS", fontsize=8, fontweight="bold")
    axes.set_xlabel("Global X (m)")
    axes.set_ylabel("Global Y (m)" if "elevation" not in title.lower() and "section" not in title.lower() else "Global Z (m)")


def _grid_bubbles(axes: plt.Axes, x_values: Sequence[float], y_values: Sequence[float]) -> None:
    for index, value in enumerate(sorted(set(round(float(x), 3) for x in x_values)), 1):
        axes.axvline(value, color="#b4c0c8", linewidth=0.45, linestyle="--", zorder=0)
        axes.text(value, 1.01, str(index), transform=axes.get_xaxis_transform(), ha="center", va="bottom", fontsize=7,
                  bbox={"boxstyle": "circle", "facecolor": "white", "edgecolor": "#666666"})
    for index, value in enumerate(sorted(set(round(float(y), 3) for y in y_values)), 1):
        axes.axhline(value, color="#b4c0c8", linewidth=0.45, linestyle="--", zorder=0)
        axes.text(1.005, value, str(index), transform=axes.get_yaxis_transform(), ha="left", va="center", fontsize=7,
                  bbox={"boxstyle": "circle", "facecolor": "white", "edgecolor": "#666666"})


def _plan_sheet(
    model: StructuralModel,
    *,
    sheet: str,
    title: str,
    floors: Sequence[int],
    options: DrawingOptions,
    pdf: PdfPages,
) -> None:
    figure, axes = _new_figure(title)
    selected = [member for floor in floors for member in _floor_members(model, floor)]
    selected_ids = {member.id for member in selected}
    x_values = []
    y_values = []
    for member in selected:
        start, end = model.nodes[member.start], model.nodes[member.end]
        x_values.extend((start.x, end.x))
        y_values.extend((start.y, end.y))
        axes.plot((start.x, end.x), (start.y, end.y), color=_member_color(member), linewidth=0.8)
    nodes = [
        node for node in model.nodes.values()
        if _node_level(model, node.id) in floors and abs(node.z - 3.0 * _node_level(model, node.id)) < 1e-6
    ]
    axes.scatter([node.x for node in nodes], [node.y for node in nodes], s=3, color="#555555", zorder=3)
    if x_values and y_values:
        _grid_bubbles(axes, x_values, y_values)
    for member in selected[: options.label_limit]:
        start, end = model.nodes[member.start], model.nodes[member.end]
        axes.text((start.x + end.x) / 2, (start.y + end.y) / 2, f"M{member.id}\n{_section_label(member)}",
                  fontsize=5, ha="center", va="center", color="#333333")
    if nodes:
        minimum_x, maximum_x = min(node.x for node in nodes), max(node.x for node in nodes)
        minimum_y, maximum_y = min(node.y for node in nodes), max(node.y for node in nodes)
        axes.annotate(f"Plan dimensions: {maximum_x - minimum_x:.2f} m x {maximum_y - minimum_y:.2f} m",
                      xy=(minimum_x, minimum_y), xytext=(0.02, 0.02), textcoords="axes fraction", fontsize=7)
    axes.legend(
        handles=[
            Line2D([], [], color="#222222", label="Columns / primary members"),
            Line2D([], [], color="#2980b9", label="Braces"),
            Line2D([], [], color="#c0392b", label="Skybridge members"),
            Line2D([], [], marker="o", color="#555555", linestyle="None", markersize=3, label="Model nodes"),
        ],
        loc="upper right",
        fontsize=7,
        title=f"Levels: {', '.join(str(f) for f in floors)}",
    )
    _title_block(model=model, figure=figure, axes=axes, sheet=sheet, title=title, options=options, scale=options.plan_scale)
    pdf.savefig(figure)
    plt.close(figure)


def _elevation_sheet(
    model: StructuralModel,
    *,
    sheet: str,
    title: str,
    along: str,
    options: DrawingOptions,
    pdf: PdfPages,
) -> None:
    figure, axes = _new_figure(title)
    projected: list[tuple[float, float, Member]] = []
    for member in model.members.values():
        start, end = model.nodes[member.start], model.nodes[member.end]
        horizontal_start = start.x if along == "x" else start.y
        horizontal_end = end.x if along == "x" else end.y
        projected.append((horizontal_start, horizontal_end, member))
        axes.plot((horizontal_start, horizontal_end), (start.z, end.z), color=_member_color(member), linewidth=0.28, alpha=0.8)
    levels = sorted({round(node.z, 3) for node in model.nodes.values()})
    for level in levels:
        axes.axhline(level, color="#ccd5da", linewidth=0.3, zorder=0)
        if level > 0 and abs(level / 3.0 - round(level / 3.0)) < 1e-6:
            axes.text(1.005, level, f"F{int(round(level / 3.0))} | {level:g} m", transform=axes.get_yaxis_transform(), fontsize=6, va="center")
    axes.set_xlabel(f"Global {'X' if along == 'x' else 'Y'} (m)")
    axes.set_ylabel("Global Z (m)")
    axes.legend(handles=[
        Line2D([], [], color="#222222", label="Structural members"),
        Line2D([], [], color="#c0392b", label="Skybridge members"),
    ], loc="upper right", fontsize=7)
    _title_block(model=model, figure=figure, axes=axes, sheet=sheet, title=title, options=options, scale=options.elevation_scale)
    pdf.savefig(figure)
    plt.close(figure)


def _section_sheet(model: StructuralModel, options: DrawingOptions, pdf: PdfPages) -> None:
    figure, axes = _new_figure("Representative section through skybridge")
    for member in model.members.values():
        start, end = model.nodes[member.start], model.nodes[member.end]
        if member.member_type.startswith("BRIDGE_") or (
            min(start.x, end.x) <= 0.0 <= max(start.x, end.x)
            and max(start.z, end.z) >= 110.0
        ):
            axes.plot((start.y, end.y), (start.z, end.z), color=_member_color(member), linewidth=0.75)
    for floor in (41, 42):
        z = 3.0 * floor
        axes.axhline(z, color="#777777", linestyle="--", linewidth=0.6)
        axes.text(1.005, z, f"F{floor} | {z:g} m", transform=axes.get_yaxis_transform(), fontsize=7, va="center")
    axes.set_xlabel("Global Y (m)")
    axes.set_ylabel("Global Z (m)")
    axes.legend(handles=[
        Line2D([], [], color="#c0392b", label="Skybridge members"),
        Line2D([], [], color="#222222", label="Adjacent structural members"),
    ], loc="upper right", fontsize=7)
    _title_block(model=model, figure=figure, axes=axes, sheet="S-301", title="Representative section through skybridge",
                 options=options, scale=options.elevation_scale)
    pdf.savefig(figure)
    plt.close(figure)


def generate_drawings_pdf(
    model: StructuralModel,
    output_path: str | Path,
    options: Optional[DrawingOptions] = None,
) -> Path:
    """Write the coordinated vector drawing set and return its path."""
    if not isinstance(model, StructuralModel):
        raise TypeError("model must be a StructuralModel")
    if not model.nodes:
        raise ValueError("cannot generate drawings from a model without nodes")
    settings = options or DrawingOptions()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(destination) as pdf:
        for zone, first, last in _ZONES:
            _plan_sheet(model, sheet="S-101", title=f"Typical floor plan — {zone}",
                        floors=(first,), options=settings, pdf=pdf)
        _plan_sheet(model, sheet="S-102", title="Skybridge plan — floors 41 and 42",
                    floors=(41, 42), options=settings, pdf=pdf)
        _plan_sheet(model, sheet="S-103", title="Roof plan — floor 88",
                    floors=(88,), options=settings, pdf=pdf)
        _elevation_sheet(model, sheet="S-201", title="Front elevation", along="x", options=settings, pdf=pdf)
        _elevation_sheet(model, sheet="S-202", title="Side elevation", along="y", options=settings, pdf=pdf)
        _section_sheet(model, settings, pdf)
        metadata = pdf.infodict()
        metadata["Title"] = f"{settings.project_name or model.project_name} coordinated drawing set"
        metadata["Author"] = settings.drawn_by
        metadata["Subject"] = _NOTE
    return destination


write_drawings_pdf = generate_drawings_pdf

__all__ = ["DrawingOptions", "generate_drawings_pdf", "write_drawings_pdf"]
