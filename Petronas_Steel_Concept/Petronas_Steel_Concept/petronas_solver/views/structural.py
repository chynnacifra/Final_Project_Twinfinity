"""Structural result diagrams and deformed-shape views.

Plots are illustrative post-processing graphics, not code validation,
capacity checks, or design approvals. Large force diagrams batch member
geometry and omit per-member labels to remain practical for full models.
"""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
from petronas_solver.core.checks import stale_results_banner
from petronas_solver.core.elements import local_axes
from petronas_solver.core.model import StructuralModel
from petronas_solver.core.parallel import (
    FORCE_QUANTITIES,
    MemberForceDiagramData,
)
from petronas_solver.core.results import (
    MemberForceRecovery,
    ResultRecoveryError,
    member_end_forces,
)
from petronas_solver.core.solver import SolverResult
from petronas_solver.loads.combinations import CombinedResult
from petronas_solver.properties.libraries import load_section
from petronas_solver.theme import PALETTE
from petronas_solver.views.result_coloring import (
    AXIAL_FORCE_COLORMAP,
    NONNEGATIVE_RESULT_COLORMAP,
    RESULT_COLOR_CONFIG,
    nonnegative_result_norm,
    signed_result_norm,
)
from petronas_solver.views._model_scene import (
    ModelView,
    apply_shared_geometry_limits,
    finalize_model_view,
    load_arrow_segments,
    load_glyph_data,
    make_model_axes,
    member_tower,
    tower_centers,
)


_MAX_DIAGRAM_MEMBERS = 100
_QUANTITY_CONFIG = {
    "axial": ("Axial force", "N", PALETTE["plot_primary"]),
    "shear_y": ("Local shear Y", "N", PALETTE["plot_secondary"]),
    "shear_z": ("Local shear Z", "N", PALETTE["plot_tertiary"]),
    "moment_y": ("Bending moment Y", "N*m", PALETTE["plot_primary"]),
    "moment_z": ("Bending moment Z", "N*m", PALETTE["plot_secondary"]),
    "torsion": ("Torsion", "N*m", PALETTE["plot_tertiary"]),
}


class StructuralViewError(ValueError):
    """Raised when a requested structural result view cannot be generated."""


@dataclass(frozen=True)
class SelectedResults:
    """Named case selection resolved to its displacement vector and label."""

    case_id: str
    label: str
    displacements: NDArray[np.float64]


def select_results(
    results: Mapping[str, Union[ArrayLike, SolverResult, CombinedResult]],
    case_id: str,
) -> SelectedResults:
    """Resolve a basic case or combination by its exact ID for plotting."""
    if not case_id.strip():
        raise ValueError("case_id must not be empty")
    try:
        selected = results[case_id]
    except KeyError as error:
        raise StructuralViewError(
            f"result case/combination {case_id!r} is not available"
        ) from error
    if isinstance(selected, CombinedResult):
        vector = np.asarray(selected.displacements, dtype=float)
        label = f"Combination {case_id}"
    elif isinstance(selected, SolverResult):
        if case_id not in selected.load_cases:
            raise StructuralViewError(
                f"solver results do not contain load case {case_id!r}"
            )
        vector = np.asarray(selected.load_cases[case_id].displacements, dtype=float)
        label = f"Load case {case_id}"
    else:
        vector = np.asarray(selected, dtype=float)
        label = f"Results {case_id}"
    if vector.ndim != 1 or not np.all(np.isfinite(vector)):
        raise StructuralViewError(
            f"displacements for {case_id!r} must be a finite one-dimensional vector"
        )
    return SelectedResults(case_id, label, vector.copy())


def _selected_members(
    model: StructuralModel,
    member_ids: Iterable[int],
    *,
    max_members: Optional[int] = _MAX_DIAGRAM_MEMBERS,
) -> Tuple[int, ...]:
    selected = tuple(dict.fromkeys(member_ids))
    if not selected:
        raise StructuralViewError("select at least one member")
    if max_members is not None and len(selected) > max_members:
        raise StructuralViewError(
            f"select at most {max_members} members per plot; "
            "use a full-model result view for larger selections"
        )
    missing = [member_id for member_id in selected if member_id not in model.members]
    if missing:
        raise StructuralViewError(f"unknown member IDs: {missing}")
    return selected


def _diagram_stations(
    model: StructuralModel,
    recovery: Union[MemberForceRecovery, MemberForceDiagramData],
    member_id: int,
    quantity: str,
) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(recovery, MemberForceDiagramData):
        row = int(np.searchsorted(recovery.member_ids, member_id))
        if (
            row >= recovery.member_ids.size
            or int(recovery.member_ids[row]) != member_id
        ):
            raise StructuralViewError(
                f"precomputed force recovery has no member {member_id}"
            )
        index = FORCE_QUANTITIES.index(quantity)
        end_values = recovery.end_values[row, :, index]
        ratios = np.linspace(0.0, 1.0, 11)
        return (
            ratios * model.member_length(member_id),
            end_values[0] + ratios * (end_values[1] - end_values[0]),
        )
    try:
        member_stations = recovery.stations[member_id]
    except KeyError as error:
        raise StructuralViewError(
            f"force recovery has no member {member_id}"
        ) from error
    x = np.asarray([station.position_m for station in member_stations], dtype=float)
    y = np.asarray([station.value(quantity) for station in member_stations], dtype=float)
    if x.size < 2:
        raise StructuralViewError(
            f"member {member_id} needs at least two force stations to plot"
        )
    return x, y


def _add_stale_banner(ax: object, model: StructuralModel) -> None:
    banner = stale_results_banner(model)
    if banner:
        ax.text2D(
            0.5,
            0.98,
            banner,
            transform=ax.transAxes,
            ha="center",
            va="top",
            color=PALETTE["surface"],
            fontsize=11,
            fontweight="bold",
            bbox={
                "facecolor": PALETTE["stale"],
                "edgecolor": PALETTE["stale"],
                "alpha": 0.95,
            },
            zorder=20,
        )


def _add_illustrative_label(fig: object, label: str, stale: bool) -> None:
    marker = "STALE — " if stale else ""
    fig.text(
        0.99,
        0.01,
        f"{marker}ILLUSTRATIVE ANALYSIS GRAPHIC — NOT A DESIGN APPROVAL | {label}",
        ha="right",
        va="bottom",
        fontsize=8,
        color=PALETTE["stale"] if stale else PALETTE["muted"],
    )


def plot_force_diagrams(
    model: StructuralModel,
    recovery: Union[MemberForceRecovery, MemberForceDiagramData],
    member_ids: Iterable[int],
    quantity: str,
    *,
    case_id: str,
    scale: Optional[float] = None,
    ax: Optional[object] = None,
):
    """Plot selected members' axial, shear, or bending response diagrams.

    Values are plotted in local axes; local x runs i-to-j, and positive
    ordinates follow the SectionForceStation component convention. Peak labels
    include their values and units for selections up to 100 members. Larger
    selections are batched and omit per-member labels.
    """
    import matplotlib.pyplot as plt

    if quantity not in _QUANTITY_CONFIG:
        raise ValueError(
            f"quantity must be one of {sorted(_QUANTITY_CONFIG)}"
        )
    selected = _selected_members(model, member_ids, max_members=None)
    title, units, color = _QUANTITY_CONFIG[quantity]
    all_values = [
        abs(float(value))
        for member_id in selected
        for value in _diagram_stations(
            model, recovery, member_id, quantity
        )[1]
    ]
    peak = max(all_values, default=0.0)
    if scale is None:
        model_span = max(
            float(np.linalg.norm(
                np.asarray((model.nodes[member.end].x, model.nodes[member.end].y, model.nodes[member.end].z))
                - np.asarray((model.nodes[member.start].x, model.nodes[member.start].y, model.nodes[member.start].z))
            ))
            for member in (model.members[member_id] for member_id in selected)
        )
        scale = 0.18 * model_span / peak if peak > 0.0 else 1.0
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("diagram scale must be positive and finite")

    if ax is None:
        fig = plt.figure()
    else:
        fig = ax.figure
    ax = make_model_axes(fig, ax)
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    base_segments = []
    diagram_segments = []
    connector_segments = []
    bounds = []
    peak_labels = []
    for member_id in selected:
        member = model.members[member_id]
        start_node = model.nodes[member.start]
        end_node = model.nodes[member.end]
        start = np.asarray((start_node.x, start_node.y, start_node.z), dtype=float)
        end = np.asarray((end_node.x, end_node.y, end_node.z), dtype=float)
        ex, ey, ez = local_axes(start, end, member.beta_deg)
        x, values = _diagram_stations(
            model, recovery, member_id, quantity
        )
        base = start[None, :] + (x / x[-1])[:, None] * (end - start)[None, :]
        direction = ey if quantity in ("shear_y", "moment_z", "torsion") else ez
        if quantity == "axial":
            direction = ex
        diagram = base + values[:, None] * scale * direction[None, :]
        base_segments.append(base)
        diagram_segments.append(diagram)
        connector_segments.extend(zip(base, diagram))
        bounds.extend((base, diagram))
        if len(selected) <= _MAX_DIAGRAM_MEMBERS:
            peak_index = int(np.argmax(np.abs(values)))
            peak_labels.append(
                (
                    diagram[peak_index],
                    f"M{member_id}: {values[peak_index]:.4g} {units}",
                )
            )
    ax.add_collection3d(
        Line3DCollection(base_segments, colors=PALETTE["silver"], linewidths=0.7)
    )
    ax.add_collection3d(
        Line3DCollection(diagram_segments, colors=color, linewidths=1.2)
    )
    ax.add_collection3d(
        Line3DCollection(
            connector_segments, colors=color, linewidths=0.35, alpha=0.35
        )
    )
    for position, label in peak_labels:
        ax.text(*position, label, fontsize=8, color=color)
    points = np.concatenate(bounds, axis=0)
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    span = upper - lower
    span[span <= 1e-9] = 1.0
    padding = span * 0.04
    lower -= padding
    upper += padding
    ax.set_xlim(float(lower[0]), float(upper[0]))
    ax.set_ylim(float(lower[1]), float(upper[1]))
    ax.set_zlim(float(lower[2]), float(upper[2]))
    ax.set_box_aspect(tuple(float(value) for value in upper - lower))
    ax.set_xlabel("Global X (m)")
    ax.set_ylabel("Global Y (m)")
    ax.set_zlabel("Global Z (m)")
    ax.set_title(
        f"{title} diagram | case/combination {case_id}\n"
        f"Local x: i to j; positive local-axis/right-hand-rule sign; "
        f"diagram scale = {scale:.4g} m/{units}"
        + (
            f"\nPeak labels hidden for clarity ({len(selected)} members)"
            if len(selected) > _MAX_DIAGRAM_MEMBERS
            else ""
        )
    )
    _add_stale_banner(ax, model)
    _add_illustrative_label(fig, f"{case_id} | {quantity}", model.results_stale)
    return fig, ax


def plot_axial_force(
    model: StructuralModel,
    recovery: Union[MemberForceRecovery, MemberForceDiagramData],
    member_ids: Iterable[int],
    *,
    case_id: str,
    ax: Optional[object] = None,
):
    """Color each member by its governing signed axial force (N)."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.ticker import FormatStrFormatter
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    selected = _selected_members(model, member_ids, max_members=None)
    peaks = {}
    for member_id in selected:
        _, values = _diagram_stations(model, recovery, member_id, "axial")
        peaks[member_id] = float(values[int(np.argmax(np.abs(values)))])
    peak_values = np.asarray(list(peaks.values()), dtype=float)
    norm, scale = signed_result_norm(peak_values)
    cmap = AXIAL_FORCE_COLORMAP
    if ax is None:
        fig = plt.figure()
    else:
        fig = ax.figure
    ax = make_model_axes(fig, ax)

    segments = []
    for member_id in selected:
        member = model.members[member_id]
        start_node = model.nodes[member.start]
        end_node = model.nodes[member.end]
        segments.append(
            (
                (start_node.x, start_node.y, start_node.z),
                (end_node.x, end_node.y, end_node.z),
            )
        )
    ax.add_collection3d(
        Line3DCollection(
            segments,
            colors=cmap(norm([peaks[member_id] for member_id in selected])),
            linewidths=1.0,
        )
    )
    apply_shared_geometry_limits(ax, model, tower_centers(model))
    scalar_map = ScalarMappable(norm=norm, cmap=cmap)
    scalar_map.set_array(peak_values)
    colorbar = fig.colorbar(
        scalar_map,
        ax=ax,
        label="Governing signed axial force (N)",
    )
    colorbar.set_ticks(
        np.linspace(-scale, scale, 5)
    )
    colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%+.3g"))
    colorbar.update_ticks()
    colorbar.ax.text(
        0.5,
        1.03,
        "TENSION (+)",
        transform=colorbar.ax.transAxes,
        ha="center",
        color=RESULT_COLOR_CONFIG["signed"]["colors"][-1],
        fontsize=8,
        fontweight="bold",
    )
    colorbar.ax.text(
        0.5,
        -0.07,
        "COMPRESSION (−)",
        transform=colorbar.ax.transAxes,
        ha="center",
        va="top",
        color=RESULT_COLOR_CONFIG["signed"]["colors"][0],
        fontsize=8,
        fontweight="bold",
    )
    ax.set_xlabel("Global X (m)")
    ax.set_ylabel("Global Y (m)")
    ax.set_zlabel("Global Z (m)")
    ax.set_title(
        f"Axial force by member: tension (+) / compression (-) | "
        f"case/combination {case_id}"
    )
    _add_stale_banner(ax, model)
    _add_illustrative_label(fig, f"{case_id} | axial force color", model.results_stale)
    return fig, ax


def plot_deformed_shape(
    model: StructuralModel,
    displacements: ArrayLike,
    *,
    case_id: str,
    scale_factor: float,
    member_ids: Optional[Iterable[int]] = None,
    ax: Optional[object] = None,
):
    """Plot original structure in gray and selected deformed members.

    The user-supplied ``scale_factor`` is printed verbatim in the title and
    scales translations only. Rotations are not represented in this line model.
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    if not math.isfinite(scale_factor) or scale_factor <= 0.0:
        raise ValueError("scale_factor must be positive and finite")
    vector = np.asarray(displacements, dtype=float)
    expected_size = 6 * len(model.nodes)
    if vector.shape != (expected_size,) or not np.all(np.isfinite(vector)):
        raise StructuralViewError(
            f"displacements must be a finite vector of shape ({expected_size},)"
        )
    selected = (
        tuple(model.members)
        if member_ids is None
        else _selected_members(model, member_ids)
    )
    if not selected:
        raise StructuralViewError("cannot plot a deformed shape without members")
    node_positions = {node_id: index for index, node_id in enumerate(sorted(model.nodes))}
    translations = {
        node_id: vector[6 * node_positions[node_id] : 6 * node_positions[node_id] + 3]
        for node_id in model.nodes
    }
    if ax is None:
        fig = plt.figure()
    else:
        fig = ax.figure
    ax = make_model_axes(fig, ax)

    original_segments = []
    deformed_segments = []
    for member_id in selected:
        member = model.members[member_id]
        start_node = model.nodes[member.start]
        end_node = model.nodes[member.end]
        start = np.asarray((start_node.x, start_node.y, start_node.z), dtype=float)
        end = np.asarray((end_node.x, end_node.y, end_node.z), dtype=float)
        deformed_start = start + scale_factor * translations[member.start]
        deformed_end = end + scale_factor * translations[member.end]
        original_segments.append((start, end))
        deformed_segments.append((deformed_start, deformed_end))
    all_points = np.asarray(
        [
            point
            for segment in original_segments + deformed_segments
            for point in segment
        ],
        dtype=float,
    )
    lower = all_points.min(axis=0)
    upper = all_points.max(axis=0)
    span = upper - lower
    span[span <= 1e-9] = 1.0
    padding = 0.04 * span
    lower -= padding
    upper += padding
    ax.set_xlim(float(lower[0]), float(upper[0]))
    ax.set_ylim(float(lower[1]), float(upper[1]))
    ax.set_zlim(float(lower[2]), float(upper[2]))
    ax.set_box_aspect(tuple(float(value) for value in span + 2.0 * padding))
    ax.add_collection3d(
        Line3DCollection(
            original_segments, colors=PALETTE["silver"], linewidths=0.8
        )
    )
    ax.add_collection3d(
        Line3DCollection(
            deformed_segments, colors=PALETTE["plot_secondary"], linewidths=1.2
        )
    )
    ax.plot([], [], [], color=PALETTE["silver"], label="Original")
    ax.plot(
        [], [], [], color=PALETTE["plot_secondary"], label="Deformed"
    )
    ax.legend()
    ax.set_xlabel("Global X (m)")
    ax.set_ylabel("Global Y (m)")
    ax.set_zlabel("Global Z (m)")
    ax.set_title(
        f"Deformed shape | case/combination {case_id} | "
        f"scale factor = {scale_factor:g}"
    )
    _add_stale_banner(ax, model)
    _add_illustrative_label(fig, f"{case_id} | scale {scale_factor:g}", model.results_stale)
    return fig, ax


def plot_result_contour(
    model: StructuralModel,
    values: ArrayLike,
    *,
    result_type: str,
    case_id: str,
    ax: Optional[object] = None,
):
    """Display displacement or reaction magnitudes as a node/member contour."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    vector = np.asarray(values, dtype=float)
    expected = 6 * len(model.nodes)
    if vector.shape != (expected,) or not np.all(np.isfinite(vector)):
        raise StructuralViewError(
            f"{result_type} values must have shape ({expected},)"
        )
    if result_type == "displacement":
        components = vector.reshape((-1, 6))[:, :3]
        units = "m"
        title = "Displacement magnitude"
    elif result_type == "reaction":
        components = vector.reshape((-1, 6))[:, :3]
        units = "N"
        title = "Reaction magnitude"
    else:
        raise ValueError("result_type must be displacement or reaction")
    magnitudes = np.linalg.norm(components, axis=1)
    node_ids = sorted(model.nodes)
    positions = {
        node_id: np.asarray(
            (model.nodes[node_id].x, model.nodes[node_id].y, model.nodes[node_id].z),
            dtype=float,
        )
        for node_id in node_ids
    }
    if ax is None:
        fig = plt.figure()
    else:
        fig = ax.figure
    ax = make_model_axes(fig, ax)
    norm = nonnegative_result_norm(magnitudes)
    cmap = NONNEGATIVE_RESULT_COLORMAP
    segments = []
    segment_values = []
    for member in model.members.values():
        segments.append((positions[member.start], positions[member.end]))
        start_index = node_ids.index(member.start)
        end_index = node_ids.index(member.end)
        segment_values.append((magnitudes[start_index] + magnitudes[end_index]) / 2.0)
    collection = Line3DCollection(
        segments,
        cmap=cmap,
        norm=norm,
        linewidths=1.0,
        array=np.asarray(segment_values, dtype=float),
    )
    ax.add_collection3d(collection)
    ax.scatter(
        [position[0] for position in positions.values()],
        [position[1] for position in positions.values()],
        [position[2] for position in positions.values()],
        c=magnitudes,
        cmap=cmap,
        norm=norm,
        s=12,
        depthshade=False,
    )
    scalar_map = ScalarMappable(norm=norm, cmap=cmap)
    scalar_map.set_array(magnitudes)
    fig.colorbar(scalar_map, ax=ax, label=f"{title} ({units})")
    apply_shared_geometry_limits(ax, model, tower_centers(model))
    ax.set_title(f"{title} | case/combination {case_id}")
    return fig, ax


def plot_structural_model(
    model: StructuralModel,
    *,
    ax: Optional[object] = None,
    section_path: Optional[Union[str, Path]] = None,
) -> ModelView:
    """Draw analytical members by member type with tower/type visibility toggles.

    Section depth is used to scale the displayed line width when a member has a
    section assignment; absent assignments use a thin schematic line. Matplotlib
    3D axes provide interactive rotate, pan, and zoom controls.
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    if not model.members:
        raise StructuralViewError("cannot draw a structural view without members")
    centers = tower_centers(model)
    figure = ax.figure if ax is not None else plt.figure(figsize=(12, 8))
    axes = make_model_axes(figure, ax)

    member_types = tuple(sorted({member.member_type for member in model.members.values()}))
    member_palette = (
        PALETTE["plot_primary"],
        PALETTE["plot_secondary"],
        PALETTE["plot_tertiary"],
        PALETTE["ice"],
    )
    colors_by_type = {
        member_type: member_palette[index % len(member_palette)]
        for index, member_type in enumerate(member_types)
    }
    group_labels = [center.name for center in centers]
    if len(centers) >= 2:
        group_labels.append("Skybridge")
    group_labels.extend(f"Type: {member_type}" for member_type in member_types)

    from collections import defaultdict

    grouped_segments = defaultdict(list)
    grouped_members = defaultdict(list)
    members_by_type = defaultdict(list)

    for member in model.members.values():
        start = model.nodes[member.start]
        end = model.nodes[member.end]
        segment = ((start.x, start.y, start.z), (end.x, end.y, end.z))
        tower = member_tower(model, member.id, centers)
        group_key = (member.member_type, tower)
        grouped_segments[group_key].append(segment)
        grouped_members[group_key].append(member)
        members_by_type[member.member_type].append(member)

    groups_by_artist: Dict[object, Tuple[str, ...]] = {}
    member_metadata: Dict[object, list[Tuple[int, int, str, float, float]]] = {}
    member_details: Dict[object, list[dict[str, object]]] = {}
    lineweights = {
        "COLUMN": 0.65,
        "CORE": 0.6,
        "BRIDGE": 0.5,
        "BRACE": 0.45,
        "GIRDER": 0.45,
        "SPIRE": 0.5,
    }
    for (member_type, tower_name), segments in sorted(grouped_segments.items()):
        linewidth = max(0.45, next(
            (weight for prefix, weight in lineweights.items() if prefix in member_type),
            0.5,
        ))
        collection = Line3DCollection(
            segments,
            colors=[colors_by_type[member_type]],
            linewidths=linewidth,
            antialiaseds=True,
            alpha=0.82,
            label=member_type,
        )
        collection.set_picker(5)
        axes.add_collection3d(collection)
        groups_by_artist[collection] = (
            f"Type: {member_type}",
            tower_name,
        )
        members_in_group = grouped_members[(member_type, tower_name)]
        member_metadata[collection] = [
            (
                member.id,
                member.start,
                member.member_type,
                model.nodes[member.start].z,
                model.nodes[member.end].z,
            )
            for member in members_in_group
        ]
        member_details[collection] = [
            {
                "member_id": member.id,
                "start_node": member.start,
                "end_node": member.end,
                "group": member.member_type,
                "section": member.section_label or "—",
                "length_m": float(
                    np.linalg.norm(
                        np.asarray(
                            (
                                model.nodes[member.end].x - model.nodes[member.start].x,
                                model.nodes[member.end].y - model.nodes[member.start].y,
                                model.nodes[member.end].z - model.nodes[member.start].z,
                            )
                        )
                    )
                ),
                "start": (
                    model.nodes[member.start].x,
                    model.nodes[member.start].y,
                    model.nodes[member.start].z,
                ),
                "end": (
                    model.nodes[member.end].x,
                    model.nodes[member.end].y,
                    model.nodes[member.end].z,
                ),
            }
            for member in members_in_group
        ]

    coordinates = np.asarray(
        [(node.x, node.y, node.z) for node in model.nodes.values()], dtype=float
    )
    node_artist = axes.scatter(
        coordinates[:, 0],
        coordinates[:, 1],
        coordinates[:, 2],
        s=12,
        c=PALETTE["ice"],
        edgecolors=PALETTE["navy"],
        linewidths=0.25,
        depthshade=False,
        label="_nodes",
    )
    node_artist.set_picker(8)
    label_artists = tuple(
        axes.text(
            node.x,
            node.y,
            node.z,
            f"N{node.id}",
            fontsize=6,
            color=PALETTE["navy"],
        )
        for node in model.nodes.values()
    )
    for artist in label_artists:
        artist.set_visible(False)

    model_height = max(float(np.ptp(coordinates[:, 2])), 1.0)
    support_artists = []
    for support in model.supports.values():
        node = model.nodes.get(support.node_id)
        if node is None:
            continue
        size = model_height * 0.012
        if all(support.restraints):
            points = [
                (node.x - size, node.y - size, node.z),
                (node.x + size, node.y - size, node.z),
                (node.x + size, node.y + size, node.z),
                (node.x - size, node.y + size, node.z),
                (node.x - size, node.y - size, node.z),
            ]
        else:
            points = [
                (node.x - size, node.y - size, node.z),
                (node.x + size, node.y - size, node.z),
                (node.x, node.y, node.z + size * 1.6),
                (node.x - size, node.y - size, node.z),
            ]
        support_artist = Line3DCollection(
            [points], colors=PALETTE["plot_tertiary"], linewidths=1.2
        )
        axes.add_collection3d(support_artist)
        support_artists.append(support_artist)

    extruded_artists = {}
    prism_radius = model_height * 0.0015
    for member_type, members in members_by_type.items():
        prism_segments = []
        for member in members:
            start = np.asarray(
                [(model.nodes[member.start].x), model.nodes[member.start].y, model.nodes[member.start].z]
            )
            end = np.asarray(
                [(model.nodes[member.end].x), model.nodes[member.end].y, model.nodes[member.end].z]
            )
            direction = end - start
            length = float(np.linalg.norm(direction))
            if length <= 1e-12:
                continue
            side = np.cross(direction, np.asarray((0.0, 0.0, 1.0)))
            if np.linalg.norm(side) <= 1e-12:
                side = np.cross(direction, np.asarray((0.0, 1.0, 0.0)))
            side = side / np.linalg.norm(side) * prism_radius
            other = np.cross(direction / length, side)
            corners_start = [start + side, start - side, start + other, start - other]
            corners_end = [end + side, end - side, end + other, end - other]
            prism_segments.extend(
                [(tuple(corners_start[i]), tuple(corners_start[(i + 1) % 4]))
                 for i in range(4)]
            )
            prism_segments.extend(
                [(tuple(corners_end[i]), tuple(corners_end[(i + 1) % 4]))
                 for i in range(4)]
            )
            prism_segments.extend(
                [(tuple(corners_start[i]), tuple(corners_end[i])) for i in range(4)]
            )
        if prism_segments:
            prism = Line3DCollection(
                prism_segments,
                colors=[colors_by_type[member_type]],
                linewidths=0.55,
                alpha=0.45,
            )
            prism.set_visible(False)
            axes.add_collection3d(prism)
            extruded_artists[member_type] = (prism,)

    load_artists = []
    load_artists_by_case = defaultdict(list)
    load_labels_by_case = defaultdict(list)
    load_geometry = {}
    load_label_data_by_case = {}
    for case_name, loads in model.load_cases.items():
        origins, directions, lengths, label_data = load_glyph_data(
            model, case_name, loads, model_height
        )
        if not len(origins):
            continue
        arrow = Line3DCollection(
            load_arrow_segments(origins, directions, lengths, 1.0),
            colors=PALETTE["sky"],
            linewidths=0.8,
        )
        arrow.set_visible(False)
        axes.add_collection3d(arrow)
        load_artists.append(arrow)
        load_artists_by_case[case_name].append(arrow)
        load_labels_by_case[case_name] = ()
        load_geometry[arrow] = (origins, directions, lengths)
        load_label_data_by_case[case_name] = label_data
    apply_shared_geometry_limits(axes, model, centers)
    axes.set_title("")
    view = finalize_model_view(
        figure,
        axes,
        groups_by_artist,
        group_labels,
        controls_title="Visible towers / types",
    )
    for support_artist in support_artists:
        support_artist.set_visible(True)
    view.legend_entries = tuple(member_types)
    view.node_artist = node_artist
    view.label_artists = label_artists
    view.support_artists = tuple(support_artists)
    view.load_artists = tuple(load_artists)
    view.load_label_artists = ()
    view.load_artists_by_case = dict(load_artists_by_case)
    view.load_labels_by_case = dict(load_labels_by_case)
    view.load_geometry = load_geometry
    view.load_label_data_by_case = load_label_data_by_case
    view.extruded_artists = extruded_artists
    view.extruded_visibility = {
        artist: artist.get_visible()
        for artists in extruded_artists.values()
        for artist in artists
    }
    view.member_metadata = member_metadata
    view.member_details = member_details
    view.base_visibility = {artist: True for artist in groups_by_artist}
    view.wireframe_artists = set(member_metadata)
    return view


def add_rendered_section_members(model: StructuralModel, view: ModelView) -> None:
    """Add hidden 3D I-section surfaces from the assigned section catalog."""
    from collections import defaultdict
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    section_cache = {}
    member_groups = defaultdict(list)
    centers = tower_centers(model)
    for member in model.members.values():
        if not member.section_label:
            raise StructuralViewError(
                f"member {member.id} has no section label; rendered view unavailable"
            )
        if member.section_label not in section_cache:
            section_cache[member.section_label] = load_section(member.section_label)
        section = section_cache[member.section_label]
        member_groups[
            (member.member_type, member_tower(model, member.id, centers))
        ].append((member, section))

    axes = view.axes
    limits = (axes.get_xlim3d(), axes.get_ylim3d(), axes.get_zlim3d())
    artists_by_group = dict(view.artists_by_group)
    groups_by_artist = dict(view.groups_by_artist)
    base_visibility = dict(view.base_visibility)
    member_metadata = dict(view.member_metadata)
    member_details = dict(view.member_details)
    rendered_artists = set(view.rendered_artists)
    rendered_face_member_ids = dict(view.rendered_face_member_ids)
    rendered_base_colors = dict(view.rendered_base_colors)

    line_colors = {}
    for artist, entries in view.member_metadata.items():
        colors = artist.get_colors()
        if len(colors):
            for entry in entries:
                line_colors[entry[0]] = colors[0]

    added_artists = []
    try:
        for (member_type, tower_name), items in member_groups.items():
            faces = []
            metadata = []
            details = []
            face_member_ids = []
            member_colors = []
            for member, section in items:
                start = model.nodes[member.start]
                end = model.nodes[member.end]
                point_i = np.asarray((start.x, start.y, start.z), dtype=float)
                point_j = np.asarray((end.x, end.y, end.z), dtype=float)
                ex, ey, ez = local_axes(point_i, point_j, member.beta_deg)
                half_depth = section.depth_m / 2.0
                half_width = section.flange_width_m / 2.0
                half_web = section.web_thickness_m / 2.0
                tf = section.flange_thickness_m
                outline = (
                    (-half_width, -half_depth),
                    (half_width, -half_depth),
                    (half_width, -half_depth + tf),
                    (half_web, -half_depth + tf),
                    (half_web, half_depth - tf),
                    (half_width, half_depth - tf),
                    (half_width, half_depth),
                    (-half_width, half_depth),
                    (-half_width, half_depth - tf),
                    (-half_web, half_depth - tf),
                    (-half_web, -half_depth + tf),
                    (-half_width, -half_depth + tf),
                )
                start_profile = [
                    point_i + ey * y_value + ez * z_value
                    for y_value, z_value in outline
                ]
                end_profile = [
                    point_j + ey * y_value + ez * z_value
                    for y_value, z_value in outline
                ]
                faces.extend(
                    [
                        start_profile[index],
                        start_profile[(index + 1) % len(outline)],
                        end_profile[(index + 1) % len(outline)],
                        end_profile[index],
                    ]
                    for index in range(len(outline))
                )
                face_member_ids.extend([member.id] * len(outline))
                color = line_colors.get(member.id, PALETTE["plot_primary"])
                member_colors.extend([color] * len(outline))
                metadata.append(
                    (
                        member.id,
                        member.start,
                        member.member_type,
                        start.z,
                        end.z,
                    )
                )
                details.append(
                    {
                        "member_id": member.id,
                        "start_node": member.start,
                        "end_node": member.end,
                        "group": member.member_type,
                        "section": member.section_label,
                        "length_m": float(np.linalg.norm(point_j - point_i)),
                        "start": tuple(point_i),
                        "end": tuple(point_j),
                    }
                )

            collection = Poly3DCollection(
                faces,
                facecolors=member_colors,
                edgecolors=member_colors,
                linewidths=0.12,
                alpha=0.9,
                zsort="average",
            )
            collection.set_picker(True)
            collection.set_visible(False)
            axes.add_collection3d(collection)
            added_artists.append(collection)
            groups = (f"Type: {member_type}", tower_name)
            groups_by_artist[collection] = groups
            member_metadata[collection] = metadata
            member_details[collection] = details
            base_visibility[collection] = True
            rendered_artists.add(collection)
            rendered_face_member_ids[collection] = tuple(face_member_ids)
            rendered_base_colors[collection] = tuple(member_colors)
            for group in groups:
                artists_by_group[group] = tuple(artists_by_group.get(group, ())) + (
                    collection,
                )
    except Exception:
        for artist in added_artists:
            artist.remove()
        raise
    finally:
        axes.set_xlim3d(limits[0])
        axes.set_ylim3d(limits[1])
        axes.set_zlim3d(limits[2])

    view.artists_by_group = artists_by_group
    view.groups_by_artist = groups_by_artist
    view.base_visibility = base_visibility
    view.member_metadata = member_metadata
    view.member_details = member_details
    view.rendered_artists = rendered_artists
    view.rendered_face_member_ids = rendered_face_member_ids
    view.rendered_base_colors = rendered_base_colors


def recover_selected_member_forces(
    model: StructuralModel,
    results: Mapping[str, Union[ArrayLike, SolverResult, CombinedResult]],
    case_id: str,
    member_ids: Iterable[int],
    *,
    member_loads: Optional[Mapping[int, Sequence[object]]] = None,
    stations: int = 11,
    max_members: Optional[int] = _MAX_DIAGRAM_MEMBERS,
) -> MemberForceRecovery:
    """Select one case/combination and recover forces only for selected members.

    The core recovery currently computes every member. This view-facing helper
    restricts the model to the requested member subset to avoid needlessly
    processing the full Petronas frame.
    """
    from copy import copy

    selection = _selected_members(
        model, member_ids, max_members=max_members
    )
    selected_results = select_results(results, case_id)
    subset = StructuralModel(
        project_name=model.project_name,
        unit_system_name=model.unit_system_name,
        nodes={
            node_id: copy(model.nodes[node_id])
            for member_id in selection
            for node_id in (
                model.members[member_id].start,
                model.members[member_id].end,
            )
        },
        members={member_id: copy(model.members[member_id]) for member_id in selection},
        supports={
            node_id: copy(support)
            for node_id, support in model.supports.items()
            if any(
                node_id in (model.members[member_id].start, model.members[member_id].end)
                for member_id in selection
            )
        },
    )
    node_positions = {node_id: index for index, node_id in enumerate(sorted(model.nodes))}
    subset_vector = np.zeros(6 * len(subset.nodes), dtype=float)
    for subset_position, node_id in enumerate(sorted(subset.nodes)):
        original_position = node_positions[node_id]
        subset_vector[6 * subset_position : 6 * subset_position + 6] = (
            selected_results.displacements[
                6 * original_position : 6 * original_position + 6
            ]
        )
    selected_loads = None
    if member_loads is not None:
        selected_loads = {
            member_id: loads
            for member_id, loads in member_loads.items()
            if member_id in selection
        }
    subset._mark_results_current()
    return member_end_forces(
        subset,
        subset_vector,
        member_loads=selected_loads,
        stations=stations,
    )
