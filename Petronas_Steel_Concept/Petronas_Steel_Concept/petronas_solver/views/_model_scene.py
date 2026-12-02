"""Shared geometry, tower classification, and visibility controls for model views."""

from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from petronas_solver.core.model import StructuralModel
from petronas_solver.theme import PALETTE


_SETBACK_ZONES = (
    (1, 48, 26.0, 19.0),
    (49, 68, 22.0, 17.5),
    (69, 80, 18.5, 15.5),
    (81, 88, 16.0, 14.0),
)


@dataclass(frozen=True)
class TowerCenter:
    name: str
    x: float
    y: float


def load_glyph_data(
    model: StructuralModel,
    case_name: str,
    loads: Mapping[int, Sequence[float]],
    model_height: float,
    scale: float = 1.0,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Tuple[Tuple[Tuple[float, float, float], str], ...],
]:
    origins = []
    directions = []
    lengths = []
    labels = []
    for node_id, values in loads.items():
        node = model.nodes.get(node_id)
        if node is None or len(values) < 3:
            continue
        vector = np.asarray(values[:3], dtype=float)
        magnitude = float(np.linalg.norm(vector))
        if magnitude <= 1e-12:
            continue
        direction = vector / magnitude
        length = model_height * min(0.09, max(0.018, magnitude / 1.0e6))
        origin = np.asarray((node.x, node.y, node.z), dtype=float)
        origins.append(origin)
        directions.append(direction)
        lengths.append(length)
        labels.append(
            (
                (node.x, node.y, node.z + length * scale),
                f"{case_name}: {magnitude / 1000.0:.3g} kN",
            )
        )
    return (
        np.asarray(origins, dtype=float).reshape((-1, 3)),
        np.asarray(directions, dtype=float).reshape((-1, 3)),
        np.asarray(lengths, dtype=float),
        tuple(labels),
    )


def load_arrow_segments(
    origins: np.ndarray,
    directions: np.ndarray,
    lengths: np.ndarray,
    scale: float,
) -> np.ndarray:
    if not len(origins):
        return np.empty((0, 2, 3), dtype=float)
    scaled_lengths = lengths * scale
    tips = origins + directions * scaled_lengths[:, None]
    sides = np.cross(directions, np.asarray((0.0, 0.0, 1.0)))
    side_lengths = np.linalg.norm(sides, axis=1)
    vertical = side_lengths <= 1e-12
    sides[vertical] = np.cross(
        directions[vertical], np.asarray((0.0, 1.0, 0.0))
    )
    side_lengths = np.linalg.norm(sides, axis=1)
    sides = sides / side_lengths[:, None] * scaled_lengths[:, None] * 0.12
    bases = tips - directions * scaled_lengths[:, None] * 0.22
    shafts = np.stack((origins, tips), axis=1)
    left_heads = np.stack((tips, bases + sides), axis=1)
    right_heads = np.stack((tips, bases - sides), axis=1)
    return np.stack((shafts, left_heads, right_heads), axis=1).reshape(
        (-1, 2, 3)
    )


@dataclass
class ModelView:
    figure: object
    axes: object
    artists_by_group: Mapping[str, Sequence[object]]
    groups_by_artist: Mapping[object, Tuple[str, ...]]
    visibility: Dict[str, bool]
    controls: Tuple[object, ...] = ()
    control_axes: Tuple[object, ...] = ()
    legend_entries: Tuple[str, ...] = ()
    node_artist: Optional[object] = None
    label_artists: Tuple[object, ...] = ()
    support_artists: Tuple[object, ...] = ()
    load_artists: Tuple[object, ...] = ()
    load_label_artists: Tuple[object, ...] = ()
    load_artists_by_case: Mapping[str, Sequence[object]] = field(default_factory=dict)
    load_labels_by_case: Mapping[str, Sequence[object]] = field(default_factory=dict)
    load_geometry: Mapping[
        object, Tuple[np.ndarray, np.ndarray, np.ndarray]
    ] = field(default_factory=dict)
    load_label_data_by_case: Mapping[
        str, Sequence[Tuple[Tuple[float, float, float], str]]
    ] = field(default_factory=dict)
    load_scale: float = 1.0
    loads_visible: bool = False
    load_labels_visible: bool = False
    selected_load_case: str = ""
    member_metadata: Mapping[object, Sequence[Tuple[int, int, str, float, float]]] = field(
        default_factory=dict
    )
    base_visibility: Mapping[object, bool] = field(default_factory=dict)
    member_details: Mapping[object, Sequence[Mapping[str, object]]] = field(
        default_factory=dict
    )
    extruded_artists: Mapping[str, Sequence[object]] = field(default_factory=dict)
    members_visible: bool = True
    extruded_visibility: Dict[object, bool] = field(default_factory=dict)
    wireframe_artists: set[object] = field(default_factory=set)
    rendered_artists: set[object] = field(default_factory=set)
    wireframe_visible: bool = True
    rendered_visible: bool = False
    rendered_face_member_ids: Mapping[object, Sequence[int]] = field(
        default_factory=dict
    )
    rendered_base_colors: Mapping[object, Sequence[object]] = field(
        default_factory=dict
    )

    def _refresh_member_visibility(self) -> None:
        for artist, groups in self.groups_by_artist.items():
            mode_visible = (
                self.wireframe_visible
                if artist in self.wireframe_artists
                else self.rendered_visible
                if artist in self.rendered_artists
                else True
            )
            artist.set_visible(
                self.members_visible
                and mode_visible
                and self.base_visibility.get(artist, True)
                and all(self.visibility.get(name, True) for name in groups)
            )

    def set_visible(self, group: str, visible: bool) -> None:
        if group not in self.visibility:
            raise KeyError(f"unknown visibility group {group!r}")
        self.visibility[group] = bool(visible)
        self._refresh_member_visibility()
        self.figure.canvas.draw_idle()

    def isolate_group(self, group: str) -> None:
        for artist, groups in self.groups_by_artist.items():
            enabled = group in groups
            self.visibility.update({name: enabled for name in groups})
        self._refresh_member_visibility()
        self.figure.canvas.draw_idle()

    def hide_group(self, group: str) -> None:
        self.set_visible(group, False)

    def set_members_visible(self, visible: bool) -> None:
        self.members_visible = bool(visible)
        self._refresh_member_visibility()
        for artists in self.extruded_artists.values():
            for artist in artists:
                artist.set_visible(
                    self.members_visible
                    and self.extruded_visibility.get(artist, False)
                )
        self.figure.canvas.draw_idle()

    def set_display_modes(self, wireframe: bool, rendered: bool) -> None:
        self.wireframe_visible = bool(wireframe)
        self.rendered_visible = bool(rendered)
        self._refresh_member_visibility()
        self.figure.canvas.draw_idle()

    def set_elevation_filter(self, z_min: float, z_max: float) -> None:
        for artist, metadata in self.member_metadata.items():
            visible = any(
                z_min <= min(start_z, end_z) <= z_max
                or z_min <= max(start_z, end_z) <= z_max
                or (min(start_z, end_z) < z_min and max(start_z, end_z) > z_max)
                for _, _, _, start_z, end_z in metadata
            )
            self.base_visibility[artist] = visible
        self._refresh_member_visibility()
        self.figure.canvas.draw_idle()

    def inspect_artist(
        self, artist: object
    ) -> Sequence[Tuple[int, int, str, float, float]]:
        return self.member_metadata.get(artist, ())

    def inspect_member(self, artist: object, index: int) -> Mapping[str, object]:
        details = self.member_details.get(artist, ())
        if 0 <= index < len(details):
            return details[index]
        return {}

    def set_nodes_visible(self, visible: bool) -> None:
        if self.node_artist is not None:
            self.node_artist.set_visible(bool(visible))
            self.figure.canvas.draw_idle()

    def set_labels_visible(self, visible: bool) -> None:
        for artist in self.label_artists:
            artist.set_visible(bool(visible))
        self.figure.canvas.draw_idle()

    def set_supports_visible(self, visible: bool) -> None:
        for artist in self.support_artists:
            artist.set_visible(bool(visible))
        self.figure.canvas.draw_idle()

    def set_loads_visible(self, visible: bool) -> None:
        self.loads_visible = bool(visible)
        self._update_load_visibility()
        self.figure.canvas.draw_idle()

    def set_load_labels_visible(self, visible: bool) -> None:
        self.load_labels_visible = bool(visible)
        self._update_load_visibility()
        self.figure.canvas.draw_idle()

    def set_load_case(self, case_name: str) -> None:
        self.selected_load_case = case_name
        self._update_load_visibility()
        self.figure.canvas.draw_idle()

    def set_load_scale(self, scale: float) -> None:
        self.load_scale = float(scale)
        for artist, (origins, directions, lengths) in self.load_geometry.items():
            artist.set_segments(
                load_arrow_segments(origins, directions, lengths, self.load_scale)
            )
        self.figure.canvas.draw_idle()

    def refresh_loads(self, model: StructuralModel) -> None:
        """Rebuild load glyphs after load cases are added or edited."""
        for artist in self.load_artists:
            artist.remove()
        for artist in self.load_label_artists:
            artist.remove()

        model_height = max(
            (node.z for node in model.nodes.values()), default=1.0
        ) - min((node.z for node in model.nodes.values()), default=0.0)
        model_height = max(model_height, 1.0)
        artists = []
        labels = []
        artists_by_case: Dict[str, Tuple[object, ...]] = {}
        labels_by_case: Dict[str, Tuple[object, ...]] = {}
        geometry: Dict[object, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        label_data_by_case = {}
        for case_name, loads in model.load_cases.items():
            origins, directions, lengths, label_data = load_glyph_data(
                model, case_name, loads, model_height, self.load_scale
            )
            if not len(origins):
                continue
            arrow = Line3DCollection(
                load_arrow_segments(
                    origins, directions, lengths, self.load_scale
                ),
                colors=PALETTE["sky"],
                linewidths=1.5,
            )
            arrow.set_visible(False)
            self.axes.add_collection3d(arrow)
            artists.append(arrow)
            artists_by_case[case_name] = (arrow,)
            labels_by_case[case_name] = ()
            geometry[arrow] = (origins, directions, lengths)
            label_data_by_case[case_name] = label_data

        self.load_artists = tuple(artists)
        self.load_label_artists = tuple(labels)
        self.load_artists_by_case = artists_by_case
        self.load_labels_by_case = labels_by_case
        self.load_geometry = geometry
        self.load_label_data_by_case = label_data_by_case
        self._update_load_visibility()
        self.figure.canvas.draw_idle()

    def _create_load_labels(self, case_name: str) -> None:
        if self.load_labels_by_case.get(case_name):
            return
        labels = [
            self.axes.text(
                *position,
                text,
                fontsize=6,
                color=PALETTE["sky"],
            )
            for position, text in self.load_label_data_by_case.get(
                case_name, ()
            )
        ]
        self.load_labels_by_case = {
            **self.load_labels_by_case,
            case_name: tuple(labels),
        }
        self.load_label_artists = self.load_label_artists + tuple(labels)

    def _update_load_visibility(self) -> None:
        if self.load_labels_visible:
            self._create_load_labels(self.selected_load_case)
        selected_artists = set(
            self.load_artists_by_case.get(self.selected_load_case, ())
        )
        selected_labels = set(
            self.load_labels_by_case.get(self.selected_load_case, ())
        )
        for artist in self.load_artists:
            artist.set_visible(self.loads_visible and artist in selected_artists)
        for artist in self.load_label_artists:
            artist.set_visible(
                self.load_labels_visible and artist in selected_labels
            )

    def set_extruded_visible(self, group: str, visible: bool) -> None:
        for artist in self.extruded_artists.get(group, ()):
            self.extruded_visibility[artist] = bool(visible)
            artist.set_visible(self.members_visible and bool(visible))
        self.figure.canvas.draw_idle()

    def set_theme(self) -> None:
        make_model_axes(self.figure, self.axes)
        self.figure.canvas.draw_idle()


class ModelViewError(ValueError):
    """Raised when a view cannot be generated from the supplied model."""


class _VisibilityControl:
    """Compatibility adapter for older callers without drawing a legend."""

    def __init__(self, view: ModelView, labels: Sequence[str]) -> None:
        self._view = view
        self._labels = labels

    def set_active(self, index: int) -> None:
        if 0 <= index < len(self._labels):
            label = self._labels[index]
            self._view.set_visible(label, not self._view.visibility[label])


def tower_centers(model: StructuralModel) -> Tuple[TowerCenter, ...]:
    """Infer tower plan centers from the separated grade-level node clusters."""
    if not model.nodes:
        raise ModelViewError("cannot create a model view without nodes")

    minimum_z = min(node.z for node in model.nodes.values())
    base_nodes = [
        node for node in model.nodes.values()
        if abs(node.z - minimum_z) <= 1e-6
    ]
    x_values = np.unique([node.x for node in base_nodes])
    groups: Tuple[np.ndarray, ...]
    if x_values.size >= 2:
        gaps = np.diff(x_values)
        split_at = int(np.argmax(gaps))
        typical_gap = float(np.median(gaps))
        largest_gap = float(gaps[split_at])
        is_two_towers = largest_gap >= 10.0 or (
            typical_gap > 0.0 and largest_gap >= 3.5 * typical_gap
        )
        groups = (
            (x_values[: split_at + 1], x_values[split_at + 1 :])
            if is_two_towers and split_at + 1 < x_values.size
            else (x_values,)
        )
    else:
        groups = (x_values,)

    centers = []
    for index, group_x in enumerate(groups):
        x_set = set(float(value) for value in group_x)
        group_nodes = [node for node in base_nodes if node.x in x_set]
        centers.append(
            TowerCenter(
                f"Tower {'AB'[index] if index < 2 else index + 1}",
                float(np.mean(group_x)),
                float(np.mean([node.y for node in group_nodes])),
            )
        )
    return tuple(centers)


def member_tower(
    model: StructuralModel,
    member_id: int,
    centers: Sequence[TowerCenter],
) -> str:
    member = model.members[member_id]
    if member.member_type.startswith("BRIDGE_"):
        return "Skybridge"
    start = model.nodes[member.start]
    end = model.nodes[member.end]
    midpoint_x = (start.x + end.x) / 2.0
    midpoint_y = (start.y + end.y) / 2.0
    return min(
        centers,
        key=lambda center: (midpoint_x - center.x) ** 2
        + (midpoint_y - center.y) ** 2,
    ).name


def star_plan(
    center_x: float,
    center_y: float,
    tip_radius: float,
    notch_radius: float,
) -> np.ndarray:
    """Return a 16-vertex star ring with alternating tip and notch radii."""
    angles = np.deg2rad(90.0 - 22.5 * np.arange(16))
    radii = np.where(np.arange(16) % 2 == 0, tip_radius, notch_radius)
    return np.column_stack(
        (center_x + radii * np.cos(angles), center_y + radii * np.sin(angles))
    )


def setback_radii(floor: int) -> Tuple[float, float]:
    if not 1 <= floor <= 88:
        raise ValueError("architectural envelope floor must be between 1 and 88")
    for first, last, tip, notch in _SETBACK_ZONES:
        if first <= floor <= last:
            return tip, notch
    raise AssertionError("all supported floors must belong to a setback zone")


def make_model_axes(figure: object, ax: Optional[object] = None):
    if ax is None:
        ax = figure.add_subplot(111, projection="3d")
    figure.patch.set_facecolor(PALETTE["background"])
    ax.set_facecolor(PALETTE["plot_background"])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor(PALETTE["plot_surface"])
        axis.pane.set_edgecolor(PALETTE["plot_grid"])
        axis._axinfo["grid"]["color"] = PALETTE["plot_grid"]
    ax.tick_params(colors=PALETTE["muted"])
    ax.xaxis.label.set_color(PALETTE["plot_primary"])
    ax.yaxis.label.set_color(PALETTE["plot_primary"])
    ax.zaxis.label.set_color(PALETTE["plot_primary"])
    ax.title.set_color(PALETTE["plot_primary"])
    return ax


def apply_shared_geometry_limits(
    ax: object,
    model: StructuralModel,
    centers: Sequence[TowerCenter],
) -> None:
    coordinates = np.asarray(
        [(node.x, node.y, node.z) for node in model.nodes.values()],
        dtype=float,
    )
    minimum = coordinates.min(axis=0)
    maximum = coordinates.max(axis=0)
    if len(centers) == 2 and maximum[2] >= 240.0:
        minimum[:2] = np.minimum(minimum[:2], [
            min(center.x for center in centers) - 28.0,
            min(center.y for center in centers) - 28.0,
        ])
        maximum[:2] = np.maximum(maximum[:2], [
            max(center.x for center in centers) + 28.0,
            max(center.y for center in centers) + 28.0,
        ])
        maximum[2] = max(maximum[2], 337.5)
    span = maximum - minimum
    span[span <= 1e-9] = 1.0
    padding = 0.04 * span
    minimum -= padding
    maximum += padding
    ax.set_xlim(float(minimum[0]), float(maximum[0]))
    ax.set_ylim(float(minimum[1]), float(maximum[1]))
    ax.set_zlim(float(minimum[2]), float(maximum[2]))
    ax.set_box_aspect(tuple(float(value) for value in span + 2.0 * padding))
    ax.set_xlabel("Global X (m)")
    ax.set_ylabel("Global Y (m)")
    ax.set_zlabel("Global Z (m)")


def finalize_model_view(
    figure: object,
    ax: object,
    groups_by_artist: Mapping[object, Tuple[str, ...]],
    group_labels: Iterable[str],
    *,
    controls_title: str,
) -> ModelView:
    labels = tuple(dict.fromkeys(group_labels))
    visibility = {label: True for label in labels}
    artists_by_group: Dict[str, list[object]] = {label: [] for label in labels}
    for artist, groups in groups_by_artist.items():
        for group in groups:
            artists_by_group.setdefault(group, []).append(artist)

    controls = ()
    control_axes = ()

    view = ModelView(
        figure=figure,
        axes=ax,
        artists_by_group=artists_by_group,
        groups_by_artist=groups_by_artist,
        visibility=visibility,
        controls=controls,
        control_axes=control_axes,
    )
    view.controls = (_VisibilityControl(view, labels),)
    return view


def add_scene_legend(ax: object, entries: Sequence[Tuple[object, str]]) -> None:
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=color, linewidth=2.0, label=label)
        for color, label in entries
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8)
