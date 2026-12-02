"""Decorative architectural envelope views for the conceptual twin towers."""

from typing import Dict, List, Optional, Tuple

import numpy as np

from petronas_solver.core.model import StructuralModel
from petronas_solver.theme import PALETTE
from petronas_solver.views._model_scene import (
    ModelView,
    ModelViewError,
    add_scene_legend,
    apply_shared_geometry_limits,
    finalize_model_view,
    make_model_axes,
    setback_radii,
    star_plan,
    tower_centers,
)


_ENVELOPE_COLOR = PALETTE["ice"]
_SKYBRIDGE_COLOR = PALETTE["steel"]
_SPIRE_COLOR = PALETTE["royal"]


def _skybridge_bounds(
    model: StructuralModel,
    left_center: float,
    right_center: float,
    y_center: float,
) -> Tuple[float, float, float, float, float, float]:
    bridge_node_ids = {
        node_id
        for member in model.members.values()
        if member.member_type.startswith("BRIDGE_")
        for node_id in (member.start, member.end)
    }
    bridge_nodes = [
        model.nodes[node_id]
        for node_id in bridge_node_ids
        if 123.0 - 1e-6 <= model.nodes[node_id].z <= 126.0 + 1e-6
    ]
    if bridge_nodes:
        x0 = min(node.x for node in bridge_nodes)
        x1 = max(node.x for node in bridge_nodes)
        y0 = min(node.y for node in bridge_nodes)
        y1 = max(node.y for node in bridge_nodes)
        z0 = min(node.z for node in bridge_nodes)
        z1 = max(node.z for node in bridge_nodes)
    else:
        x0, x1 = left_center + 26.0, right_center - 26.0
        y0 = y_center - 4.5
        y1 = y_center + 4.5
        z0, z1 = 123.0, 126.0
    if x1 <= x0:
        raise ModelViewError("skybridge nodes do not span between the towers")
    if y1 - y0 <= 1e-6:
        y0, y1 = y0 - 4.5, y1 + 4.5
    if z1 - z0 <= 1e-6:
        z1 = z0 + 3.0
    return x0, x1, y0, y1, z0, z1


def _tower_envelope_faces(center_x: float, center_y: float) -> List[np.ndarray]:
    faces: List[np.ndarray] = []
    previous_ring = None
    previous_z = None
    previous_tip = None
    previous_notch = None
    for first_floor, last_floor in ((1, 48), (49, 68), (69, 80), (81, 88)):
        tip, notch = setback_radii(first_floor)
        lower_z = (first_floor - 1) * 3.0
        upper_z = last_floor * 3.0
        lower = star_plan(center_x, center_y, tip, notch)
        upper = lower.copy()
        lower3 = np.column_stack((lower, np.full(16, lower_z)))
        upper3 = np.column_stack((upper, np.full(16, upper_z)))
        for index in range(16):
            next_index = (index + 1) % 16
            faces.append(
                np.asarray(
                    (
                        lower3[index],
                        lower3[next_index],
                        upper3[next_index],
                        upper3[index],
                    )
                )
            )
        if previous_ring is not None and previous_z is not None:
            previous = star_plan(
                center_x, center_y, previous_tip, previous_notch
            )
            previous3 = np.column_stack((previous, np.full(16, previous_z)))
            for index in range(16):
                next_index = (index + 1) % 16
                faces.append(
                    np.asarray(
                        (
                            previous3[index],
                            previous3[next_index],
                            lower3[next_index],
                            lower3[index],
                        )
                    )
                )
        previous_ring = upper3
        previous_z = upper_z
        previous_tip = tip
        previous_notch = notch

    faces.append(previous_ring)
    return faces


def _add_spire(ax: object, center_x: float, center_y: float):
    rings = (
        (264.0, 7.5),
        (288.0, 0.75),
        (337.5, 0.12),
    )
    artists = []
    angles = np.deg2rad(45.0 + 90.0 * np.arange(4))
    for (z0, r0), (z1, r1) in zip(rings, rings[1:]):
        lower = np.column_stack(
            (center_x + r0 * np.cos(angles), center_y + r0 * np.sin(angles))
        )
        upper = np.column_stack(
            (center_x + r1 * np.cos(angles), center_y + r1 * np.sin(angles))
        )
        for index in range(4):
            next_index = (index + 1) % 4
            artists.extend(
                ax.plot(
                    (lower[index, 0], lower[next_index, 0]),
                    (lower[index, 1], lower[next_index, 1]),
                    (z0, z0),
                    color=_SPIRE_COLOR,
                    linewidth=1.2,
                    label="_nolegend_",
                )
            )
            artists.extend(
                ax.plot(
                    (lower[index, 0], upper[index, 0]),
                    (lower[index, 1], upper[index, 1]),
                    (z0, z1),
                    color=_SPIRE_COLOR,
                    linewidth=1.2,
                    label="_nolegend_",
                )
            )
            artists.extend(
                ax.plot(
                    (lower[index, 0], upper[next_index, 0]),
                    (lower[index, 1], upper[next_index, 1]),
                    (z0, z1),
                    color=_SPIRE_COLOR,
                    linewidth=0.8,
                    label="_nolegend_",
                )
            )
    artists.extend(
        ax.plot(
            (center_x, center_x),
            (center_y, center_y),
            (288.0, 337.5),
            color=_SPIRE_COLOR,
            linewidth=1.6,
        )
    )
    return artists


def plot_architectural_view(
    model: StructuralModel,
    *,
    ax: Optional[object] = None,
) -> ModelView:
    """Render decorative tower shells, skybridge, and spires with toggles.

    Toolbar rotate/pan/zoom is provided by Matplotlib's 3D axes. Checkboxes
    toggle each tower and each decorative component; all geometry uses the
    global coordinates and shared scene limits used by the structural view.
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    centers = tower_centers(model)
    figure = ax.figure if ax is not None else plt.figure(figsize=(13, 9))
    axes = make_model_axes(figure, ax)
    if ax is None:
        axes.set_position((0.05, 0.10, 0.70, 0.82))

    groups_by_artist: Dict[object, Tuple[str, ...]] = {}
    group_labels = [center.name for center in centers]
    group_labels.extend(
        ("Decoration: Envelope", "Decoration: Skybridge", "Decoration: Spire")
    )

    for center in centers:
        shell = Poly3DCollection(
            _tower_envelope_faces(center.x, center.y),
            facecolors=_ENVELOPE_COLOR,
            edgecolors=PALETTE["navy"],
            linewidths=0.22,
            alpha=0.20,
        )
        axes.add_collection3d(shell)
        groups_by_artist[shell] = (center.name, "Decoration: Envelope")
        for artist in _add_spire(axes, center.x, center.y):
            groups_by_artist[artist] = (center.name, "Decoration: Spire")

    if len(centers) >= 2:
        left, right = sorted(centers, key=lambda tower: tower.x)[:2]
        y_center = (left.y + right.y) / 2.0
        x0, x1, y0, y1, z0, z1 = _skybridge_bounds(
            model, left.x, right.x, y_center
        )
        corners = np.asarray(
            (
                (x0, y0, z0),
                (x1, y0, z0),
                (x1, y1, z0),
                (x0, y1, z0),
                (x0, y0, z1),
                (x1, y0, z1),
                (x1, y1, z1),
                (x0, y1, z1),
            ),
            dtype=float,
        )
        faces = [
            corners[list(face)]
            for face in (
                (0, 1, 2, 3),
                (4, 5, 6, 7),
                (0, 1, 5, 4),
                (1, 2, 6, 5),
                (2, 3, 7, 6),
                (3, 0, 4, 7),
            )
        ]
        bridge = Poly3DCollection(
            faces,
            facecolors=_SKYBRIDGE_COLOR,
            edgecolors=PALETTE["royal"],
            linewidths=0.7,
            alpha=0.8,
        )
        axes.add_collection3d(bridge)
        groups_by_artist[bridge] = ("Decoration: Skybridge",)

    add_scene_legend(
        axes,
        (
            (_ENVELOPE_COLOR, "DECORATIVE envelope — carries no stiffness, mass, or load"),
            (_SKYBRIDGE_COLOR, "DECORATIVE skybridge envelope"),
            (_SPIRE_COLOR, "DECORATIVE spires"),
        ),
    )
    apply_shared_geometry_limits(axes, model, centers)
    axes.set_title("Architectural envelope | global model coordinates")
    view = finalize_model_view(
        figure,
        axes,
        groups_by_artist,
        group_labels,
        controls_title="Visible components",
    )
    figure.text(
        0.05,
        0.025,
        "DECORATIVE geometry only — analytical stiffness, mass, and loads are "
        "represented only by structural members.",
        fontsize=8,
        color="dimgray",
    )
    view.legend_entries = (
        "Decorative envelope",
        "Decorative skybridge",
        "Decorative spires",
    )
    return view


plot_architectural_model = plot_architectural_view
