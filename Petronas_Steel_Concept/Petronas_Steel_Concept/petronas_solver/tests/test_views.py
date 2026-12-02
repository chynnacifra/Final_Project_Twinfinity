import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from petronas_solver.core.model import Member, Node, StructuralModel
from petronas_solver.core.results import MemberForceRecovery, SectionForceStation
from petronas_solver.views._model_scene import setback_radii, star_plan
from petronas_solver.views.architectural import plot_architectural_view
from petronas_solver.views.structural import (
    plot_axial_force,
    plot_force_diagrams,
    plot_structural_model,
)


@pytest.fixture
def twin_tower_view_model() -> StructuralModel:
    model = StructuralModel(project_name="Two-tower view test")
    node_id = 1
    member_id = 1
    base_positions = (
        (-15.0, -5.0),
        (-10.0, 0.0),
        (-5.0, 5.0),
        (85.0, -5.0),
        (90.0, 0.0),
        (95.0, 5.0),
    )
    for x, y in base_positions:
        base_id = node_id
        roof_id = node_id + 1
        spire_id = node_id + 2
        model.add_node(Node(base_id, x, y, 0.0))
        model.add_node(Node(roof_id, x, y, 264.0))
        model.add_node(Node(spire_id, x, y, 337.5))
        model.add_member(Member(member_id, base_id, roof_id, "COLUMN_CORE"))
        member_id += 1
        model.add_member(Member(member_id, roof_id, spire_id, "SPIRE_MAST"))
        member_id += 1
        node_id += 3

    left = node_id
    right = node_id + 1
    model.add_node(Node(left, 16.0, 0.0, 123.0))
    model.add_node(Node(right, 64.0, 0.0, 123.0))
    model.add_member(Member(member_id, left, right, "BRIDGE_CHORD"))
    return model


def test_architectural_and_structural_views_share_geometry_and_toggle_groups(
    twin_tower_view_model: StructuralModel,
) -> None:
    architectural = plot_architectural_view(twin_tower_view_model)
    structural = plot_structural_model(twin_tower_view_model)
    try:
        np.testing.assert_allclose(
            architectural.axes.get_xlim(), structural.axes.get_xlim()
        )
        np.testing.assert_allclose(
            architectural.axes.get_ylim(), structural.axes.get_ylim()
        )
        np.testing.assert_allclose(
            architectural.axes.get_zlim(), structural.axes.get_zlim()
        )
        assert "Decoration: Envelope" in architectural.visibility
        assert "Decoration: Skybridge" in architectural.visibility
        assert "Decoration: Spire" in architectural.visibility
        assert "Type: COLUMN_CORE" in structural.visibility
        assert "Type: BRIDGE_CHORD" in structural.visibility
        assert "Tower A" in structural.visibility
        assert "Tower B" in structural.visibility
        assert any(
            "DECORATIVE" in text.get_text()
            for text in architectural.figure.texts
        )
        assert not any(
            "ANALYTICAL" in text.get_text()
            for text in structural.figure.texts
        )
        assert structural.axes.get_legend() is None

        for group in (
            "Decoration: Envelope",
            "Decoration: Skybridge",
            "Decoration: Spire",
        ):
            artists = architectural.artists_by_group[group]
            architectural.set_visible(group, False)
            assert artists and all(not artist.get_visible() for artist in artists)
            architectural.set_visible(group, True)

        tower_a_artists = structural.artists_by_group["Tower A"]
        tower_b_artists = structural.artists_by_group["Tower B"]
        assert tower_a_artists and tower_b_artists
        structural.set_visible("Tower A", False)
        assert all(not artist.get_visible() for artist in tower_a_artists)
        assert all(artist.get_visible() for artist in tower_b_artists)

        type_artists = structural.artists_by_group["Type: COLUMN_CORE"]
        structural.set_visible("Tower A", True)
        type_index = tuple(structural.visibility).index("Type: COLUMN_CORE")
        structural.controls[0].set_active(type_index)
        assert all(not artist.get_visible() for artist in type_artists)
        structural.set_visible("Type: COLUMN_CORE", True)
        bridge_artists = structural.artists_by_group["Type: BRIDGE_CHORD"]
        structural.set_visible("Type: BRIDGE_CHORD", False)
        assert bridge_artists and all(
            not artist.get_visible() for artist in bridge_artists
        )
        assert structural.axes.get_legend() is None
    finally:
        import matplotlib.pyplot as plt

        plt.close(architectural.figure)
        plt.close(structural.figure)


def test_architectural_star_plan_uses_each_explicit_setback_radius() -> None:
    expected = (
        (1, (26.0, 19.0)),
        (49, (22.0, 17.5)),
        (69, (18.5, 15.5)),
        (81, (16.0, 14.0)),
    )
    for floor, (tip, notch) in expected:
        assert setback_radii(floor) == (tip, notch)
        ring = star_plan(0.0, 0.0, tip, notch)
        assert np.linalg.norm(ring[0]) == pytest.approx(tip)
        assert np.linalg.norm(ring[1]) == pytest.approx(notch)


def test_full_model_force_views_batch_members_above_detail_limit() -> None:
    model = StructuralModel(project_name="Batched force-view test")
    stations = {}
    member_count = 101
    for member_id in range(1, member_count + 1):
        x = float(member_id)
        start_id = 2 * member_id - 1
        end_id = start_id + 1
        model.add_node(Node(start_id, x, 0.0, 0.0))
        model.add_node(Node(end_id, x, 0.0, 5.0))
        model.add_member(Member(member_id, start_id, end_id, "COLUMN_CORE"))
        stations[member_id] = (
            SectionForceStation(
                member_id, 0.0, 0.0, 100.0, 10.0, 5.0, 1.0, 2.0, 3.0
            ),
            SectionForceStation(
                member_id, 5.0, 1.0, 80.0, 0.0, 0.0, 0.0, 0.0, 0.0
            ),
        )
    recovery = MemberForceRecovery({}, stations, {})

    force_figure, force_axes = plot_force_diagrams(
        model,
        recovery,
        model.members,
        "shear_y",
        case_id="test",
    )
    axial_figure, axial_axes = plot_axial_force(
        model,
        recovery,
        model.members,
        case_id="test",
    )
    try:
        assert len(force_axes.collections) == 3
        assert len(force_axes.collections[0]._segments3d) == member_count
        assert len(force_axes.collections[1]._segments3d) == member_count
        assert len(force_axes.collections[2]._segments3d) == 2 * member_count
        assert not any(
            text.get_text().startswith("M") for text in force_axes.texts
        )
        assert "Peak labels hidden" in force_axes.get_title()

        assert len(axial_axes.collections) == 1
        assert len(axial_axes.collections[0]._segments3d) == member_count
    finally:
        import matplotlib.pyplot as plt

        plt.close(force_figure)
        plt.close(axial_figure)
