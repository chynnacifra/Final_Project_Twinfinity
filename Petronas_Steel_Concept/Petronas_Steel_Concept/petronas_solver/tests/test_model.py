from pathlib import Path

import pytest

from petronas_solver.core.io_csv import load_petronas_csv
from petronas_solver.core.model import (
    Diaphragm,
    Member,
    ModelFileError,
    Node,
    Release,
    StructuralModel,
    Support,
    load_model,
    save_model,
)
from petronas_solver.core.solver import solve
from petronas_solver.properties.type_table import apply_type_table


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_model() -> StructuralModel:
    model = StructuralModel(project_name="Test frame")
    model.add_node(Node(id=1, x=0.0, y=0.0, z=0.0))
    model.add_node(Node(id=2, x=3.0, y=4.0, z=0.0))
    model.add_member(Member(id=1, start=1, end=2, member_type="BEAM_CORE"))
    model._mark_results_current()
    return model


def test_add_entities_length_and_summary() -> None:
    model = make_model()
    model.add_support(Support(node_id=1, restraints=(True, True, True, True, True, True)))
    model.add_diaphragm(
        Diaphragm(
            id=1,
            name="Tower A floor 1",
            tower="A",
            floor=1,
            master_node=1,
            node_ids=(1, 2),
        )
    )

    assert model.member_length(1) == pytest.approx(5.0)
    assert model.summary() == {"nodes": 2, "members": 1, "supports": 1}
    assert model.results_stale is True


def test_node_coordinate_edit_marks_results_stale() -> None:
    model = make_model()

    model.nodes[2].z = 1.0

    assert model.results_stale is True


def test_member_property_edit_marks_results_stale() -> None:
    model = make_model()

    model.members[1].beta_deg = 15.0

    assert model.results_stale is True


def test_support_diaphragm_and_project_metadata_edits_mark_results_stale() -> None:
    model = make_model()
    support = Support(node_id=1)
    diaphragm = Diaphragm(
        id=1,
        name="Tower A floor 1",
        tower="A",
        floor=1,
        master_node=1,
        node_ids=(1, 2),
    )
    model.add_support(support)
    model.add_diaphragm(diaphragm)

    model._mark_results_current()
    support.restraints = (True, False, False, False, False, False)
    assert model.results_stale is True

    model._mark_results_current()
    diaphragm.floor = 2
    assert model.results_stale is True

    model._mark_results_current()
    model.unit_system_name = "SI (kN, m)"
    assert model.results_stale is True


def test_add_member_requires_existing_endpoint_nodes() -> None:
    model = StructuralModel()
    model.add_node(Node(id=1, x=0.0, y=0.0, z=0.0))

    with pytest.raises(ValueError, match="missing node 9"):
        model.add_member(Member(id=1, start=1, end=9, member_type="BEAM_CORE"))


def test_node_and_member_ids_cannot_be_changed_after_insertion() -> None:
    model = make_model()

    with pytest.raises(AttributeError, match="IDs cannot be changed"):
        model.nodes[1].id = 3
    with pytest.raises(AttributeError, match="IDs cannot be changed"):
        model.members[1].id = 3


def test_release_and_default_restraints_are_six_boolean_values() -> None:
    release = Release(
        releases_start=(False, False, False, True, True, False),
        releases_end=(False, False, False, True, True, False),
    )
    support = Support(node_id=1)

    assert len(release.releases_start) == 6
    assert support.restraints == (False, False, False, False, False, False)


def test_rejects_release_tuple_with_wrong_size() -> None:
    with pytest.raises(ValueError, match="exactly six"):
        Member(
            id=1,
            start=1,
            end=2,
            member_type="BRACE_CORE",
            releases_start=(False, True),
        )


def test_json_round_trip_preserves_entities_and_load_cases(tmp_path) -> None:
    model = StructuralModel(
        project_name="JSON round-trip",
        unit_system_name="SI (m, N, Pa)",
    )
    model.add_node(Node(10, 0.0, 0.0, 0.0, story=1, grid="A-1"))
    model.add_node(Node(20, 4.0, 0.0, 0.0, story=2, grid="A-2"))
    model.add_member(
        Member(
            7,
            10,
            20,
            "BEAM_CORE",
            section_label="W14X730",
            material_label="A992",
            beta_deg=17.5,
            releases_start=(False, False, False, False, True, True),
            releases_end=(False, False, False, False, True, True),
        )
    )
    model.add_support(Support(10, (True, True, True, True, True, True)))
    model.add_diaphragm(Diaphragm(1, "Floor", "A", 1, 10, (10, 20)))
    model.set_load_case("tip", {20: (0.0, 0.0, -12_000.0, 0.0, 0.0, 0.0)})
    model.set_analysis_assumption(
        "formulation",
        "3D linear-elastic frame with Z-up axes, each member as a beam-column element",
    )
    model.set_analysis_limit("scope", "conceptual twin-tower steel frame; no member design")
    path = tmp_path / "nested" / "model.json"

    save_model(model, path)
    restored = load_model(path)

    assert restored.project_name == model.project_name
    assert restored.unit_system_name == model.unit_system_name
    assert restored.nodes == model.nodes
    assert restored.members == model.members
    assert restored.supports == model.supports
    assert restored.diaphragms == model.diaphragms
    assert restored.load_cases == model.load_cases
    assert restored.analysis_assumptions == model.analysis_assumptions
    assert restored.analysis_limits == model.analysis_limits
    assert restored.results_stale is True
    assert restored.get_load_case_vector("tip") == model.get_load_case_vector("tip")


def test_unit_profile_metadata_round_trips_without_staling_results(tmp_path) -> None:
    model = make_model()
    model.set_load_case("tip", {2: (1_000.0, 0.0, 0.0, 0.0, 0.0, 0.0)})
    model._mark_results_current()
    model.set_display_unit_profile({"Length": "ft", "Forces": "kip"})
    model.set_load_case_unit_profile(
        "tip",
        {"Length": "ft", "Forces": "kip", "Moment": "kip·ft"},
    )

    assert model.results_stale is False
    path = tmp_path / "unit-profiles.json"
    save_model(model, path)
    restored = load_model(path)

    assert restored.display_unit_profile == {
        "Length": "ft",
        "Forces": "kip",
    }
    assert restored.load_case_unit_profiles["tip"] == {
        "Length": "ft",
        "Forces": "kip",
        "Moment": "kip·ft",
    }
    assert restored.load_cases == model.load_cases
    assert restored.results_stale is True


def test_saved_and_reopened_model_reanalyzes_to_identical_displacements(tmp_path) -> None:
    model = StructuralModel(project_name="Reanalysis after reopen")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, 4.0, 0.0, 0.0))
    model.add_member(
        Member(
            1,
            1,
            2,
            "BEAM_CORE",
            section_label="W14X730",
            material_label="A992",
        )
    )
    model.add_support(Support(1, (True, True, True, True, True, True)))
    model.set_load_case("tip", {2: (0.0, 0.0, -12_000.0, 0.0, 0.0, 0.0)})
    save_path = tmp_path / "reanalysis.json"
    save_model(model, save_path)

    first = solve(model, use_diaphragms=False).load_cases["tip"].displacements
    restored = load_model(save_path)
    assert restored.results_stale is True
    second = solve(restored, use_diaphragms=False).load_cases["tip"].displacements

    assert restored.results_stale is False
    assert second == pytest.approx(first, rel=1e-12, abs=1e-14)

    restored.members[1].section_label = "W14X665"
    assert restored.results_stale is True
    edited = solve(restored, use_diaphragms=False).load_cases["tip"].displacements
    assert restored.results_stale is False
    assert edited != pytest.approx(second, rel=1e-8, abs=1e-14)


def test_load_model_rejects_unsupported_json_format_version(tmp_path) -> None:
    path = tmp_path / "unsupported.json"
    path.write_text(
        '{"format_version": 999, "project_name": "Test", '
        '"unit_system_name": "SI (m, N, Pa)"}',
        encoding="utf-8",
    )

    with pytest.raises(ModelFileError, match="Unsupported model format version"):
        load_model(path)


def test_saved_petronas_demo_reopens_with_geometry_assignments_and_load_cases() -> None:
    demo_path = PROJECT_ROOT / "data" / "models" / "petronas_demo.json"

    demo = load_model(demo_path)
    source = load_petronas_csv(
        PROJECT_ROOT / "data" / "petronas" / "nodes.csv",
        PROJECT_ROOT / "data" / "petronas" / "member_incidences.csv",
    )
    apply_type_table(source)

    assert len(demo.nodes) == len(source.nodes) == 4496
    assert len(demo.members) == len(source.members) == 13806
    assert len(demo.supports) == len(source.supports) == 50
    assert demo.members[1].section_label == source.members[1].section_label
    assert demo.members[1].material_label == source.members[1].material_label
    assert demo.members[1].releases_start == source.members[1].releases_start
    assert set(demo.load_cases) == {
        "Dead Load",
        "Service Dead Load",
        "Wind Load +X",
        "Wind Load -X",
        "Wind Load +Y",
        "Wind Load -Y",
        "Live Load",
        "Seismic Load +X",
        "Seismic Load -X",
        "Seismic Load +Y",
        "Seismic Load -Y",
    }
    assert demo.results_stale is True
