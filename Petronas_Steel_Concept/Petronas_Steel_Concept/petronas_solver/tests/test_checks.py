import csv
from pathlib import Path

import pytest

from petronas_solver.core.checks import (
    AnalysisReadinessError,
    require_analysis_ready,
    run_model_checks,
    stale_results_banner,
)
from petronas_solver.core.io_csv import load_petronas_csv
from petronas_solver.core.model import (
    Diaphragm,
    Member,
    Node,
    StructuralModel,
    Support,
)
from petronas_solver.properties.type_table import apply_type_table


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PETRONAS_DATA_DIR = PROJECT_ROOT / "data" / "petronas"


def _codes(model: StructuralModel) -> set[str]:
    return {issue.code for issue in run_model_checks(model)}


def _supported_two_node_model(
    *,
    second_node=(1.0, 0.0, 0.0),
    section_label="W14X730",
    material_label="A992",
) -> StructuralModel:
    model = StructuralModel(project_name="Model-check fixture")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, *second_node))
    member = Member(1, 1, 2, "BEAM_CORE")
    member.section_label = section_label
    member.material_label = material_label
    model.add_member(member)
    model.add_support(Support(1, (True, True, True, True, True, True)))
    return model


def test_current_petronas_placeholders_block_analysis() -> None:
    model = load_petronas_csv(
        PETRONAS_DATA_DIR / "nodes.csv",
        PETRONAS_DATA_DIR / "member_incidences.csv",
    )
    apply_type_table(model)

    with pytest.raises(AnalysisReadinessError) as error:
        require_analysis_ready(model)

    message = str(error.value)
    assert "TRIAL - not designed" in message
    assert "Material 'A992' is marked" not in message


def test_verified_assignment_and_property_catalogs_pass_gate(tmp_path) -> None:
    assignment_path = tmp_path / "assignments.csv"
    material_path = tmp_path / "materials.csv"
    section_path = tmp_path / "sections.csv"

    with assignment_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "MemberType",
                "FloorZone",
                "SectionLabel",
                "MaterialLabel",
                "BetaDeg",
                "ReleaseStart",
                "ReleaseEnd",
                "Status",
                "Source",
            ]
        )
        writer.writerow(
            [
                "BEAM_CORE",
                "ALL",
                "SECTION_TEST_ONLY",
                "MATERIAL_TEST_ONLY",
                0,
                "000000",
                "000000",
                "VERIFIED",
                "Synthetic unit-test fixture; not engineering data",
            ]
        )

    with material_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "Label",
                "E_Pa",
                "G_Pa",
                "Density_kg_m3",
                "Fy_Pa",
                "Fu_Pa",
                "Status",
                "Source",
                "Notes",
            ]
        )
        writer.writerow(
            [
                "MATERIAL_TEST_ONLY",
                200e9,
                77e9,
                7850,
                250e6,
                400e6,
                "VERIFIED",
                "Synthetic unit-test fixture; not engineering data",
                "Synthetic test data",
            ]
        )

    with section_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "Label",
                "A_m2",
                "Iy_m4",
                "Iz_m4",
                "J_m4",
                "d_m",
                "bf_m",
                "tw_m",
                "tf_m",
                "mass_kg_per_m",
                "Status",
                "Source",
                "Notes",
            ]
        )
        writer.writerow(
            [
                "SECTION_TEST_ONLY",
                0.01,
                1e-5,
                1e-5,
                1e-6,
                0.3,
                0.2,
                0.01,
                0.02,
                100,
                "VERIFIED",
                "Synthetic unit-test fixture; not engineering data",
                "Synthetic test data",
            ]
        )

    model = StructuralModel()
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, 1.0, 0.0, 0.0))
    member = Member(1, 1, 2, "BEAM_CORE")
    member.section_label = "SECTION_TEST_ONLY"
    member.material_label = "MATERIAL_TEST_ONLY"
    model.add_member(member)

    report = require_analysis_ready(
        model,
        assignment_path=assignment_path,
        material_path=material_path,
        section_path=section_path,
    )

    assert report.members_checked == 1
    assert report.material_labels_checked == 1
    assert report.section_labels_checked == 1


def test_duplicate_nodes_are_reported_with_one_millimeter_tolerance() -> None:
    model = _supported_two_node_model()
    model.add_node(Node(3, 0.0005, 0.0, 0.0))

    assert "duplicate-nodes" in _codes(model)


def test_zero_length_members_and_self_loops_are_reported() -> None:
    zero_length = _supported_two_node_model(second_node=(0.0, 0.0, 0.0))
    assert "zero-length-member" in _codes(zero_length)

    self_loop = _supported_two_node_model()
    self_loop.members[1].end = self_loop.members[1].start
    assert "member-self-loop" in _codes(self_loop)


def test_orphan_nodes_and_missing_member_assignments_are_reported() -> None:
    orphan = _supported_two_node_model()
    orphan.add_node(Node(3, 2.0, 0.0, 0.0))
    assert "orphan-node" in _codes(orphan)

    missing_assignments = _supported_two_node_model(
        section_label=None,
        material_label=None,
    )
    codes = _codes(missing_assignments)
    assert "missing-section" in codes
    assert "missing-material" in codes


def test_missing_member_node_reference_is_reported() -> None:
    model = StructuralModel()
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.members[1] = Member(1, 1, 99, "BEAM_CORE")

    assert "member-missing-nodes" in _codes(model)


def test_warning_messages_include_a_suggested_correction() -> None:
    model = _supported_two_node_model()
    model.add_node(Node(3, 2.0, 0.0, 0.0))

    warnings = [issue for issue in run_model_checks(model) if issue.severity == "WARNING"]
    assert warnings
    assert all("Suggested correction:" in issue.message for issue in warnings)


def test_disconnected_tower_sides_warn_when_skybridge_is_removed() -> None:
    model = StructuralModel(project_name="Disconnected tower check")
    for node_id, x in ((1, -2.0), (2, -1.0), (3, 1.0), (4, 2.0)):
        model.add_node(Node(node_id, x, 0.0, 0.0))
    for member_id, start, end in ((1, 1, 2), (2, 3, 4)):
        member = Member(member_id, start, end, "BEAM_CORE")
        member.section_label = "W14X730"
        member.material_label = "A992"
        model.add_member(member)

    codes = _codes(model)
    assert "disconnected-components" in codes
    assert "skybridge-missing" in codes


def test_node_connected_only_by_pinned_members_warns_about_rotation() -> None:
    model = _supported_two_node_model()
    pinned = (False, False, False, False, True, True)
    model.members[1].releases_start = pinned
    model.members[1].releases_end = pinned

    assert "pinned-only-node" in _codes(model)


def test_support_check_requires_six_restraints_and_six_rigid_body_modes() -> None:
    insufficient = _supported_two_node_model()
    insufficient.supports[1].restraints = (True, False, False, False, False, False)
    codes = _codes(insufficient)
    assert "insufficient-support-dofs" in codes
    assert "rigid-body-motion" in codes

    deficient_rank = StructuralModel(project_name="Rank-deficient supports")
    deficient_rank.add_node(Node(1, 0.0, 0.0, 0.0))
    deficient_rank.add_node(Node(2, 0.0, 0.0, 0.0))
    deficient_rank.add_support(Support(1, (True, True, True, False, False, False)))
    deficient_rank.add_support(Support(2, (True, True, True, False, False, False)))
    assert "rigid-body-motion" in _codes(deficient_rank)


def test_nonplanar_diaphragm_is_reported() -> None:
    model = StructuralModel(project_name="Nonplanar diaphragm check")
    for node_id, point in enumerate(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.01)),
        start=1,
    ):
        model.add_node(Node(node_id, *point))
    model.add_diaphragm(
        Diaphragm(1, "Nonplanar floor", "A", 1, 1, (1, 2, 3, 4))
    )

    assert "diaphragm-nonplanar" in _codes(model)


def test_stale_results_banner_tracks_model_staleness() -> None:
    model = _supported_two_node_model()

    assert stale_results_banner(model).startswith("STALE:")
    model._mark_results_current()
    assert stale_results_banner(model) == ""


def test_stale_results_cannot_be_cleared_manually() -> None:
    model = _supported_two_node_model()

    with pytest.raises(ValueError, match="only after a successful solve"):
        model.results_stale = False
