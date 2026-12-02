from pathlib import Path

from petronas_solver.core.io_csv import load_petronas_csv
from petronas_solver.properties.libraries import load_section_labels
from petronas_solver.properties.type_table import (
    apply_type_table,
    load_type_assignments,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PETRONAS_DATA_DIR = PROJECT_ROOT / "data" / "petronas"
BRACE_TYPES = {
    "BRACE_CORE",
    "BRACE_OUTRIGGER",
    "BRIDGE_DIAGONAL",
    "BRIDGE_PLAN_BRACE",
    "BRIDGE_LEG",
    "BRIDGE_LEG_TIE",
    "SPIRE_LEG",
}


def load_project_model():
    return load_petronas_csv(
        PETRONAS_DATA_DIR / "nodes.csv",
        PETRONAS_DATA_DIR / "member_incidences.csv",
    )


def test_assigns_sections_and_material_to_every_member(capsys) -> None:
    model = load_project_model()

    report = apply_type_table(model)

    assert report.assigned_members == 13806
    assert report.missing_section_ids == ()
    assert report.missing_material_ids == ()
    assert all(member.section_label for member in model.members.values())
    assert all(member.material_label == "A992" for member in model.members.values())
    assert "assigned: 13,806" in capsys.readouterr().out


def test_trial_assignment_table_is_complete_and_unverified() -> None:
    assignments = load_type_assignments()

    assert len({assignment.member_type for assignment in assignments.values()}) == 16
    assert all(
        not assignment.section_label.startswith("PLACEHOLDER_")
        for assignment in assignments.values()
    )
    assert all(assignment.material_label == "A992" for assignment in assignments.values())
    assert all(
        assignment.status == "TRIAL - not designed"
        for assignment in assignments.values()
    )
    assert all(
        assignment.integrity_status == "VERIFIED - data integrity"
        for assignment in assignments.values()
    )
    assert all(assignment.source for assignment in assignments.values())


def test_placeholder_section_catalog_comes_from_project_csv_only() -> None:
    labels = load_section_labels()
    assignments = load_type_assignments()

    assert labels == {
        assignment.section_label for assignment in assignments.values()
    }


def test_brace_types_have_pinned_end_moment_releases_and_keep_torsion() -> None:
    model = load_project_model()
    apply_type_table(model)

    for member in model.members.values():
        if member.member_type in BRACE_TYPES:
            expected_start = (
                (False, False, False, False, False, False)
                if member.member_type == "BRIDGE_LEG"
                else (False, False, False, False, True, True)
            )
            expected_end = (False, False, False, False, True, True)
            assert member.releases_start == expected_start
            assert member.releases_end == expected_end


def test_rigid_member_types_have_no_end_releases() -> None:
    model = load_project_model()
    apply_type_table(model)

    for member in model.members.values():
        if member.member_type not in BRACE_TYPES:
            assert member.releases_start == (False, False, False, False, False, False)
            assert member.releases_end == (False, False, False, False, False, False)
