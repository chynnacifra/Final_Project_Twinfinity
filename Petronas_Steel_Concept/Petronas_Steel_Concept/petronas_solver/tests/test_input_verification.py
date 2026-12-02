import csv
from pathlib import Path

import pytest

from petronas_solver.verify_inputs import (
    STATUS_INTEGRITY,
    STATUS_SOURCE,
    verify_inputs,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REFERENCE_DIR = DATA_DIR / "reference"


def _csv_rows(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def _assert_source_status_has_reference(row, status_column: str = "status") -> None:
    if row.get(status_column) != STATUS_SOURCE:
        return
    source = (row.get("source") or row.get("Source") or "").lower()
    relative_source = source.split(",", maxsplit=1)[0].strip()
    source_path = PROJECT_ROOT / Path(relative_source.replace("/", "\\"))
    if source_path.is_file():
        return
    referenced_files = {
        path.name.lower() for path in REFERENCE_DIR.iterdir() if path.is_file()
    } if REFERENCE_DIR.exists() else set()
    source_files = {
        token.strip(" ,;()[]")
        for token in source.replace("\\", "/").split()
        if "." in token.rsplit("/", 1)[-1]
    }
    assert source_files.intersection(referenced_files), (
        f"VERIFIED - source row has no matching document in the project or "
        f"{REFERENCE_DIR}: {source!r}"
    )


def test_material_integrity_and_source_statuses() -> None:
    report = verify_inputs()
    material = report["materials"]

    assert material["errors"] == []
    assert material["status_after"] == STATUS_INTEGRITY
    assert material["source_status_after"] == STATUS_SOURCE
    assert material["risa_source"]["verified"] is True
    assert material["risa_source"]["Fu_MPa"] == pytest.approx(399.895923)
    assert material["g_difference_pct"] <= 1.0
    assert material["unit_weight_difference_pct"] <= 1.0
    assert material["Fy_Fu_ratio"] <= 0.85
    assert material["rows"][0]["Fy_status"] == STATUS_SOURCE
    assert material["rows"][0]["Fu_status"] == STATUS_SOURCE
    assert material["rows"][0]["Fy_source"].endswith(
        "Commentary, page 16.1-354 (PDF page 422); "
        "A992/A992M minimum yield stress 50 ksi (345 MPa)"
    )
    assert "minimum ultimate tensile strength Fu = 65 ksi (448 MPa)" in (
        material["rows"][0]["Fu_source"]
    )
    assert "A992M metric value" in material["rows"][0]["notes"]
    assert "rejected as conflicting" in material["rows"][0]["notes"]


def test_all_sections_pass_integrity_checks() -> None:
    report = verify_inputs()
    sections = report["sections"]

    assert sections["errors"] == []
    assert sections["row_checks"]
    assert all(
        check["status_after"] == STATUS_INTEGRITY
        for check in sections["row_checks"].values()
    )
    assert len(sections["row_checks"]) == 22


def test_aisc_shapes_database_comparison_is_applied_when_present() -> None:
    report = verify_inputs()
    sections = report["sections"]
    comparison = sections["comparison_summary"]

    assert sections["reference_workbook_exists"]
    assert comparison is not None
    assert comparison["matched_count"] == 22
    assert comparison["unmatched_count"] == 0
    assert all(row["Status"] == STATUS_SOURCE for row in sections["rows"])
    assert all(
        float(row["maximum_difference_pct"]) <= 0.5
        for row in comparison["rows"]
    )


def test_assignments_cover_model_with_integrity_and_trial_status() -> None:
    report = verify_inputs()
    assignments = report["assignments"]

    assert assignments["errors"] == []
    assert assignments["member_count"] == 13806
    assert set(assignments["member_counts"]) == {
        "COLUMN_CORE",
        "COLUMN_PERIMETER",
        "BEAM_CORE",
        "BEAM_PERIMETER",
        "GIRDER_RADIAL",
        "BRACE_CORE",
        "BRACE_OUTRIGGER",
        "BRIDGE_CHORD",
        "BRIDGE_POST",
        "BRIDGE_DIAGONAL",
        "BRIDGE_CROSS",
        "BRIDGE_PLAN_BRACE",
        "BRIDGE_LEG",
        "BRIDGE_LEG_TIE",
        "SPIRE_LEG",
        "SPIRE_MAST",
    }
    assert all(row["status"] == STATUS_INTEGRITY for row in assignments["rows"])
    assert all(row["Status"] == "TRIAL - not designed" for row in assignments["rows"])
    assert all(
        "TRIAL - not designed; not checked for member demands, buckling, "
        "drift or serviceability" in row["notes"]
        for row in assignments["rows"]
    )


def test_verified_source_status_requires_local_reference_document() -> None:
    paths = (
        DATA_DIR / "materials" / "materials.csv",
        DATA_DIR / "sections" / "sections.csv",
        DATA_DIR / "member_type_assignments.csv",
    )
    for path in paths:
        for row in _csv_rows(path):
            _assert_source_status_has_reference(row)
            _assert_source_status_has_reference(row, "Status")
            for status_field, source_field in (
                ("Fy_status", "Fy_source"),
                ("Fu_status", "Fu_source"),
            ):
                if row.get(status_field) == STATUS_SOURCE:
                    source_path = PROJECT_ROOT / Path(
                        row[source_field].split(";", maxsplit=1)[0]
                    )
                    assert source_path.is_file()
