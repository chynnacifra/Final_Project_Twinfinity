import csv
from pathlib import Path

import pytest

from petronas_solver.properties.libraries import (
    PropertyLibraryError,
    load_material,
    load_section,
)
from petronas_solver.properties.type_table import load_type_assignments


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_a992_material_csv_loads_properties_and_source_statuses() -> None:
    material = load_material("A992")

    assert material.E_pa == pytest.approx(200e9)
    assert material.G_pa == pytest.approx(77.22e9)
    assert material.density_kg_m3 == pytest.approx(7850.0)
    assert material.Fy_pa == pytest.approx(345e6)
    assert material.Fu_pa == pytest.approx(450e6)
    assert material.status == "VERIFIED - source"
    assert material.integrity_status == "VERIFIED - data integrity"
    assert material.Fy_status == "VERIFIED - source"
    assert material.Fu_status == "VERIFIED - source"
    assert "PDF page 422" in material.Fy_source
    assert "PDF page 1" in material.Fu_source
    assert "58 ksi" in material.notes
    assert "450 MPa" in material.notes


def test_sections_are_loaded_with_si_properties_and_provenance() -> None:
    section = load_section("W14X730")

    assert section.A_m2 == pytest.approx(0.138709)
    assert section.Iy_m4 == pytest.approx(5.952109386e-3)
    assert section.Iz_m4 == pytest.approx(1.964612329e-3)
    assert section.J_m4 == pytest.approx(6.03535567e-4)
    assert section.depth_m == pytest.approx(0.569)
    assert section.flange_width_m == pytest.approx(0.4547)
    assert section.web_thickness_m == pytest.approx(0.078)
    assert section.flange_thickness_m == pytest.approx(0.1247)
    assert section.mass_kg_per_m == pytest.approx(1086.4)
    assert section.status == "VERIFIED - source"
    assert "aisc-shapes-database-v160-2.xlsx" in section.source
    assert section.Zx_m3 == pytest.approx(1660 * 0.0254**3)
    assert section.Sx_m3 == pytest.approx(1280 * 0.0254**3)
    assert section.ry_m == pytest.approx(4.69 * 0.0254)
    assert section.rts_m == pytest.approx(5.68 * 0.0254)


def test_assignments_use_only_real_section_catalog_labels_and_a992() -> None:
    assignments = load_type_assignments()
    sections_path = PROJECT_ROOT / "data" / "sections" / "sections.csv"
    with sections_path.open(newline="", encoding="utf-8-sig") as source:
        catalog_labels = {row["Label"] for row in csv.DictReader(source)}

    assert len(assignments) == 32
    assert all(
        assignment.section_label in catalog_labels
        for assignment in assignments.values()
    )
    assert all(
        assignment.material_label == "A992"
        for assignment in assignments.values()
    )
    assert all(
        assignment.status == "TRIAL - not designed"
        for assignment in assignments.values()
    )


def test_verified_records_require_a_source_citation(tmp_path) -> None:
    path = tmp_path / "materials.csv"
    path.write_text(
        "Label,E_Pa,G_Pa,Density_kg_m3,Fy_Pa,Fu_Pa,Status,Source,Notes\n"
        "M,200000000000,77000000000,7850,345000000,450000000,VERIFIED,,\n",
        encoding="utf-8",
    )

    with pytest.raises(PropertyLibraryError, match="require a Source citation"):
        load_material("M", path)
