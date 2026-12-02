import csv
import math
from io import BytesIO

import numpy as np
import pytest
from pypdf import PdfReader
from matplotlib.figure import Figure

from petronas_solver.core.model import Member, Node, StructuralModel
from petronas_solver.core.unity_check import (
    MemberDesignInput,
    MemberUnityResult,
    UnityCheckError,
    UnityCheckReport,
    _compression_strength,
    _major_flexural_strength,
    _shear_strength,
    load_member_design_inputs,
    run_aisc_unity_checks,
    write_member_design_input_template,
)
from petronas_solver.loads.combinations import (
    CombinedResult,
    CombinationDefinition,
    CombinationTerm,
)
from petronas_solver.properties.libraries import load_material, load_section
from petronas_solver.outputs.unity_check_report import generate_unity_check_report


def _small_member_model() -> StructuralModel:
    model = StructuralModel(project_name="Unity check test")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, 0.0, 0.0, 3.0))
    member = Member(
        1,
        1,
        2,
        "BEAM_CORE",
        section_label="W14X730",
        material_label="A992",
    )
    model.add_member(member)
    model._mark_results_current()
    return model


def test_compression_capacity_includes_both_flexural_and_torsional_buckling() -> None:
    material = load_material("A992")
    section = load_section("W14X730")
    design = MemberDesignInput(Kx=1.0, Ky=1.0, Kz=1.0, Lb_m=3.0)
    capacity, calculation = _compression_strength(material, section, 3.0, design)

    fe_x = math.pi**2 * material.E_pa / (3.0 / section.rx_m) ** 2
    fe_y = math.pi**2 * material.E_pa / (3.0 / section.ry_m) ** 2
    fe_z = (
        math.pi**2 * material.E_pa * section.Cw_m6 / 3.0**2
        + material.G_pa * section.J_m4
    ) / (section.Iy_m4 + section.Iz_m4)
    fe = min(fe_x, fe_y, fe_z)
    ratio = material.Fy_pa / fe
    expected_fn = (
        0.658**ratio * material.Fy_pa
        if ratio <= 2.25
        else 0.877 * fe
    )

    assert capacity == pytest.approx(0.9 * expected_fn * section.A_m2)
    assert "AISC E3/E4" in calculation[0]


def test_major_flexural_strength_is_plastic_for_compact_w_shape_with_short_lb() -> None:
    material = load_material("A992")
    section = load_section("W14X730")

    capacity, calculation = _major_flexural_strength(
        material,
        section,
        Lb_m=1.0,
        cb=1.0,
    )

    assert capacity == pytest.approx(0.9 * material.Fy_pa * section.Zx_m3)
    assert "Lb <= Lp" in calculation[0]


def test_shear_capacity_uses_aisc_rolled_w_shape_web_area() -> None:
    material = load_material("A992")
    section = load_section("W14X730")

    capacity, explanation = _shear_strength(material, section)

    assert capacity == pytest.approx(
        0.6 * material.Fy_pa * section.depth_m * section.web_thickness_m
    )
    assert "AISC G2" in explanation


def test_design_input_template_requires_explicit_values(tmp_path) -> None:
    model = _small_member_model()
    path = write_member_design_input_template(model, tmp_path / "design.csv")

    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert rows == [
        {
            "MemberID": "1",
            "MemberType": "BEAM_CORE",
            "SectionLabel": "W14X730",
            "Length_m": "3",
            "Kx": "",
            "Ky": "",
            "Kz": "",
            "Lb_m": "",
            "Ae_m2": "",
            "Status": "UNVERIFIED",
            "Source": "",
        }
    ]

    path.write_text(
        "MemberID,Kx,Ky,Kz,Lb_m,Ae_m2\n1,1.0,1.1,1.0,3.0,\n",
        encoding="utf-8",
    )
    assert load_member_design_inputs(path)[1] == MemberDesignInput(
        Kx=1.0,
        Ky=1.1,
        Kz=1.0,
        Lb_m=3.0,
    )

    path.write_text(
        "MemberID,Kx,Ky,Kz,Lb_m,Ae_m2,Status,Source\n"
        "1,1.0,1.1,1.0,3.0,,VERIFIED,Reviewed stability calculation\n",
        encoding="utf-8",
    )
    assert load_member_design_inputs(path)[1] == MemberDesignInput(
        Kx=1.0,
        Ky=1.1,
        Kz=1.0,
        Lb_m=3.0,
        status="VERIFIED",
        source="Reviewed stability calculation",
    )

    path.write_text(
        "MemberID,Kx,Ky,Kz,Lb_m,Ae_m2,Status,Source\n"
        "1,1.0,1.1,1.0,3.0,,VERIFIED,\n",
        encoding="utf-8",
    )
    with pytest.raises(UnityCheckError, match="require a source citation"):
        load_member_design_inputs(path)


def test_trial_assignment_never_receives_pass_or_unity_ratio() -> None:
    model = _small_member_model()
    definition = CombinationDefinition(
        id="LRFD-TEST",
        name="Verified test combination",
        category="LRFD",
        factors={"D": CombinationTerm(factor=1.0)},
        status="VERIFIED",
        source="Synthetic unit-test combination",
    )
    combination = CombinedResult(
        definition=definition,
        displacements=np.zeros(12),
        reactions=np.zeros(12),
        member_responses={},
        story_responses={},
        support_responses={},
    )

    report = run_aisc_unity_checks(
        model,
        {"LRFD-TEST": combination},
        {
            1: MemberDesignInput(
                Kx=1.0,
                Ky=1.0,
                Kz=1.0,
                Lb_m=3.0,
            )
        },
    )

    assert report.results[1].status == "INCOMPLETE"
    assert report.results[1].unity_ratio is None
    assert "TRIAL - not designed" in report.results[1].reasons[0]
    assert any("basic-load vectors" in warning for warning in report.warnings)


def test_unverified_member_design_inputs_never_receive_a_ratio(tmp_path) -> None:
    model = _small_member_model()
    assignment_path = tmp_path / "assignments.csv"
    assignment_path.write_text(
        "MemberType,FloorZone,SectionLabel,MaterialLabel,BetaDeg,"
        "ReleaseStart,ReleaseEnd,Status,Source,status\n"
        "BEAM_CORE,ALL,W14X730,A992,0,000000,000000,"
        "VERIFIED - source,Reviewed member assignment,"
        "VERIFIED - data integrity\n",
        encoding="utf-8",
    )
    definition = CombinationDefinition(
        id="LRFD-TEST",
        name="Verified test combination",
        category="LRFD",
        factors={"D": CombinationTerm(factor=1.0)},
        status="VERIFIED",
        source="Synthetic unit-test combination",
    )
    combination = CombinedResult(
        definition=definition,
        displacements=np.zeros(12),
        reactions=np.zeros(12),
        member_responses={},
        story_responses={},
        support_responses={},
    )

    report = run_aisc_unity_checks(
        model,
        {"LRFD-TEST": combination},
        {
            1: MemberDesignInput(
                Kx=1.0,
                Ky=1.0,
                Kz=1.0,
                Lb_m=3.0,
            )
        },
        assignment_path=assignment_path,
    )

    assert report.results[1].status == "INCOMPLETE"
    assert report.results[1].unity_ratio is None
    assert "design inputs are UNVERIFIED" in report.results[1].reasons[0]


def test_unity_report_includes_design_inputs_limitations_and_member_data(tmp_path) -> None:
    model = _small_member_model()
    report = UnityCheckReport(
        code="AISC 360-22",
        format="LRFD",
        results={
            1: MemberUnityResult(
                member_id=1,
                status="SCREENING PASS",
                governing_combination="LRFD-1",
                unity_ratio=0.75,
                governing_station_m=1.5,
                axial_ratio=0.2,
                major_flexure_ratio=0.3,
                minor_flexure_ratio=0.1,
                shear_ratio=0.4,
                calculation=("AISC H1-1b", "UC=0.75"),
            )
        },
        warnings=("First-order analysis; screening only.",),
    )
    inputs = {
        1: MemberDesignInput(
            Kx=1.0,
            Ky=1.1,
            Kz=1.0,
            Lb_m=3.0,
            status="VERIFIED",
            source="Reviewed stability calculation",
        )
    }
    diagram = BytesIO()
    Figure(figsize=(1.0, 1.0)).savefig(diagram, format="png")

    path = generate_unity_check_report(
        model,
        report,
        tmp_path / "unity.pdf",
        inputs,
        diagram.getvalue(),
    )
    text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)

    assert "AISC 360-22 LRFD Unity Check" in text
    assert "First-order analysis" in text
    assert "LRFD-1" in text
    assert "SCREENING PASS" in text
    assert "1.1" in text
    assert "Reviewed stability calculation" in text
    assert "3D Model Unity-Ratio Diagram" in text
