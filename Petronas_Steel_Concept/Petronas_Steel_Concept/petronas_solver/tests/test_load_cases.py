from pathlib import Path

import numpy as np
import pytest

from petronas_solver.core.model import Member, Node, StructuralModel, load_model
from petronas_solver.loads.cases import (
    FloorAreaLoad,
    GravityLoadInputs,
    GravityPressureInput,
    LoadCase,
    MemberPointLoad,
    MemberUniformLoad,
    NodalLoad,
    generate_gravity_load_cases,
    gravity_cases_from_model,
    self_weight_loads,
    validate_self_weight_assignment,
)
from petronas_solver.properties.libraries import load_material, load_section


_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _weight_model() -> StructuralModel:
    model = StructuralModel(project_name="Self-weight test")
    for node in (
        Node(1, 0.0, 0.0, 0.0),
        Node(2, 4.0, 0.0, 0.0),
        Node(3, 4.0, 0.0, 3.0),
        Node(4, 8.0, 0.0, 6.0),
    ):
        model.add_node(node)
    for member in (
        Member(1, 1, 2, "BEAM_CORE", "W14X730", "A992"),
        Member(2, 2, 3, "COLUMN_CORE", "W14X730", "A992"),
        Member(3, 3, 4, "BRACE_CORE", "W14X730", "A992"),
    ):
        model.add_member(member)
    return model


def test_self_weight_matches_area_length_unit_weight_and_acts_downward(
    capsys,
) -> None:
    model = _weight_model()
    material = load_material("A992")
    section = load_section("W14X730")

    result = self_weight_loads(model)

    expected_by_member = {
        member.id: (
            section.A_m2
            * model.member_length(member.id)
            * material.unit_weight_kN_m3
            * 1000.0
        )
        for member in model.members.values()
    }
    assert result.total_weight_n == pytest.approx(sum(expected_by_member.values()))
    assert result.member_type_totals_n == pytest.approx(
        {
            model.members[member_id].member_type: weight
            for member_id, weight in expected_by_member.items()
        }
    )

    vector = result.as_vector(model)
    nodal_forces = vector.reshape((-1, 6))[:, :3]
    np.testing.assert_allclose(
        nodal_forces.sum(axis=0),
        (0.0, 0.0, -result.total_weight_n),
        atol=1e-8,
    )
    assert np.all(np.isfinite(vector))
    output = capsys.readouterr().out
    assert "GRAND TOTAL" in output
    assert "Weight (N)" in output
    assert "Weight (kN)" in output


def test_vertical_member_self_weight_has_no_end_couples() -> None:
    model = StructuralModel(project_name="Vertical self-weight test")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, 0.0, 0.0, 3.0))
    model.add_member(Member(1, 1, 2, "COLUMN_CORE", "W14X730", "A992"))

    result = self_weight_loads(model)

    assert result.nodal_loads[1].moment == pytest.approx((0.0, 0.0, 0.0))
    assert result.nodal_loads[2].moment == pytest.approx((0.0, 0.0, 0.0))
    assert result.nodal_loads[1].force[2] == pytest.approx(
        -result.total_weight_n / 2.0
    )
    assert result.nodal_loads[2].force[2] == pytest.approx(
        -result.total_weight_n / 2.0
    )


def test_inclined_member_self_weight_transfers_end_moments() -> None:
    model = StructuralModel(project_name="Inclined self-weight test")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, 3.0, 0.0, 4.0))
    model.add_member(Member(1, 1, 2, "BRACE_CORE", "W14X730", "A992"))

    result = self_weight_loads(model)

    assert any(abs(value) > 0.0 for value in result.nodal_loads[1].moment)
    assert any(abs(value) > 0.0 for value in result.nodal_loads[2].moment)
    np.testing.assert_allclose(
        result.nodal_loads[1].force,
        (0.0, 0.0, -result.total_weight_n / 2.0),
        atol=1e-8,
    )
    np.testing.assert_allclose(
        result.nodal_loads[2].force,
        (0.0, 0.0, -result.total_weight_n / 2.0),
        atol=1e-8,
    )
    force_sum = np.sum(
        [load.force for load in result.nodal_loads.values()], axis=0
    )
    np.testing.assert_allclose(force_sum, (0.0, 0.0, -result.total_weight_n), atol=1e-8)


def test_released_inclined_member_has_no_released_end_moment_loads() -> None:
    model = StructuralModel(project_name="Released inclined member self-weight")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, 3.0, 0.0, 4.0))
    pinned = (False, False, False, False, True, True)
    model.add_member(
        Member(
            1, 1, 2, "BRACE_CORE", "W14X730", "A992",
            releases_start=pinned,
            releases_end=pinned,
        )
    )

    result = self_weight_loads(model)

    assert result.nodal_loads[1].moment == pytest.approx((0.0, 0.0, 0.0))
    assert result.nodal_loads[2].moment == pytest.approx((0.0, 0.0, 0.0))


def test_load_case_categories_and_self_weight_cannot_be_duplicated() -> None:
    dead = LoadCase("D", "Dead load", "Dead", self_weight_factor=1.0)
    live = LoadCase("L", "Live load", "Live")
    assert validate_self_weight_assignment((dead, live)) == "D"

    with pytest.raises(ValueError, match="exactly one"):
        validate_self_weight_assignment(
            (dead, LoadCase("D2", "Second dead", "Dead", self_weight_factor=1.0))
        )
    with pytest.raises(ValueError, match="exactly one"):
        validate_self_weight_assignment((live,))
    with pytest.raises(ValueError, match="category"):
        LoadCase("X", "Unknown", "Snow")  # type: ignore[arg-type]


def test_load_dataclasses_validate_member_units_and_floor_area() -> None:
    assert NodalLoad(1, force=(0.0, 0.0, -5.0)).force[2] == -5.0
    assert MemberUniformLoad(
        1, 10.0, (0.0, 0.0, -1.0), "global"
    ).units == "N/m"
    assert MemberPointLoad(
        1, 0.5, 100.0, (0.0, 0.0, -1.0), "local"
    ).units == "N"
    assert FloorAreaLoad(1, 2000.0, {1: 2.5}).nodal_tributary_areas_m2[1] == 2.5

    with pytest.raises(ValueError, match="N/m"):
        MemberUniformLoad(1, 10.0, (0.0, 0.0, -1.0), "global", units="kN/m")


def test_gravity_pressure_input_requires_units_and_verified_source() -> None:
    pressure = GravityPressureInput(0.75)
    assert pressure.units == "kPa"
    assert pressure.status == "UNVERIFIED"

    with pytest.raises(ValueError, match="nonnegative"):
        GravityPressureInput(-0.1)
    with pytest.raises(ValueError, match="use kPa"):
        GravityPressureInput(0.75, units="N/m^2")
    with pytest.raises(ValueError, match="requires a source"):
        GravityPressureInput(0.75, status="VERIFIED")


def _gravity_inputs(model: StructuralModel) -> GravityLoadInputs:
    # Synthetic test-only values; none are adopted project or code loads.
    bridge_nodes: dict[int, dict[int, float]] = {41: {}, 42: {}}
    for member in model.members.values():
        if not member.member_type.startswith("BRIDGE_"):
            continue
        for node_id in (member.start, member.end):
            floor = round(model.nodes[node_id].z / 3.0)
            if floor in bridge_nodes and model.nodes[node_id].z == floor * 3.0:
                bridge_nodes[floor][node_id] = 1.0

    floor_types = ("office", "roof", "skybridge")
    super_dead = {
        component: {
            floor_type: GravityPressureInput(0.1)
            for floor_type in floor_types
        }
        for component in ("floor_finish", "ceiling", "services", "partitions")
    }
    live = {
        floor_type: GravityPressureInput(0.5)
        for floor_type in floor_types
    }
    return GravityLoadInputs(
        super_dead_kpa_by_component_and_floor_type=super_dead,
        live_kpa_by_floor_type=live,
        skybridge_nodal_tributary_areas_m2_by_floor=bridge_nodes,
    )


def test_gravity_cases_generate_and_report_unfactored_loads(capsys) -> None:
    model = load_model(_PROJECT_ROOT / "data" / "models" / "petronas_demo.json")
    inputs = _gravity_inputs(model)

    cases = generate_gravity_load_cases(model, inputs)

    assert cases.dead.load_case.self_weight_factor == 1.0
    assert validate_self_weight_assignment(
        (cases.dead.load_case, cases.super_dead.load_case, cases.live.load_case)
    ) == "DEAD"
    for result in (cases.dead, cases.super_dead, cases.live):
        vertical_sum_n = -result.vector.reshape((-1, 6))[:, 2].sum()
        assert result.total_vertical_load_kN == pytest.approx(vertical_sum_n / 1000.0)
        assert result.vector.shape == (6 * len(model.nodes),)
        assert result.loaded_member_count > 0
        assert result.input_status == "UNVERIFIED"

    assert any(
        isinstance(load, MemberUniformLoad)
        for load in cases.super_dead.load_case.loads
    )
    assert any(
        isinstance(load, FloorAreaLoad)
        for load in cases.super_dead.load_case.loads
    )
    assert cases.dead.total_vertical_load_kN == pytest.approx(
        226556.040925918, rel=1e-8
    )
    table = cases.summary_table()
    assert "Total vertical load (kN)" in table
    assert "Loaded members" in table
    assert "UNVERIFIED" in table
    assert table in capsys.readouterr().out

    cases.live.store_on_model(model)
    assert cases.live.load_case.name in model.load_cases


def test_floor_dead_load_is_added_only_to_dead_case(capsys) -> None:
    model = load_model(_PROJECT_ROOT / "data" / "models" / "petronas_demo.json")
    inputs = _gravity_inputs(model)
    baseline = generate_gravity_load_cases(model, inputs)
    with_floor_dead = generate_gravity_load_cases(
        model,
        GravityLoadInputs(
            super_dead_kpa_by_component_and_floor_type=(
                inputs.super_dead_kpa_by_component_and_floor_type
            ),
            live_kpa_by_floor_type=inputs.live_kpa_by_floor_type,
            skybridge_nodal_tributary_areas_m2_by_floor=(
                inputs.skybridge_nodal_tributary_areas_m2_by_floor
            ),
            floor_dead_kpa_by_floor_type={
                floor_type: GravityPressureInput(0.75)
                for floor_type in ("office", "roof", "skybridge")
            },
        ),
    )

    assert (
        with_floor_dead.dead.total_vertical_load_kN
        > baseline.dead.total_vertical_load_kN
    )
    assert with_floor_dead.super_dead.total_vertical_load_kN == pytest.approx(
        baseline.super_dead.total_vertical_load_kN
    )
    assert with_floor_dead.live.total_vertical_load_kN == pytest.approx(
        baseline.live.total_vertical_load_kN
    )


def test_stored_gravity_cases_can_be_rebuilt_for_seismic_weighting(capsys) -> None:
    model = load_model(_PROJECT_ROOT / "data" / "models" / "petronas_demo.json")
    cases = generate_gravity_load_cases(model, _gravity_inputs(model))
    for case in (cases.dead, cases.super_dead, cases.live):
        case.store_on_model(model)

    rebuilt = gravity_cases_from_model(model)

    for original, reconstructed in (
        (cases.dead, rebuilt.dead),
        (cases.super_dead, rebuilt.super_dead),
        (cases.live, rebuilt.live),
    ):
        np.testing.assert_allclose(reconstructed.vector, original.vector)
