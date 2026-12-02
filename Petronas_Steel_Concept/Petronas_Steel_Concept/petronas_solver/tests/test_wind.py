from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from petronas_solver.core.model import Node, StructuralModel, load_model
from petronas_solver.loads.wind import (
    WindInputError,
    WindInputs,
    WindParameter,
    _perimeter_node_tributary_widths,
    _projected_width,
    calculate_wind_loads,
    wind_exposure_coefficient,
)


_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _petronas_model() -> StructuralModel:
    return load_model(_PROJECT_ROOT / "data" / "models" / "petronas_demo.json")


def _made_up_inputs(model: StructuralModel) -> WindInputs:
    # Synthetic test values only; these are not NSCP values or project inputs.
    elevations = {float(floor * 3) for floor in range(1, 89)}
    spire_nodes = {
        node_id: node
        for node_id, node in model.nodes.items()
        if node.z > 264.0
    }
    elevations.update(node.z for node in spire_nodes.values())
    height_terms = {
        z: WindParameter(1.0, "dimensionless")
        for z in elevations
    }
    eccentricities = {
        (direction, floor): WindParameter(0.1, "m")
        for direction in ("WindX", "WindY")
        for floor in range(1, 89)
    }
    spire_areas = {
        direction: {
            node_id: WindParameter(0.5, "m^2")
            for node_id in spire_nodes
        }
        for direction in ("WindX", "WindY")
    }
    return WindInputs(
        basic_wind_speed=WindParameter(35.0, "m/s"),
        risk_category=WindParameter("II"),
        exposure_category=WindParameter("C"),
        importance_factor=WindParameter(1.0, "dimensionless"),
        topographic_factor=WindParameter(1.1, "dimensionless"),
        directionality_factor=WindParameter(0.85, "dimensionless"),
        enclosure_classification=WindParameter("Enclosed"),
        natural_frequency_estimate=WindParameter(0.2, "Hz"),
        damping_ratio=WindParameter(0.02, "dimensionless"),
        velocity_pressure_coefficient=WindParameter(
            0.6, "Pa/(m/s)^2"
        ),
        exposure_coefficient_by_z=height_terms,
        gust_overall_multiplier=WindParameter(0.9, "dimensionless"),
        gust_response_multiplier=WindParameter(1.7, "dimensionless"),
        gust_speed_multiplier=WindParameter(0.8, "dimensionless"),
        gust_peak_factor_background=WindParameter(3.4, "dimensionless"),
        gust_peak_factor_resonant=WindParameter(3.4, "dimensionless"),
        turbulence_intensity_by_z={
            z: WindParameter(0.2, "dimensionless") for z in elevations
        },
        background_response_by_z={
            z: WindParameter(0.5, "dimensionless") for z in elevations
        },
        resonant_response_by_z={
            z: WindParameter(0.25, "dimensionless") for z in elevations
        },
        simple_procedure_height_limit=WindParameter(300.0, "m"),
        simple_procedure_frequency_limit=WindParameter(0.1, "Hz"),
        windward_pressure_coefficient=WindParameter(0.8, "dimensionless"),
        leeward_pressure_coefficient=WindParameter(-0.5, "dimensionless"),
        side_pressure_coefficient=WindParameter(-0.7, "dimensionless"),
        internal_pressure_coefficient=WindParameter(0.18, "dimensionless"),
        eccentricity_m_by_direction_and_floor=eccentricities,
        spire_projected_area_m2_by_direction_and_node=spire_areas,
    )


def test_wind_inputs_are_unverified_and_unset_by_default() -> None:
    inputs = WindInputs()
    assert inputs.basic_wind_speed.value is None
    assert inputs.basic_wind_speed.status == "UNVERIFIED"
    assert inputs.exposure_category.value is None
    assert inputs.damping_ratio.value is None


def test_wind_calculation_refuses_missing_code_inputs() -> None:
    with pytest.raises(WindInputError, match="basic_wind_speed.*unset"):
        calculate_wind_loads(_petronas_model(), WindInputs())

    inputs = replace(
        _made_up_inputs(_petronas_model()), risk_category=WindParameter()
    )
    with pytest.raises(WindInputError, match="risk_category.*unset"):
        calculate_wind_loads(_petronas_model(), inputs)


def test_wind_floor_forces_gust_factor_and_spire_loads() -> None:
    model = _petronas_model()
    inputs = _made_up_inputs(model)

    analysis = calculate_wind_loads(model, inputs)

    assert analysis.input_status == "UNVERIFIED"
    assert analysis.simple_procedure_allowed is True
    assert analysis.wind_x.load_case.category == "WindX"
    assert analysis.wind_y.load_case.category == "WindY"
    for wind_case, component in ((analysis.wind_x, 0), (analysis.wind_y, 1)):
        assert sum(row.force_n for row in wind_case.rows) == pytest.approx(
            wind_case.base_shear_n
        )
        assert (
            wind_case.vector.reshape((-1, 6))[:, component].sum()
            == pytest.approx(wind_case.base_shear_n)
        )
        assert any(row.floor == "Spire" for row in wind_case.rows)
        floor_one_tower = next(
            row
            for row in wind_case.rows
            if row.floor == 1 and row.tower == "A"
        )
        assert floor_one_tower.exposed_width_m == pytest.approx(52.0)
        assert floor_one_tower.tributary_height_m == pytest.approx(4.5)
        assert floor_one_tower.projected_area_m2 == pytest.approx(52.0 * 4.5)
        qz = 0.6 * 1.0 * 1.1 * 0.85 * 1.0 * 35.0**2
        response = ((3.4 * 0.5) ** 2 + (3.4 * 0.25) ** 2) ** 0.5
        gust = 0.9 * (1.0 + 1.7 * 0.2 * response) / (
            1.0 + 1.7 * 0.8 * 0.2
        )
        assert floor_one_tower.velocity_pressure_pa == pytest.approx(qz)
        assert floor_one_tower.gust_effect_factor == pytest.approx(gust)
        assert floor_one_tower.windward_pressure_pa == pytest.approx(
            qz * gust * (0.8 - 0.18)
        )
        assert floor_one_tower.leeward_pressure_pa == pytest.approx(
            qz * gust * (-0.5 - 0.18)
        )
        assert floor_one_tower.side_pressure_pa == pytest.approx(
            qz * gust * (-0.7 - 0.18)
        )
        assert floor_one_tower.torsional_moment_nm == pytest.approx(
            floor_one_tower.force_n * 0.1
        )
        assert floor_one_tower.exposure_coefficient_kz == pytest.approx(1.0)
        assert floor_one_tower.turbulence_intensity == pytest.approx(0.2)
        assert floor_one_tower.background_response_factor == pytest.approx(0.5)
        assert floor_one_tower.resonant_response_factor == pytest.approx(0.25)
        floor_one_perimeter = {
            node_id
            for member in model.members.values()
            if member.member_type == "BEAM_PERIMETER"
            and model.nodes[member.start].z == 3.0
            and model.nodes[member.end].z == 3.0
            for node_id in (member.start, member.end)
            if model.nodes[node_id].x < 0.0
        }
        node_positions = {
            node_id: position
            for position, node_id in enumerate(sorted(model.nodes))
        }
        component_values = wind_case.vector.reshape((-1, 6))[
            [node_positions[node_id] for node_id in floor_one_perimeter],
            component,
        ]
        assert np.count_nonzero(component_values) > 1
        assert component_values.sum() == pytest.approx(
            sum(row.force_n for row in wind_case.rows if row.floor == 1 and row.tower == "A")
        )

        zone_widths = {
            floor: next(
                row.exposed_width_m
                for row in wind_case.rows
                if row.floor == floor and row.tower == "A"
            )
            for floor in (1, 49, 69, 81)
        }
        assert zone_widths == pytest.approx(
            {1: 52.0, 49: 44.0, 69: 37.0, 81: 32.0}
        )

    assert "base shear" in analysis.wind_x.table()
    assert "Aproj (m^2)" in analysis.wind_x.table()
    assert "Kz" in analysis.wind_x.table()
    analysis.wind_x.store_on_model(model)
    assert analysis.wind_x.load_case.name in model.load_cases


def test_wind_calculation_requires_explicit_spire_area_inputs() -> None:
    model = _petronas_model()
    inputs = _made_up_inputs(model)
    incomplete = WindInputs(
        **{
            **inputs.__dict__,
            "spire_projected_area_m2_by_direction_and_node": {},
        }
    )

    with pytest.raises(WindInputError, match="spire projected areas"):
        calculate_wind_loads(model, incomplete)


def test_wind_flags_when_simple_procedure_criteria_are_not_met() -> None:
    model = _petronas_model()
    inputs = _made_up_inputs(model)
    inputs = WindInputs(
        **{
            **inputs.__dict__,
            "simple_procedure_height_limit": WindParameter(200.0, "m"),
        }
    )

    analysis = calculate_wind_loads(model, inputs)

    assert analysis.simple_procedure_allowed is False
    assert any("FLAG" in note for note in analysis.applicability_notes)


def test_exposure_profile_increases_velocity_pressure_with_height() -> None:
    low = wind_exposure_coefficient(10.0, "C")
    high = wind_exposure_coefficient(100.0, "C")

    assert low < high
    assert wind_exposure_coefficient(10.0, "B") != low
    with pytest.raises(WindInputError, match="category must be B, C, or D"):
        wind_exposure_coefficient(10.0, "A")


def test_direct_overall_gust_path_does_not_apply_separate_importance_factor() -> None:
    model = _petronas_model()
    inputs = _made_up_inputs(model)
    direct_inputs = WindInputs(
        **{
            **inputs.__dict__,
            "importance_factor": WindParameter(5.0, "dimensionless"),
            "overall_gust_factor": WindParameter(0.85, "dimensionless"),
        }
    )

    analysis = calculate_wind_loads(model, direct_inputs)
    row = next(
        row
        for row in analysis.wind_x.rows
        if row.floor == 1 and row.tower == "A"
    )

    assert row.velocity_pressure_pa == pytest.approx(
        0.6 * 1.0 * 1.1 * 0.85 * 35.0**2
    )
    assert row.gust_effect_factor == pytest.approx(0.85)


def test_wind_projected_width_uses_the_transverse_tower_axis() -> None:
    model = StructuralModel()
    model.add_node(Node(1, -3.0, -2.0, 0.0))
    model.add_node(Node(2, 4.0, -2.0, 0.0))
    model.add_node(Node(3, 4.0, 6.0, 0.0))
    model.add_node(Node(4, -3.0, 6.0, 0.0))
    node_ids = (1, 2, 3, 4)
    weights = _perimeter_node_tributary_widths(model, node_ids, "WindX")

    assert _projected_width(model, node_ids, 0.5, 2.0, "WindX") == pytest.approx(8.0)
    assert _projected_width(model, node_ids, 0.5, 2.0, "WindY") == pytest.approx(7.0)
    assert sum(weights.values()) == pytest.approx(8.0)
