from pathlib import Path

import numpy as np
import pytest

from petronas_solver.core.model import StructuralModel, load_model
from petronas_solver.core.solver import build_floor_diaphragms
from petronas_solver.loads.cases import (
    GravityCaseResult,
    GravityLoadCases,
    LoadCase,
)
from petronas_solver.loads.seismic import (
    SeismicInputError,
    SeismicInputs,
    SeismicParameter,
    calculate_seismic_loads,
)


_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _petronas_model() -> StructuralModel:
    return load_model(_PROJECT_ROOT / "data" / "models" / "petronas_demo.json")


def _fake_gravity_cases(model: StructuralModel) -> GravityLoadCases:
    """Create solver-order nodal loads solely to exercise seismic arithmetic."""
    vector_size = 6 * len(model.nodes)
    positions = {
        node_id: position
        for position, node_id in enumerate(sorted(model.nodes))
    }
    dead = np.zeros(vector_size)
    super_dead = np.zeros(vector_size)
    live = np.zeros(vector_size)
    for diaphragm in build_floor_diaphragms(model, disabled_floors=()):
        start = 6 * positions[diaphragm.master_node]
        dead[start + 2] = -1000.0
        super_dead[start + 2] = -500.0
        live[start + 2] = -250.0

    dead_case = LoadCase("DEAD", "DEAD - self-weight only", "Dead", self_weight_factor=1.0)
    super_case = LoadCase("SUPER_DEAD", "SUPER DEAD", "SuperDead")
    live_case = LoadCase("LIVE", "LIVE", "Live")
    return GravityLoadCases(
        dead=GravityCaseResult(dead_case, dead, 176.0, 100, "UNVERIFIED"),
        super_dead=GravityCaseResult(
            super_case, super_dead, 88.0, 100, "UNVERIFIED"
        ),
        live=GravityCaseResult(live_case, live, 44.0, 100, "UNVERIFIED"),
    )


def _made_up_inputs() -> SeismicInputs:
    # Synthetic arithmetic inputs only; no value is adopted for the project.
    eccentricities = {
        (direction, floor): SeismicParameter(0.5, "m")
        for direction in ("SeismicX", "SeismicY")
        for floor in range(1, 89)
    }
    return SeismicInputs(
        zone_factor=SeismicParameter(0.4, "dimensionless"),
        soil_profile=SeismicParameter("SD"),
        near_source_factor_na=SeismicParameter(1.0, "dimensionless"),
        near_source_factor_nv=SeismicParameter(1.0, "dimensionless"),
        importance_factor=SeismicParameter(1.0, "dimensionless"),
        response_modification_factor_r=SeismicParameter(5.0, "dimensionless"),
        overstrength_factor=SeismicParameter(3.0, "dimensionless"),
        period_coefficient_ct=SeismicParameter(0.02, "s/m^x"),
        period_exponent=SeismicParameter(0.75, "dimensionless"),
        spectral_coefficient_ca=SeismicParameter(0.3, "dimensionless"),
        spectral_coefficient_cv=SeismicParameter(0.4, "s"),
        period_upper_limit_multiplier=SeismicParameter(1.2, "dimensionless"),
        base_shear_cv_multiplier=SeismicParameter(1.0, "dimensionless"),
        base_shear_max_ca_multiplier=SeismicParameter(2.5, "dimensionless"),
        base_shear_min_ca_multiplier=SeismicParameter(0.11, "dimensionless"),
        base_shear_min_zone_multiplier=SeismicParameter(0.8, "dimensionless"),
        live_load_fraction=SeismicParameter(0.25, "dimensionless"),
        vertical_k_low_period_s=SeismicParameter(0.5, "s"),
        vertical_k_high_period_s=SeismicParameter(2.5, "s"),
        vertical_k_low_period_exponent=SeismicParameter(1.0, "dimensionless"),
        vertical_k_high_period_exponent=SeismicParameter(2.0, "dimensionless"),
        equivalent_static_height_limit_m=SeismicParameter(200.0, "m"),
        eccentricity_m_by_direction_and_floor=eccentricities,
    )


def test_seismic_inputs_default_to_none_and_unverified() -> None:
    inputs = SeismicInputs()
    assert inputs.zone_factor.value is None
    assert inputs.zone_factor.status == "UNVERIFIED"
    assert inputs.soil_profile.value is None
    assert inputs.period_coefficient_ct.value is None


def test_seismic_analysis_refuses_missing_code_inputs() -> None:
    with pytest.raises(SeismicInputError, match="zone_factor.*unset"):
        calculate_seismic_loads(_petronas_model(), None, SeismicInputs())  # type: ignore[arg-type]


def test_equivalent_static_cases_conserve_base_shear_and_report_limitation() -> None:
    model = _petronas_model()
    gravity = _fake_gravity_cases(model)
    inputs = _made_up_inputs()

    analysis = calculate_seismic_loads(model, gravity, inputs)

    assert analysis.input_status == "UNVERIFIED"
    assert analysis.approximate_period_s == pytest.approx(
        0.02 * 264.0**0.75
    )
    assert analysis.period_upper_limit_s == pytest.approx(
        1.2 * analysis.approximate_period_s
    )
    assert analysis.equivalent_static_applicable is False
    assert any("264 m" in note and "dynamic analysis" in note for note in analysis.applicability_notes)
    assert "LIMITATION" in analysis.summary_table()

    total_weight = sum(row.total_weight_kn for row in analysis.floor_weights)
    expected_weight = 176.0 + 88.0 + 0.25 * 44.0
    assert total_weight == pytest.approx(expected_weight)
    assert sum(row.dead_weight_kn for row in analysis.floor_weights) == pytest.approx(176.0)
    assert sum(row.super_dead_weight_kn for row in analysis.floor_weights) == pytest.approx(88.0)
    assert sum(row.live_weight_included_kn for row in analysis.floor_weights) == pytest.approx(11.0)

    for case, component, name in (
        (analysis.seismic_x, 0, "Seismic Load +X"),
        (analysis.seismic_y, 1, "Seismic Load +Y"),
    ):
        assert case.load_case.category in ("SeismicX", "SeismicY")
        assert case.load_case.name == name
        assert sum(row.floor_force_kn for row in case.rows) == pytest.approx(
            case.base_shear_kn
        )
        assert (
            case.vector.reshape((-1, 6))[:, component].sum() / 1000.0
            == pytest.approx(case.base_shear_kn)
        )
        assert case.rows[0].story_shear_kn == pytest.approx(case.base_shear_kn)
        expected_top_force = (
            min(0.07 * analysis.design_period_s * case.base_shear_kn, 0.25 * case.base_shear_kn)
            if analysis.design_period_s > 0.7
            else 0.0
        )
        assert case.top_force_kn == pytest.approx(expected_top_force)
        assert case.rows[0].overturning_moment_kn_m == pytest.approx(
            sum(row.floor_force_kn * row.height_m for row in case.rows)
        )
        assert any(row.torsional_moment_kn_m > 0.0 for row in case.rows)
        assert "Cs raw=" in case.table()
        case.store_on_model(model)
        assert case.load_case.name in model.load_cases


def test_base_shear_minimum_and_maximum_limits_are_reported() -> None:
    model = _petronas_model()
    gravity = _fake_gravity_cases(model)
    inputs = _made_up_inputs()
    result = calculate_seismic_loads(model, gravity, inputs).seismic_x

    assert result.selected_base_shear_coefficient == pytest.approx(
        min(
            max(result.raw_base_shear_coefficient, result.minimum_base_shear_coefficient),
            result.maximum_base_shear_coefficient,
        )
    )
    assert result.minimum_base_shear_coefficient <= result.selected_base_shear_coefficient
    assert result.selected_base_shear_coefficient <= result.maximum_base_shear_coefficient
