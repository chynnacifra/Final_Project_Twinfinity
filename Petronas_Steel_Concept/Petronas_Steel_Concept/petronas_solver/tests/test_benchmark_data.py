import json
from pathlib import Path

import pytest


BENCHMARK_FILE = (
    Path(__file__).resolve().parents[1]
    / "validation"
    / "benchmark_data.json"
)


@pytest.fixture(scope="module")
def benchmark_data():
    with BENCHMARK_FILE.open(encoding="utf-8") as source:
        return json.load(source)


def test_benchmark_references_match_hand_calculated_values(benchmark_data) -> None:
    benchmarks = {
        benchmark["id"]: benchmark for benchmark in benchmark_data["benchmarks"]
    }
    assert set(benchmarks) == {
        "simply_supported_beam_udl",
        "cantilever_tip_load",
        "symmetric_portal_lateral_load",
    }

    beam = benchmarks["simply_supported_beam_udl"]
    beam_values = {
        item["quantity"]: item["reference"]
        for item in beam["hand_calculation"]
    }
    beam_properties = beam["properties"]
    span = beam_properties["span_L"]["value"]
    load = beam_properties["uniform_load_w"]["value"]
    elastic_modulus = beam_properties["E"]["value"]
    inertia = beam_properties["I_about_global_Y"]["value"]
    assert beam_values["left_vertical_reaction"] == pytest.approx(load * span / 2)
    assert beam_values["right_vertical_reaction"] == pytest.approx(load * span / 2)
    assert beam_values["maximum_sagging_moment"] == pytest.approx(
        load * span**2 / 8
    )
    assert beam_values["maximum_deflection"] == pytest.approx(
        -5 * load * span**4 / (384 * elastic_modulus * inertia)
    )

    cantilever = benchmarks["cantilever_tip_load"]
    cantilever_values = {
        item["quantity"]: item["reference"]
        for item in cantilever["hand_calculation"]
    }
    cantilever_properties = cantilever["properties"]
    length = cantilever_properties["length_L"]["value"]
    tip_force = cantilever_properties["tip_force_P"]["value"]
    elastic_modulus = cantilever_properties["E"]["value"]
    inertia = cantilever_properties["I_about_global_Y"]["value"]
    assert cantilever_values["base_vertical_reaction"] == pytest.approx(-tip_force)
    assert cantilever_values["base_reaction_moment_about_global_Y"] == pytest.approx(
        -length * abs(tip_force)
    )
    assert cantilever_values["tip_deflection"] == pytest.approx(
        tip_force * length**3 / (3 * elastic_modulus * inertia)
    )

    portal = benchmarks["symmetric_portal_lateral_load"]
    portal_values = {
        item["quantity"]: item["reference"]
        for item in portal["hand_calculation"]
    }
    portal_properties = portal["properties"]
    load = portal_properties["total_lateral_load_P"]["value"]
    height = portal_properties["column_height_H"]["value"]
    elastic_modulus = portal_properties["E"]["value"]
    inertia = portal_properties["column_I_about_global_Y"]["value"]
    assert portal_values["horizontal_reaction_at_each_base"] == pytest.approx(
        -load / 2
    )
    assert portal_values[
        "base_reaction_moment_about_global_Y_at_each_column"
    ] == pytest.approx(-load * height / 2)
    assert portal_values["column_top_end_moment"] == pytest.approx(0.0)
    assert portal_values["sway_at_both_top_nodes"] == pytest.approx(
        load * height**3 / (6 * elastic_modulus * inertia)
    )


def test_benchmarks_state_assumptions_and_project_tolerances(benchmark_data) -> None:
    assert benchmark_data["comparison_tolerance"]["status"] == (
        "PROJECT_DEFINED"
    )
    for benchmark in benchmark_data["benchmarks"]:
        assumptions = " ".join(benchmark["assumptions"]).lower()
        assert "shear deformation" in assumptions
        assert "axial deformation" in assumptions
    assert all(
        benchmark["model"]["nodes"]
        and benchmark["model"]["members"]
        and benchmark["model"]["supports"]
        for benchmark in benchmark_data["benchmarks"]
    )
    portal_model = next(
        benchmark["model"]
        for benchmark in benchmark_data["benchmarks"]
        if benchmark["id"] == "symmetric_portal_lateral_load"
    )
    assert portal_model["diaphragms"][0]["dofs"] == ["UX"]
    assert all(
        member["releases_end"] == [False, False, False, False, True, True]
        for member in portal_model["members"]
    )
