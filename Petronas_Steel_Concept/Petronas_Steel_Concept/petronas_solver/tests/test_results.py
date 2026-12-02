import csv
from pathlib import Path

import numpy as np
import pytest

from petronas_solver.core.model import (
    Diaphragm,
    Member,
    Node,
    StructuralModel,
    Support,
)
from petronas_solver.core.results import (
    BuildingResponseCase,
    DisplacementDriftInputs,
    DisplacementInput,
    building_response_report,
    joint_equilibrium,
    joint_displacement_table,
    local_to_global_forces,
    member_end_forces,
    member_load_equivalent_vector,
    displacement_drift_report,
    format_drift_summary_table,
    format_building_response_table,
)
from petronas_solver.core.elements import local_axes
from petronas_solver.core.solver import solve
from petronas_solver.loads.cases import (
    MemberCoupleLoad,
    MemberPointLoad,
    MemberUniformLoad,
)
from petronas_solver.loads.combinations import (
    CombinationDefinition,
    CombinationTerm,
    SolvedBasicCase,
    combine_solved_cases,
)
from petronas_solver.views.structural import (
    StructuralViewError,
    plot_axial_force,
    plot_deformed_shape,
    plot_force_diagrams,
    recover_selected_member_forces,
    select_results,
)


def _cantilever(*, length: float = 4.0, released: bool = False) -> StructuralModel:
    model = StructuralModel(project_name="Member force recovery")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, length, 0.0, 0.0))
    releases = (False, False, False, False, True, True) if released else (
        False,
        False,
        False,
        False,
        False,
        False,
    )
    model.add_member(
        Member(
            1,
            1,
            2,
            "BEAM_CORE",
            section_label="W14X730",
            material_label="A992",
            releases_start=releases,
            releases_end=releases,
        )
    )
    model.add_support(Support(1, (True, True, True, True, True, True)))
    return model


def test_benchmark_cantilever_member_end_actions_and_joint_equilibrium() -> None:
    model = _cantilever(length=3.0)
    applied = np.zeros(12)
    applied[8] = -5_000.0
    result = solve(model, {"tip load": applied}, use_diaphragms=False)
    case = result.load_cases["tip load"]
    recovery = member_end_forces(model, case.displacements)

    end_forces = recovery.end_forces[1].local_end_forces
    assert end_forces[2] == pytest.approx(5_000.0)
    assert end_forces[4] == pytest.approx(-15_000.0)
    np.testing.assert_allclose(
        [station.shear_z_n for station in recovery.stations[1]],
        np.full(11, -5_000.0),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        [station.moment_y_n_m for station in recovery.stations[1]],
        np.linspace(15_000.0, 0.0, 11),
        atol=1e-6,
    )

    base = joint_equilibrium(
        model, recovery, 1, applied, case.reactions, tolerance=1e-6
    )
    tip = joint_equilibrium(
        model, recovery, 2, applied, case.reactions, tolerance=1e-6
    )
    assert base.is_balanced
    assert tip.is_balanced
    np.testing.assert_allclose(base.residual, np.zeros(6), atol=1e-6)
    np.testing.assert_allclose(tip.residual, np.zeros(6), atol=1e-6)


def test_uniform_member_load_is_included_in_recovery_and_equilibrium() -> None:
    model = _cantilever()
    line_load = MemberUniformLoad(
        1, 5_000.0, (0.0, 0.0, -1.0), "local"
    )
    applied = member_load_equivalent_vector(model, [line_load])
    solved = solve(model, {"UDL": applied}, use_diaphragms=False)
    case = solved.load_cases["UDL"]
    recovery = member_end_forces(
        model, case.displacements, member_loads=[line_load], stations=11
    )

    assert recovery.end_forces[1].local_end_forces[2] == pytest.approx(20_000.0)
    assert recovery.end_forces[1].local_end_forces[4] == pytest.approx(-40_000.0)
    assert recovery.stations[1][0].shear_z_n == pytest.approx(-20_000.0)
    assert recovery.stations[1][-1].shear_z_n == pytest.approx(0.0, abs=1e-6)
    assert recovery.stations[1][0].moment_y_n_m == pytest.approx(40_000.0)
    assert recovery.stations[1][-1].moment_y_n_m == pytest.approx(0.0, abs=1e-6)
    assert joint_equilibrium(
        model, recovery, 1, np.zeros(12), case.reactions
    ).is_balanced
    assert joint_equilibrium(
        model, recovery, 2, np.zeros(12), case.reactions
    ).is_balanced


def test_released_brace_end_moments_are_zero() -> None:
    model = _cantilever(released=True)
    model.add_support(Support(2, (False, True, True, True, True, True)))
    applied = np.zeros(12)
    applied[6] = 2_000.0
    case = solve(model, applied, use_diaphragms=False).load_cases["Load Case 1"]
    recovery = member_end_forces(model, case.displacements)

    assert recovery.end_forces[1].local_end_forces[4] == 0.0
    assert recovery.end_forces[1].local_end_forces[5] == 0.0
    assert recovery.end_forces[1].local_end_forces[10] == 0.0
    assert recovery.end_forces[1].local_end_forces[11] == 0.0


def test_pinned_member_uniform_load_has_zero_end_moments() -> None:
    model = _cantilever(released=True)
    model.add_support(Support(2, (True, True, True, True, True, True)))
    line_load = MemberUniformLoad(
        1, 5_000.0, (0.0, 0.0, -1.0), "local"
    )
    equivalent = member_load_equivalent_vector(model, [line_load])
    solved = solve(model, equivalent, use_diaphragms=False)
    case = solved.load_cases["Load Case 1"]
    recovery = member_end_forces(
        model, case.displacements, member_loads=[line_load], stations=11
    )

    forces = recovery.end_forces[1].local_end_forces
    assert forces[4] == 0.0
    assert forces[5] == 0.0
    assert forces[10] == 0.0
    assert forces[11] == 0.0
    assert recovery.stations[1][0].moment_y_n_m == pytest.approx(0.0, abs=1e-6)
    assert recovery.stations[1][-1].moment_y_n_m == pytest.approx(0.0, abs=1e-6)


def test_point_load_station_is_inserted_and_extrema_report_its_location() -> None:
    model = _cantilever()
    point_load = MemberPointLoad(
        1, 0.4, 10_000.0, (0.0, 0.0, -1.0), "local"
    )
    equivalent = member_load_equivalent_vector(model, [point_load])
    case = solve(model, equivalent, use_diaphragms=False).load_cases["Load Case 1"]
    recovery = member_end_forces(
        model, case.displacements, member_loads=[point_load], stations=5
    )

    station_positions = [station.position_ratio for station in recovery.stations[1]]
    assert 0.4 in station_positions
    point_index = station_positions.index(0.4)
    left_shear = recovery.stations[1][point_index - 1].shear_z_n
    right_shear = recovery.stations[1][point_index].shear_z_n
    assert left_shear == pytest.approx(-10_000.0, abs=1e-6)
    assert right_shear == pytest.approx(0.0, abs=1e-6)
    minimum, maximum = recovery.extrema_for(1, "moment_y")
    assert 0.0 <= minimum.position_ratio <= 1.0
    assert 0.0 <= maximum.position_ratio <= 1.0


def test_member_couple_load_assembles_and_recovers_station_moment() -> None:
    model = _cantilever()
    couple = MemberCoupleLoad(
        1, 0.4, 12_000.0, (0.0, 1.0, 0.0), "local"
    )
    equivalent = member_load_equivalent_vector(model, [couple])
    assert equivalent[1] + equivalent[7] == pytest.approx(0.0)
    assert equivalent[2] + equivalent[8] == pytest.approx(0.0)
    assert equivalent[4] + equivalent[10] - 4.0 * equivalent[8] == pytest.approx(
        12_000.0
    )

    case = solve(model, equivalent, use_diaphragms=False).load_cases["Load Case 1"]
    recovery = member_end_forces(
        model, case.displacements, member_loads=[couple], stations=5
    )
    station_positions = [station.position_ratio for station in recovery.stations[1]]
    assert 0.4 in station_positions
    point_index = station_positions.index(0.4)
    left_moment = recovery.stations[1][point_index - 1].moment_y_n_m
    right_moment = recovery.stations[1][point_index].moment_y_n_m
    assert left_moment - right_moment == pytest.approx(12_000.0)


def test_actual_petronas_vertical_core_column_recovers_axial_force() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data" / "petronas"
    node_rows = {}
    with (data_dir / "nodes.csv").open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            node_rows[int(row["NodeID"])] = row

    column_row = None
    with (data_dir / "member_incidences.csv").open(
        newline="", encoding="utf-8-sig"
    ) as source:
        for row in csv.DictReader(source):
            if row["MemberType"] != "COLUMN_CORE":
                continue
            start = node_rows[int(row["StartNodeID"])]
            end = node_rows[int(row["EndNodeID"])]
            if abs(float(end["Z"]) - float(start["Z"])) > 1e-8:
                column_row = (row, start, end)
                break
    assert column_row is not None, "expected a vertical core column in Petronas input"
    member_row, start_row, end_row = column_row

    model = StructuralModel(project_name="Petronas core column force check")
    start_id = int(member_row["StartNodeID"])
    end_id = int(member_row["EndNodeID"])
    model.add_node(
        Node(start_id, float(start_row["X"]), float(start_row["Y"]), float(start_row["Z"]))
    )
    model.add_node(
        Node(end_id, float(end_row["X"]), float(end_row["Y"]), float(end_row["Z"]))
    )
    model.add_member(
        Member(
            int(member_row["MemberID"]),
            start_id,
            end_id,
            "COLUMN_CORE",
            section_label="W14X730",
            material_label="A992",
        )
    )
    model.add_support(Support(start_id, (True, True, True, True, True, True)))
    load = np.zeros(12)
    node_position = {node_id: index for index, node_id in enumerate(sorted(model.nodes))}
    top_offset = 6 * node_position[end_id]
    load[top_offset + 2] = -100_000.0

    solved = solve(model, load, use_diaphragms=False)
    case = solved.load_cases["Load Case 1"]
    recovery = member_end_forces(model, case.displacements)
    section = recovery.stations[int(member_row["MemberID"])]

    assert abs(section[0].axial_n) == pytest.approx(100_000.0, rel=1e-9)
    assert abs(section[-1].axial_n) == pytest.approx(100_000.0, rel=1e-9)
    assert section[0].axial_n < 0.0
    assert section[-1].axial_n < 0.0
    assert max(abs(station.shear_y_n) for station in section) == pytest.approx(0.0)
    assert max(abs(station.shear_z_n) for station in section) == pytest.approx(0.0)

    tension_load = load.copy()
    tension_load[top_offset + 2] = 100_000.0
    tension_solved = solve(model, tension_load, use_diaphragms=False)
    tension_recovery = member_end_forces(
        model, tension_solved.load_cases["Load Case 1"].displacements
    )
    tension_section = tension_recovery.stations[int(member_row["MemberID"])]
    assert tension_section[0].axial_n > 0.0
    assert tension_section[-1].axial_n > 0.0

def test_full_model_force_recovery_can_explicitly_exceed_member_plot_limit() -> None:
    model = StructuralModel(project_name="Full-model force recovery")
    for node_id in range(1, 103):
        model.add_node(Node(node_id, float(node_id - 1), 0.0, 0.0))
    for member_id in range(1, 102):
        model.add_member(
            Member(
                member_id,
                member_id,
                member_id + 1,
                "BEAM_CORE",
                "W14X730",
                "A992",
            )
        )
    model._mark_results_current()
    results = {"case": np.zeros(6 * len(model.nodes))}

    with pytest.raises(StructuralViewError, match="at most 100"):
        recover_selected_member_forces(
            model, results, "case", model.members
        )

    recovery = recover_selected_member_forces(
        model,
        results,
        "case",
        model.members,
        max_members=None,
    )
    assert len(recovery.stations) == 101


def _two_tower_story_model() -> StructuralModel:
    model = StructuralModel(project_name="Two-tower drift check")
    for node_id, x, z in (
        (1, -10.0, 0.0),
        (2, -10.0, 3.0),
        (3, -10.0, 6.0),
        (4, 10.0, 0.0),
        (5, 10.0, 3.0),
        (6, 10.0, 6.0),
    ):
        model.add_node(Node(node_id, x, 0.0, z))
    for member_id, start, end in (
        (1, 1, 2),
        (2, 2, 3),
        (3, 4, 5),
        (4, 5, 6),
    ):
        model.add_member(
            Member(
                member_id,
                start,
                end,
                "COLUMN_CORE",
                section_label="W14X730",
                material_label="A992",
            )
        )
    model.add_support(Support(1, (True, True, True, True, True, True)))
    model.add_support(Support(4, (True, True, True, True, True, True)))
    model.add_diaphragm(Diaphragm(1, "A floor 1", "A", 1, 2, (2,)))
    model.add_diaphragm(Diaphragm(2, "A floor 2", "A", 2, 3, (3,)))
    model.add_diaphragm(Diaphragm(3, "B floor 1", "B", 1, 5, (5,)))
    model.add_diaphragm(Diaphragm(4, "B floor 2", "B", 2, 6, (6,)))
    solve(model, np.zeros(36), use_diaphragms=False)
    return model


def test_joint_displacement_table_returns_translations_and_rotations() -> None:
    model = _two_tower_story_model()
    displacement = np.zeros(36)
    displacement[6:12] = (0.003, -0.002, 0.001, 0.01, -0.02, 0.03)

    rows = joint_displacement_table(model, displacement)

    assert len(rows) == 6
    assert rows[1].node_id == 2
    assert rows[1].ux_m == pytest.approx(0.003)
    assert rows[1].uy_m == pytest.approx(-0.002)
    assert rows[1].uz_m == pytest.approx(0.001)
    assert rows[1].rx_rad == pytest.approx(0.01)
    assert rows[1].ry_rad == pytest.approx(-0.02)
    assert rows[1].rz_rad == pytest.approx(0.03)


def test_drift_report_hand_check_maximum_and_unverified_criterion_per_tower() -> None:
    model = _two_tower_story_model()
    first = np.zeros(36)
    first[6] = 0.003
    first[12] = 0.015
    first[24] = 0.006
    first[30] = 0.012
    second = 2.0 * first
    inputs = DisplacementDriftInputs(
        displacement_adjustment=DisplacementInput(2.0, "dimensionless multiplier"),
        drift_criterion=DisplacementInput(
            0.003, "dimensionless drift ratio"
        ),
        serviceability_basis="Project drift criterion; UNVERIFIED pending approval.",
    )

    reports = displacement_drift_report(
        model,
        {"C1": first, "C2": second},
        inputs=inputs,
    )
    report = reports["C1"]

    # Hand check: Tower A floor 1 -> 2 has (0.015 - 0.003) / 3.0 = 0.004.
    tower_a = report.tower_summaries["A"]
    assert tower_a.lower_floor == 1
    assert tower_a.upper_floor == 2
    assert tower_a.raw_max_drift_ratio == pytest.approx(0.004)
    assert tower_a.max_drift_ratio == pytest.approx(0.008)
    assert tower_a.governing_axis == "X"
    assert tower_a.criterion_status == "EXCEEDS UNVERIFIED ADJUSTED CRITERION"
    assert tower_a.adjustment_status == "UNVERIFIED"
    assert report.tower_summaries["B"].raw_max_drift_ratio == pytest.approx(0.002)
    assert report.tower_summaries["B"].criterion_status == (
        "EXCEEDS UNVERIFIED ADJUSTED CRITERION"
    )
    assert reports["C2"].tower_summaries["A"].max_drift_ratio == pytest.approx(0.016)
    assert report.floor_displacements[0].adjusted_ux_m == pytest.approx(0.006)
    summary_table = format_drift_summary_table(reports)
    assert "C1 | A | 0.008" in summary_table
    assert "C2 | B |" in summary_table
    assert "Project drift criterion" in summary_table


def test_drift_is_not_checked_without_criterion_or_adjustment() -> None:
    model = _two_tower_story_model()
    displacement = np.zeros(36)
    displacement[12] = 0.003

    report = displacement_drift_report(model, {"raw": displacement})["raw"]

    assert report.displacement_adjustment.value is None
    assert report.drift_criterion.value is None
    assert all(
        row.criterion_status == "NOT CHECKED"
        for row in report.inter_story_drifts
    )
    assert report.tower_summaries["A"].max_drift_ratio == pytest.approx(0.001)
    assert report.tower_summaries["A"].criterion_status == "NOT CHECKED"


def test_drift_uses_actual_height_when_intermediate_floor_is_disabled() -> None:
    model = _two_tower_story_model()
    model.add_node(Node(7, -10.0, 0.0, 12.0))
    model.add_member(
        Member(
            5,
            3,
            7,
            "COLUMN_CORE",
            section_label="W14X730",
            material_label="A992",
        )
    )
    model.add_diaphragm(Diaphragm(5, "A floor 4", "A", 4, 7, (7,)))
    solve(model, np.zeros(42), use_diaphragms=False)
    displacement = np.zeros(42)
    displacement[12] = 0.003
    displacement[36] = 0.009

    report = displacement_drift_report(
        model, {"raw": displacement}, disabled_floors=(3,)
    )["raw"]
    upper_story = next(
        row
        for row in report.inter_story_drifts
        if row.tower == "A" and row.lower_floor == 2
    )

    assert upper_story.upper_floor == 4
    assert upper_story.story_height_m == pytest.approx(6.0)
    assert upper_story.drift_x == pytest.approx(0.001)


def test_local_to_global_force_transform_matches_joint_member_action() -> None:
    model = _cantilever()
    model.add_node(Node(3, 0.0, 2.0, 3.0))
    model.add_member(
        Member(
            2,
            2,
            3,
            "BRACE_CORE",
            section_label="W14X730",
            material_label="A992",
        )
    )
    model.add_support(Support(2, (True, True, True, True, True, True)))
    applied = np.zeros(18)
    applied[14] = -2_000.0
    result = solve(model, applied, use_diaphragms=False)
    case = result.load_cases["Load Case 1"]
    recovery = member_end_forces(model, case.displacements)
    member = model.members[2]
    start = model.nodes[member.start]
    end = model.nodes[member.end]
    axes = local_axes((start.x, start.y, start.z), (end.x, end.y, end.z))

    transformed = local_to_global_forces(
        recovery.end_forces[2].local_end_forces,
        *axes,
    )
    np.testing.assert_allclose(
        transformed,
        recovery.end_forces[2].global_joint_actions,
        atol=1e-8,
    )
    joint = joint_equilibrium(
        model, recovery, member.start, applied, case.reactions
    )
    np.testing.assert_allclose(
        joint.member_actions[2],
        -transformed[:6],
        atol=1e-8,
    )


def test_building_response_base_shear_story_shear_overturning_and_balance() -> None:
    model = _two_tower_story_model()
    loads = np.zeros(36)
    loads[12] = 1_000.0
    loads[30 + 1] = 700.0
    solved = solve(model, {"WX": loads}, use_diaphragms=False)
    case = BuildingResponseCase.from_solver_result(
        "WX", loads, solved, verification_status="UNVERIFIED"
    )
    combo = CombinationDefinition(
        "C1",
        "Two times wind",
        "Serviceability",
        {"WX": CombinationTerm(2.0)},
    )

    reports = building_response_report(
        model,
        {"WX": case},
        combinations={"C1": combo},
        ref_point=(0.0, 0.0, 0.0),
    )
    wind = reports["WX"]
    tower_a = next(row for row in wind.base_shear if row.tower == "A")
    tower_b = next(row for row in wind.base_shear if row.tower == "B")
    global_base = next(row for row in wind.base_shear if row.tower == "GLOBAL")

    assert tower_a.applied_x_n == pytest.approx(1_000.0)
    assert tower_a.resisted_x_n == pytest.approx(1_000.0)
    assert tower_a.residual_x_n == pytest.approx(0.0, abs=1e-8)
    assert tower_b.applied_y_n == pytest.approx(700.0)
    assert tower_b.resisted_y_n == pytest.approx(700.0)
    assert global_base.applied_x_n == pytest.approx(1_000.0)
    assert global_base.applied_y_n == pytest.approx(700.0)

    a_story = [
        row
        for row in wind.story_responses
        if row.tower == "A" and row.lower_floor == 1
    ][0]
    assert a_story.upper_floor == 2
    assert a_story.story_shear_x_n == pytest.approx(1_000.0)
    assert a_story.overturning_moment_y_n_m == pytest.approx(3_000.0)
    assert wind.global_balance.is_balanced
    assert wind.global_balance.force_residual_norm_n <= wind.global_balance.force_tolerance_n
    assert wind.global_balance.moment_residual_norm_n_m <= (
        wind.global_balance.moment_tolerance_n_m
    )
    assert len(wind.support_reactions) == len(model.supports)
    assert all(row.axes.startswith("Global") for row in wind.support_reactions)

    combined = reports["C1"]
    combined_a = next(row for row in combined.base_shear if row.tower == "A")
    assert combined_a.applied_x_n == pytest.approx(2_000.0)
    assert combined_a.resisted_x_n == pytest.approx(2_000.0)
    assert combined.global_balance.is_balanced
    assert "BALANCED" in format_building_response_table(reports)


def test_global_balance_reports_residual_over_threshold_explicitly() -> None:
    model = _two_tower_story_model()
    loads = np.zeros(36)
    loads[12] = 1_000.0
    solved = solve(model, loads, use_diaphragms=False)
    reactions = solved.load_cases["Load Case 1"].reactions.copy()
    reactions[0] += 0.01
    case = BuildingResponseCase("bad-balance", loads, reactions)

    report = building_response_report(
        model,
        {"bad-balance": case},
        absolute_force_tolerance_n=1e-6,
        relative_tolerance=0.0,
    )["bad-balance"]

    assert report.global_balance.force_residual_norm_n == pytest.approx(0.01)
    assert report.global_balance.force_tolerance_n == pytest.approx(1e-6)
    assert not report.global_balance.is_balanced


def test_structural_plots_show_peak_units_scale_case_and_stale_status() -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    model = _cantilever(length=3.0)
    load = np.zeros(12)
    load[8] = -5_000.0
    solved = solve(model, {"WX": load}, use_diaphragms=False)
    selection = select_results({"WX": solved}, "WX")
    recovery = recover_selected_member_forces(
        model, {"WX": solved}, "WX", [1]
    )
    combination = CombinationDefinition(
        "SLS",
        "Scale test",
        "Serviceability",
        {"WX": CombinationTerm(1.0)},
    )
    combined = combine_solved_cases(
        combination,
        {"WX": SolvedBasicCase.from_solver_result("WX", solved)},
    )
    assert select_results({"SLS": combined}, "SLS").case_id == "SLS"

    force_fig, force_ax = plot_force_diagrams(
        model,
        recovery,
        [1],
        "moment_y",
        case_id=selection.case_id,
    )
    assert "N*m" in force_ax.texts[0].get_text()
    assert "case/combination WX" in force_ax.get_title()

    axial_fig, axial_ax = plot_axial_force(model, recovery, [1], case_id="WX")
    assert "Governing signed axial force" in axial_fig.axes[-1].get_ylabel()
    assert "tension (+) / compression (-)" in axial_ax.get_title()
    assert "WX" in axial_ax.get_title()

    deformed_fig, deformed_ax = plot_deformed_shape(
        model,
        selection.displacements,
        case_id="WX",
        scale_factor=25.0,
    )
    assert "scale factor = 25" in deformed_ax.get_title()
    assert "Deformed" in deformed_ax.get_legend().get_texts()[1].get_text()

    model.mark_stale()
    stale_fig, stale_ax = plot_deformed_shape(
        model,
        selection.displacements,
        case_id="WX",
        scale_factor=2.0,
    )
    assert any("STALE:" in text.get_text() for text in stale_ax.texts)
    assert "STALE" in stale_fig.texts[-1].get_text()

    with pytest.raises(StructuralViewError, match="not available"):
        select_results({"WX": solved}, "MISSING")
    for figure in (force_fig, axial_fig, deformed_fig, stale_fig):
        plt.close(figure)
