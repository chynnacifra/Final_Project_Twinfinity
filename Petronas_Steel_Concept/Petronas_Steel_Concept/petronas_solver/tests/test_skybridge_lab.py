import numpy as np
import pytest

from petronas_solver.core.model import Member, Node, StructuralModel, Support
from petronas_solver.core.results import member_end_forces
from petronas_solver.core.skybridge_lab import (
    build_scenarios,
    combination_load_vector,
    detect_bridge_members,
    run_study_scenario,
)
from petronas_solver.core.solver import solve
from petronas_solver.loads.combinations import (
    CombinationDefinition,
    CombinationTerm,
)


def _two_portal_frames_with_link() -> StructuralModel:
    model = StructuralModel(project_name="Two portal frames with skybridge link")
    for node in (
        Node(1, 0.0, 0.0, 0.0),
        Node(2, 2.0, 0.0, 0.0),
        Node(3, 0.0, 0.0, 3.0),
        Node(4, 2.0, 0.0, 3.0),
        Node(5, 8.0, 0.0, 0.0),
        Node(6, 10.0, 0.0, 0.0),
        Node(7, 8.0, 0.0, 3.0),
        Node(8, 10.0, 0.0, 3.0),
        Node(9, 5.0, 0.0, 2.4),
    ):
        model.add_node(node)
    for member in (
        Member(1, 1, 3, "COLUMN_CORE", "W14X730", "A992"),
        Member(2, 2, 4, "COLUMN_CORE", "W14X730", "A992"),
        Member(3, 3, 4, "BEAM_CORE", "W14X730", "A992"),
        Member(4, 5, 7, "COLUMN_CORE", "W14X730", "A992"),
        Member(5, 6, 8, "COLUMN_CORE", "W14X730", "A992"),
        Member(6, 7, 8, "BEAM_CORE", "W14X730", "A992"),
        Member(7, 4, 7, "BRIDGE_CHORD", "W14X730", "A992"),
        Member(8, 4, 9, "BRACE_OUTRIGGER", "W14X730", "A992"),
        Member(9, 9, 7, "BRIDGE_DIAGONAL", "W14X730", "A992"),
    ):
        model.add_member(member)
    for node_id in (1, 2, 5, 6):
        model.add_support(Support(node_id, (True, True, True, True, True, True)))
    model.set_load_case("WindX", {4: (1000.0, 0.0, 0.0, 0.0, 0.0, 0.0)})
    return model


def test_detection_builds_no_bridge_pinned_and_rigid_variants_without_mutating_source():
    model = _two_portal_frames_with_link()
    before_loads = model.get_load_vectors()
    before_members = {
        member_id: (member.releases_start, member.releases_end)
        for member_id, member in model.members.items()
    }

    detected = detect_bridge_members(model)

    assert detected.bridge_member_ids == (7, 9)
    assert detected.strut_member_ids == (8,)
    scenarios = build_scenarios(model, detected.member_ids)
    no_bridge, pinned, rigid = scenarios

    assert no_bridge.removed_member_ids == (7, 8, 9)
    assert 7 not in no_bridge.model.members
    assert 8 not in no_bridge.model.members
    assert 9 not in no_bridge.model.members
    assert no_bridge.isolated_node_ids == (9,)
    assert pinned.released_ends
    assert pinned.model.members[7].releases_start[4:6] == (True, True)
    assert pinned.model.members[7].releases_end[4:6] == (True, True)
    assert rigid.model.members[7].releases_start[3:6] == (False, False, False)
    assert rigid.model.members[7].releases_end[3:6] == (False, False, False)
    assert model.get_load_vectors() == before_loads
    assert {
        member_id: (member.releases_start, member.releases_end)
        for member_id, member in model.members.items()
    } == before_members


def test_small_frame_study_is_stable_and_equilibrated_for_all_scenarios():
    model = _two_portal_frames_with_link()
    solve(model, model.get_load_vectors(), use_diaphragms=False)
    assert not model.results_stale
    detected = detect_bridge_members(model)
    scenarios = build_scenarios(model, detected.member_ids)
    combination = CombinationDefinition(
        "W1",
        "Wind X",
        "Serviceability",
        {"WX": CombinationTerm(1.0)},
    )
    load = combination_load_vector(model, combination, {"WX": "WindX"})

    outcomes = [
        run_study_scenario(
            scenario,
            load,
            selected_member_ids=detected.member_ids,
            bridge_member_ids=detected.bridge_member_ids,
            use_diaphragms=False,
            use_skybridge_diaphragms=False,
        )
        for scenario in scenarios
    ]

    assert all(outcome.error is None for outcome in outcomes), [
        outcome.error for outcome in outcomes
    ]
    assert all(outcome.metrics is not None for outcome in outcomes)
    assert all(
        outcome.metrics.equilibrium_force_residual_n < 1e-5
        and outcome.metrics.equilibrium_moment_residual_n_m < 1e-5
        for outcome in outcomes
    )
    assert outcomes[0].metrics.peak_bridge_forces == {}
    assert outcomes[0].metrics.peak_strut_forces == {}
    assert outcomes[1].metrics.peak_bridge_forces["axial"] > 0.0
    pinned_forces = member_end_forces(
        scenarios[1].model,
        outcomes[1].result.load_cases["Pinned bridge"].displacements,
    )
    np.testing.assert_allclose(
        pinned_forces.end_forces[7].local_end_forces[[4, 5, 10, 11]],
        np.zeros(4),
        atol=1e-12,
    )
    assert outcomes[2].metrics.solve_time_s >= 0.0
    assert not model.results_stale


def test_no_bridge_detection_and_empty_selection_have_clear_errors():
    model = _two_portal_frames_with_link()
    model.members.pop(7)
    model.members.pop(8)
    model.members.pop(9)

    detected = detect_bridge_members(model)
    assert detected.member_ids == ()
    with pytest.raises(ValueError, match="No skybridge"):
        build_scenarios(model, detected.member_ids)
