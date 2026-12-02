from pathlib import Path

import numpy as np
import pytest

from petronas_solver.core.checks import run_model_checks
from petronas_solver.core.model import (
    Diaphragm,
    Member,
    Node,
    StructuralModel,
    Support,
    load_model,
)
from petronas_solver.core.results import joint_equilibrium, member_end_forces
from petronas_solver.core.solver import (
    SolverAssemblyError,
    SolverError,
    assemble_global_stiffness,
    build_dof_maps,
    build_floor_diaphragms,
    global_equilibrium_check,
    reduce_global_stiffness,
    solve,
)
from petronas_solver.properties.libraries import load_material, load_section


def _axial_model() -> StructuralModel:
    model = StructuralModel(project_name="Two-member axial check")
    for node_id, x in ((1, 0.0), (2, 3.0), (3, 6.0)):
        model.add_node(Node(node_id, x, 0.0, 0.0))
    for member_id, start, end in ((1, 1, 2), (2, 2, 3)):
        model.add_member(
            Member(
                member_id,
                start,
                end,
                "BEAM_CORE",
                section_label="W14X730",
                material_label="A992",
            )
        )
    model.add_support(Support(1, (True, True, True, True, True, True)))
    return model


def _floor_model() -> StructuralModel:
    model = StructuralModel(project_name="Floor diaphragm check")
    node_id = 1
    for floor in (1, 41, 42):
        for ix in range(5):
            for iy in range(5):
                model.add_node(
                    Node(
                        node_id,
                        -20.0 + ix,
                        -2.0 + iy,
                        3.0 * floor,
                    )
                )
                node_id += 1
    return model


def _cantilever_model() -> StructuralModel:
    model = StructuralModel(project_name="Cantilever solver check")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, 4.0, 0.0, 0.0))
    model.add_member(
        Member(
            1,
            1,
            2,
            "BEAM_CORE",
            section_label="W14X730",
            material_label="A992",
        )
    )
    model.add_support(Support(1, (True, True, True, True, True, True)))
    return model


def _simply_supported_model() -> StructuralModel:
    model = StructuralModel(project_name="Simply supported beam check")
    for node_id, x in ((1, 0.0), (2, 3.0), (3, 6.0)):
        model.add_node(Node(node_id, x, 0.0, 0.0))
    for member_id, start, end in ((1, 1, 2), (2, 2, 3)):
        model.add_member(
            Member(
                member_id,
                start,
                end,
                "BEAM_CORE",
                section_label="W14X730",
                material_label="A992",
            )
        )
    model.add_support(Support(1, (True, True, True, True, False, False)))
    model.add_support(Support(3, (False, True, True, False, False, False)))
    return model


def test_solve_recovers_rigid_diaphragm_constraint_reactions() -> None:
    project_root = Path(__file__).resolve().parents[1]
    model = load_model(project_root / "data" / "models" / "petronas_demo.json")
    result = solve(model, model.get_load_vectors(), use_diaphragms=True)
    case = next(iter(result.load_cases.values()))

    assert case.diaphragm_reactions
    for diaphragm_id, recovered in case.diaphragm_reactions.items():
        assert recovered.diaphragm_id == diaphragm_id
        assert recovered.node_reactions
        assert all(node_id in model.nodes for node_id in recovered.node_reactions)
        assert all(
            values.shape == (6,) and np.all(np.isfinite(values))
            for values in recovered.node_reactions.values()
        )


def test_petronas_demo_load_cases_solve_and_recover_balanced_member_forces() -> None:
    project_root = Path(__file__).resolve().parents[1]
    model = load_model(project_root / "data" / "models" / "petronas_demo.json")
    assert run_model_checks(model) == []

    load_vectors = model.get_load_vectors()
    result = solve(model, load_vectors, use_diaphragms=True)
    assert set(result.load_cases) == set(load_vectors)

    node_ids = sorted(model.nodes)
    for case_name, load_values in load_vectors.items():
        load_vector = np.asarray(load_values, dtype=float)
        case = result.load_cases[case_name]
        assert np.all(np.isfinite(case.displacements))
        assert np.all(np.isfinite(case.reactions))

        equilibrium = global_equilibrium_check(model, load_vector, case.reactions)
        reduced_load = np.asarray(
            result.dof_maps.transformation.T @ load_vector
        ).ravel()
        free_load_scale = np.linalg.norm(
            reduced_load[result.dof_maps.free_dofs]
        )
        assert case.free_residual_norm <= 1e-9 * max(free_load_scale, 1.0)
        load_rows = load_vector.reshape((-1, 6))
        reaction_rows = case.reactions.reshape((-1, 6))
        force_scale = sum(
            np.linalg.norm(load[0:3]) + np.linalg.norm(reaction[0:3])
            for load, reaction in zip(load_rows, reaction_rows)
        )
        moment_scale = 0.0
        for node_id, load, reaction in zip(node_ids, load_rows, reaction_rows):
            position = np.asarray(
                (
                    model.nodes[node_id].x,
                    model.nodes[node_id].y,
                    model.nodes[node_id].z,
                )
            )
            moment_scale += (
                np.linalg.norm(load[3:6])
                + np.linalg.norm(reaction[3:6])
                + np.linalg.norm(np.cross(position, load[0:3]))
                + np.linalg.norm(np.cross(position, reaction[0:3]))
            )

        assert np.linalg.norm(equilibrium.force_residual) <= 1e-9 * max(
            force_scale, 1.0
        )
        assert np.linalg.norm(equilibrium.moment_residual) <= 1e-9 * max(
            moment_scale, 1.0
        )

    wind_case = result.load_cases["Wind Load +X"]
    recovery = member_end_forces(model, wind_case.displacements, stations=3)
    assert set(recovery.end_forces) == set(model.members)
    assert all(
        np.all(np.isfinite(member_forces.local_end_forces))
        for member_forces in recovery.end_forces.values()
    )

    for node_id in (
        min(model.supports),
        result.dof_maps.diaphragms[0].master_node,
    ):
        joint = joint_equilibrium(
            model,
            recovery,
            node_id,
            load_vectors["Wind Load +X"],
            wind_case.reactions,
            diaphragm_reactions=wind_case.diaphragm_reactions,
        )
        assert joint.is_balanced


def test_two_member_sparse_assembly_matches_hand_calculated_axial_matrix() -> None:
    model = _axial_model()

    stiffness = assemble_global_stiffness(model, report=False)

    material = load_material("A992")
    section = load_section("W14X730")
    axial = material.E_pa * section.A_m2 / 3.0
    np.testing.assert_allclose(
        stiffness[[0, 6, 12], :][:, [0, 6, 12]].toarray(),
        axial * np.array(
            [
                [1.0, -1.0, 0.0],
                [-1.0, 2.0, -1.0],
                [0.0, -1.0, 1.0],
            ]
        ),
        rtol=1e-12,
        atol=1e-6,
    )
    assert stiffness.format == "csc"
    np.testing.assert_allclose(stiffness.toarray(), stiffness.T.toarray())


def test_supports_produce_sorted_free_and_restrained_dof_maps() -> None:
    maps = build_dof_maps(_axial_model(), use_diaphragms=False)

    assert maps.total_dofs == 18
    assert maps.independent_dofs == 18
    np.testing.assert_array_equal(maps.restrained_dofs, np.arange(6))
    np.testing.assert_array_equal(maps.free_dofs, np.arange(6, 18))
    assert maps.node_dof_indices[2] == (6, 7, 8, 9, 10, 11)


def test_floor_diaphragms_skip_bridge_levels_by_default_and_can_be_disabled() -> None:
    model = _floor_model()

    defaults = build_floor_diaphragms(model)
    all_floors = build_floor_diaphragms(model, disabled_floors=())

    assert [diaphragm.floor for diaphragm in defaults] == [1]
    assert [diaphragm.floor for diaphragm in all_floors] == [1, 41, 42]


def test_rigid_diaphragm_transform_uses_master_offsets_and_reduces_dofs() -> None:
    model = _floor_model()
    diaphragm = build_floor_diaphragms(model)[0]
    maps = build_dof_maps(model)
    master = model.nodes[diaphragm.master_node]
    slave_id = next(
        node_id for node_id in diaphragm.node_ids if node_id != diaphragm.master_node
    )
    slave = model.nodes[slave_id]
    indices = maps.node_dof_indices
    transform = maps.transformation

    assert transform.shape == (450, 378)
    assert maps.independent_dofs == 378
    master_ux = transform.getrow(indices[diaphragm.master_node][0]).indices[0]
    master_uy = transform.getrow(indices[diaphragm.master_node][1]).indices[0]
    master_rz = transform.getrow(indices[diaphragm.master_node][5]).indices[0]
    assert transform[indices[slave_id][0], master_ux] == 1.0
    assert transform[indices[slave_id][0], master_rz] == pytest.approx(
        -(slave.y - master.y)
    )
    assert transform[indices[slave_id][1], master_uy] == 1.0
    assert transform[indices[slave_id][1], master_rz] == pytest.approx(
        slave.x - master.x
    )
    assert transform[indices[slave_id][5], master_rz] == 1.0

    full = assemble_global_stiffness(_axial_model(), report=False)
    assert reduce_global_stiffness(full, build_dof_maps(_axial_model())).shape == (
        18,
        18,
    )


def test_invalid_floor_group_and_unsupported_slave_support_fail_explicitly() -> None:
    model = _floor_model()
    model.add_node(Node(1000, -30.0, 0.0, 3.0))
    with pytest.raises(SolverAssemblyError, match="expected 25"):
        build_floor_diaphragms(model)

    supported_model = _floor_model()
    diaphragm = build_floor_diaphragms(supported_model)[0]
    slave = next(
        node_id for node_id in diaphragm.node_ids if node_id != diaphragm.master_node
    )
    supported_model.add_support(
        Support(slave, (True, False, False, False, False, False))
    )
    with pytest.raises(SolverAssemblyError, match="multiple master terms"):
        build_dof_maps(supported_model)


def test_explicit_diaphragm_is_used_instead_of_geometry_inference() -> None:
    model = StructuralModel()
    model.add_node(Node(1, -1.0, 0.0, 3.0))
    model.add_node(Node(2, 1.0, 0.0, 3.0))
    model.add_diaphragm(
        Diaphragm(
            1,
            "Explicit floor",
            "A",
            1,
            1,
            (1, 2),
        )
    )

    maps = build_dof_maps(model)

    assert maps.independent_dofs == 9


def test_ux_only_diaphragm_ties_only_global_ux_dofs() -> None:
    model = StructuralModel(project_name="UX-only spreader check")
    model.add_node(Node(1, 0.0, 0.0, 3.0))
    model.add_node(Node(2, 4.0, 0.0, 3.0))
    model.add_diaphragm(
        Diaphragm(1, "Spreader", "PORTAL", 1, 1, (1, 2), dofs=("UX",))
    )

    maps = build_dof_maps(model)
    master_ux = maps.node_dof_indices[1][0]
    slave_ux = maps.node_dof_indices[2][0]
    master_uy = maps.node_dof_indices[1][1]
    slave_uy = maps.node_dof_indices[2][1]

    assert maps.transformation.getrow(master_ux).indices[0] == (
        maps.transformation.getrow(slave_ux).indices[0]
    )
    assert maps.transformation.getrow(master_uy).indices[0] != (
        maps.transformation.getrow(slave_uy).indices[0]
    )


def test_cantilever_solve_returns_displacement_reaction_and_equilibrium() -> None:
    model = _cantilever_model()
    maps = build_dof_maps(model, use_diaphragms=False)
    load = np.zeros(maps.total_dofs)
    load[maps.node_dof_indices[2][2]] = -12_000.0

    result = solve(model, {"tip load": load}, use_diaphragms=False)
    case = result.load_cases["tip load"]
    material = load_material("A992")
    section = load_section("W14X730")
    expected_tip_deflection = -12_000.0 * 4.0**3 / (
        3.0 * material.E_pa * section.Iy_m4
    )

    assert case.displacements.shape == (12,)
    assert case.displacements[maps.node_dof_indices[2][2]] == pytest.approx(
        expected_tip_deflection, rel=1e-10
    )
    assert case.reactions[maps.node_dof_indices[1][2]] == pytest.approx(12_000.0)
    assert case.reactions[maps.node_dof_indices[1][4]] == pytest.approx(-48_000.0)
    assert case.free_residual_norm < 1e-7

    equilibrium = global_equilibrium_check(model, load, case.reactions)
    np.testing.assert_allclose(equilibrium.force_residual, np.zeros(3), atol=1e-8)
    np.testing.assert_allclose(equilibrium.moment_residual, np.zeros(3), atol=1e-8)


def test_simply_supported_beam_reactions_balance_center_load() -> None:
    model = _simply_supported_model()
    maps = build_dof_maps(model, use_diaphragms=False)
    load = np.zeros(maps.total_dofs)
    load[maps.node_dof_indices[2][2]] = -10_000.0

    result = solve(model, load, use_diaphragms=False)
    case = result.load_cases["Load Case 1"]
    left_reaction = case.reactions[maps.node_dof_indices[1][2]]
    right_reaction = case.reactions[maps.node_dof_indices[3][2]]

    assert left_reaction == pytest.approx(5_000.0, rel=1e-10)
    assert right_reaction == pytest.approx(5_000.0, rel=1e-10)
    assert left_reaction + right_reaction == pytest.approx(10_000.0)
    equilibrium = global_equilibrium_check(
        model, load, case.reactions, ref_point=(0.0, 0.0, 0.0)
    )
    np.testing.assert_allclose(equilibrium.force_residual, np.zeros(3), atol=1e-8)
    np.testing.assert_allclose(equilibrium.moment_residual, np.zeros(3), atol=1e-8)
    assert case.free_residual_norm < 1e-7


def test_multiple_load_cases_share_one_sparse_factorization(monkeypatch) -> None:
    import petronas_solver.core.solver as solver_module
    from threadpoolctl import threadpool_info

    model = _cantilever_model()
    maps = build_dof_maps(model, use_diaphragms=False)
    load = np.zeros(maps.total_dofs)
    load[maps.node_dof_indices[2][2]] = -1_000.0
    original_splu = solver_module.splu
    factorization_calls = 0
    blas_threads_during_factorization = []
    monkeypatch.setattr(solver_module, "_solver_thread_count", lambda: 2)

    def counting_splu(matrix):
        nonlocal factorization_calls
        factorization_calls += 1
        blas_threads_during_factorization.extend(
            pool["num_threads"]
            for pool in threadpool_info()
            if pool["user_api"] == "blas"
        )
        return original_splu(matrix)

    monkeypatch.setattr(solver_module, "splu", counting_splu)
    result = solve(
        model,
        {"case 1": load, "case 2": 2.0 * load},
        use_diaphragms=False,
    )

    assert factorization_calls == 1
    assert blas_threads_during_factorization
    assert set(blas_threads_during_factorization) == {2}
    np.testing.assert_allclose(
        result.load_cases["case 2"].displacements,
        2.0 * result.load_cases["case 1"].displacements,
        rtol=1e-12,
        atol=1e-14,
    )


def test_disconnected_free_node_raises_singularity_error_with_node_id() -> None:
    model = _cantilever_model()
    model.add_node(Node(99, 10.0, 0.0, 0.0))
    load = np.zeros(18)

    with pytest.raises(SolverError, match=r"singular.*node 99"):
        solve(model, load, use_diaphragms=False)
    assert model.results_stale is True


def test_successful_solve_clears_stale_state_and_later_edits_restore_it() -> None:
    model = _cantilever_model()
    load = np.zeros(12)
    load[8] = -1_000.0

    solve(model, load, use_diaphragms=False)
    assert model.results_stale is False

    model.members[1].section_label = "W14X665"
    assert model.results_stale is True
