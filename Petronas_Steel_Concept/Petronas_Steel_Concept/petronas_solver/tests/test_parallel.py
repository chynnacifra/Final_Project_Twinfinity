import numpy as np

from petronas_solver.core.model import Member, Node, StructuralModel, Support
from petronas_solver.core.parallel import (
    recover_member_force_diagram_data,
    recover_member_force_diagrams,
    recommended_worker_count,
)
from petronas_solver.core.solver import solve


def _cantilever_model() -> StructuralModel:
    model = StructuralModel(project_name="Parallel result recovery check")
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


def test_parallel_diagram_recovery_matches_single_process() -> None:
    model = _cantilever_model()
    dead = np.zeros(12)
    dead[6] = 4_000.0
    wind = np.zeros(12)
    wind[7] = 2_000.0
    solved = solve(
        model,
        {"D": dead, "WX": wind},
        use_diaphragms=False,
    )
    vectors = {
        name: case.displacements
        for name, case in solved.load_cases.items()
    }
    expected = {
        name: recover_member_force_diagram_data(model, vector)
        for name, vector in vectors.items()
    }
    progress = []

    actual = recover_member_force_diagrams(
        model,
        vectors,
        max_workers=2,
        progress_callback=lambda completed, total: progress.append(
            (completed, total)
        ),
    )

    assert set(actual) == set(expected)
    assert progress[-1] == (2, 2)
    for case_id in expected:
        np.testing.assert_array_equal(
            actual[case_id].member_ids,
            expected[case_id].member_ids,
        )
        np.testing.assert_allclose(
            actual[case_id].end_values,
            expected[case_id].end_values,
            rtol=1e-12,
            atol=1e-10,
        )


def test_parallel_worker_count_is_bounded_and_skips_small_models() -> None:
    assert recommended_worker_count(13_806, 12, cpu_count=16) == 4
    assert recommended_worker_count(999, 12, cpu_count=16) == 1
    assert recommended_worker_count(13_806, 1, cpu_count=16) == 1
