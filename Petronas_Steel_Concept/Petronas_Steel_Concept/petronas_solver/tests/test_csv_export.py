import csv
from pathlib import Path

import numpy as np

from petronas_solver.core.model import Member, Node, StructuralModel
from petronas_solver.outputs.csv_export import CSVExportRun, export_csv_results


def test_csv_exports_have_run_metadata_units_and_expected_files(tmp_path: Path) -> None:
    model = StructuralModel(project_name="CSV test model")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, 1.0, 2.0, 3.0))
    model.add_member(Member(1, 1, 2, "COLUMN", section_label="W12", material_label="A992"))

    outputs = export_csv_results(model, tmp_path, CSVExportRun(run_id="RUN-CSV"))

    assert set(outputs) == {
        "nodes", "members", "reactions", "displacements",
        "member_end_forces", "envelopes", "floor_displacements", "story_shears",
    }
    assert all(path.name.startswith("petronas_RUN-CSV_") for path in outputs.values())
    with outputs["nodes"].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows[0][0:2] == ["# run_id", "RUN-CSV"]
    assert rows[0][4:6] == ["units", "coordinates: m"]
    assert rows[1] == ["node_id", "x_m", "y_m", "z_m"]
    assert rows[2] == ["1", "0.0", "0.0", "0.0"]


def test_solver_vectors_are_exported_in_sorted_node_dof_order(tmp_path: Path) -> None:
    from petronas_solver.core.solver import DofMaps, LoadCaseResult, SolverResult
    from scipy.sparse import csc_matrix

    model = StructuralModel()
    model.add_node(Node(2, 2.0, 0.0, 0.0))
    model.add_node(Node(1, 1.0, 0.0, 0.0))
    result = LoadCaseResult(
        displacements=np.arange(12, dtype=float),
        reactions=np.arange(12, dtype=float) + 100.0,
        residual=np.zeros(12),
        residual_norm=0.0,
        free_residual_norm=0.0,
    )
    run = CSVExportRun(
        run_id="RUN-VECTORS",
        solver_result=SolverResult(
            load_cases={"D": result},
            stiffness=csc_matrix((1, 1)),
            dof_maps=None,  # type: ignore[arg-type]
        ),
    )
    outputs = export_csv_results(model, tmp_path, run)
    with outputs["displacements"].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows[2][0:2] == ["D", "1"]
    assert rows[2][2:] == [str(float(value)) for value in range(6)]
