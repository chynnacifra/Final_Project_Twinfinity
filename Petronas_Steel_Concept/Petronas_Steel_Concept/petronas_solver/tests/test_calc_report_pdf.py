from pathlib import Path

import numpy as np
from pypdf import PdfReader

from petronas_solver.core.model import Node, StructuralModel
from petronas_solver.outputs.calc_report_pdf import (
    CalculationReportRun,
    generate_calculation_report,
)
from petronas_solver.outputs.run import FinalizedRun, generate_coordinated_outputs


def test_calculation_report_is_data_driven_and_contains_required_sections(tmp_path: Path) -> None:
    model = StructuralModel(project_name="Report test model")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, 3.0, 0.0, 0.0))
    output = tmp_path / "calculation_report.pdf"

    generate_calculation_report(
        model,
        output,
        CalculationReportRun(
            run_id="RUN-TEST",
            run_date="2026-11-09T00:00:00+00:00",
            load_calculations={"D": [{"total_n": 12.5}]},
            wind_tables={"WindX": [{"base_shear_n": 40.0}]},
            seismic_tables={"SeismicX": [{"base_shear_kn": 0.2}]},
            code_references=("Instructor-approved NSCP 2015 copy, source supplied by user",),
            warnings=("Example warning",),
        ),
    )

    text = "\n".join(page.extract_text() or "" for page in PdfReader(output).pages)
    assert output.stat().st_size > 0
    assert "RUN-TEST" in text
    assert "Project, model, and run identity" in text
    assert "Load calculations and code references" in text
    assert "Limits and engineering interpretation" in text
    assert "STALE RESULTS" in text
    assert "12.5" in text
    assert "capacity" not in text.lower()


def test_current_solver_result_is_reported_without_typed_values(tmp_path: Path) -> None:
    from petronas_solver.core.solver import LoadCaseResult, SolverResult
    from scipy.sparse import csc_matrix

    model = StructuralModel(project_name="Solved report")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    result = LoadCaseResult(
        displacements=np.array([0.25]),
        reactions=np.array([2.0]),
        residual=np.array([0.0]),
        residual_norm=0.0,
        free_residual_norm=0.0,
    )
    run = CalculationReportRun(
        solver_result=SolverResult(
            load_cases={"D": result},
            stiffness=csc_matrix((1, 1)),
            dof_maps=None,  # type: ignore[arg-type]
        )
    )
    output = tmp_path / "solved.pdf"
    model._results_stale = False
    generate_calculation_report(model, output, run)
    text = "\n".join(page.extract_text() or "" for page in PdfReader(output).pages)
    assert "Solved report" in text
    assert "0.25" in text
    assert "2" in text


def test_combination_status_is_presented_as_illustrative_without_mutation(
    tmp_path: Path,
) -> None:
    model = StructuralModel(project_name="Illustrative combination report")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    combination = {
        "id": "C1",
        "category": "ASD",
        "status": "UNVERIFIED",
        "factors": "D:1.0",
    }
    output = tmp_path / "illustrative_combination.pdf"

    generate_calculation_report(
        model,
        output,
        CalculationReportRun(
            code_references=("Selected educational reference",),
            combinations=(combination,),
        ),
    )

    text = "\n".join(page.extract_text() or "" for page in PdfReader(output).pages)
    assert "Illustrative Results" in text
    assert combination["status"] == "UNVERIFIED"


def test_calculation_report_includes_skybridge_study_findings(tmp_path: Path) -> None:
    from matplotlib.figure import Figure

    model = StructuralModel(project_name="Skybridge report")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    output = tmp_path / "skybridge_report.pdf"
    chart = tmp_path / "skybridge_chart.png"
    Figure(figsize=(2, 2)).savefig(chart)

    generate_calculation_report(
        model,
        output,
        CalculationReportRun(
            skybridge_study={
                "combination_name": "W1",
                "findings": "Pinned bridge retains 80% of the rigid-case benefit.",
                "outcomes": (),
                "metric_rows": (
                    {
                        "metric": "Maximum resultant inter-story drift",
                        "unit": "%",
                        "description": "Largest resultant level-to-level displacement change divided by story height.",
                        "values": {"A": 1.2, "B": 1.0, "C": 0.8},
                        "changes": {"A": 50.0, "B": 25.0},
                    },
                ),
                "chart_paths": (chart,),
            }
        ),
    )

    text = "\n".join(page.extract_text() or "" for page in PdfReader(output).pages)
    assert "Skybridge Lab scenario study" in text
    assert "Load combination: W1" in text
    assert "A - No bridge" in text
    assert "C - Rigid bridge" in text
    assert "Detailed metric comparison" in text
    assert "Metric definitions" in text
    assert "Largest resultant level-to-level displacement change" in text
    assert "Pinned bridge retains 80%" in text
    assert output.stat().st_size > chart.stat().st_size


def test_coordinated_outputs_share_one_finalized_run_id(tmp_path: Path) -> None:
    model = StructuralModel(project_name="Coordinated output model")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, 3.0, 0.0, 0.0))
    run = FinalizedRun(run_id="RUN-COORDINATED")

    outputs = generate_coordinated_outputs(model, tmp_path, run)

    assert outputs.calculation_report.name.startswith("petronas_RUN-COORDINATED")
    assert outputs.drawings.name.startswith("petronas_RUN-COORDINATED")
    assert outputs.poster_pdf.name.startswith("petronas_RUN-COORDINATED")
    assert outputs.validation_report.name.startswith("petronas_RUN-COORDINATED")
    assert outputs.csv_files
    assert all(
        path.name.startswith("petronas_RUN-COORDINATED")
        for path in outputs.csv_files.values()
    )
