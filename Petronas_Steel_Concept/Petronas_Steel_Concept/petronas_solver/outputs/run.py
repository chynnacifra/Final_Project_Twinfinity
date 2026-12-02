"""Shared finalized-run storage and coordinated artifact generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from uuid import uuid4

from petronas_solver.core.model import StructuralModel
from petronas_solver.core.solver import SolverResult
from petronas_solver.validation.benchmarks_common import (
    BENCHMARK_DATA_PATH,
    RESULTS_PATH,
)


@dataclass(frozen=True)
class FinalizedRun:
    """Immutable analysis data shared by every coordinated output."""

    run_id: str = field(default_factory=lambda: f"RUN-{uuid4().hex[:12]}")
    run_date: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        )
    )
    units: str = "SI: m, N, Pa; report tables use kN and kN*m where stated"
    solver_result: Optional[SolverResult] = None
    load_calculations: Mapping[str, Any] = field(default_factory=dict)
    wind_tables: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    seismic_tables: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    combinations: Sequence[Any] = ()
    member_forces: Mapping[Any, Any] = field(default_factory=dict)
    story_results: Mapping[Any, Any] = field(default_factory=dict)
    governing_results: Sequence[Any] = ()
    validation_evidence: Sequence[Any] = ()
    warnings: Sequence[str] = ()
    code_references: Sequence[str] = ()
    envelopes: Any = None
    floor_displacements: Mapping[str, Any] = field(default_factory=dict)
    building_responses: Mapping[str, Any] = field(default_factory=dict)
    benchmark_data_path: Path = BENCHMARK_DATA_PATH
    benchmark_results_path: Path = RESULTS_PATH
    invalid_model_tests: Sequence[Any] = ()
    equilibrium_checks: Sequence[Any] = ()
    refinement_checks: Sequence[Any] = ()

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ValueError("run_id must not be empty")
        if not self.run_date.strip():
            raise ValueError("run_date must not be empty")


@dataclass(frozen=True)
class CoordinatedOutputPaths:
    """Paths generated from one finalized run."""

    calculation_report: Path
    drawings: Path
    csv_files: Mapping[str, Path]
    poster_pdf: Path
    poster_png: Path
    validation_report: Path


def generate_coordinated_outputs(
    model: StructuralModel,
    output_directory: str | Path,
    run: FinalizedRun,
) -> CoordinatedOutputPaths:
    """Generate every project artifact from the same finalized run object."""
    if not isinstance(model, StructuralModel):
        raise TypeError("model must be a StructuralModel")
    if not isinstance(run, FinalizedRun):
        raise TypeError("run must be a FinalizedRun")
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)

    from petronas_solver.outputs.calc_report_pdf import generate_calculation_report
    from petronas_solver.outputs.csv_export import export_csv_results
    from petronas_solver.outputs.drawings_pdf import generate_drawings_pdf
    from petronas_solver.outputs.poster_a1 import generate_poster_a1
    from petronas_solver.validation.validation_report import (
        generate_validation_report,
    )
    from petronas_solver.outputs.drawings_pdf import DrawingOptions

    report = generate_calculation_report(
        model, directory / f"petronas_{run.run_id}_calculation_report.pdf", run
    )
    drawings = generate_drawings_pdf(
        model,
        directory / f"petronas_{run.run_id}_drawings.pdf",
        DrawingOptions(project_name=model.project_name, drawing_date=run.run_date[:10]),
    )
    csv_files = export_csv_results(model, directory, run)
    poster_pdf, poster_png = generate_poster_a1(
        model,
        directory / f"petronas_{run.run_id}_poster.pdf",
        run,
    )
    validation = generate_validation_report(
        directory / f"petronas_{run.run_id}_validation.pdf", run
    )
    return CoordinatedOutputPaths(
        calculation_report=report,
        drawings=drawings,
        csv_files=csv_files,
        poster_pdf=poster_pdf,
        poster_png=poster_png,
        validation_report=validation,
    )


__all__ = ["CoordinatedOutputPaths", "FinalizedRun", "generate_coordinated_outputs"]
