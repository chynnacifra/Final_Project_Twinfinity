from pathlib import Path

from pypdf import PdfReader

from petronas_solver.validation.validation_report import (
    ValidationReportRun,
    generate_validation_report,
)


def test_validation_report_contains_benchmarks_assumptions_and_limits(tmp_path: Path) -> None:
    output = tmp_path / "validation.pdf"
    generate_validation_report(output, ValidationReportRun(run_id="VALIDATION-TEST"))

    text = "\n".join(page.extract_text() or "" for page in PdfReader(output).pages)
    assert "VALIDATION-TEST" in text
    assert "Simply supported beam with uniform load" in text
    assert "Cantilever with transverse tip load" in text
    assert "Symmetric pinned-top portal" in text
    assert "PASS" in text
    assert "BLOCKED" in text
    assert "Equilibrium alone does not prove" in text
    assert "construction-ready claim" in text
