import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from pypdf import PdfReader

from petronas_solver.core.model import Member, Node, StructuralModel, Support
from petronas_solver.core.solver import solve
from petronas_solver.gui.editor import EditorWindow
from petronas_solver.gui.results_panel import (
    DetailedReportOverviewDialog,
    DetailedResultsReportDialog,
)
from petronas_solver.loads.combinations import (
    CombinedResult,
    CombinationDefinition,
    CombinationTerm,
)
from petronas_solver.outputs.results_report_pdf import (
    REPORT_SECTIONS,
    generate_results_report,
)
from petronas_solver.gui.unit_selection import METRIC_PROFILE

pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtWidgets import QApplication, QFileDialog
from PySide6.QtGui import QDesktopServices


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _solved_model() -> tuple[StructuralModel, dict]:
    model = StructuralModel(project_name="Detailed report test")
    for node in (
        Node(1, 0.0, 0.0, 0.0),
        Node(2, 0.0, 0.0, 3.0),
        Node(3, 4.0, 0.0, 3.0),
        Node(4, 4.0, 0.0, 0.0),
    ):
        model.add_node(node)
    for member in (
        Member(1, 1, 2, "COLUMN_CORE", "W14X730", "A992"),
        Member(2, 2, 3, "BRIDGE_CHORD", "W14X730", "A992"),
        Member(3, 4, 3, "COLUMN_CORE", "W14X730", "A992"),
    ):
        model.add_member(member)
    for node_id in (1, 4):
        model.add_support(Support(node_id, (True, True, True, True, True, True)))
    model.set_load_case("WindX", {2: (1000.0, 0.0, 0.0, 0.0, 0.0, 0.0)})
    result = solve(model, model.get_load_vectors(), use_diaphragms=False)
    model._mark_results_current()
    return model, {"WindX": result}


def test_detailed_pdf_includes_selected_model_results_and_diagrams(tmp_path: Path) -> None:
    model, results = _solved_model()
    definition = CombinationDefinition(
        "C1",
        "Service combination",
        "Serviceability",
        {"D": CombinationTerm(1.0), "WX": CombinationTerm(0.7)},
    )
    solved_case = results["WindX"].load_cases["WindX"]
    results["C1"] = CombinedResult(
        definition,
        solved_case.displacements,
        solved_case.reactions,
        {},
        {},
        {},
    )
    output = generate_results_report(
        model,
        results,
        tmp_path / "detailed.pdf",
        sections=tuple(REPORT_SECTIONS),
        combination_definitions=(definition,),
        diagram_case_id="WindX",
    )

    text = "\n".join(page.extract_text() or "" for page in PdfReader(output).pages)
    assert output.stat().st_size > 0
    assert "Detailed report test" in text
    assert "W14X730" in text
    assert "Service combination" in text
    assert "Illustrative Results" in text
    assert definition.status == "UNVERIFIED"
    assert "Displacements" in text
    assert "Member force results" in text
    assert "Local member end actions" in text
    assert "Member internal-force extrema" in text
    assert "Reaction contour" in text
    assert "Deformed shape" in text
    assert "Bending moment diagram" in text
    assert "WindX" in text
    assert "C1" in text
    assert text.count("Deformed shape") >= 2


def test_report_dialog_select_all_and_export_selected_sections(qapp, tmp_path: Path) -> None:
    model, results = _solved_model()
    dialog = DetailedResultsReportDialog(
        model,
        results,
        (),
        METRIC_PROFILE,
        current_case="WindX",
    )
    try:
        assert all(check.isChecked() for check in dialog.section_checks.values())
        dialog.section_checks["members"].setChecked(False)
        assert not dialog.select_all_check.isChecked()
        dialog.select_all_check.setChecked(True)
        assert all(check.isChecked() for check in dialog.section_checks.values())

        for check in dialog.section_checks.values():
            check.setChecked(False)
        dialog.section_checks["nodes"].setChecked(True)
        dialog.section_checks["overview"].setChecked(True)
        output = dialog.write_report(tmp_path / "selected.pdf")
        text = "\n".join(
            page.extract_text() or "" for page in PdfReader(output).pages
        )
        assert "Nodes" in text
        assert "Project overview and assumptions" in text
        assert "W14X730" not in text
    finally:
        dialog.close()


def test_report_requires_at_least_one_section(tmp_path: Path) -> None:
    model, results = _solved_model()
    with pytest.raises(ValueError, match="at least one"):
        generate_results_report(
            model,
            results,
            tmp_path / "empty.pdf",
            sections=(),
        )


def test_report_overview_previews_only_selected_sections(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    model, results = _solved_model()
    pdf_path = generate_results_report(
        model,
        results,
        tmp_path / "preview.pdf",
        sections=("members", "load_cases", "diagrams"),
        diagram_case_id="WindX",
    )
    overview = DetailedReportOverviewDialog(
        model,
        results,
        (),
        ("members", "load_cases", "diagrams"),
        "WindX",
        METRIC_PROFILE,
        pdf_path,
    )
    try:
        opened_urls = []
        monkeypatch.setattr(
            QDesktopServices,
            "openUrl",
            lambda url: opened_urls.append(url) or True,
        )
        overview._open_pdf_preview()
        content = overview.preview.toPlainText()
        assert Path(opened_urls[0].toLocalFile()) == pdf_path.resolve()
        assert "3 member records" in content
        assert "1 named load cases and 1 nodal load entries" in content
        assert "Five diagrams for each of 1 solved cases" in content
        assert "Nodes" not in content
        assert overview.download_button.text() == "Download this exact PDF..."
    finally:
        overview.close()


def test_download_after_preview_copies_the_exact_preview_pdf(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    model, results = _solved_model()
    dialog = DetailedResultsReportDialog(
        model,
        results,
        (),
        METRIC_PROFILE,
        current_case="WindX",
    )
    for check in dialog.section_checks.values():
        check.setChecked(False)
    dialog.section_checks["nodes"].setChecked(True)
    preview_path = dialog._create_preview_pdf()
    destination = tmp_path / "downloaded.pdf"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(destination), "PDF files (*.pdf)"),
    )
    try:
        dialog._choose_destination(preview_path)
        assert destination.read_bytes() == preview_path.read_bytes()
    finally:
        dialog.close()
        try:
            preview_path.unlink()
        except FileNotFoundError:
            pass


def test_editor_has_a_results_ribbon_with_detailed_report_action(qapp) -> None:
    model, _ = _solved_model()
    window = EditorWindow(model)
    try:
        tabs = [
            window.ribbon_tabs.tabText(index)
            for index in range(window.ribbon_tabs.count())
        ]
        assert "RESULTS" in tabs
        actions = window._ribbon_buttons_by_tab["RESULTS"]
        report_button = next(
            button for button in actions
            if button.accessibleName() == "Detailed report"
        )
        save_button = next(
            button
            for button in window._ribbon_buttons_by_tab["FILE"]
            if button.accessibleName() == "Save"
        )
        assert report_button.isEnabled()
        assert "preview the generated PDF" in report_button.toolTip()
        assert not report_button.icon().isNull()
        assert report_button.icon().cacheKey() != save_button.icon().cacheKey()
    finally:
        window.close()
