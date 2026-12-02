import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest

os.environ.setdefault(
    "QT_QPA_PLATFORM",
    "windows" if sys.platform == "win32" else "offscreen",
)

qt_core = pytest.importorskip("PySide6.QtCore")
qt_widgets = pytest.importorskip("PySide6.QtWidgets")
pytest.importorskip("PySide6.QtPrintSupport")

QSettings = qt_core.QSettings
QApplication = qt_widgets.QApplication

from petronas_solver.core.model import Member, Node, StructuralModel, Support
from petronas_solver.gui import printing
from petronas_solver.gui.printing import PrintError, PrintPreviewDialog


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _model() -> StructuralModel:
    model = StructuralModel(project_name="Print test frame")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, 0.0, 0.0, 3.0))
    model.add_member(Member(1, 1, 2, "COLUMN"))
    model.add_support(Support(1, (True, True, True, True, True, True)))
    return model


@pytest.fixture
def dialog(qapp, tmp_path: Path, monkeypatch):
    settings = QSettings(
        str(tmp_path / "print.ini"),
        QSettings.Format.IniFormat,
    )
    monkeypatch.setattr(printing, "QSettings", lambda *_args: settings)
    instance = PrintPreviewDialog(
        _model(),
        None,
        {},
        {},
        {},
        has_current_results=False,
    )
    yield instance
    instance.close()


def test_print_preview_shows_only_currently_available_content(dialog) -> None:
    assert dialog.isModal()
    assert dialog.printer_combo.itemText(0) == "Save as PDF"
    assert {
        dialog.paper_combo.itemText(index)
        for index in range(dialog.paper_combo.count())
    } == {"A4", "A3", "A2", "A1", "Letter", "Legal", "Tabloid"}
    assert dialog.content_model.item(0).isEnabled()
    for index in (2, 3, 4):
        assert not dialog.content_model.item(index).isEnabled()
    assert len(dialog._build_pages(dialog._options())) == 1


def test_custom_page_range_validation_and_model_pdf_print(dialog, tmp_path) -> None:
    options = replace(
        dialog._options(),
        page_selection="Custom range",
        page_range="1, 3-4",
    )
    assert dialog._selected_page_indexes(options, 5) == (0, 2, 3)
    with pytest.raises(PrintError, match="outside"):
        dialog._selected_page_indexes(
            replace(options, page_range="0-2"),
            5,
        )
    with pytest.raises(PrintError, match="custom page range"):
        dialog._selected_page_indexes(
            replace(options, page_range="all"),
            5,
        )

    pdf_path = tmp_path / "model-view.pdf"
    dialog.printer.setOutputFormat(
        printing.QPrinter.OutputFormat.PdfFormat
    )
    dialog.printer.setOutputFileName(str(pdf_path))
    pages = dialog._build_pages(dialog._options())
    dialog._render_pages(dialog.printer, pages, dialog._options(), (0,))

    from pypdf import PdfReader

    reader = PdfReader(pdf_path)
    assert len(reader.pages) == 1
    content = reader.pages[0]["/Contents"].get_object().get_data()
    assert len(content) > 1000
    assert pages[0].title == "3D Model View"
    assert pages[0].units == "Geometry: m"


def test_input_tables_are_paginated_with_units(dialog) -> None:
    dialog.content_combo.setCurrentIndex(1)
    pages = dialog._build_pages(dialog._options())

    assert len(pages) >= 6
    assert all(page.units for page in pages)
    assert all(page.headers for page in pages)
