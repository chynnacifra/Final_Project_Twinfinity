import os
import csv
from pathlib import Path

import pytest
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from petronas_solver.core.model import Member, Node, StructuralModel, Support
from petronas_solver.core.solver import LoadCaseResult, SolverResult
from petronas_solver.gui.exporters import (
    ExportError,
    ExportOptions,
    ExportOptionsDialog,
    export_csv_model,
    export_dxf,
    export_excel_model,
    export_excel_results,
    export_pdf_drawings,
)


pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _frame_model() -> StructuralModel:
    model = StructuralModel(project_name="Export test frame")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, 3.048, 0.0, 0.0))
    model.add_node(Node(3, 3.048, 0.0, 3.0))
    model.add_member(Member(1, 1, 2, "BEAM"))
    model.add_member(Member(2, 2, 3, "COLUMN"))
    model.add_support(Support(1, (True, True, True, True, True, True)))
    model.set_load_case("D", {3: (1000.0, 0.0, -1000.0, 0.0, 0.0, 0.0)})
    return model


def _options(
    kind: str,
    destination: Path,
    content=("nodes", "members"),
    *,
    unit_key="metric",
    case_id=None,
) -> ExportOptions:
    return ExportOptions(
        kind=kind,
        content=tuple(content),
        destination=destination,
        base_name="export-test",
        unit_key=unit_key,
        decimals=3,
        case_id=case_id,
    )


def test_model_csv_exports_separate_tables_with_units_and_converted_geometry(
    tmp_path: Path,
) -> None:
    model = _frame_model()
    options = _options(
        "csv_model",
        tmp_path,
        ("nodes", "members"),
        unit_key="imperial",
    )

    outcome = export_csv_model(model, options)

    assert {path.name for path in outcome.files} == {
        "export-test_nodes.csv",
        "export-test_members.csv",
    }
    with (tmp_path / "export-test_nodes.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        rows = list(csv.reader(stream))
    assert rows[2] == ["Units", "Geometry: ft; section dimensions: in; area: in^2; inertias: in^4; forces: kip; moments: kip*ft; stress: ksi; density: lbm/ft^3"]
    assert rows[5][1] == "X (ft)"
    assert rows[7][1] == "10.0"


def test_model_excel_includes_export_metadata_and_unit_headers(
    tmp_path: Path,
) -> None:
    model = _frame_model()
    output = tmp_path / "model.xlsx"

    export_excel_model(
        model,
        _options("excel_model", output, ("nodes",)),
    )

    from openpyxl import load_workbook

    workbook = load_workbook(output, read_only=True, data_only=True)
    assert workbook["Export Info"]["A1"].value == "Project"
    assert workbook["Nodes"]["A1"].value == "Units: Coordinates: m"
    assert workbook["Nodes"]["B2"].value == "X (m)"
    workbook.close()


def test_result_export_refuses_stale_model(tmp_path: Path) -> None:
    model = _frame_model()

    with pytest.raises(ExportError, match="stale"):
        export_excel_results(
            model,
            None,
            {},
            _options(
                "excel_results",
                tmp_path / "results.xlsx",
                ("displacements",),
                case_id="D",
            ),
        )


def test_current_analysis_results_export_to_excel(tmp_path: Path) -> None:
    from scipy.sparse import csc_matrix

    model = _frame_model()
    model._mark_results_current()
    case = LoadCaseResult(
        displacements=np.zeros(18),
        reactions=np.zeros(18),
        residual=np.zeros(18),
        residual_norm=0.0,
        free_residual_norm=0.0,
    )
    solver_result = SolverResult(
        load_cases={"D": case},
        stiffness=csc_matrix((1, 1)),
        dof_maps=None,  # type: ignore[arg-type]
    )
    output = tmp_path / "results.xlsx"

    export_excel_results(
        model,
        solver_result,
        {},
        _options(
            "excel_results",
            output,
            ("displacements", "reactions"),
            case_id="D",
        ),
    )

    from openpyxl import load_workbook

    workbook = load_workbook(output, read_only=True, data_only=True)
    assert workbook["Displacements"]["A1"].value == "Units: Translations: m; rotations: rad"
    assert workbook["Reactions"]["C2"].value == "Fx (kN)"
    workbook.close()


def test_pdf_and_dxf_exports_include_requested_views_and_support_layer(
    tmp_path: Path,
) -> None:
    model = _frame_model()
    dxf_path = tmp_path / "drawings.dxf"
    pdf_path = tmp_path / "drawings.pdf"

    export_dxf(
        model,
        _options("dxf", dxf_path, ("wireframe", "plans", "elevations")),
    )
    export_pdf_drawings(
        model,
        None,
        {},
        _options("pdf", pdf_path, ("plans", "elevations", "3d")),
    )

    import ezdxf
    from pypdf import PdfReader

    drawing = ezdxf.readfile(dxf_path)
    layers = {layer.dxf.name for layer in drawing.layers}
    assert {
        "WIRE_COLUMNS",
        "WIRE_BEAMS",
        "WIRE_BRACES",
        "WIRE_SUPPORTS",
        "PLAN_COLUMNS",
        "PLAN_BEAMS",
        "PLAN_BRACES",
        "PLAN_SUPPORTS",
        "ELEV_X_COLUMNS",
        "ELEV_Y_SUPPORTS",
        "LABELS",
    } <= layers
    reader = PdfReader(pdf_path)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "output units: m" in text
    assert "Scale: Fit to page" in text
    assert "Sheet 1 of" in text


def test_pdf_options_enable_load_case_only_for_deformed_shape(
    qapp,
) -> None:
    dialog = ExportOptionsDialog(
        "pdf",
        "Export test frame",
        result_cases=("D",),
    )
    try:
        assert dialog.case_combo.isEnabled()
        dialog._content_checks["deformed_shape"].setChecked(False)
        assert not dialog.case_combo.isEnabled()
        dialog._content_checks["deformed_shape"].setChecked(True)
        assert dialog.case_combo.isEnabled()
    finally:
        dialog.close()


def test_csv_dialog_preserves_dotted_file_prefixes(qapp, tmp_path: Path) -> None:
    dialog = ExportOptionsDialog("csv_model", "Export test frame")
    try:
        dialog.path_edit.setText(str(tmp_path))
        dialog.base_name_edit.setText("tower.v2.csv")

        assert dialog._output_paths(("nodes",)) == (
            tmp_path / "tower.v2_nodes.csv",
        )
    finally:
        dialog.close()
