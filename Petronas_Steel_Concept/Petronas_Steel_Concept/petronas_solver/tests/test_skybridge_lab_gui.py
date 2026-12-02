import csv
import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

qt_widgets = pytest.importorskip("PySide6.QtWidgets")
QApplication = qt_widgets.QApplication

from petronas_solver.core.model import StructuralModel
from petronas_solver.gui.skybridge_lab import SkybridgeResultsDialog


@pytest.fixture(scope="module")
def qapp():
    application = QApplication.instance() or QApplication([])
    yield application


def _outcome(scenario_id, roof_displacement):
    base_reaction = SimpleNamespace(
        shear_x_n=10000.0,
        shear_y_n=20000.0,
        moment_x_n_m=30000.0,
        moment_y_n_m=40000.0,
    )
    metrics = SimpleNamespace(
        roof_displacement_m={
            "Tower A": (roof_displacement, 0.0),
            "Tower B": (0.5 * roof_displacement, 0.0),
        },
        max_overall_displacement_m=roof_displacement,
        max_drift_ratio=0.01,
        max_drift_level_m=12.0,
        base_reactions={
            "Tower A": base_reaction,
            "Tower B": base_reaction,
            "Total": base_reaction,
        },
        peak_bridge_forces={"axial": 1000.0, "shear": 2000.0, "moment": 3000.0},
        peak_strut_forces={"axial": 4000.0, "shear": 5000.0, "moment": 6000.0},
        max_tower_moment_n_m=7000.0,
        max_support_reaction_n=8000.0,
        solve_time_s=0.25,
        equilibrium_force_residual_n=0.0,
        equilibrium_moment_residual_n_m=0.0,
        drift_profile={},
    )
    scenario = SimpleNamespace(
        scenario_id=scenario_id,
        label={"A": "No bridge", "B": "Pinned bridge", "C": "Rigid bridge"}[scenario_id],
        removed_member_ids=(),
        released_ends=(),
        isolated_node_ids=(),
        model=StructuralModel(),
    )
    return SimpleNamespace(
        scenario=scenario,
        metrics=metrics,
        result=None,
        error=None,
        solve_time_s=0.25,
    )


def test_skybridge_comparison_labels_units_and_csv_are_descriptive(qapp, tmp_path):
    dialog = SkybridgeResultsDialog(
        StructuralModel(),
        (
            _outcome("A", 0.1),
            _outcome("B", 0.075),
            _outcome("C", 0.05),
        ),
        "Wind X",
        (),
    )
    try:
        headers = [
            dialog.table.horizontalHeaderItem(index).text()
            for index in range(dialog.table.columnCount())
        ]
        assert headers[2] == "A - No bridge"
        assert headers[4] == "B - Pinned bridge"
        assert headers[6] == "C - Rigid bridge"
        assert headers[3] == "No bridge vs rigid (%)"

        rows = {
            dialog.table.item(row, 0).text(): row
            for row in range(dialog.table.rowCount())
        }
        drift_row = rows["Maximum resultant inter-story drift"]
        assert dialog.table.item(drift_row, 1).text() == "%"
        assert dialog.table.item(drift_row, 2).text() == "1"
        roof_row = rows["Tower A roof displacement - global X"]
        assert dialog.table.item(roof_row, 2).text() == "100"
        assert dialog.table.item(roof_row, 3).text() == "+100.00%"
        assert dialog.table.item(roof_row, 4).text() == "75"
        assert dialog.table.item(roof_row, 6).text() == "50"
        axial_row = rows["Peak selected bridge axial"]
        assert dialog.table.item(axial_row, 1).text() == "kN"
        assert dialog.table.item(axial_row, 2).text() == "1"
        assert "Scenario C - Rigid bridge is the reference" in dialog.findings.toPlainText()

        metrics_path = tmp_path / "metrics.csv"
        dialog._write_metrics_csv(metrics_path)
        with metrics_path.open(newline="", encoding="utf-8") as stream:
            exported = list(csv.reader(stream))
        assert exported[0][3:8] == [
            "A - No bridge",
            "No bridge vs rigid (%)",
            "B - Pinned bridge",
            "Pinned vs rigid (%)",
            "C - Rigid bridge",
        ]
        details_path = tmp_path / "details.csv"
        dialog._write_details_csv(details_path)
        with details_path.open(newline="", encoding="utf-8") as stream:
            details = list(csv.reader(stream))
        assert details[0][:2] == ["scenario_id", "scenario_label"]
        assert details[1][:2] == ["A", "No bridge"]
    finally:
        dialog.close()
