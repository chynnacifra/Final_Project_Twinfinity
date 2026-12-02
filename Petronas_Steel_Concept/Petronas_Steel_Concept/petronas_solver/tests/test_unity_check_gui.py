import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

qt_widgets = pytest.importorskip("PySide6.QtWidgets")
QApplication = qt_widgets.QApplication

from petronas_solver.core.model import Member, Node, StructuralModel
from petronas_solver.core.unity_check import (
    MemberUnityResult,
    UnityCheckReport,
)
from petronas_solver.gui.editor import EditorWindow
from petronas_solver.gui.unity_check_dialog import UnityCheckDialog


@pytest.fixture(scope="module")
def qapp():
    application = QApplication.instance() or QApplication([])
    yield application


def _model() -> StructuralModel:
    model = StructuralModel(project_name="Unity UI test")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, 0.0, 0.0, 3.0))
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
    return model


def test_unity_check_commands_are_in_home_ribbon(qapp) -> None:
    window = EditorWindow(_model())
    try:
        buttons = {
            button.accessibleName(): button
            for button in window._ribbon_buttons_by_tab["HOME"]
        }
        assert {
            "Unity Check",
            "Import Design Inputs",
            "Design Input Template",
        }.issubset(buttons.keys())
        design_icons = [
            buttons[label].icon()
            for label in (
                "Unity Check",
                "Import Design Inputs",
                "Design Input Template",
            )
        ]
        assert all(not icon.isNull() for icon in design_icons)
        assert len({icon.cacheKey() for icon in design_icons}) == 3
    finally:
        window.close()


def test_unity_dialog_exposes_model_diagram_and_member_data(qapp) -> None:
    model = _model()
    report = UnityCheckReport(
        code="AISC 360-22",
        format="LRFD",
        results={
            1: MemberUnityResult(
                member_id=1,
                status="INCOMPLETE",
                reasons=("Trial assignment.",),
            )
        },
        warnings=("Screening only.",),
    )
    dialog = UnityCheckDialog(model, report, {})
    try:
        assert dialog.tabs.count() == 3
        assert dialog.tabs.tabText(0) == "MODEL DIAGRAM"
        assert dialog.tabs.tabText(1) == "MEMBER DATA"
        assert dialog.table.rowCount() == 1
        assert dialog.figure.axes[0].name == "3d"
    finally:
        dialog.close()
