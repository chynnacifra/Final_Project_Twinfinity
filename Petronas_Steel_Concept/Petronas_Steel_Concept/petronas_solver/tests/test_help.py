import os
import sys

import pytest

os.environ.setdefault(
    "QT_QPA_PLATFORM",
    "windows" if sys.platform == "win32" else "offscreen",
)

qt_core = pytest.importorskip("PySide6.QtCore")
qt_widgets = pytest.importorskip("PySide6.QtWidgets")

QApplication = qt_widgets.QApplication
QWidget = qt_widgets.QWidget

from petronas_solver.gui.help import (
    ABOUT_DETAILS,
    HELP_TOPICS,
    AboutDialog,
    HelpContentsDialog,
    SampleProjectsDialog,
    create_help_menu,
    ribbon_tool_help,
)
from petronas_solver.gui.editor import EditorWindow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_help_contents_searches_topics_and_opens_requested_topic(qapp) -> None:
    dialog = HelpContentsDialog("theory")

    assert dialog.isModal()
    assert dialog.topic_list.currentItem().text() == "Theory and Assumptions"
    assert len(HELP_TOPICS) >= 10

    dialog.search_edit.setText("singular matrix")

    assert dialog.topic_list.currentItem().text() == "Troubleshooting"
    assert "Singular stiffness matrix" in dialog.topic_view.toPlainText()

    dialog.search_edit.setText("no such help topic")

    assert dialog.topic_view.toPlainText() == ""
    assert "No help topics match" in dialog.message_label.text()
    dialog.close()


def test_about_dialog_uses_supplied_and_explicitly_missing_metadata(qapp) -> None:
    dialog = AboutDialog()
    details = {
        name: dialog.value_labels[name].text()
        for name, _value in ABOUT_DETAILS
    }

    assert dialog.isModal()
    assert details["Program"] == "Petronas Structural Solver"
    assert details["Version"] == "Not specified"
    assert details["Developer"] == "Chynna Gabriella Cifra"
    assert details["Course"] == "Not specified"
    assert details["Professor"] == "Not specified"
    assert "PySide6/Qt" in details["Libraries"]
    dialog.close()


def test_sample_projects_dialog_lists_and_accepts_bundled_model(qapp) -> None:
    dialog = SampleProjectsDialog()

    assert dialog.isModal()
    assert dialog.project_list.count() >= 1
    item = next(
        dialog.project_list.item(index)
        for index in range(dialog.project_list.count())
        if dialog.project_list.item(index).text() == "Petronas Demo"
    )
    dialog.project_list.setCurrentItem(item)
    assert dialog.open_button.isEnabled()

    dialog._accept_selected_project()

    assert dialog.result() == qt_widgets.QDialog.DialogCode.Accepted
    assert dialog.selected_project_path.name == "petronas_demo.json"
    dialog.close()


def test_help_menu_callbacks_and_ribbon_tool_descriptions(qapp) -> None:
    parent = QWidget()
    called = []
    callback_keys = (
        "contents",
        "quick_start",
        "shortcuts",
        "samples",
        "theory",
        "errors",
        "about",
        "whats_this",
    )
    menu = create_help_menu(
        parent,
        {key: lambda key=key: called.append(key) for key in callback_keys},
    )

    action_labels = {
        action.text()
        for action in menu.actions()
        if not action.isSeparator()
    }
    assert "Help Contents (F1)" in action_labels
    assert "What's This?" in action_labels
    menu.actions()[0].trigger()
    assert called == ["contents"]

    for label in ("Open", "Export", "Print", "Solve", "Boundary conditions"):
        description = ribbon_tool_help(label)
        assert description.tooltip
        assert description.whats_this
        assert description.topic_id

    parent.close()


def test_editor_adds_help_menu_context_descriptions_and_f1(qapp) -> None:
    window = EditorWindow()
    buttons = window._ribbon_buttons_by_tab["FILE"]
    help_button = next(
        button for button in buttons if button.accessibleName() == "Help"
    )

    assert help_button.menu() is not None
    assert help_button.toolTip()
    assert help_button.whatsThis()
    assert len(help_button.menu().actions()) >= 8
    assert window._help_shortcut.key().toString() == "F1"
    assert all(
        button.toolTip() and button.whatsThis()
        for tab_buttons in window._ribbon_buttons_by_tab.values()
        for button in tab_buttons
    )
    window._run_ribbon_action("Solve", lambda: None)
    assert window._current_help_topic == "solving"
    window.close()
