import os
from datetime import datetime, timedelta, timezone

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

qt_core = pytest.importorskip("PySide6.QtCore")
qt_widgets = pytest.importorskip("PySide6.QtWidgets")

QSettings = qt_core.QSettings
QTimer = qt_core.QTimer
QApplication = qt_widgets.QApplication
QMessageBox = qt_widgets.QMessageBox

from petronas_solver.core.model import Member, Node, StructuralModel, Support
from petronas_solver.core.model import save_model
from petronas_solver.gui import editor
from petronas_solver.gui.editor import EditorWindow
from petronas_solver.gui.recent import (
    RecentProjectsDialog,
    RecentProjectsError,
    RecentProjectsStore,
)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _settings(tmp_path):
    return QSettings(str(tmp_path / "recent.ini"), QSettings.Format.IniFormat)


def _portal_model() -> StructuralModel:
    model = StructuralModel(project_name="Recent test")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, 0.0, 0.0, 3.0))
    model.add_member(Member(1, 1, 2, "COLUMN_CORE"))
    model.add_support(Support(1, (True, True, True, True, True, True)))
    model.set_load_case("WindX", {2: (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)})
    return model


def test_store_keeps_ten_unpinned_projects_and_all_pinned_projects(tmp_path):
    store = RecentProjectsStore(_settings(tmp_path))
    first_path = tmp_path / "project-0.json"
    store.record(
        first_path,
        "Project 0",
        when=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    store.set_pinned(first_path, True)

    for index in range(1, 13):
        store.record(
            tmp_path / f"project-{index}.json",
            f"Project {index}",
            when=datetime(2026, 1, 1, tzinfo=timezone.utc)
            + timedelta(seconds=index),
        )

    projects = store.projects()
    assert len(projects) == 11
    assert projects[0].path == first_path.resolve()
    assert projects[0].pinned
    assert {project.name for project in projects[1:]} == {
        f"Project {index}" for index in range(3, 13)
    }
    assert RecentProjectsStore(_settings(tmp_path)).projects() == projects


def test_store_updates_activity_preserves_pin_and_supports_remove_clear(tmp_path):
    store = RecentProjectsStore(_settings(tmp_path))
    path = tmp_path / "saved.json"
    first_seen = datetime(2026, 1, 1, tzinfo=timezone.utc)
    last_seen = first_seen + timedelta(days=1)
    store.record(path, "First Name", when=first_seen)
    store.set_pinned(path, True)
    store.record(path, "Renamed", when=last_seen)

    entry = store.projects()[0]
    assert entry.name == "Renamed"
    assert entry.last_activity == last_seen
    assert entry.pinned

    store.remove(path)
    assert store.projects() == ()
    store.record(path, "Renamed", when=last_seen)
    store.clear()
    assert store.projects() == ()


def test_store_reports_malformed_settings(tmp_path):
    settings = _settings(tmp_path)
    settings.setValue(RecentProjectsStore.SETTINGS_KEY, "{broken")
    settings.sync()

    with pytest.raises(RecentProjectsError):
        RecentProjectsStore(settings).projects()


def test_more_dialog_search_filters_projects(qapp, tmp_path):
    store = RecentProjectsStore(_settings(tmp_path))
    store.record(tmp_path / "tower-a.json", "Tower A")
    store.record(tmp_path / "tower-b.json", "Tower B")
    dialog = RecentProjectsDialog(store, lambda _path: False, lambda _path: None)
    try:
        assert dialog.project_list.count() == 2
        dialog.search_edit.setText("tower-a")
        assert dialog.project_list.count() == 1
        assert "Tower A" in dialog.project_list.item(0).text()
    finally:
        dialog.close()


def test_open_and_save_update_recent_projects_and_unsaved_prompt(
    qapp, tmp_path, monkeypatch
):
    store = RecentProjectsStore(_settings(tmp_path))
    monkeypatch.setattr(editor, "RecentProjectsStore", lambda: store)
    path = tmp_path / "project.json"
    save_model(_portal_model(), path)
    window = EditorWindow()
    try:
        assert window.open_model(path)
        assert not window._model_has_unsaved_changes()
        assert store.projects()[0].path == path.resolve()
        recent_button = next(
            button
            for button in window._ribbon_buttons_by_tab["FILE"]
            if button.accessibleName() == "Recent Projects"
        )
        assert recent_button.isEnabled()

        assert window.model is not None
        window.model.project_name = "Saved changes"
        assert window._model_has_unsaved_changes()
        assert window._save_model_to(path)
        assert not window._model_has_unsaved_changes()
        assert store.projects()[0].name == "Saved changes"
        window.model.mark_stale()
        assert not window._model_has_unsaved_changes()

        window.model.project_name = "Changed but not saved"
        assert window._model_has_unsaved_changes()

        def discard_changes():
            dialog = QApplication.activeModalWidget()
            assert isinstance(dialog, QMessageBox)
            next(
                button
                for button in dialog.buttons()
                if button.text() == "Discard"
            ).click()

        QTimer.singleShot(0, discard_changes)
        replacement = _portal_model()
        replacement.project_name = "Replacement"
        window.set_model(replacement)
        assert window.model is replacement
    finally:
        window.close()
