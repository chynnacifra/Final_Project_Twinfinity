"""Recent-project storage and dialog for the PySide6 editor."""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Optional, Tuple

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)


class RecentProjectsError(ValueError):
    """Raised when recent-project settings cannot be read or written."""


@dataclass(frozen=True)
class RecentProject:
    path: Path
    name: str
    last_activity: datetime
    pinned: bool = False


class RecentProjectsStore:
    """Persist native JSON project history in application QSettings."""

    SETTINGS_KEY = "files/recentProjectsV1"
    MAX_UNPINNED = 10

    def __init__(self, settings: Optional[QSettings] = None) -> None:
        self._settings = (
            settings
            if settings is not None
            else QSettings("Petronas", "StructuralSolver")
        )

    def projects(self) -> Tuple[RecentProject, ...]:
        raw = self._settings.value(self.SETTINGS_KEY, "[]")
        try:
            payload = json.loads(str(raw))
        except (TypeError, ValueError) as error:
            raise RecentProjectsError(
                "The saved recent-project list is not valid. Clear or repair the "
                "list in application settings."
            ) from error
        if not isinstance(payload, list):
            raise RecentProjectsError("The saved recent-project list is invalid.")

        projects = []
        seen_paths = set()
        for item in payload:
            if not isinstance(item, dict):
                raise RecentProjectsError("A recent-project entry is invalid.")
            path_value = item.get("path")
            name = item.get("name")
            activity_value = item.get("last_activity")
            pinned = item.get("pinned", False)
            if (
                not isinstance(path_value, str)
                or not path_value
                or not isinstance(name, str)
                or not name
                or not isinstance(activity_value, str)
                or type(pinned) is not bool
            ):
                raise RecentProjectsError("A recent-project entry is incomplete.")
            try:
                path = Path(path_value).expanduser().resolve()
                activity = datetime.fromisoformat(activity_value)
            except (OSError, ValueError) as error:
                raise RecentProjectsError(
                    "A recent-project entry contains an invalid path or date."
                ) from error
            if activity.utcoffset() is None:
                raise RecentProjectsError(
                    "A recent-project entry contains a date without a timezone."
                )
            normalized = self._path_key(path)
            if normalized in seen_paths:
                continue
            seen_paths.add(normalized)
            projects.append(RecentProject(path, name, activity, pinned))

        projects.sort(key=lambda project: project.last_activity, reverse=True)
        pinned_projects = [project for project in projects if project.pinned]
        unpinned_projects = [
            project for project in projects if not project.pinned
        ][: self.MAX_UNPINNED]
        return tuple(pinned_projects + unpinned_projects)

    def record(
        self,
        path: Path,
        name: str,
        *,
        when: Optional[datetime] = None,
    ) -> None:
        destination = path.expanduser().resolve()
        timestamp = (when or datetime.now().astimezone()).astimezone()
        pinned = next(
            (
                project.pinned
                for project in self.projects()
                if self._path_key(project.path) == self._path_key(destination)
            ),
            False,
        )
        entries = [
            project
            for project in self.projects()
            if self._path_key(project.path) != self._path_key(destination)
        ]
        entries.append(
            RecentProject(
                destination,
                name.strip() or destination.stem,
                timestamp,
                pinned,
            )
        )
        self._write(entries)

    def set_pinned(self, path: Path, pinned: bool) -> None:
        normalized = self._path_key(path.expanduser().resolve())
        entries = self.projects()
        found = False
        updated = []
        for project in entries:
            if self._path_key(project.path) == normalized:
                found = True
                project = RecentProject(
                    project.path, project.name, project.last_activity, pinned
                )
            updated.append(project)
        if found:
            self._write(updated)

    def remove(self, path: Path) -> None:
        normalized = self._path_key(path.expanduser().resolve())
        self._write(
            project
            for project in self.projects()
            if self._path_key(project.path) != normalized
        )

    def clear(self) -> None:
        self._write(())

    def _write(self, projects: Iterable[RecentProject]) -> None:
        ordered = sorted(
            projects, key=lambda project: project.last_activity, reverse=True
        )
        pinned_projects = [project for project in ordered if project.pinned]
        unpinned_projects = [
            project for project in ordered if not project.pinned
        ][: self.MAX_UNPINNED]
        payload = [
            {
                "path": str(project.path),
                "name": project.name,
                "last_activity": project.last_activity.isoformat(),
                "pinned": project.pinned,
            }
            for project in pinned_projects + unpinned_projects
        ]
        self._settings.setValue(self.SETTINGS_KEY, json.dumps(payload))
        self._settings.sync()
        if self._settings.status() != QSettings.Status.NoError:
            raise RecentProjectsError("Could not save the recent-project list.")

    @staticmethod
    def _path_key(path: Path) -> str:
        return str(path).casefold()


class RecentProjectsDialog(QDialog):
    """Search and manage recent projects."""

    def __init__(
        self,
        store: RecentProjectsStore,
        open_project: Callable[[Path], bool],
        open_folder: Callable[[Path], None],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._store = store
        self._open_project = open_project
        self._open_folder = open_folder
        self.setWindowTitle("Recent Projects")
        self.setMinimumSize(620, 400)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Search by project name, file name, or folder:"))
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search recent projects...")
        self.search_edit.textChanged.connect(self._refresh_list)
        layout.addWidget(self.search_edit)

        self.project_list = QListWidget()
        self.project_list.currentItemChanged.connect(self._update_actions)
        self.project_list.itemDoubleClicked.connect(
            lambda _item: self._open_selected()
        )
        layout.addWidget(self.project_list, 1)

        actions = QHBoxLayout()
        self.open_button = QPushButton("Open")
        self.pin_button = QPushButton("Pin")
        self.remove_button = QPushButton("Remove")
        self.folder_button = QPushButton("Open Containing Folder")
        self.clear_button = QPushButton("Clear List")
        self.close_button = QPushButton("Close")
        self.open_button.clicked.connect(self._open_selected)
        self.pin_button.clicked.connect(self._toggle_pin)
        self.remove_button.clicked.connect(self._remove_selected)
        self.folder_button.clicked.connect(self._open_selected_folder)
        self.clear_button.clicked.connect(self._clear_list)
        self.close_button.clicked.connect(self.reject)
        for button in (
            self.open_button,
            self.pin_button,
            self.remove_button,
            self.folder_button,
            self.clear_button,
            self.close_button,
        ):
            actions.addWidget(button)
        layout.addLayout(actions)
        self._refresh_list()

    def _refresh_list(self, _query: str = "") -> None:
        selected_path = self._selected_path()
        query = self.search_edit.text().strip().casefold()
        self.project_list.clear()
        try:
            projects = self._store.projects()
        except RecentProjectsError as error:
            QMessageBox.warning(self, "Recent Projects", str(error))
            projects = ()
        for project in projects:
            searchable = f"{project.name} {project.path}".casefold()
            if query and query not in searchable:
                continue
            stamp = project.last_activity.astimezone().strftime("%Y-%m-%d %H:%M")
            status = "Pinned; " if project.pinned else ""
            status += "Last opened/saved " + stamp
            if not project.path.is_file():
                status += " - Missing"
            item = QListWidgetItem(
                f"{project.name} - {project.path.parent} - {status}"
            )
            item.setData(Qt.ItemDataRole.UserRole, str(project.path))
            self.project_list.addItem(item)
            if selected_path == project.path:
                self.project_list.setCurrentItem(item)
        if self.project_list.count() == 0:
            empty = QListWidgetItem("No matching recent projects.")
            empty.setFlags(Qt.ItemFlag.NoItemFlags)
            self.project_list.addItem(empty)
        self._update_actions()

    def _selected_path(self) -> Optional[Path]:
        item = self.project_list.currentItem()
        if item is None:
            return None
        path = item.data(Qt.ItemDataRole.UserRole)
        return Path(path) if path else None

    def _selected_project(self) -> Optional[RecentProject]:
        selected = self._selected_path()
        if selected is None:
            return None
        return next(
            (
                project
                for project in self._store.projects()
                if RecentProjectsStore._path_key(project.path)
                == RecentProjectsStore._path_key(selected)
            ),
            None,
        )

    def _update_actions(self, *_args) -> None:
        project = self._selected_project()
        has_selection = project is not None
        self.open_button.setEnabled(has_selection)
        self.pin_button.setEnabled(has_selection)
        self.remove_button.setEnabled(has_selection)
        self.folder_button.setEnabled(has_selection)
        if project is not None:
            self.pin_button.setText("Unpin" if project.pinned else "Pin")

    def _open_selected(self, *_args) -> None:
        selected = self._selected_path()
        if selected is not None and self._open_project(selected):
            self.accept()
        else:
            self._refresh_list()

    def _toggle_pin(self) -> None:
        project = self._selected_project()
        if project is None:
            return
        try:
            self._store.set_pinned(project.path, not project.pinned)
        except RecentProjectsError as error:
            QMessageBox.warning(self, "Could Not Update Recent Projects", str(error))
            return
        self._refresh_list()

    def _remove_selected(self) -> None:
        selected = self._selected_path()
        if selected is None:
            return
        try:
            self._store.remove(selected)
        except RecentProjectsError as error:
            QMessageBox.warning(self, "Could Not Update Recent Projects", str(error))
            return
        self._refresh_list()

    def _open_selected_folder(self) -> None:
        selected = self._selected_path()
        if selected is not None:
            self._open_folder(selected)

    def _clear_list(self) -> None:
        choice = QMessageBox.question(
            self,
            "Clear Recent Projects",
            "Remove all pinned and unpinned projects from the recent list?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if choice != QMessageBox.StandardButton.Yes:
            return
        try:
            self._store.clear()
        except RecentProjectsError as error:
            QMessageBox.warning(self, "Could Not Clear Recent Projects", str(error))
            return
        self._refresh_list()
