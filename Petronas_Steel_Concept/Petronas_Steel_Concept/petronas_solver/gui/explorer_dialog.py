"""Compact searchable dialogs for browsing structural model data."""

import csv
from pathlib import Path
from typing import Callable, Optional, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


class ExplorerTableDialog(QDialog):
    """Display an immutable model-data table with search and CSV export."""

    def __init__(
        self,
        title: str,
        headers: Sequence[str],
        rows: Sequence[Sequence[object]],
        parent: Optional[QWidget] = None,
        action_text: str = "",
        action_callback: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(820, 560)
        self._rows = tuple(tuple(str(value) for value in row) for row in rows)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Filter rows...")
        self.table = QTableWidget(len(self._rows), len(headers))
        self.table.setHorizontalHeaderLabels(list(headers))
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        for row_index, row in enumerate(self._rows):
            for column_index, value in enumerate(row):
                self.table.setItem(
                    row_index,
                    column_index,
                    QTableWidgetItem(value),
                )
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setStretchLastSection(True)

        self.search_input.textChanged.connect(self._filter_rows)
        export_button = QPushButton("Export CSV...")
        export_button.clicked.connect(self._export_csv)
        close_buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close_buttons.rejected.connect(self.reject)
        close_buttons.accepted.connect(self.accept)
        actions = QHBoxLayout()
        actions.addWidget(QLabel(f"{len(self._rows):,} records"))
        actions.addStretch(1)
        if action_text and action_callback is not None:
            action_button = QPushButton(action_text)
            action_button.clicked.connect(
                lambda: (self.accept(), action_callback())
            )
            actions.addWidget(action_button)
        actions.addWidget(export_button)
        actions.addWidget(close_buttons)
        layout = QVBoxLayout(self)
        layout.addWidget(self.search_input)
        layout.addWidget(self.table, 1)
        layout.addLayout(actions)

    def _filter_rows(self, query: str) -> None:
        needle = query.casefold().strip()
        for row in range(self.table.rowCount()):
            matches = not needle or any(
                needle in (self.table.item(row, column).text().casefold()
                           if self.table.item(row, column) is not None
                           else "")
                for column in range(self.table.columnCount())
            )
            self.table.setRowHidden(row, not matches)

    def _export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export table",
            "",
            "CSV files (*.csv)",
        )
        if not path:
            return
        destination = Path(path)
        if destination.suffix.lower() != ".csv":
            destination = destination.with_suffix(".csv")
        try:
            with destination.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    self.table.horizontalHeaderItem(column).text()
                    for column in range(self.table.columnCount())
                )
                for row in range(self.table.rowCount()):
                    if self.table.isRowHidden(row):
                        continue
                    writer.writerow(
                        self.table.item(row, column).text()
                        if self.table.item(row, column) is not None
                        else ""
                        for column in range(self.table.columnCount())
                    )
        except OSError as error:
            QMessageBox.warning(
                self,
                "CSV export failed",
                f"Could not write {destination}: {error}",
            )


class SupportEditorDialog(QDialog):
    """Edit nodal support restraints in a cancel-safe modal form."""

    _DOFS = ("UX", "UY", "UZ", "RX", "RY", "RZ")

    def __init__(
        self,
        node_ids: Sequence[int],
        supports: dict[int, Sequence[bool]],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Node boundary conditions")
        self.resize(620, 480)
        self._node_ids = set(node_ids)
        self.supports = {
            int(node_id): tuple(bool(value) for value in restraints)
            for node_id, restraints in supports.items()
        }
        self._initial_supports = dict(self.supports)
        self.table = QTableWidget()
        self.table.setColumnCount(7)
        self.table.setHorizontalHeaderLabels(("Node", *self._DOFS))
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self._selection_changed)

        self.node_input = QSpinBox()
        self.node_input.setRange(1, 2_147_483_647)
        self.restraint_checks = [QCheckBox(dof) for dof in self._DOFS]
        self.add_button = QPushButton("Add / update support")
        self.add_button.clicked.connect(self._apply_row)
        self.remove_button = QPushButton("Remove selected")
        self.remove_button.clicked.connect(self._remove_selected)
        self._refresh_table()

        form = QHBoxLayout()
        form.addWidget(QLabel("Node:"))
        form.addWidget(self.node_input)
        for checkbox in self.restraint_checks:
            form.addWidget(checkbox)
        buttons = QHBoxLayout()
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.remove_button)
        buttons.addStretch(1)
        apply_button = QPushButton("Apply changes")
        apply_button.clicked.connect(self.accept)
        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)
        buttons.addWidget(apply_button)
        buttons.addWidget(cancel_button)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Restraints: UX, UY, UZ, RX, RY, RZ"))
        layout.addLayout(form)
        layout.addLayout(buttons)
        layout.addWidget(self.table, 1)

    def _refresh_table(self) -> None:
        self.table.setRowCount(len(self.supports))
        for row, (node_id, restraints) in enumerate(sorted(self.supports.items())):
            self.table.setItem(row, 0, QTableWidgetItem(str(node_id)))
            for column, restrained in enumerate(restraints, start=1):
                self.table.setItem(
                    row,
                    column,
                    QTableWidgetItem("Fixed" if restrained else "Free"),
                )
        self.table.resizeColumnsToContents()

    def _selection_changed(self) -> None:
        selected = self.table.selectedItems()
        if not selected:
            return
        node_id = int(selected[0].text())
        self.node_input.setValue(node_id)
        for checkbox, restrained in zip(
            self.restraint_checks, self.supports[node_id]
        ):
            checkbox.setChecked(restrained)

    def _apply_row(self) -> None:
        node_id = self.node_input.value()
        if node_id not in self._node_ids:
            QMessageBox.warning(
                self,
                "Unknown node",
                f"Node {node_id} is not in this model.",
            )
            return
        restraints = tuple(
            checkbox.isChecked() for checkbox in self.restraint_checks
        )
        if not any(restraints):
            QMessageBox.warning(
                self,
                "No restraints selected",
                "Select at least one restrained degree of freedom.",
            )
            return
        self.supports[node_id] = restraints
        self._refresh_table()

    def _remove_selected(self) -> None:
        selected = self.table.selectedItems()
        if selected:
            self.supports.pop(int(selected[0].text()), None)
            self._refresh_table()

    def reject(self) -> None:
        if self.supports != self._initial_supports:
            answer = QMessageBox.question(
                self,
                "Discard support changes?",
                "Support edits have not been applied to the model. "
                "Discard these changes?",
                QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Discard:
                return
        super().reject()
