"""Case/combination selector and results tables."""

import csv
import atexit
from html import escape
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QTimer,
    QUrl,
    Qt,
    Signal,
)
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QFileDialog,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QTabWidget,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from petronas_solver.core.model import StructuralModel
from petronas_solver.core.parallel import MemberForceDiagramData
from petronas_solver.core.solver import SolverResult
from petronas_solver.gui.dashboard_widgets import set_style_state
from petronas_solver.gui.unit_selection import METRIC_PROFILE, UnitProfile
from petronas_solver.loads.combinations import (
    CombinedResult,
    CombinationDefinition,
    ResponseKey,
)
from petronas_solver.outputs.results_report_pdf import (
    REPORT_SECTIONS,
    generate_results_report,
)
from petronas_solver.views.structural import (
    StructuralViewError,
    plot_axial_force,
    plot_force_diagrams,
    plot_result_contour,
    recover_selected_member_forces,
)


ResultValue = Union[SolverResult, CombinedResult]
_DIAGRAM_MODES = ("Reactions", "Axial", "Shear", "Moment")


class DetailedReportOverviewDialog(QDialog):
    """Preview the selected report scope and the data each section will contain."""

    def __init__(
        self,
        model: StructuralModel,
        results: Mapping[str, ResultValue],
        combination_definitions: Sequence[CombinationDefinition],
        sections: Sequence[str],
        diagram_case_id: str,
        unit_profile: UnitProfile,
        preview_pdf_path: Path,
        *,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Detailed Report Overview")
        self.resize(700, 620)
        self.preview_pdf_path = preview_pdf_path

        layout = QVBoxLayout(self)
        self.preview = QTextBrowser()
        self.preview.setOpenExternalLinks(False)
        self.preview.setHtml(
            self._overview_html(
                model,
                results,
                combination_definitions,
                sections,
                diagram_case_id,
                unit_profile,
            )
        )
        layout.addWidget(self.preview, 1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.back_button = QPushButton("Back to report options")
        self.open_pdf_button = QPushButton("Open exact PDF preview...")
        self.download_button = QPushButton("Download this exact PDF...")
        buttons.addWidget(self.back_button)
        buttons.addWidget(self.open_pdf_button)
        buttons.addWidget(self.download_button)
        layout.addLayout(buttons)
        self.status_label = QLabel(
            f"{escape(preview_pdf_path.name)} is the generated PDF. Open it to "
            "inspect the exact pages, then download this same file."
        )
        self.status_label.setWordWrap(True)
        layout.insertWidget(1, self.status_label)
        self.back_button.clicked.connect(self.reject)
        self.open_pdf_button.clicked.connect(self._open_pdf_preview)
        self.download_button.clicked.connect(self.accept)

    def _open_pdf_preview(self) -> None:
        opened = QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(self.preview_pdf_path.resolve()))
        )
        if not opened:
            self.status_label.setText(
                "Could not open a PDF viewer. You can still download this exact "
                "generated PDF using the button below."
            )

    @staticmethod
    def _overview_html(
        model: StructuralModel,
        results: Mapping[str, ResultValue],
        combination_definitions: Sequence[CombinationDefinition],
        sections: Sequence[str],
        diagram_case_id: str,
        unit_profile: UnitProfile,
    ) -> str:
        combined_count = sum(
            isinstance(result, CombinedResult) for result in results.values()
        )
        envelope_count = sum(
            len(result.member_responses)
            + len(result.story_responses)
            + len(result.support_responses)
            for result in results.values()
            if isinstance(result, CombinedResult)
        )
        load_rows = sum(len(nodal_loads) for nodal_loads in model.load_cases.values())
        definitions = sorted(combination_definitions, key=lambda item: item.id)
        section_overviews = {
            "overview": (
                "Project identity, result freshness, model counts, assumptions, "
                "analysis limits, and diaphragm settings."
            ),
            "nodes": f"{len(model.nodes):,} node coordinate records.",
            "members": f"{len(model.members):,} member records with endpoints, "
            "section/material assignments, orientation, and end releases.",
            "supports": f"{len(model.supports):,} support restraint records.",
            "load_cases": (
                f"{len(model.load_cases):,} named load cases and {load_rows:,} "
                "nodal load entries."
            ),
            "combinations": (
                f"{len(definitions):,} configured combinations, including factors, "
                "verification status, and source."
            ),
            "summary": (
                f"{len(results):,} solved cases / combinations with displacement, "
                "support-reaction, and solver-residual summaries."
            ),
            "displacements": (
                f"{len(results) * len(model.nodes):,} node-result rows across "
                f"{len(results):,} solved cases / combinations."
            ),
            "reactions": (
                f"{len(results) * len(model.supports):,} support-result rows across "
                f"{len(results):,} solved cases / combinations."
            ),
            "member_forces": (
                f"{len(results) * len(model.members):,} member-result records with "
                "local end actions and sampled min/max values for all six local "
                "force and moment components across every solved result."
            ),
            "envelopes": (
                f"{envelope_count:,} member, story, and support envelope records "
                f"from {combined_count:,} solved combinations."
            ),
            "diagrams": (
                f"Five diagrams for each of {len(results):,} solved cases / "
                f"combinations; {diagram_case_id or 'the first case'} appears first."
                if results and model.members
                else "Five diagrams per solved result, when cases and members are available."
            ),
        }
        rows = "".join(
            "<tr><td><b>{}</b></td><td>{}</td></tr>".format(
                escape(REPORT_SECTIONS[key]),
                escape(section_overviews[key]),
            )
            for key in sections
        )
        stale = model.results_stale
        freshness = (
            "<span style='color:#a21d24'><b>STALE — solve again before relying "
            "on these results.</b></span>"
            if stale
            else "<b>Current</b>"
        )
        combination_names = (
            ", ".join(escape(item.id) for item in definitions)
            if definitions
            else "No combination definitions configured."
        )
        return (
            f"<h2>{escape(model.project_name)} — report overview</h2>"
            f"<p><b>Result freshness:</b> {freshness}</p>"
            f"<p><b>Project model:</b> {len(model.nodes):,} nodes, "
            f"{len(model.members):,} members, {len(model.supports):,} supports, "
            f"{len(model.diaphragms):,} diaphragms.</p>"
            f"<p><b>Available results:</b> {len(results):,} solved cases / "
            f"combinations ({combined_count:,} combinations).</p>"
            f"<p><b>Report units:</b> {escape(unit_profile.unit('Length').symbol)}, "
            f"{escape(unit_profile.unit('Forces').symbol)}, "
            f"{escape(unit_profile.unit('Moment').symbol)}.</p>"
            f"<p><b>Configured combinations:</b> {combination_names}</p>"
            "<h3>Included sections</h3>"
            "<table border='1' cellspacing='0' cellpadding='6' width='100%'>"
            "<tr><th align='left'>Section</th><th align='left'>Included content</th></tr>"
            f"{rows}</table>"
            "<p>This overview reflects the current checkbox selections. The downloaded "
            "PDF will include the full rows and diagrams described above.</p>"
        )


class DetailedResultsReportDialog(QDialog):
    """Choose report sections and save them together as a PDF."""

    def __init__(
        self,
        model: StructuralModel,
        results: Mapping[str, ResultValue],
        combination_definitions: Sequence[CombinationDefinition],
        unit_profile: UnitProfile,
        *,
        current_case: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.model = model
        self.results = dict(results)
        self.combination_definitions = tuple(combination_definitions)
        self.unit_profile = unit_profile
        self._preview_pdf_path: Optional[Path] = None
        self.setWindowTitle("Detailed Results Report")
        self.resize(620, 680)

        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "Choose the report sections to include. Selected sections are "
                "combined into one downloadable PDF."
            )
        )

        self.section_checks: Dict[str, QCheckBox] = {}
        section_group = QGroupBox("Report sections")
        section_layout = QGridLayout(section_group)
        self.select_all_check = QCheckBox("Select all sections")
        self.select_all_check.setChecked(True)
        section_layout.addWidget(self.select_all_check, 0, 0, 1, 2)
        for index, (key, label) in enumerate(REPORT_SECTIONS.items(), start=1):
            check = QCheckBox(label)
            check.setChecked(True)
            self.section_checks[key] = check
            section_layout.addWidget(check, index, 0, 1, 2)
            check.toggled.connect(self._update_select_all)
            check.toggled.connect(self._invalidate_preview)
        self.select_all_check.toggled.connect(self._set_all_sections)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(section_group)
        layout.addWidget(scroll, 1)

        diagram_row = QHBoxLayout()
        diagram_row.addWidget(QLabel("Show first in diagrams:"))
        self.case_combo = QComboBox()
        self.case_combo.addItems(sorted(self.results))
        if current_case in self.results:
            self.case_combo.setCurrentText(current_case)
        self.case_combo.setToolTip(
            "All solved cases and combinations are included; this choice only "
            "sets which result's diagrams appear first."
        )
        self.case_combo.currentTextChanged.connect(self._invalidate_preview)
        diagram_row.addWidget(self.case_combo, 1)
        layout.addLayout(diagram_row)

        if not self.results or not self.model.members:
            self.section_checks["member_forces"].setToolTip(
                "Solved results and at least one member are required."
            )
        if not self.results or not self.model.members:
            self.case_combo.setEnabled(False)
            self.section_checks["diagrams"].setToolTip(
                "Solved results and at least one member are required for diagrams."
            )
        status_messages = [
            "Member-force tables and response diagrams cover every available "
            "solved case and combination; full reports may be large."
        ]
        if model.results_stale:
            status_messages.append(
                "Stale analysis results will be clearly marked in the report."
            )
        self.status_label = QLabel("\n".join(status_messages))
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.download_button = QPushButton("Download PDF...")
        self.download_button.setEnabled(bool(self.section_checks))
        self.close_button = QPushButton("Close")
        buttons.addWidget(self.download_button)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)
        self.preview_button = QPushButton("Preview PDF...")
        buttons.insertWidget(1, self.preview_button)
        self.download_button.clicked.connect(self._choose_destination)
        self.preview_button.clicked.connect(self._preview_report)
        self.close_button.clicked.connect(self.reject)

    def _set_all_sections(self, checked: bool) -> None:
        for check in self.section_checks.values():
            check.setChecked(checked)

    def _update_select_all(self, _checked: bool = False) -> None:
        checked = all(check.isChecked() for check in self.section_checks.values())
        self.select_all_check.blockSignals(True)
        self.select_all_check.setChecked(checked)
        self.select_all_check.blockSignals(False)
        available = any(check.isChecked() for check in self.section_checks.values())
        self.download_button.setEnabled(available)
        self.preview_button.setEnabled(available)

    def _invalidate_preview(self, *_args) -> None:
        self._preview_pdf_path = None

    def _preview_report(self) -> None:
        sections = self._selected_sections()
        if not sections:
            return
        try:
            preview_pdf_path = self._create_preview_pdf()
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            self.status_label.setText(f"Could not generate report preview: {error}")
            return
        preview = DetailedReportOverviewDialog(
            self.model,
            self.results,
            self.combination_definitions,
            sections,
            self.case_combo.currentText(),
            self.unit_profile,
            preview_pdf_path,
            parent=self,
        )
        QTimer.singleShot(0, preview._open_pdf_preview)
        if preview.exec() == QDialog.DialogCode.Accepted:
            self._choose_destination(preview_pdf_path)

    def _create_preview_pdf(self) -> Path:
        file_descriptor, filename = tempfile.mkstemp(
            prefix="petronas-results-preview-",
            suffix=".pdf",
        )
        os.close(file_descriptor)
        preview_path = Path(filename)
        try:
            self.write_report(preview_path)
        except (OSError, ValueError, TypeError, RuntimeError):
            try:
                preview_path.unlink()
            except OSError:
                pass
            raise
        self._preview_pdf_path = preview_path
        atexit.register(_remove_report_preview, str(preview_path))
        return preview_path

    def _choose_destination(self, preview_pdf_path: Optional[Path] = None) -> None:
        stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "-", self.model.project_name)
        stem = stem.strip(" .") or "structural-model"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Download detailed results report",
            f"{stem}-results-report.pdf",
            "PDF files (*.pdf)",
        )
        if not path:
            return
        destination = Path(path)
        if destination.suffix.lower() != ".pdf":
            destination = destination.with_suffix(".pdf")
        try:
            exact_preview = preview_pdf_path or self._preview_pdf_path
            if exact_preview is not None and exact_preview.is_file():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(exact_preview, destination)
            else:
                self.write_report(destination)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            self.status_label.setText(f"Report export failed: {error}")
            return
        self.status_label.setText(f"Report saved to {destination}")

    def write_report(self, destination: str | Path) -> Path:
        """Create a report at a known path; useful to callers and tests."""
        selected = self._selected_sections()
        if not selected:
            raise ValueError("select at least one report section")
        return generate_results_report(
            self.model,
            self.results,
            destination,
            sections=selected,
            combination_definitions=self.combination_definitions,
            diagram_case_id=self.case_combo.currentText(),
            unit_profile=self.unit_profile,
        )

    def _selected_sections(self) -> Tuple[str, ...]:
        return tuple(
            key for key, check in self.section_checks.items() if check.isChecked()
        )


def _remove_report_preview(filename: str) -> None:
    try:
        Path(filename).unlink()
    except FileNotFoundError:
        pass
    except PermissionError:
        # A PDF viewer can keep the temporary preview open until it exits.
        pass


class _EnvelopeTableModel(QAbstractTableModel):
    _HEADERS = (
        "Governing combination",
        "Entity",
        "Quantity",
        "Extreme",
        "Value",
        "Location",
    )

    def __init__(self, entity_label: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.entity_label = entity_label
        self._combination_id = ""
        self._responses: Mapping[ResponseKey, float] = {}
        self._keys: Tuple[ResponseKey, ...] = ()
        self._unit_profile = METRIC_PROFILE

    def set_responses(
        self,
        combination_id: str,
        responses: Mapping[ResponseKey, float],
        unit_profile: UnitProfile,
    ) -> None:
        self.beginResetModel()
        self._combination_id = combination_id
        self._responses = responses
        self._unit_profile = unit_profile
        self._keys = tuple(
            sorted(
                (key for key in responses if key.kind == self.entity_label.lower()),
                key=lambda key: (key.entity_id, key.quantity, key.location),
            )
        )
        self.endResetModel()

    def clear(self) -> None:
        self.set_responses("", {}, self._unit_profile)

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._keys) * 2

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._HEADERS)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if (
            not index.isValid()
            or role != Qt.ItemDataRole.DisplayRole
            or index.row() >= self.rowCount()
        ):
            return None
        key = self._keys[index.row() // 2]
        column = index.column()
        if column == 0:
            return self._combination_id
        if column == 1:
            return f"{self.entity_label} {key.entity_id}"
        if column == 2:
            if key.kind == "member":
                category = (
                    "Moment"
                    if key.quantity in {"torsion", "moment_y", "moment_z"}
                    else "Forces"
                )
                return f"{key.quantity} ({self._unit_profile.unit(category).symbol})"
            if key.kind == "story":
                return f"{key.quantity} (ratio)"
            return key.quantity
        if column == 3:
            return "Maximum" if index.row() % 2 == 0 else "Minimum"
        if column == 4:
            value = self._responses[key]
            if key.kind == "member":
                category = (
                    "Moment"
                    if key.quantity in {"torsion", "moment_y", "moment_z"}
                    else "Forces"
                )
                value = self._unit_profile.from_si(value, category)
            return f"{value:.6g}"
        if column == 5:
            return key.location or f"{key.kind} {key.entity_id}"
        return None

    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ):
        if (
            orientation == Qt.Orientation.Horizontal
            and role == Qt.ItemDataRole.DisplayRole
            and 0 <= section < len(self._HEADERS)
        ):
            return self._HEADERS[section]
        return None


def _selected_vectors(
    results: Mapping[str, ResultValue], case_id: str
) -> Tuple[np.ndarray, np.ndarray]:
    selected = results[case_id]
    if isinstance(selected, CombinedResult):
        return selected.displacements, selected.reactions
    case = selected.load_cases.get(case_id)
    if case is None:
        raise StructuralViewError(
            f"solver results do not contain load case {case_id!r}"
        )
    return case.displacements, case.reactions


def _build_result_figure(
    model: StructuralModel,
    results: Mapping[str, ResultValue],
    case_id: str,
    mode: str,
    member_force_diagram_cache: Optional[
        Mapping[str, MemberForceDiagramData]
    ] = None,
) -> Figure:
    if not model.members:
        raise StructuralViewError("the model has no members to display")
    _, reactions = _selected_vectors(results, case_id)
    if mode == "Reactions":
        figure, _ = plot_result_contour(
            model,
            reactions,
            result_type="reaction",
            case_id=case_id,
        )
        return figure

    recovery = (
        member_force_diagram_cache.get(case_id)
        if member_force_diagram_cache is not None
        else None
    )
    if recovery is None:
        recovery = recover_selected_member_forces(
            model,
            results,
            case_id,
            model.members,
            max_members=None,
        )
    if mode == "Axial":
        figure, _ = plot_axial_force(
            model,
            recovery,
            model.members,
            case_id=case_id,
        )
        return figure
    if mode in {"Shear", "Moment"}:
        quantity = "shear_y" if mode == "Shear" else "moment_y"
        figure, _ = plot_force_diagrams(
            model,
            recovery,
            model.members,
            quantity,
            case_id=case_id,
        )
        return figure
    raise ValueError(f"unsupported response diagram mode {mode!r}")


class ResultDiagramDialog(QDialog):
    """Display response diagrams separately from the 3D model and result tables."""

    def __init__(
        self,
        model: StructuralModel,
        results: Mapping[str, ResultValue],
        *,
        case_id: str = "",
        mode: str = "Reactions",
        member_force_diagram_cache: Optional[
            Mapping[str, MemberForceDiagramData]
        ] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        if mode not in _DIAGRAM_MODES:
            raise ValueError(f"unsupported response diagram mode {mode!r}")
        self.model = model
        self.results = dict(results)
        self.mode = mode
        self.member_force_diagram_cache = dict(
            member_force_diagram_cache or {}
        )
        self.plot_canvas: Optional[FigureCanvasQTAgg] = None
        self.setWindowTitle("Response diagrams")
        self.resize(1000, 720)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Case / combination:"))
        self.case_selector = QComboBox()
        self.case_selector.addItems(sorted(self.results))
        if case_id in self.results:
            self.case_selector.setCurrentText(case_id)
        controls.addWidget(self.case_selector)
        self.export_button = QPushButton("Export PNG...")
        controls.addWidget(self.export_button)
        controls.addStretch(1)

        self.status_label = QLabel()
        self.plot_container = QWidget()
        self.plot_layout = QVBoxLayout(self.plot_container)
        self.plot_layout.setContentsMargins(0, 0, 0, 0)
        self.button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.button_box.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addWidget(self.status_label)
        layout.addWidget(self.plot_container, 1)
        layout.addWidget(self.button_box)
        self.case_selector.currentTextChanged.connect(self._refresh_plot)
        self.export_button.clicked.connect(self._export_png)
        self._refresh_plot()

    def _refresh_plot(self, *_args) -> None:
        self._clear_plot()
        case_id = self.case_selector.currentText()
        if not case_id:
            self.status_label.setText("No solved cases are available.")
            return
        try:
            figure = _build_result_figure(
                self.model,
                self.results,
                case_id,
                self.mode,
                self.member_force_diagram_cache,
            )
        except (StructuralViewError, ValueError, RuntimeError) as error:
            self.status_label.setText(f"Diagram unavailable: {error}")
            return

        self.status_label.setText(f"{self.mode} — {case_id}")
        self.plot_canvas = FigureCanvasQTAgg(figure)
        self.plot_canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        toolbar = NavigationToolbar2QT(self.plot_canvas, self.plot_container)
        self.plot_layout.addWidget(toolbar)
        self.plot_layout.addWidget(self.plot_canvas, 1)
        self.plot_canvas.draw()

    def _clear_plot(self) -> None:
        if self.plot_canvas is not None:
            plt.close(self.plot_canvas.figure)
        self.plot_canvas = None
        while self.plot_layout.count():
            item = self.plot_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _export_png(self) -> None:
        if self.plot_canvas is None:
            self.status_label.setText("No diagram is available to export.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export response diagram", "", "PNG files (*.png)"
        )
        if not path:
            return
        try:
            self.plot_canvas.figure.savefig(path, dpi=150, bbox_inches="tight")
        except OSError as error:
            self.status_label.setText(f"Export failed: {error}")

    def closeEvent(self, event) -> None:
        self._clear_plot()
        super().closeEvent(event)

    def done(self, result: int) -> None:
        self._clear_plot()
        super().done(result)


class ResultsPanel(QWidget):
    """Show solver results and governing response envelopes."""

    solve_requested = Signal()
    reset_view_requested = Signal()
    display_changed = Signal()

    def __init__(
        self,
        model: StructuralModel,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.model = model
        self.unit_profile = METRIC_PROFILE
        self.results: Dict[str, ResultValue] = {}
        self.combination_definitions: Tuple[CombinationDefinition, ...] = ()
        self.case_selector = QComboBox()
        self.case_selector.setObjectName("LoadCaseField")
        self.case_selector.currentTextChanged.connect(self._refresh_selected)
        self.stale_banner = QLabel()
        self.stale_banner.setObjectName("StaleBanner")
        self.stale_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.displacement_table = QTableWidget(self)
        self.reaction_table = QTableWidget(self)
        for table in (self.displacement_table, self.reaction_table):
            table.setColumnCount(7)
            table.setAlternatingRowColors(True)
            table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            table.setSelectionBehavior(
                QAbstractItemView.SelectionBehavior.SelectRows
            )
            table.setWordWrap(False)
            table.verticalHeader().setVisible(False)
            table.verticalHeader().setDefaultSectionSize(28)
            table.horizontalHeader().setSectionResizeMode(
                0, QHeaderView.ResizeMode.ResizeToContents
            )
            for column in range(1, 7):
                table.horizontalHeader().setSectionResizeMode(
                    column, QHeaderView.ResizeMode.Stretch
                )
        self.plot_scale = 1.0
        self.result_mode = "Deflection"
        self.result_actions: Dict[str, QPushButton] = {}
        self.tabs = QTabWidget()
        self.member_envelope_table = QTableView(self)
        self.story_envelope_table = QTableView(self)
        self.member_envelope_model = _EnvelopeTableModel("Member", self)
        self.story_envelope_model = _EnvelopeTableModel("Story", self)
        for table, model in (
            (self.member_envelope_table, self.member_envelope_model),
            (self.story_envelope_table, self.story_envelope_model),
        ):
            table.setModel(model)
            table.setAlternatingRowColors(True)
            table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            table.setSelectionBehavior(
                QAbstractItemView.SelectionBehavior.SelectRows
            )
            table.setWordWrap(False)
            table.verticalHeader().setVisible(False)
            table.verticalHeader().setDefaultSectionSize(28)
            table.horizontalHeader().setSectionResizeMode(
                0, QHeaderView.ResizeMode.ResizeToContents
            )
            for column in range(1, 6):
                table.horizontalHeader().setSectionResizeMode(
                    column, QHeaderView.ResizeMode.Stretch
                )
        self.tabs.addTab(self.displacement_table, "DISPLACEMENTS")
        self.tabs.addTab(self.reaction_table, "REACTIONS")
        self.tabs.addTab(self.member_envelope_table, "MEMBER ENVELOPE")
        self.tabs.addTab(self.story_envelope_table, "STORY ENVELOPE")
        self._set_envelope_tabs_enabled(False)
        self.tabs.currentChanged.connect(self._refresh_active_envelope_table)

        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("Case / combination:"))
        toolbar.addWidget(self.case_selector, 1)
        export_button = QPushButton("Export")
        export_button.setToolTip("Export the selected results table")
        export_menu = QMenu(export_button)
        export_csv = export_menu.addAction("Current table as CSV")
        export_csv.triggered.connect(self._export_csv)
        export_button.setMenu(export_menu)
        toolbar.addWidget(export_button)

        scale_toolbar = QHBoxLayout()
        scale_toolbar.addWidget(QLabel("Deformed scale"))
        self.scale_slider = QSlider(Qt.Orientation.Horizontal)
        self.scale_slider.setRange(1, 1000)
        self.scale_slider.setValue(100)
        self.scale_slider.setMaximumWidth(150)
        self.scale_slider.valueChanged.connect(self._scale_changed)
        scale_toolbar.addWidget(self.scale_slider)
        scale_toolbar.addStretch(1)
        summary = QHBoxLayout()
        self.max_displacement = QLabel("Max displacement: —")
        self.max_reaction = QLabel("Max reaction: —")
        self.status_label = QLabel("Status: no results")
        for label in (self.max_displacement, self.max_reaction, self.status_label):
            summary.addWidget(label)
        summary.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self.stale_banner)
        layout.addLayout(toolbar)
        layout.addLayout(scale_toolbar)
        layout.addLayout(summary)
        layout.addWidget(self.tabs, 1)
        self.refresh_stale_state()

    def set_model(self, model: StructuralModel) -> None:
        self.model = model
        self.set_results({})

    def set_unit_profile(self, profile: UnitProfile) -> None:
        self.unit_profile = profile
        self._refresh_selected(self.case_selector.currentText())

    def set_combination_definitions(
        self, definitions: Sequence[CombinationDefinition]
    ) -> None:
        self.combination_definitions = tuple(definitions)

    def open_detailed_report(self) -> None:
        dialog = DetailedResultsReportDialog(
            self.model,
            self.results,
            self.combination_definitions,
            self.unit_profile,
            current_case=self.case_selector.currentText(),
            parent=self,
        )
        dialog.exec()

    def set_results(self, results: Mapping[str, ResultValue]) -> None:
        current = self.case_selector.currentText()
        self.results = dict(results)
        self.case_selector.blockSignals(True)
        self.case_selector.clear()
        self.case_selector.addItems(sorted(self.results))
        if current in self.results:
            self.case_selector.setCurrentText(current)
        self.case_selector.blockSignals(False)
        self._refresh_selected(self.case_selector.currentText())
        self.refresh_stale_state()

    def refresh_stale_state(self) -> None:
        stale = self.model.results_stale
        self.stale_banner.setText(
            "STALE — model or analysis settings changed; solve again before "
            "using these results."
            if stale
            else ""
        )
        set_style_state(self.stale_banner, "stale" if stale else "current")
        # The dashboard header owns the single visible stale indicator.
        self.stale_banner.setVisible(False)
        self._update_result_actions()

    def _update_result_actions(self) -> None:
        available = bool(self.results) and not self.model.results_stale
        for button in self.result_actions.values():
            button.setEnabled(available)

    def _select_result_mode(self, mode: str, *, emit: bool = True) -> None:
        self.result_mode = mode
        for label, button in self.result_actions.items():
            button.setChecked(label == mode)
        if emit:
            self.display_changed.emit()

    def _scale_changed(self, value: int) -> None:
        self.plot_scale = value / 100.0
        self.display_changed.emit()

    def _selected_vectors(self, case_id: str):
        return _selected_vectors(self.results, case_id)

    def _refresh_selected(self, case_id: str) -> None:
        self.refresh_stale_state()
        if not case_id or case_id not in self.results:
            self.displacement_table.clear()
            self.displacement_table.setRowCount(0)
            self.reaction_table.clear()
            self.reaction_table.setRowCount(0)
            self._clear_envelope_tables()
            self._set_envelope_tabs_enabled(False)
            self.max_displacement.setText("Max displacement: —")
            self.max_reaction.setText("Max reaction: —")
            self.status_label.setText("Status: no results")
            self.display_changed.emit()
            return
        displacements, reactions = self._selected_vectors(case_id)
        self._fill_displacements(displacements)
        self._fill_reactions(reactions)
        self._fill_envelope_tables(case_id)
        translational_displacements = displacements.reshape((-1, 6))[:, :3]
        translational_reactions = reactions.reshape((-1, 6))[:, :3]
        max_disp = (
            float(np.max(np.linalg.norm(translational_displacements, axis=1)))
            if translational_displacements.size
            else 0.0
        )
        max_reaction = (
            float(np.max(np.abs(translational_reactions)))
            if translational_reactions.size
            else 0.0
        )
        displayed_max_disp = self.unit_profile.from_si(max_disp, "Deflections")
        displayed_max_reaction = self.unit_profile.from_si(max_reaction, "Forces")
        self.max_displacement.setText(
            f"Max displacement: {displayed_max_disp:.6g} "
            f"{self.unit_profile.unit('Deflections').symbol}"
        )
        self.max_reaction.setText(
            f"Max reaction: {displayed_max_reaction:.6g} "
            f"{self.unit_profile.unit('Forces').symbol}"
        )
        self.status_label.setText(
            "Status: STALE" if self.model.results_stale else "Status: current"
        )
        self.display_changed.emit()

    def _clear_envelope_tables(self) -> None:
        self.member_envelope_model.clear()
        self.story_envelope_model.clear()

    def _set_envelope_tabs_enabled(self, enabled: bool) -> None:
        envelope_tables = (self.member_envelope_table, self.story_envelope_table)
        if not enabled and self.tabs.currentWidget() in envelope_tables:
            self.tabs.setCurrentWidget(self.displacement_table)
        for table in envelope_tables:
            self.tabs.setTabEnabled(self.tabs.indexOf(table), enabled)

    def _fill_envelope_tables(self, case_id: str) -> None:
        selected = self.results[case_id]
        if not isinstance(selected, CombinedResult):
            self._clear_envelope_tables()
            self._set_envelope_tabs_enabled(False)
            return
        self._set_envelope_tabs_enabled(True)
        self._refresh_active_envelope_table()

    def _refresh_active_envelope_table(self, _index: int = -1) -> None:
        case_id = self.case_selector.currentText()
        if not case_id or case_id not in self.results:
            return
        selected = self.results[case_id]
        if not isinstance(selected, CombinedResult):
            return
        active_table = self.tabs.currentWidget()
        if active_table is self.member_envelope_table and selected.member_responses:
            self.member_envelope_model.set_responses(
                case_id, selected.member_responses, self.unit_profile
            )
        elif active_table is self.story_envelope_table and selected.story_responses:
            self.story_envelope_model.set_responses(
                case_id, selected.story_responses, self.unit_profile
            )

    def _fill_displacements(self, values: np.ndarray) -> None:
        node_ids = sorted(self.model.nodes)
        expected = 6 * len(node_ids)
        if values.shape != (expected,):
            raise StructuralViewError(
                f"displacement result has {values.size} values; expected {expected}"
            )
        displacement_unit = self.unit_profile.unit("Deflections").symbol
        headers = (
            "Node",
            f"UX ({displacement_unit})",
            f"UY ({displacement_unit})",
            f"UZ ({displacement_unit})",
            "RX (rad)",
            "RY (rad)",
            "RZ (rad)",
        )
        self.displacement_table.setColumnCount(len(headers))
        self.displacement_table.setHorizontalHeaderLabels(headers)
        self.displacement_table.setRowCount(len(node_ids))
        for row, node_id in enumerate(node_ids):
            node_item = QTableWidgetItem(str(node_id))
            node_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.displacement_table.setItem(row, 0, node_item)
            for dof in range(6):
                value = float(values[row * 6 + dof])
                if dof < 3:
                    value = self.unit_profile.from_si(value, "Deflections")
                item = QTableWidgetItem(f"{value:.6g}")
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                self.displacement_table.setItem(row, dof + 1, item)
        self.displacement_table.resizeColumnsToContents()

    def _fill_reactions(self, values: np.ndarray) -> None:
        node_ids = sorted(self.model.nodes)
        expected = 6 * len(node_ids)
        if values.shape != (expected,):
            raise StructuralViewError(
                f"reaction result has {values.size} values; expected {expected}"
            )
        force_unit = self.unit_profile.unit("Forces").symbol
        moment_unit = self.unit_profile.unit("Moment").symbol
        headers = (
            "Support node",
            f"FX ({force_unit})",
            f"FY ({force_unit})",
            f"FZ ({force_unit})",
            f"MX ({moment_unit})",
            f"MY ({moment_unit})",
            f"MZ ({moment_unit})",
        )
        supports = sorted(self.model.supports)
        self.reaction_table.setColumnCount(len(headers))
        self.reaction_table.setHorizontalHeaderLabels(headers)
        self.reaction_table.setRowCount(len(supports))
        node_positions = {node_id: index for index, node_id in enumerate(node_ids)}
        for row, node_id in enumerate(supports):
            node_item = QTableWidgetItem(str(node_id))
            node_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.reaction_table.setItem(row, 0, node_item)
            start = node_positions[node_id] * 6
            for dof in range(6):
                category = "Forces" if dof < 3 else "Moment"
                displayed = self.unit_profile.from_si(
                    float(values[start + dof]), category
                )
                item = QTableWidgetItem(f"{displayed:.6g}")
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                self.reaction_table.setItem(row, dof + 1, item)
        self.reaction_table.resizeColumnsToContents()

    def _export_csv(self) -> None:
        table = self.tabs.currentWidget()
        if not isinstance(table, (QTableWidget, QTableView)):
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export results CSV", "", "CSV files (*.csv)"
        )
        if not path:
            return
        try:
            with Path(path).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                if isinstance(table, QTableWidget):
                    column_count = table.columnCount()
                    row_count = table.rowCount()
                    writer.writerow(
                        [
                            table.horizontalHeaderItem(column).text()
                            for column in range(column_count)
                        ]
                    )
                    for row in range(row_count):
                        writer.writerow(
                            [
                                table.item(row, column).text()
                                if table.item(row, column) is not None
                                else ""
                                for column in range(column_count)
                            ]
                        )
                else:
                    model = table.model()
                    column_count = model.columnCount()
                    row_count = model.rowCount()
                    writer.writerow(
                        [
                            model.headerData(
                                column, Qt.Orientation.Horizontal
                            )
                            for column in range(column_count)
                        ]
                    )
                    for row in range(row_count):
                        writer.writerow(
                            [
                                model.data(
                                    model.index(row, column),
                                    Qt.ItemDataRole.DisplayRole,
                                )
                                or ""
                                for column in range(column_count)
                            ]
                        )
        except OSError as error:
            self.status_label.setText(f"Status: export failed ({error})")


__all__ = [
    "DetailedReportOverviewDialog",
    "DetailedResultsReportDialog",
    "ResultDiagramDialog",
    "ResultsPanel",
]
