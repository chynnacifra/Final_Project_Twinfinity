"""PySide6 model editor and background analysis window.

The GUI is an adapter around ``core`` and ``loads``; no Qt dependency is
imported by the analysis engine.
"""

import csv
import json
import re
from pathlib import Path
from uuid import uuid4
from datetime import datetime
from typing import Callable, Dict, Iterable, Optional, Tuple

import numpy as np
from PySide6.QtCore import QSettings, QSize, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QCursor,
    QDesktopServices,
    QDoubleValidator,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QProgressDialog,
    QPushButton,
    QDockWidget,
    QMenu,
    QSizePolicy,
    QStyle,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTabBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QWhatsThis,
)
from PySide6.QtCore import Qt

from petronas_solver.core.checks import run_model_checks
from petronas_solver.core.elements import ElementError
from petronas_solver.core.io_csv import load_petronas_csv
from petronas_solver.core.model import (
    Diaphragm,
    Member,
    Node,
    Support,
    StructuralModel,
    load_model,
    save_model,
)
from petronas_solver.core.parallel import (
    MemberForceDiagramData,
    recover_member_force_diagram_data,
    recover_member_force_diagrams,
    recommended_worker_count,
)
from petronas_solver.core.result_archive import (
    SavedResults,
    load_results,
    model_fingerprint,
    read_results_id,
    results_path,
    save_results,
)
from petronas_solver.core.solver import (
    SolverAssemblyError,
    SolverError,
    SolverResult,
    solve,
)
from petronas_solver.core.unity_check import (
    MemberDesignInput,
    load_member_design_inputs,
    run_aisc_unity_checks,
    write_member_design_input_template,
)
from petronas_solver.gui.results_panel import ResultDiagramDialog, ResultsPanel
from petronas_solver.gui.unity_check_dialog import UnityCheckDialog
from petronas_solver.gui.envelope_results import prepare_combination_results
from petronas_solver.gui.viewer3d import Viewer3D
from petronas_solver.gui.load_animation import LoadAnimationController
from petronas_solver.gui.load_generator_dialogs import (
    GravityLoadDialog,
    LoadGeneratorReportDialog,
    SeismicLoadDialog,
    WindLoadDialog,
    gravity_calculation_sheet,
    gravity_report_tables,
    seismic_calculation_sheet,
    seismic_report_tables,
    wind_calculation_sheet,
    wind_report_tables,
)
from petronas_solver.gui.explorer_dialog import (
    ExplorerTableDialog,
    SupportEditorDialog,
)
from petronas_solver.gui.model_view_settings import ModelViewSettingsDialog
from petronas_solver.gui.recent import (
    RecentProjectsDialog,
    RecentProjectsError,
    RecentProjectsStore,
)
from petronas_solver.gui.exporters import (
    ExportOptionsDialog,
    ExportOutcome,
    ExportProgressDialog,
    ExportWorker,
    export_csv_model,
    export_csv_results,
    export_dxf,
    export_excel_model,
    export_excel_results,
    export_pdf_drawings,
)
from petronas_solver.gui.help import (
    AboutDialog,
    HelpContentsDialog,
    SampleProjectsDialog,
    create_help_menu,
    ribbon_tool_help,
)
from petronas_solver.gui.printing import PrintPreviewDialog
from petronas_solver.gui.unit_selection import (
    METRIC_PROFILE,
    UNIT_CHOICES,
    UnitProfile,
    UnitSelectionDialog,
    load_default_unit_profile,
    save_default_unit_profile,
)
from petronas_solver.gui.skybridge_lab import (
    MemberSelectionDialog,
    SkybridgeResultsDialog,
    SkybridgeStudyWorker,
)
from petronas_solver.gui.dashboard_widgets import (
    DashboardHeader,
    DashboardSurface,
    THEME_QSS,
    set_style_state,
    scroll_widget,
)
# GLASS EXPLORER.
from petronas_solver.gui.glass_explorer import (
    GLASS_EXPLORER_STYLESHEET,
    GLASS_PROPERTIES_STYLESHEET,
    ExplorerItemDelegate,
    GlassPanel,
    make_icon_chip,
)
from petronas_solver.theme import PALETTE, load_application_fonts
from petronas_solver.loads.combinations import (
    CombinationDefinition,
    CombinationError,
    CombinationTerm,
    CombinedResult,
    ResponseKey,
    combine_solver_results,
)
from petronas_solver.core.skybridge_lab import (
    build_scenarios,
    combination_load_vector,
    detect_bridge_members,
)
from petronas_solver.properties.libraries import (
    load_material,
    load_section,
    load_section_labels,
)
from petronas_solver.loads.wind import WindFloorRow


_BASIC_CASES = ("D", "SD", "L", "WindX", "WindY", "SeismicX", "SeismicY")
_COMBINATION_CASES = ("D", "SD", "L", "WX", "WY", "EX", "EY")
_GENERATOR_COMBINATION_ALIASES = {
    "gravity": {"D", "SD", "L"},
    "wind": {"WX", "WY"},
    "seismic": {"EX", "EY"},
}
_COMBINATION_CASE_CANDIDATES = {
    "D": (
        "DEAD - self-weight and floor DL",
        "DEAD - self-weight only",
        "Dead Load",
        "D",
    ),
    "SD": (
        "SUPER DEAD - floor finish, ceiling, services, partitions",
        "Super Dead Load",
        "SD",
    ),
    "L": ("LIVE - floor, roof, and skybridge", "Live Load", "L"),
    "WX": ("Wind X", "Wind Load +X", "WindX", "WX"),
    "WY": ("Wind Y", "Wind Load +Y", "WindY", "WY"),
    "EX": ("Seismic Load +X", "Seismic X", "SeismicX", "EX"),
    "EY": ("Seismic Load +Y", "Seismic Y", "SeismicY", "EY"),
}
_ILLUSTRATIVE_RESULT_STATUS = "Illustrative Results"
_PETRONAS_DEMO_MODEL = (
    Path(__file__).resolve().parents[1] / "data" / "models" / "petronas_demo.json"
)
_PETRONAS_DEMO_CASES = (
    "Dead Load",
    "SUPER DEAD - floor finish, ceiling, services, partitions",
    "Service Dead Load",
    "Wind Load +X",
    "Wind Load -X",
    "Wind Load +Y",
    "Wind Load -Y",
    "Live Load",
    "Seismic Load +X",
    "Seismic Load -X",
    "Seismic Load +Y",
    "Seismic Load -Y",
)
_BRIDGE_TYPE_PREFIX = "BRIDGE_"
_ROTATIONAL_RELEASE_DOFS = (4, 5)


def _store_load_vector(
    model: StructuralModel, case_name: str, vector: np.ndarray
) -> None:
    values = np.asarray(vector, dtype=float)
    expected = 6 * len(model.nodes)
    if values.shape != (expected,) or not np.all(np.isfinite(values)):
        raise ValueError(
            f"load vector for {case_name!r} must contain {expected} finite values"
        )
    nodal_loads = {}
    for position, node_id in enumerate(sorted(model.nodes)):
        components = values[6 * position : 6 * position + 6]
        if np.any(components != 0.0):
            nodal_loads[node_id] = tuple(float(value) for value in components)
    model.set_load_case(case_name, nodal_loads)


def _remove_duplicate_service_lumped_case(model: StructuralModel) -> bool:
    service_name = "Service Dead Load"
    duplicate_name = "Service Lumped Dead Load"
    if service_name not in model.load_cases or duplicate_name not in model.load_cases:
        return False
    service = np.asarray(model.get_load_case_vector(service_name), dtype=float)
    duplicate = np.asarray(model.get_load_case_vector(duplicate_name), dtype=float)
    if not np.array_equal(service, duplicate):
        return False
    model.remove_load_case(duplicate_name)
    return True


class SavedResultsWorker(QThread):
    def __init__(
        self,
        path: Path,
        model: StructuralModel,
        results_id: str,
        fingerprint: str,
        settings: tuple[bool, bool],
        definitions: Dict[str, CombinationDefinition],
        parent: QWidget,
    ) -> None:
        super().__init__(parent)
        self.path = path
        self.model = model
        self.results_id = results_id
        self.fingerprint = fingerprint
        self.initial_settings = settings
        self.initial_definitions = dict(definitions)
        self.pending_mode: Optional[str] = None
        self.results: Optional[SavedResults] = None
        self.error: Optional[str] = None

    def run(self) -> None:
        try:
            self.results = load_results(self.path, self.fingerprint)
        except Exception as error:
            self.error = str(error)


class SolveWorker(QThread):
    """Run the sparse solver off the UI thread and report progress/errors."""

    progress = Signal(int, str)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        model: StructuralModel,
        *,
        use_diaphragms: bool,
        use_skybridge_diaphragms: bool,
        precompute_force_diagrams: bool = True,
        combination_definitions: Optional[
            Dict[str, CombinationDefinition]
        ] = None,
        case_aliases: Optional[Dict[str, str]] = None,
        cache_results_on_success: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.model = model
        self.use_diaphragms = use_diaphragms
        self.use_skybridge_diaphragms = use_skybridge_diaphragms
        self.combination_definitions = dict(combination_definitions or {})
        self.case_aliases = dict(case_aliases or {})
        self.precompute_force_diagrams = precompute_force_diagrams
        self.cache_results_on_success = cache_results_on_success
        self.prepared_solver_result: Optional[SolverResult] = None
        self.combination_results: Dict[str, CombinedResult] = {}
        self.combination_errors: Tuple[str, ...] = ()
        self.envelope_warnings: Tuple[str, ...] = ()
        self.member_response_cache: Dict[str, Dict[ResponseKey, float]] = {}
        self.member_force_diagram_cache: Dict[str, MemberForceDiagramData] = {}

    def run(self) -> None:
        try:
            self.progress.emit(5, "Assembling structural stiffness...")
            disabled_floors = (
                () if self.use_skybridge_diaphragms else (41, 42)
            )
            result = solve(
                self.model,
                self.model.get_load_vectors(),
                use_diaphragms=self.use_diaphragms,
                disabled_diaphragm_floors=disabled_floors,
            )
            self.progress.emit(85, "Recovering member and story envelopes...")
            preparation = prepare_combination_results(
                self.model,
                result,
                self.combination_definitions,
                self.case_aliases,
                disabled_diaphragm_floors=disabled_floors,
            )
            if self.precompute_force_diagrams:
                displacement_cases = {
                    name: case.displacements
                    for name, case in result.load_cases.items()
                }
                displacement_cases.update(
                    {
                        name: combined.displacements
                        for name, combined in preparation.results.items()
                    }
                )
                worker_count = recommended_worker_count(
                    len(self.model.members),
                    len(displacement_cases),
                )
                self.progress.emit(
                    88,
                    (
                        f"Precomputing result diagrams on {worker_count} CPU "
                        f"process{'es' if worker_count != 1 else ''}..."
                    ),
                )
                self.member_force_diagram_cache = recover_member_force_diagrams(
                    self.model,
                    displacement_cases,
                    max_workers=worker_count,
                    progress_callback=lambda completed, total: self.progress.emit(
                        88 + int(11 * completed / total),
                        f"Precomputing result diagrams ({completed}/{total})...",
                    ),
                )
            self.prepared_solver_result = result
            self.combination_results = preparation.results
            self.combination_errors = preparation.combination_errors
            self.envelope_warnings = preparation.envelope_warnings
            self.member_response_cache = preparation.member_response_cache
            self.progress.emit(100, "Analysis completed.")
            self.succeeded.emit(result)
        except (
            ElementError,
            SolverAssemblyError,
            SolverError,
            ValueError,
            TypeError,
            RuntimeError,
            OSError,
        ) as error:
            self.failed.emit(f"{type(error).__name__}: {error}")


class CombinationDialog(QDialog):
    """Collect a user-entered, explicitly UNVERIFIED linear combination."""

    def __init__(
        self,
        solved_cases: Iterable[str],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add load combination")
        self.factor_inputs: Dict[str, QLineEdit] = {}
        self.direction_inputs: Dict[str, QComboBox] = {}
        form = QFormLayout(self)
        self.id_input = QLineEdit()
        self.name_input = QLineEdit()
        self.category_input = QComboBox()
        self.category_input.addItems(("LRFD", "ASD", "Serviceability"))
        form.addRow("Combination ID:", self.id_input)
        form.addRow("Name:", self.name_input)
        form.addRow("Category:", self.category_input)
        form.addRow(
            QLabel(
                "Enter only factors checked against the approved code source. "
                "Blank cases are omitted; no factors are assumed."
            )
        )
        for case in _COMBINATION_CASES:
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            factor = QLineEdit()
            factor.setPlaceholderText("factor")
            factor.setValidator(QDoubleValidator(0.0, 1.0e6, 8, factor))
            direction = QComboBox()
            direction.addItems(("+", "-"))
            row_layout.addWidget(factor)
            row_layout.addWidget(direction)
            form.addRow(f"{case} factor:", row)
            self.factor_inputs[case] = factor
            self.direction_inputs[case] = direction
        self.source_input = QLineEdit()
        self.source_input.setPlaceholderText("Optional source citation")
        form.addRow("Source:", self.source_input)
        self._solved_cases = set(solved_cases)
        self.message = QLabel()
        form.addRow(self.message)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.definition: Optional[CombinationDefinition] = None

    def _validate_and_accept(self) -> None:
        try:
            factors = {}
            for case, edit in self.factor_inputs.items():
                raw = edit.text().strip()
                if not raw:
                    continue
                if case not in self._solved_cases:
                    raise ValueError(
                        f"Case {case} has a factor but has not been added and solved."
                    )
                factor = float(raw)
                if factor < 0.0:
                    raise ValueError("Factors must be nonnegative; use +/- direction.")
                direction = 1 if self.direction_inputs[case].currentText() == "+" else -1
                factors[case] = CombinationTerm(factor, direction)
            if not factors:
                raise ValueError("Enter at least one basic-case factor.")
            source = self.source_input.text().strip()
            self.definition = CombinationDefinition(
                id=self.id_input.text().strip(),
                name=self.name_input.text().strip(),
                category=self.category_input.currentText(),
                factors=factors,
                status="VERIFIED" if source else "UNVERIFIED",
                source=source,
            )
        except (ValueError, TypeError) as error:
            self.message.setText(str(error))
            return
        self.accept()


class EditorWindow(QMainWindow):
    """Interactive model, load-case, solver, checks, and results interface."""

    def __init__(
        self,
        model: Optional[StructuralModel] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        load_application_fonts()
        self.setWindowTitle("Twinfinity")
        self.resize(1366, 768)
        self.setMinimumSize(1100, 680)
        self.setStyleSheet(THEME_QSS)
        self.model: Optional[StructuralModel] = None
        self.model_path: Optional[Path] = None
        self._unity_design_inputs: Dict[int, MemberDesignInput] = {}
        try:
            initial_units = load_default_unit_profile()
        except (KeyError, ValueError) as error:
            QMessageBox.warning(
                self,
                "Invalid Default Units",
                f"The saved default unit profile could not be loaded:\n{error}\n"
                "Standard Metric units will be used for this session.",
            )
            initial_units = METRIC_PROFILE
        self.display_units = initial_units
        self.input_units = initial_units
        self._saved_model_snapshot: Optional[dict[str, object]] = None
        self._recent_projects = RecentProjectsStore()
        self.solver_result: Optional[SolverResult] = None
        self._member_force_recovery_cache: Dict[
            str, MemberForceDiagramData
        ] = {}
        self._member_response_cache: Dict[str, Dict[ResponseKey, float]] = {}
        self.combination_definitions: Dict[str, CombinationDefinition] = {}
        self.combination_results: Dict[str, CombinedResult] = {}
        self._worker: Optional[SolveWorker] = None
        self._export_worker: Optional[ExportWorker] = None
        self._export_progress: Optional[ExportProgressDialog] = None
        self._has_completed_analysis = False
        self._saved_results_worker: Optional[SavedResultsWorker] = None
        self._archive_workers: set[SavedResultsWorker] = set()
        self._skybridge_worker: Optional[SkybridgeStudyWorker] = None
        self._skybridge_progress: Optional[QProgressDialog] = None
        self._skybridge_combination_name = ""
        self._skybridge_member_ids: Tuple[int, ...] = ()
        self._skybridge_display_model: Optional[StructuralModel] = None
        self._pending_viewport_result_mode: Optional[str] = None
        self._pending_load_animation: Optional[Tuple[str, str]] = None
        self._animation_kind_by_case: Dict[str, str] = {}
        self._animation_case_scope_by_case: Dict[str, Tuple[str, ...]] = {}
        self._animation_wind_pressure_by_case: Dict[
            str, Tuple[Tuple[WindFloorRow, ...], str]
        ] = {}
        self._animation_viewer_model_dirty = True
        self._pending_wind_pressure: Optional[
            Tuple[Tuple[WindFloorRow, ...], str]
        ] = None
        self._result_loading_dialog: Optional[QProgressDialog] = None
        self._bridge_connection_ends: Tuple[Tuple[int, bool], ...] = ()
        self._loading_controls = False
        self._pending_load_edits = False
        self._pending_section_edits = False
        self._displayed_load_case = ""
        self._reported_invalid_case_unit_profiles: set[str] = set()
        self._project_fields: Dict[str, QLineEdit] = {}
        self._explorer_items: Dict[str, QTreeWidgetItem] = {}
        self._undo_stack: list[dict[str, object]] = []
        self._redo_stack: list[dict[str, object]] = []
        self._restoring_history = False
        self._saved_views: Dict[str, Tuple[float, float]] = {}
        self._current_help_topic = "getting_started"

        self.stale_banner = QLabel()
        self.stale_banner.setObjectName("StaleBanner")
        self.stale_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.viewer = Viewer3D()
        self.animation_dialog = QDialog(self)
        self.animation_dialog.setWindowTitle("Animate Results")
        self.animation_dialog.setWindowModality(Qt.WindowModality.NonModal)
        self.animation_dialog.setModal(False)
        self.animation_dialog.resize(1000, 720)
        animation_dialog_layout = QVBoxLayout(self.animation_dialog)
        animation_dialog_layout.setContentsMargins(12, 12, 12, 12)
        animation_heading = QLabel("Load Animation")
        animation_heading.setObjectName("ExplorerHeading")
        animation_dialog_layout.addWidget(animation_heading)
        animation_choice_layout = QHBoxLayout()
        animation_choice_layout.addWidget(QLabel("Animate"))
        self.animation_case_selector = QComboBox(self.animation_dialog)
        self.animation_case_selector.setObjectName("AnimationCaseSelector")
        self.animation_case_selector.setMinimumWidth(280)
        self.animation_case_selector.setEnabled(False)
        self.animation_case_selector.currentIndexChanged.connect(
            self._animation_case_selection_changed
        )
        animation_choice_layout.addWidget(self.animation_case_selector, 1)
        animation_dialog_layout.addLayout(animation_choice_layout)
        self.animation_viewer = Viewer3D(parent=self.animation_dialog)
        self.animation_viewer.setMinimumSize(720, 420)
        animation_dialog_layout.addWidget(self.animation_viewer, 1)
        self.animation_controls = LoadAnimationController(
            self._update_load_animation_frame,
            self._animation_figure,
            self.animation_dialog,
        )
        animation_dialog_layout.addWidget(self.animation_controls)
        self.animation_dialog.finished.connect(
            lambda _result: self.animation_controls.pause()
        )
        self._viewport_fullscreen_state: Optional[dict[str, object]] = None
        self.global_axes_toggle = QCheckBox()
        self.global_axes_toggle.setChecked(False)
        self.global_axes_toggle.toggled.connect(self.viewer.set_axes_visible)
        self.results_panel: Optional[ResultsPanel] = None
        self.checks_output = QPlainTextEdit()
        self.checks_output.setReadOnly(True)
        self.diagnostics_output = QTextEdit()
        self.diagnostics_output.setReadOnly(True)
        self._diagnostic_lines: list[tuple[str, str, str]] = []
        self.viewer.display_warning.connect(
            lambda message: self._log_diagnostic("WARNING", message)
        )
        self.check_summary = QLabel("NOT RUN")
        self.section_table = QTableWidget()
        self.viewer.entity_selected.connect(self._display_selection)
        self.viewer.settings_requested.connect(self._open_model_view_settings)
        self.viewer.fullscreen_requested.connect(self._toggle_viewport_fullscreen)
        self._build_section_editor()
        self._build_load_editor()
        self._build_analysis_controls()
        self._build_window()
        self._connect_actions()
        if model is not None:
            self.set_model(model)
        self._update_stale_banner()

    def _build_section_editor(self) -> None:
        self.section_table.setColumnCount(3)
        self.section_table.setHorizontalHeaderLabels(
            ("Member type", "Section label", "Material label")
        )
        self.section_table.setEditTriggers(
            QTableWidget.EditTrigger.DoubleClicked
            | QTableWidget.EditTrigger.EditKeyPressed
        )
        self.section_note = QLabel(
            "Assign section and material by member type. These are trial "
            "properties, not member design."
        )
        section_layout = QVBoxLayout()
        section_layout.addWidget(self.section_note)
        section_layout.addWidget(self.section_table, 1)
        section_page = QWidget()
        section_page.setLayout(section_layout)
        self.section_page = section_page
        self.section_editor_dialog = QDialog(self)
        self.section_editor_dialog.setWindowTitle("Section and Material Assignments")
        self.section_editor_dialog.setModal(True)
        self.section_editor_dialog.resize(620, 480)
        dialog_layout = QVBoxLayout(self.section_editor_dialog)
        dialog_layout.addWidget(section_page, 1)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Apply
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.section_apply_button = buttons.button(
            QDialogButtonBox.StandardButton.Apply
        )
        self.section_apply_button.clicked.connect(
            self._apply_section_assignments_and_close
        )
        buttons.rejected.connect(self.section_editor_dialog.reject)
        self.section_editor_dialog.rejected.connect(
            self._discard_section_assignments
        )
        dialog_layout.addWidget(buttons)
        self.edit_tabs = QTabWidget()

    def _build_load_editor(self) -> None:
        # Compact, grouped load-entry controls keep the table as the primary editor.
        self.case_selector = QComboBox()
        self.case_selector.setObjectName("LoadCaseField")
        self.case_selector.setEditable(True)
        self.case_selector.addItems(_BASIC_CASES)
        self.node_input = QSpinBox()
        self.node_input.setRange(1, 2_147_483_647)
        self.force_inputs = [self._number_input() for _ in range(3)]
        self.moment_inputs = [self._number_input() for _ in range(3)]
        self.load_force_labels: list[QLabel] = []
        self.load_moment_labels: list[QLabel] = []
        self.load_table = QTableWidget()
        self.load_table.setColumnCount(7)
        self.load_table.setHorizontalHeaderLabels(
            self._load_table_headers()
        )
        self.load_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.load_table.setEditTriggers(
            QTableWidget.EditTrigger.DoubleClicked
            | QTableWidget.EditTrigger.EditKeyPressed
        )
        self.load_table.setAlternatingRowColors(True)
        self.load_table.horizontalHeader().setStretchLastSection(True)
        self.load_add_button = QPushButton("Add / update nodal load")
        self.load_remove_button = QPushButton("Remove selected row")
        self.load_apply_button = QPushButton("Apply load case")
        self.generate_gravity_button = QPushButton("Generate gravity floor loads")
        self.generate_wind_button = QPushButton("Generate NSCP-style wind loads")
        self.generate_seismic_button = QPushButton(
            "Generate NSCP-style seismic loads"
        )

        for field in [self.node_input, *self.force_inputs, *self.moment_inputs]:
            field.setMaximumWidth(110)
        form = QGridLayout()
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(4)
        form.addWidget(QLabel("Basic case:"), 0, 0)
        form.addWidget(self.case_selector, 0, 1)
        form.addWidget(QLabel("Node ID:"), 0, 2)
        form.addWidget(self.node_input, 0, 3)
        for column, (label, edit) in enumerate(
            zip(("FX (kN)", "FY (kN)", "FZ (kN)"), self.force_inputs)
        ):
            unit_label = QLabel(label)
            self.load_force_labels.append(unit_label)
            form.addWidget(unit_label, 1, column * 2)
            form.addWidget(edit, 1, column * 2 + 1)
        for column, (label, edit) in enumerate(
            zip(("MX (kN*m)", "MY (kN*m)", "MZ (kN*m)"), self.moment_inputs)
        ):
            unit_label = QLabel(label)
            self.load_moment_labels.append(unit_label)
            form.addWidget(unit_label, 2, column * 2)
            form.addWidget(edit, 2, column * 2 + 1)

        row_buttons = QHBoxLayout()
        row_buttons.addWidget(self.load_add_button)
        row_buttons.addWidget(self.load_remove_button)
        load_layout = QVBoxLayout()
        load_layout.setContentsMargins(8, 8, 8, 8)
        load_layout.addWidget(
            QLabel(
                "Enter equivalent nodal loads. Forces and moments are converted "
                "to N and N*m for the solver. The load generators create named "
                "basic cases and provide calculation tables for review."
            )
        )
        load_group = QGroupBox("Load case")
        load_group.setLayout(form)
        load_layout.addWidget(load_group)
        nodal_group = QGroupBox("Nodal load")
        nodal_layout = QVBoxLayout(nodal_group)
        nodal_layout.addLayout(row_buttons)
        load_layout.addWidget(nodal_group)
        table_group = QGroupBox("Load table")
        table_layout = QVBoxLayout(table_group)
        table_layout.addWidget(self.load_table, 1)
        table_group.setLayout(table_layout)
        load_layout.addWidget(table_group, 1)
        load_layout.addWidget(self.load_apply_button)
        self.demo_generators_dialog = QDialog(self)
        self.demo_generators_dialog.setWindowTitle("Load generators")
        self.demo_generators_dialog.setModal(True)
        demo_layout = QVBoxLayout(self.demo_generators_dialog)
        demo_layout.addWidget(
            QLabel(
                "Generate named gravity, wind, and seismic load cases. Review "
                "the calculation basis, assumptions, and applicability notes "
                "before using the results."
            )
        )
        for button in (
            self.generate_gravity_button,
            self.generate_wind_button,
            self.generate_seismic_button,
        ):
            button.setParent(self.demo_generators_dialog)
            demo_layout.addWidget(button)
        demo_close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        demo_close.rejected.connect(self.demo_generators_dialog.reject)
        demo_layout.addWidget(demo_close)
        load_page = QWidget()
        load_page.setLayout(load_layout)
        self.edit_tabs.addTab(load_page, "LOAD INPUTS")
        self.load_page = load_page

        self.load_table.itemSelectionChanged.connect(self._load_selected_row)
        self.load_table.itemChanged.connect(self._editor_table_edited)
        self.section_table.itemChanged.connect(self._editor_table_edited)
        self._update_load_unit_labels()
        self.case_selector.currentTextChanged.connect(
            self._load_case_selection_changed
        )

    def _load_case_unit_profile(self, case_name: str) -> UnitProfile:
        if self.model is None or case_name not in self.model.load_cases:
            return self.input_units
        units = self.model.load_case_unit_profiles.get(case_name)
        if units is None:
            return self.display_units
        try:
            return UnitProfile.from_mapping(units)
        except ValueError as error:
            if case_name not in self._reported_invalid_case_unit_profiles:
                self._reported_invalid_case_unit_profiles.add(case_name)
                self._show_error(
                    "Invalid Saved Load-Case Units",
                    f"The saved unit profile for load case {case_name!r} is "
                    f"invalid:\n{error}\nThe current display profile will be used.",
                )
            return self.display_units

    def _load_table_headers(
        self,
        profile: Optional[UnitProfile] = None,
    ) -> Tuple[str, ...]:
        profile = profile or self.display_units
        force_unit = profile.unit("Forces").symbol
        moment_unit = profile.unit("Moment").symbol
        return (
            "Node",
            f"FX ({force_unit})",
            f"FY ({force_unit})",
            f"FZ ({force_unit})",
            f"MX ({moment_unit})",
            f"MY ({moment_unit})",
            f"MZ ({moment_unit})",
        )

    def _update_load_unit_labels(self) -> None:
        force_unit = self.input_units.unit("Forces").symbol
        moment_unit = self.input_units.unit("Moment").symbol
        for label, component in zip(self.load_force_labels, "XYZ"):
            label.setText(f"F{component} ({force_unit})")
        for label, component in zip(self.load_moment_labels, "XYZ"):
            label.setText(f"M{component} ({moment_unit})")
        case_profile = self._load_case_unit_profile(
            self.case_selector.currentText()
        )
        self.load_table.setHorizontalHeaderLabels(
            self._load_table_headers(case_profile)
        )
        if hasattr(self, "load_workspace_table"):
            workspace_case = self.workspace_load_case.currentText()
            self.load_workspace_table.setHorizontalHeaderLabels(
                self._load_table_headers(
                    self._load_case_unit_profile(workspace_case)
                )
            )
        if hasattr(self, "load_workspace_summary"):
            self.load_workspace_summary.setText(
                "Equivalent nodal loads; forces in "
                f"{self.display_units.unit('Forces').symbol} and moments in "
                f"{self.display_units.unit('Moment').symbol}."
            )

    @staticmethod
    def _number_input() -> QDoubleSpinBox:
        field = QDoubleSpinBox()
        field.setRange(-1.0e9, 1.0e9)
        field.setDecimals(6)
        field.setSingleStep(1.0)
        return field

    def _build_analysis_controls(self) -> None:
        self.bridge_mode = QComboBox()
        self.bridge_mode.addItems(("Pinned", "Rigid"))
        self.bridge_help = QLabel(
            "Pinned releases local bending rotations (M2/M3) at bridge-to-tower "
            "connection ends; torsion remains unchanged."
        )
        self.diaphragm_toggle = QCheckBox(
            "Include rigid diaphragms on floors 41-42"
        )
        self.diaphragm_toggle.setChecked(False)
        self.use_diaphragms_toggle = QCheckBox(
            "Use generated floor diaphragms"
        )
        self.use_diaphragms_toggle.setChecked(True)
        self.diaphragm_help = QLabel(
            "The project tower geometry requires 25 nodes per floor to build "
            "each diaphragm. Disable for reduced/custom test models."
        )
        self.solve_button = QPushButton("SOLVE")
        self.solve_button.setProperty("buttonRole", "primary")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress_label = QLabel("Ready")
        self.add_combination_button = QPushButton("Add combination...")
        self.combination_list = QTableWidget(
            0, len(_COMBINATION_CASES) + 5
        )
        self.combination_list.setHorizontalHeaderLabels(
            (
                "ID",
                "Combination",
                "Category",
                *_COMBINATION_CASES,
                "Status",
                "Source",
            )
        )
        self.combination_list.verticalHeader().setVisible(False)
        self.combination_list.setAlternatingRowColors(True)
        self.combination_list.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        self.combination_list.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.combination_list.setMinimumHeight(190)
        header = self.combination_list.horizontalHeader()
        for column in range(self.combination_list.columnCount()):
            header.setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(
            self.combination_list.columnCount() - 1,
            QHeaderView.ResizeMode.Stretch,
        )
        self.checks_button = QPushButton("Run model checks")

        settings_group = QGroupBox("Analysis settings")
        settings_layout = QFormLayout(settings_group)
        settings_layout.addRow("Skybridge connection", self.bridge_mode)
        settings_layout.addRow(self.bridge_help)
        settings_layout.addRow(self.use_diaphragms_toggle)
        settings_layout.addRow(self.diaphragm_toggle)
        settings_layout.addRow(self.diaphragm_help)

        progress_group = QGroupBox("Solver progress")
        progress_layout = QVBoxLayout(progress_group)
        progress_layout.addWidget(self.progress)
        progress_layout.addWidget(self.progress_label)

        combinations_group = QGroupBox("Load combinations")
        combinations_layout = QVBoxLayout(combinations_group)
        combinations_note = QLabel(
            "Combinations are session settings, not part of model JSON. "
            "User-entered combinations are UNVERIFIED unless a source is provided."
        )
        combinations_note.setWordWrap(True)
        combinations_layout.addWidget(combinations_note)
        combinations_layout.addWidget(self.add_combination_button)
        combinations_layout.addWidget(self.combination_list)

        controls_layout = QVBoxLayout()
        controls_layout.addWidget(settings_group)
        controls_layout.addWidget(progress_group)
        controls_layout.addWidget(combinations_group, 1)
        controls_layout.addWidget(self.checks_button)
        controls_page = QWidget()
        controls_page.setLayout(controls_layout)
        self.edit_tabs.addTab(controls_page, "ANALYSIS")
        self.analysis_page = controls_page

    def _build_window(self) -> None:
        self.open_button = QPushButton("Open model...")
        self.open_csv_button = QPushButton("Open Petronas CSV...")
        self.save_button = QPushButton("Save")
        self.save_as_button = QPushButton("Save as...")
        self.undo_button = QPushButton("UNDO")
        self.redo_button = QPushButton("REDO")
        self.undo_button.setToolTip("Undo the last model edit (Ctrl+Z)")
        self.redo_button.setToolTip("Redo the last undone model edit (Ctrl+Y)")
        self.undo_button.setEnabled(False)
        self.redo_button.setEnabled(False)
        self.results_panel = ResultsPanel(
            self.model if self.model is not None else StructuralModel()
        )
        self.results_panel.set_combination_definitions(
            tuple(self.combination_definitions.values())
        )
        self.results_panel.set_unit_profile(self.display_units)
        self.results_panel.display_changed.connect(
            self._sync_viewport_result_overlay
        )
        self.results_panel.solve_requested.connect(self.start_solve)
        self.results_panel.reset_view_requested.connect(self.viewer.reset_view)

        self.inputs_toggle = QPushButton("Hide Properties")
        self.inputs_toggle.setToolTip("Collapse or restore the Properties panel (Ctrl+B)")
        self.inputs_toggle.setCheckable(True)
        self.inputs_toggle.toggled.connect(self._toggle_inputs)
        self.inputs_toggle.setChecked(False)
        self._input_shortcut = QShortcut(QKeySequence("Ctrl+B"), self)
        self._input_shortcut.activated.connect(
            lambda: self.inputs_toggle.setChecked(
                not self.inputs_toggle.isChecked()
            )
        )
        self.focus_button = QPushButton("Focus mode")
        self.focus_button.setCheckable(True)
        self.focus_button.setToolTip("Expand the 3D/results area; press Esc to exit")
        self.focus_button.toggled.connect(self._toggle_focus_mode)

        header = self._build_dashboard_header()
        self.dashboard_header = header
        left = self._build_input_column()
        center = self._build_center_column()
        right = self._build_explorer_column()
        ribbon = self._build_ribbon()
        self.command_ribbon = ribbon

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.addWidget(left)
        self.main_splitter.addWidget(center)
        self.main_splitter.addWidget(right)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setStretchFactor(2, 0)
        self.main_splitter.setCollapsible(0, True)
        self.main_splitter.setCollapsible(1, False)
        self.main_splitter.setCollapsible(2, True)
        self.main_splitter.setSizes(
            (220, max(1, self.width() - 450), 230)
        )

        central = DashboardSurface()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        layout.addWidget(header)
        layout.addWidget(ribbon)
        layout.addWidget(self.main_splitter, 1)
        self.setCentralWidget(central)

        self.checks_dock = QDockWidget("Warnings and diagnostics", self)
        self.checks_dock.setObjectName("ModelChecksDock")
        diagnostics_tabs = QTabWidget()
        diagnostics_tabs.addTab(self.checks_output, "Model checks")
        diagnostics_tabs.addTab(self.diagnostics_output, "Diagnostics")
        diagnostics_page = QWidget()
        diagnostics_layout = QVBoxLayout(diagnostics_page)
        diagnostics_layout.setContentsMargins(6, 4, 6, 4)
        diagnostics_layout.addWidget(self.check_summary)
        diagnostics_layout.addWidget(diagnostics_tabs)
        self.checks_dock.setWidget(diagnostics_page)
        self.checks_dock.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea)
        self.checks_dock.setMinimumHeight(120)
        self.checks_dock.setMaximumHeight(240)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.checks_dock)
        self.checks_dock.hide()
        self.diagnostics_toggle = QPushButton("Warnings")
        self.diagnostics_toggle.setToolTip("Show or hide warnings and diagnostics")
        self.diagnostics_toggle.clicked.connect(self._toggle_diagnostics)
        self.status_summary = QLabel()
        self.status_summary.setObjectName("StatusSummary")
        self.statusBar().addWidget(self.status_summary, 1)
        self.statusBar().addPermanentWidget(self.diagnostics_toggle)
        self._restore_layout_settings()

    def _build_ribbon(self) -> QWidget:
        container = QFrame()
        container.setObjectName("CommandRibbon")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(5, 2, 5, 2)
        layout.setSpacing(2)
        self.ribbon_tabs = QTabBar()
        self.ribbon_stack = QStackedWidget()
        self._ribbon_buttons_by_tab: Dict[str, list[QToolButton]] = {}
        pages = (
            ("FILE", (
                ("Project", (
                    ("Open", self.open_model_dialog),
                    ("Recent Projects", self._show_recent_projects_menu),
                    ("Import CSV", self.open_csv_dialog),
                    ("Save", self.save_current_model),
                    ("Save as", self.save_model_as_dialog),
                )),
                ("Edit history", (("Undo", self.undo), ("Redo", self.redo))),
                (
                    "Export",
                    (
                        ("Export", self._show_export_menu),
                        ("Print", self._open_print_dialog),
                    ),
                ),
                ("Help", (("Help", self._open_help_contents),)),
            )),
            ("HOME", (
                ("AISC Design", (
                    ("Unity Check", self._run_unity_check),
                    ("Import Design Inputs", self._import_unity_design_inputs),
                    ("Design Input Template", self._export_unity_design_template),
                )),
                ("Units", (
                    ("Unit Selection", self._open_unit_selection),
                )),
                ("Study", (
                    ("Skybridge Lab", self.start_skybridge_lab),
                )),
            )),
            ("MODIFY", (
                ("Properties", (
                    ("Sections", self._open_section_editor),
                    ("Boundary conditions", self._edit_supports),
                    ("Members", lambda: self._open_explorer_category("Members")),
                )),
                ("Load input", (
                    ("Edit loads", lambda: self._show_input_editor(self.load_page)),
                )),
            )),
            ("VIEW", (
                ("Window", (
                    ("View settings", self._open_model_view_settings),
                    ("Save view", self._save_camera_view),
                    ("Restore view", self._restore_camera_view),
                    ("Diagram view", self._open_diagram_view),
                )),
            )),
            ("ADVANCED", (
                ("Generators", (
                    ("Demo generators", self._open_demo_generators),
                    ("Animate Results", self._open_animation_dialog),
                )),
                ("Diagnostics", (
                    ("Model checks", self.refresh_model_checks),
                    ("Analysis limits", lambda: self._open_explorer_category("Analysis Limits")),
                )),
            )),
            ("RESULTS", (
                ("Reports", (
                    ("Detailed report", self._open_detailed_results_report),
                )),
            )),
        )
        for name, groups in pages:
            self.ribbon_tabs.addTab(name)
            page = QWidget()
            page_layout = QHBoxLayout(page)
            page_layout.setContentsMargins(2, 0, 2, 0)
            page_layout.setSpacing(3)
            self._ribbon_buttons_by_tab[name] = []
            for group_name, commands in groups:
                page_layout.addWidget(self._build_ribbon_group(name, group_name, commands))
            page_layout.addStretch(1)
            self.ribbon_stack.addWidget(page)
        self.ribbon_tabs.currentChanged.connect(self.ribbon_stack.setCurrentIndex)
        self.ribbon_tabs.setCurrentIndex(0)
        layout.addWidget(self.ribbon_tabs)
        layout.addWidget(self.ribbon_stack)
        return container

    def _build_ribbon_group(
        self,
        tab_name: str,
        title: str,
        commands: Tuple[Tuple[str, Callable[[], None]], ...],
    ) -> QWidget:
        group = QFrame()
        group.setObjectName("RibbonGroup")
        group_layout = QVBoxLayout(group)
        group_layout.setContentsMargins(5, 2, 5, 2)
        group_layout.setSpacing(2)
        command_layout = QHBoxLayout()
        command_layout.setContentsMargins(0, 0, 0, 0)
        command_layout.setSpacing(3)
        for label, callback in commands:
            button = QToolButton()
            display_label = {
                "Open": "Open",
                "Import CSV": "CSV In",
                "Save as": "Save As",
                "Boundary conditions": "Supports",
                "Members": "Members",
                "Edit loads": "Load Input",
                "View settings": "View Settings",
                "Diagram view": "Diagram View",
                "Analysis settings": "Analysis",
                "Demo generators": "Demo Generators",
            }.get(label, label)
            button.setText(display_label)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            button.setIconSize(QSize(22, 22))
            button.setMinimumSize(
                max(66, button.fontMetrics().horizontalAdvance(display_label) + 18),
                66,
            )
            button.setSizePolicy(
                QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding
            )
            button.setIcon(self._ribbon_icon(label))
            tool_help = ribbon_tool_help(label)
            button.setToolTip(tool_help.tooltip)
            button.setWhatsThis(tool_help.whats_this)
            button.setAccessibleName(label)
            if label == "Help":
                button.setMenu(
                    create_help_menu(self, self._help_menu_callbacks())
                )
                button.setPopupMode(
                    QToolButton.ToolButtonPopupMode.InstantPopup
                )
            else:
                button.clicked.connect(
                    lambda checked=False, action=callback, command=label: (
                        self._run_ribbon_action(command, action)
                    )
                )
            command_layout.addWidget(button)
            self._ribbon_buttons_by_tab[tab_name].append(button)
        caption = QLabel(title.upper())
        caption.setObjectName("RibbonGroupLabel")
        caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        group_layout.addLayout(command_layout)
        group_layout.addWidget(caption)
        return group

    def _ribbon_icon(self, label: str):
        ribbon_glyphs = {
            "Sections": "section-profile",
            "Boundary conditions": "support-symbol",
            "Members": "member-beam",
            "Edit loads": "load-arrows",
            "Import Design Inputs": "import-document",
            "Design Input Template": "input-template",
            "Detailed report": "report-document",
            "Restore view": "view-restore",
            "Skybridge Lab": "skybridge",
        }
        glyph = ribbon_glyphs.get(label)
        if glyph is not None:
            return make_icon_chip(glyph, 32, "item")
        icon_by_label = {
            "Open": QStyle.StandardPixmap.SP_DialogOpenButton,
            "Recent Projects": QStyle.StandardPixmap.SP_FileDialogListView,
            "Import CSV": QStyle.StandardPixmap.SP_DialogOpenButton,
            "Save": QStyle.StandardPixmap.SP_DialogSaveButton,
            "Save as": QStyle.StandardPixmap.SP_DialogSaveButton,
            "Undo": QStyle.StandardPixmap.SP_ArrowBack,
            "Redo": QStyle.StandardPixmap.SP_ArrowForward,
            "Export": QStyle.StandardPixmap.SP_DialogSaveButton,
            "Print": QStyle.StandardPixmap.SP_FileDialogDetailedView,
            "Help": QStyle.StandardPixmap.SP_MessageBoxInformation,
            "Unity Check": QStyle.StandardPixmap.SP_DialogApplyButton,
            "Unit Selection": QStyle.StandardPixmap.SP_FileDialogDetailedView,
            "Reset view": QStyle.StandardPixmap.SP_BrowserReload,
            "3D View": QStyle.StandardPixmap.SP_ComputerIcon,
            "View settings": QStyle.StandardPixmap.SP_FileDialogContentsView,
            "Save view": QStyle.StandardPixmap.SP_DialogSaveButton,
            "Diagram view": QStyle.StandardPixmap.SP_FileDialogDetailedView,
            "Demo generators": QStyle.StandardPixmap.SP_DialogApplyButton,
            "Animate Results": QStyle.StandardPixmap.SP_MediaPlay,
            "Analysis settings": QStyle.StandardPixmap.SP_FileDialogDetailedView,
            "Skybridge joints": QStyle.StandardPixmap.SP_DirLinkIcon,
            "Diaphragm settings": QStyle.StandardPixmap.SP_DialogApplyButton,
            "Model checks": QStyle.StandardPixmap.SP_MessageBoxWarning,
            "Warnings": QStyle.StandardPixmap.SP_MessageBoxWarning,
            "Analysis limits": QStyle.StandardPixmap.SP_MessageBoxInformation,
            "Add combination": QStyle.StandardPixmap.SP_FileDialogNewFolder,
        }
        pixmap = icon_by_label.get(label, QStyle.StandardPixmap.SP_FileIcon)
        return self.style().standardIcon(pixmap)

    def _open_unit_selection(self) -> None:
        dialog = UnitSelectionDialog(self.input_units, self)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.profile is None:
            return
        if not self._resolve_pending_editor_changes("change units"):
            return
        profile = dialog.profile
        if dialog.set_as_default:
            try:
                save_default_unit_profile(profile)
            except OSError as error:
                self._show_error("Could Not Save Default Units", str(error))
                return

        self._apply_unit_profile(profile, dialog.convert_existing)

    def _apply_unit_profile(
        self,
        profile: UnitProfile,
        convert_existing: bool,
    ) -> None:
        previous_display_units = self.display_units
        previous_input_units = self.input_units
        fields = (
            (self.force_inputs, "Forces"),
            (self.moment_inputs, "Moment"),
        )
        field_values = [
            (field, field.value(), category)
            for category_fields, category in fields
            for field in category_fields
        ]
        if self.model is not None:
            if not self.model.display_unit_profile:
                self.model.set_display_unit_profile(
                    dict(previous_display_units.units)
                )
            for case_name in self.model.load_cases:
                if case_name not in self.model.load_case_unit_profiles:
                    self.model.set_load_case_unit_profile(
                        case_name,
                        dict(previous_display_units.units),
                    )
        self.input_units = profile
        if convert_existing:
            self.display_units = profile
            if self.model is not None:
                self.model.set_display_unit_profile(dict(profile.units))
                for case_name in self.model.load_cases:
                    self.model.set_load_case_unit_profile(
                        case_name,
                        dict(profile.units),
                    )
        for field, value, category in field_values:
            si_value = previous_input_units.to_si(value, category)
            field.setValue(profile.from_si(si_value, category))
        self._update_load_unit_labels()
        if self.results_panel is not None:
            self.results_panel.set_unit_profile(self.display_units)
        if self.model is not None:
            self._populate_load_table(self.case_selector.currentText())
            self._refresh_dashboard_info()
            self.statusBar().showMessage(
                "Unit display settings updated. Save the project to preserve them.",
                8000,
            )

    def _update_ribbon_availability(self) -> None:
        has_model = self.model is not None
        editing = self._worker is None and self._export_worker is None
        solved = (
            has_model
            and self.solver_result is not None
            and not self.model.results_stale
        )
        for button in self._ribbon_buttons_by_tab.get("FILE", ()):
            label = button.accessibleName()
            if label in {"Save", "Save as", "Export", "Print"}:
                button.setEnabled(has_model and editing)
            elif label == "Help":
                button.setEnabled(True)
            elif label == "Undo":
                button.setEnabled(editing and bool(self._undo_stack))
            elif label == "Redo":
                button.setEnabled(editing and bool(self._redo_stack))
            else:
                button.setEnabled(editing)
        for tab_name in ("RESULTS", "MODIFY", "ADVANCED"):
            for button in self._ribbon_buttons_by_tab.get(tab_name, ()):
                        if (
                            tab_name == "ADVANCED"
                            and button.accessibleName() == "Animate Results"
                        ):
                            button.setEnabled(
                                has_model
                                and (
                                    editing
                                    or self._pending_load_animation is not None
                                )
                            )
                        else:
                            button.setEnabled(has_model and editing)
        for button in self._ribbon_buttons_by_tab.get("HOME", ()):
            label = button.accessibleName()
            if label == "Skybridge Lab":
                study_running = (
                    self._skybridge_worker is not None
                    and self._skybridge_worker.isRunning()
                )
                button.setEnabled(
                    has_model
                    and bool(self.model.load_cases)
                    and editing
                    and not study_running
                )
            elif label in {
                "Unity Check",
                "Import Design Inputs",
                "Design Input Template",
            }:
                button.setEnabled(has_model and editing)
        for button in self._ribbon_buttons_by_tab.get("VIEW", ()):
            button.setEnabled(
                solved if button.accessibleName() == "Diagram view" else has_model
            )
        for button in getattr(self, "viewport_result_buttons", ()):
            button.setEnabled(has_model and bool(self.model.members))
            button.setChecked(
                solved
                and self.results_panel is not None
                and self.results_panel.result_mode
                == self._viewport_result_modes.get(button.text())
            )
            if solved:
                button.setToolTip(f"Show {button.text().lower()} analysis results")
            elif self._worker is not None:
                button.setToolTip(
                    "Analysis is running; click to show this result when it finishes."
                )
            elif has_model and not self.model.load_cases:
                button.setToolTip(
                    "Add and apply a load case before analysis results can be shown."
                )
            else:
                button.setToolTip(
                    f"Run the analysis and show {button.text().lower()} results."
                )

    def _show_export_menu(self) -> None:
        if self.model is None:
            return
        menu = QMenu(self)
        excel_model_action = menu.addAction("Excel model data...")
        excel_results_action = menu.addAction("Excel analysis results...")
        csv_model_action = menu.addAction("CSV model data...")
        csv_results_action = menu.addAction("CSV analysis results...")
        dxf_action = menu.addAction("DXF drawings...")
        pdf_action = menu.addAction("PDF drawings...")
        menu.addSeparator()
        image_action = menu.addAction("Image capture...")
        report_action = menu.addAction("Calculation report PDF...")
        for action in (
            excel_model_action,
            csv_model_action,
            dxf_action,
            pdf_action,
            image_action,
            report_action,
        ):
            action.setEnabled(self._worker is None and self._export_worker is None)
        results_available = self._has_completed_analysis
        for action in (excel_results_action, csv_results_action):
            action.setEnabled(
                results_available
                and self._worker is None
                and self._export_worker is None
            )
            if not results_available:
                action.setToolTip("Run an analysis before exporting results.")

        excel_model_action.triggered.connect(
            lambda checked=False: self._open_export_dialog("excel_model")
        )
        excel_results_action.triggered.connect(
            lambda checked=False: self._open_export_dialog("excel_results")
        )
        csv_model_action.triggered.connect(
            lambda checked=False: self._open_export_dialog("csv_model")
        )
        csv_results_action.triggered.connect(
            lambda checked=False: self._open_export_dialog("csv_results")
        )
        dxf_action.triggered.connect(
            lambda checked=False: self._open_export_dialog("dxf")
        )
        pdf_action.triggered.connect(
            lambda checked=False: self._open_export_dialog("pdf")
        )
        image_action.triggered.connect(lambda checked=False: self._capture_view())
        report_action.triggered.connect(
            lambda checked=False: self._export_calculation_report()
        )
        menu.exec(QCursor.pos())

    def _open_export_dialog(self, kind: str) -> None:
        if self.model is None:
            self._show_error("No model", "Open a model before exporting.")
            return
        if self._worker is not None or self._export_worker is not None:
            return

        result_kinds = {"excel_results", "csv_results"}
        results_current = (
            self.solver_result is not None
            and not self.model.results_stale
        )
        if kind in result_kinds and not results_current:
            self._show_error(
                "Analysis results are stale",
                "The model or analysis settings changed after the last run. "
                "Run the analysis again before exporting results.",
            )
            return

        result_cases = ()
        if results_current and self.solver_result is not None:
            result_cases = tuple(
                dict.fromkeys(
                    (
                        *self.solver_result.load_cases.keys(),
                        *self.combination_results.keys(),
                    )
                )
            )
        dialog = ExportOptionsDialog(
            kind,
            self.model.project_name,
            result_cases=result_cases,
            parent=self,
        )
        if kind == "pdf" and self._has_completed_analysis and not results_current:
            dialog.warning_label.setText(
                "The model changed after its last analysis. Plans, elevations, "
                "and the 3D view can still be exported; rerun analysis to enable "
                "the deformed shape."
            )
        elif kind == "pdf" and not self._has_completed_analysis:
            dialog.warning_label.setText(
                "Run an analysis to enable deformed-shape exports. "
                "Geometry drawings can be exported now."
            )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        options = dialog.export_options
        model = self.model
        solver_result = self.solver_result
        combinations = dict(self.combination_results)
        writers = {
            "excel_model": lambda progress: export_excel_model(
                model, options, progress
            ),
            "excel_results": lambda progress: export_excel_results(
                model, solver_result, combinations, options, progress
            ),
            "csv_model": lambda progress: export_csv_model(
                model, options, progress
            ),
            "csv_results": lambda progress: export_csv_results(
                model, solver_result, combinations, options, progress
            ),
            "dxf": lambda progress: export_dxf(model, options, progress),
            "pdf": lambda progress: export_pdf_drawings(
                model, solver_result, combinations, options, progress
            ),
        }
        task = writers.get(kind)
        if task is None:
            self._show_error("Export unavailable", f"Unsupported export type: {kind}")
            return

        self._export_progress = ExportProgressDialog(
            f"Exporting {kind.replace('_', ' ')}", self
        )
        self._export_worker = ExportWorker(task, self)
        self._export_worker.progress.connect(self._export_progress.set_status)
        self._export_worker.succeeded.connect(self._export_succeeded)
        self._export_worker.failed.connect(self._export_failed)
        self._export_worker.finished.connect(self._export_finished)
        self._set_editing_enabled(False)
        self._update_ribbon_availability()
        self._export_progress.show()
        self._export_worker.start()

    def _export_succeeded(self, outcome: ExportOutcome) -> None:
        progress = self._export_progress
        if progress is not None:
            progress.set_status("Export completed.")
            progress.mark_finished()
            progress.accept()

        files = "\n".join(str(path) for path in outcome.files)
        message = f"Exported file(s):\n{files}"
        if outcome.warnings:
            message += "\n\nWarnings:\n" + "\n".join(outcome.warnings)
        box = QMessageBox(
            QMessageBox.Icon.Information,
            "Export complete",
            message + "\n\nWould you like to open an output location?",
            QMessageBox.StandardButton.NoButton,
            self,
        )
        open_file_button = None
        if len(outcome.files) == 1:
            open_file_button = box.addButton(
                "Open File", QMessageBox.ButtonRole.ActionRole
            )
        open_folder_button = box.addButton(
            "Open Folder", QMessageBox.ButtonRole.ActionRole
        )
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        clicked = box.clickedButton()
        if clicked is open_file_button and outcome.files:
            self._open_export_location(outcome.files[0])
        elif clicked is open_folder_button and outcome.files:
            self._open_export_location(outcome.files[0].parent)
        self.statusBar().showMessage(
            f"Exported {len(outcome.files)} file(s).", 8000
        )

    def _export_failed(self, message: str) -> None:
        progress = self._export_progress
        if progress is not None:
            progress.set_status("Export failed.")
            progress.mark_finished()
            progress.accept()
        self._show_error("Export failed", message)

    def _export_finished(self) -> None:
        self._export_worker = None
        progress = self._export_progress
        self._export_progress = None
        if progress is not None:
            progress.close()
            progress.deleteLater()
        self._set_editing_enabled(self._worker is None)
        self._update_ribbon_availability()

    def _open_export_location(self, path: Path) -> None:
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self._show_error(
                "Could not open export location",
                f"The system could not open {path}.",
            )

    def _open_print_dialog(self) -> None:
        if self.model is None:
            self._show_error("No model", "Open a model before printing.")
            return
        if self._worker is not None or self._export_worker is not None:
            self._show_error(
                "Task in progress",
                "Wait for the current analysis or export to finish before printing.",
            )
            return
        current_results = (
            self.solver_result is not None
            and not self.model.results_stale
        )
        dialog = PrintPreviewDialog(
            self.model,
            self.solver_result,
            self.combination_results,
            (
                self.results_panel.results
                if self.results_panel is not None
                else {}
            ),
            self._member_force_recovery_cache,
            has_current_results=current_results,
            last_analysis_is_stale=(
                self._has_completed_analysis and not current_results
            ),
            parent=self,
        )
        if self.results_panel is not None:
            selected_case = self.results_panel.case_selector.currentText()
            case_index = dialog.case_combo.findText(selected_case)
            if case_index >= 0:
                dialog.case_combo.setCurrentIndex(case_index)
        dialog.exec()

    def _show_recent_projects_menu(self) -> None:
        menu = QMenu(self)
        try:
            projects = self._recent_projects.projects()
        except RecentProjectsError as error:
            self._show_error("Could not read recent projects", str(error))
            return

        if not projects:
            empty_action = menu.addAction("No recent projects")
            empty_action.setEnabled(False)
        for project in projects:
            missing = not project.path.is_file()
            label = (
                f"{project.name} - {project.path.parent} - "
                f"Last opened/saved "
                f"{project.last_activity.astimezone().strftime('%Y-%m-%d %H:%M')}"
            )
            if project.pinned:
                label = "Pinned | " + label
            if missing:
                label += " - Missing"
            project_menu = menu.addMenu(label)
            open_action = project_menu.addAction("Open")
            open_action.triggered.connect(
                lambda checked=False, path=project.path: self._open_recent_project(
                    path
                )
            )
            pin_action = project_menu.addAction(
                "Unpin" if project.pinned else "Pin"
            )
            pin_action.triggered.connect(
                lambda checked=False, path=project.path, pinned=not project.pinned:
                self._set_recent_project_pinned(path, pinned)
            )
            remove_action = project_menu.addAction("Remove from Recent Projects")
            remove_action.triggered.connect(
                lambda checked=False, path=project.path: self._remove_recent_project(
                    path
                )
            )
            folder_action = project_menu.addAction("Open Containing Folder")
            folder_action.triggered.connect(
                lambda checked=False, path=project.path:
                self._open_recent_project_folder(path)
            )

        menu.addSeparator()
        more_action = menu.addAction("More...")
        more_action.triggered.connect(self._show_recent_projects_dialog)
        clear_action = menu.addAction("Clear List...")
        clear_action.triggered.connect(self._clear_recent_projects)
        menu.exec(QCursor.pos())

    def _show_recent_projects_dialog(self, _checked: bool = False) -> None:
        dialog = RecentProjectsDialog(
            self._recent_projects,
            self._open_recent_project,
            self._open_recent_project_folder,
            self,
        )
        dialog.exec()

    def _set_recent_project_pinned(self, path: Path, pinned: bool) -> None:
        try:
            self._recent_projects.set_pinned(path, pinned)
        except RecentProjectsError as error:
            self._show_error("Could not update recent projects", str(error))

    def _remove_recent_project(self, path: Path) -> None:
        try:
            self._recent_projects.remove(path)
        except RecentProjectsError as error:
            self._show_error("Could not update recent projects", str(error))

    def _clear_recent_projects(self, _checked: bool = False) -> None:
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
            self._recent_projects.clear()
        except RecentProjectsError as error:
            self._show_error("Could not clear recent projects", str(error))

    def _open_recent_project(self, path: Path) -> bool:
        if not path.is_file():
            self._offer_remove_missing_project(path)
            return False
        return self.open_model(path)

    def _open_recent_project_folder(self, path: Path) -> None:
        if not path.is_file() and not self._offer_remove_missing_project(path):
            return
        folder = path.parent
        if not folder.is_dir():
            self._show_error(
                "Project Folder Missing",
                f"The containing folder is unavailable:\n{folder}",
            )
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            self._show_error(
                "Could Not Open Folder", f"Could not open the project folder:\n{folder}"
            )

    def _offer_remove_missing_project(self, path: Path) -> bool:
        box = QMessageBox(self)
        box.setWindowTitle("Project File Missing")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(f"The recent project file could not be found:\n{path}")
        remove_button = box.addButton(
            "Remove from Recent Projects",
            QMessageBox.ButtonRole.DestructiveRole,
        )
        cancel_button = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel_button)
        box.exec()
        if box.clickedButton() is remove_button:
            self._remove_recent_project(path)
            return True
        return False

    def _record_recent_project(self, path: Path) -> None:
        if self.model is None:
            return
        try:
            self._recent_projects.record(path, self.model.project_name)
        except RecentProjectsError as error:
            self._show_error("Could not update recent projects", str(error))

    def _export_csv_schedule(self) -> None:
        if self.model is None:
            self._show_error("No model", "Open a model before exporting a schedule.")
            return
        categories = (
            "Project Grid",
            "Nodes",
            "Members",
            "Supports",
            "Materials",
            "Section Sets",
            "Member Groups",
            "Load Cases",
            "Nodal Loads",
            "Diaphragms",
            "Results",
        )
        category, accepted = QInputDialog.getItem(
            self, "Export CSV schedule", "Schedule:", categories, 0, False
        )
        if accepted and category:
            self._open_explorer_category(category)

    def _export_calculation_report(self) -> None:
        if self.model is None:
            self._show_error("No model", "Open a model before exporting a report.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export calculation report",
            f"{self.model.project_name or 'petronas'}-calculation-report.pdf",
            "PDF files (*.pdf)",
        )
        if not path:
            return
        destination = Path(path)
        if destination.suffix.lower() != ".pdf":
            destination = destination.with_suffix(".pdf")
        try:
            from petronas_solver.outputs.calc_report_pdf import (
                CalculationReportRun,
                generate_calculation_report,
            )

            run = CalculationReportRun(solver_result=self.solver_result)
            generate_calculation_report(self.model, destination, run)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            self._show_error("Calculation report failed", str(error))
            return
        self.statusBar().showMessage(f"Calculation report saved to {destination}", 8000)

    def _open_detailed_results_report(self) -> None:
        if self.model is None or self.results_panel is None:
            self._show_error(
                "No model",
                "Open a model before creating a detailed results report.",
            )
            return
        self.results_panel.open_detailed_report()

    def _show_workspace_tab(self, index: int) -> None:
        self.dashboard_tabs.setCurrentIndex(index)

    def _workspace_tab_index(self, label: str) -> int:
        return next(
            (
                index
                for index in range(self.dashboard_tabs.count())
                if self.dashboard_tabs.tabText(index) == label
            ),
            -1,
        )

    def _open_section_editor(self) -> None:
        if self.model is None:
            self._show_error("No model", "Open a model before assigning sections.")
            return
        if not self._resolve_pending_editor_changes("open the section editor"):
            return
        self._populate_section_table()
        self.section_editor_dialog.exec()

    def _apply_section_assignments_and_close(self) -> None:
        if self.apply_sections_by_type():
            self.section_editor_dialog.accept()

    def _discard_section_assignments(self) -> None:
        if self._pending_section_edits:
            self._pending_section_edits = False
            self._populate_section_table()

    def _focus_analysis_settings(self) -> None:
        self._show_input_editor(self.analysis_page)

    def _show_viewer_controls(self) -> None:
        self._show_workspace_tab(0)
        self.viewer.nodes_toggle.setFocus()

    def _toggle_global_axes(self) -> None:
        self.global_axes_toggle.setChecked(not self.global_axes_toggle.isChecked())

    def _open_model_view_settings(self) -> None:
        dialog = ModelViewSettingsDialog(
            self.viewer.capture_display_settings(),
            self._apply_model_view_settings,
            self,
            self._save_default_model_view_settings,
        )
        dialog.exec()

    def _save_default_model_view_settings(
        self, settings: Dict[str, object]
    ) -> None:
        QSettings("Petronas", "StructuralSolver").setValue(
            "view/modelViewSettings", json.dumps(settings)
        )
        self.statusBar().showMessage("Model view settings saved as default.", 6000)

    def _apply_default_model_view_settings(self) -> None:
        raw = QSettings("Petronas", "StructuralSolver").value(
            "view/modelViewSettings"
        )
        if not raw:
            return
        try:
            saved = json.loads(str(raw))
        except json.JSONDecodeError as error:
            self._log_diagnostic(
                "WARNING", f"Saved model-view defaults could not be read: {error}"
            )
            return
        if not isinstance(saved, dict):
            self._log_diagnostic(
                "WARNING", "Saved model-view defaults are not a settings object."
            )
            return

        current = self.viewer.capture_display_settings()
        settings = dict(current)
        boolean_keys = (
            "members_visible",
            "wireframe_visible",
            "rendered_visible",
            "hide_member_labels_when_zoomed_out",
            "show_member_legend",
            "nodes",
            "node_labels",
            "supports",
            "section_preview",
            "loads",
            "load_labels",
        )
        for key in boolean_keys:
            if isinstance(saved.get(key), bool):
                settings[key] = saved[key]
        for key in (
            "member_label",
            "member_label_location",
            "member_color",
        ):
            value = saved.get(key)
            if isinstance(value, str):
                settings[key] = value
        supported_labels = {
            value for _, value in current["member_label_options"]
        }
        if settings["member_label"] not in supported_labels:
            self._log_diagnostic(
                "WARNING",
                f"Saved member label {settings['member_label']!r} is not defined "
                "in this model; using None.",
            )
            settings["member_label"] = "none"
        supported_colors = {
            value for _, value in current["member_color_options"]
        }
        if settings["member_color"] not in supported_colors:
            self._log_diagnostic(
                "WARNING",
                f"Saved member color coding {settings['member_color']!r} is not "
                "defined in this model; using None.",
            )
            settings["member_color"] = "none"
        if settings["rendered_visible"] and not current["rendered_supported"]:
            self._log_diagnostic(
                "WARNING",
                "Saved rendered view is unavailable for this model; showing "
                "the supported wireframe mode instead.",
            )
            settings["rendered_visible"] = False
            settings["wireframe_visible"] = True
        integer_keys = (
            "member_opacity",
            "elevation_min",
            "elevation_max",
            "load_scale",
        )
        for key in integer_keys:
            if type(saved.get(key)) is int:
                settings[key] = saved[key]
        saved_groups = saved.get("member_groups")
        if isinstance(saved_groups, dict):
            settings["member_groups"] = {
                name: saved_groups.get(name, visible)
                if isinstance(saved_groups.get(name, visible), bool)
                else visible
                for name, visible in current["member_groups"].items()
            }
        saved_case = saved.get("load_case")
        if isinstance(saved_case, str) and saved_case in current["load_cases"]:
            settings["load_case"] = saved_case
        self._apply_model_view_settings(settings)

    def _apply_model_view_settings(self, settings: Dict[str, object]) -> None:
        self.viewer.apply_display_settings(settings)
        self.global_axes_toggle.setChecked(bool(settings["global_axes"]))

    def _animation_figure(self):
        if self.animation_viewer.model_view is None:
            return None
        return self.animation_viewer.model_view.figure

    def _update_load_animation_frame(
        self,
        displacements: np.ndarray,
        case_id: str,
        load_factor: float,
        scale_factor: float,
        drift_ratio: float,
        draw: bool,
    ) -> None:
        self.animation_viewer.update_deformed_shape_frame(
            displacements,
            case_id,
            load_factor,
            scale_factor,
            drift_ratio,
            draw=draw,
        )

    def _maximum_story_drift_ratio(self, displacements: np.ndarray) -> float:
        if self.model is None:
            return 0.0
        vector = np.asarray(displacements, dtype=float).reshape((-1, 6))
        node_positions = {
            node_id: position
            for position, node_id in enumerate(sorted(self.model.nodes))
        }
        tower_node_ids = {
            node_id
            for member in self.model.members.values()
            if not member.member_type.startswith("BRIDGE_")
            for node_id in (member.start, member.end)
        }
        story_values: Dict[Tuple[int, str], list[np.ndarray]] = {}
        for node_id, node in self.model.nodes.items():
            if node_id not in tower_node_ids:
                continue
            floor = int(round(node.z / 3.0))
            if (
                floor < 1
                or floor > 88
                or not np.isclose(node.z, floor * 3.0, atol=1e-6)
                or node.x == 0.0
            ):
                continue
            tower = "A" if node.x < 0.0 else "B"
            story_values.setdefault((floor, tower), []).append(
                vector[node_positions[node_id], :2]
            )
        floor_displacements = {
            key: np.mean(values, axis=0)
            for key, values in story_values.items()
        }
        maximum = 0.0
        for (floor, tower), current in floor_displacements.items():
            previous = (
                np.zeros(2)
                if floor == 1
                else floor_displacements.get((floor - 1, tower))
            )
            if previous is None:
                continue
            maximum = max(
                maximum,
                float(np.max(np.abs(current - previous)) / 3.0),
            )
        return maximum

    def _show_results(self, mode: str) -> None:
        if self.results_panel is None or self.model is None:
            self._hide_result_loading()
            return
        archive_worker = self._saved_results_worker
        if archive_worker is not None and archive_worker.model is self.model:
            archive_worker.pending_mode = mode
            self._show_result_loading(mode)
            return
        if self._worker is not None and self._worker.isRunning():
            self._pending_viewport_result_mode = mode
            self._show_result_loading(mode)
            self.progress_label.setText(
                f"Will show {mode.lower()} results when analysis finishes."
            )
            return
        if self.model.results_stale or self.solver_result is None:
            if not self.model.load_cases:
                self._hide_result_loading()
                self._show_error(
                    "Cannot show analysis results",
                    "Add and apply at least one named load case before requesting "
                    "a result view.",
                )
                return
            self._pending_viewport_result_mode = mode
            self._show_result_loading(mode)
            self.start_solve()
            if self._worker is None:
                self._pending_viewport_result_mode = None
                self._hide_result_loading()
            return
        if not self.results_panel.results:
            self._hide_result_loading()
            self._show_error(
                "Analysis results unavailable",
                "The solver has no current results to display. Run the analysis "
                "again and retry.",
            )
            return
        if mode != "Deflection":
            self._show_result_loading(mode)
        try:
            self._show_workspace_tab(0)
            self.results_panel._select_result_mode(mode, emit=False)
            self._sync_viewport_result_overlay()
            self._show_embedded_results()
            self._update_ribbon_availability()
        finally:
            self._hide_result_loading()

    def _show_result_loading(self, mode: str) -> None:
        if self._result_loading_dialog is None:
            dialog = QProgressDialog(self)
            dialog.setWindowTitle("Loading 3D results")
            dialog.setCancelButton(None)
            dialog.setWindowModality(Qt.WindowModality.WindowModal)
            dialog.setMinimumDuration(0)
            dialog.setAutoClose(False)
            dialog.setAutoReset(False)
            self._result_loading_dialog = dialog
        self._result_loading_dialog.setLabelText(
            f"Loading {mode.lower()} 3D results..."
        )
        self._result_loading_dialog.setRange(0, 0)
        self._result_loading_dialog.show()
        self._result_loading_dialog.raise_()
        self._result_loading_dialog.repaint()

    def _hide_result_loading(self) -> None:
        if self._result_loading_dialog is not None:
            self._result_loading_dialog.hide()

    def _open_diagram_view(self, mode: str = "Reactions") -> None:
        if self.model is None or self.results_panel is None:
            self._show_error("No analysis results", "Solve a model to view diagrams.")
            return
        if (
            self.model.results_stale
            or self.solver_result is None
            or not self.results_panel.results
        ):
            self._show_error(
                "No current analysis results",
                "Solve the current model before opening response diagrams.",
            )
            return
        dialog = ResultDiagramDialog(
            self.model,
            self.results_panel.results,
            case_id=self.results_panel.case_selector.currentText(),
            mode=mode,
            member_force_diagram_cache=self._member_force_recovery_cache,
            parent=self,
        )
        dialog.exec()

    def _open_demo_generators(self) -> None:
        if self.model is None:
            self._show_error(
                "No model",
                "Open a model before generating loads.",
            )
            return
        self.demo_generators_dialog.exec()

    def _run_demo_generator(self, generator: Callable[[], bool]) -> None:
        if self.demo_generators_dialog.isVisible():
            self.demo_generators_dialog.accept()
        generator()

    def _open_animation_dialog(self, case_id: Optional[str] = None) -> None:
        if self._worker is not None and self._pending_load_animation is not None:
            self.statusBar().showMessage(
                "Analysis is running; Animate Results will open when it finishes.",
                8000,
            )
            return
        if self.model is None or self.results_panel is None:
            self._show_error(
                "Animation unavailable",
                "Solve the model before opening an animation.",
            )
            return
        if self.model.results_stale or not self.results_panel.results:
            self._show_error(
                "Animation unavailable",
                "Solve the current model before selecting an animation result.",
            )
            return
        self._refresh_animation_case_choices(case_id)
        selected_case = self.animation_case_selector.currentData()
        if not isinstance(selected_case, str) or not selected_case:
            self._show_error(
                "Animation unavailable",
                "No solved load cases or combinations are available to animate.",
            )
            return
        if not self._configure_animation_result(selected_case):
            return
        self.animation_dialog.show()
        self.animation_dialog.raise_()
        self.animation_dialog.activateWindow()
        self.animation_controls.play()

    def _refresh_animation_case_choices(
        self,
        preferred_case: Optional[str] = None,
    ) -> None:
        panel = self.results_panel
        if panel is None:
            cases = []
        else:
            all_cases = set(panel.results)
            previous_case = self.animation_case_selector.currentData()
            scope_case = next(
                (
                    candidate
                    for candidate in (
                        preferred_case,
                        previous_case,
                        panel.case_selector.currentText(),
                    )
                    if isinstance(candidate, str)
                    and candidate in self._animation_case_scope_by_case
                ),
                None,
            )
            scope = (
                self._animation_case_scope_by_case.get(scope_case)
                if scope_case is not None
                else None
            )
            if scope is None:
                cases = sorted(all_cases)
            else:
                kind = self._animation_kind_by_case.get(scope_case, "")
                relevant_aliases = _GENERATOR_COMBINATION_ALIASES.get(kind, set())
                scoped_cases = set(scope)
                for combination_id, result in panel.results.items():
                    if not isinstance(result, CombinedResult):
                        continue
                    factors = result.definition.factors
                    if not relevant_aliases.intersection(factors):
                        continue
                    scoped_cases.add(combination_id)
                    self._animation_case_scope_by_case[combination_id] = scope
                    for alias in factors:
                        candidates = _COMBINATION_CASE_CANDIDATES.get(alias, ())
                        related_case = next(
                            (candidate for candidate in candidates if candidate in all_cases),
                            None,
                        )
                        if related_case is not None:
                            scoped_cases.add(related_case)
                cases = sorted(all_cases.intersection(scoped_cases))

        previous_case = self.animation_case_selector.currentData()
        selected_case: Optional[str] = None
        if preferred_case is not None and preferred_case in cases:
            selected_case = preferred_case
        elif isinstance(previous_case, str) and previous_case in cases:
            selected_case = previous_case
        elif panel is not None and panel.case_selector.currentText() in cases:
            selected_case = panel.case_selector.currentText()
        elif cases:
            selected_case = cases[0]
        self.animation_case_selector.blockSignals(True)
        try:
            self.animation_case_selector.clear()
            for case in cases:
                self.animation_case_selector.addItem(
                    f"Deflected shape: {case}",
                    case,
                )
            if selected_case is not None:
                self.animation_case_selector.setCurrentIndex(
                    self.animation_case_selector.findData(selected_case)
                )
            self.animation_case_selector.setEnabled(bool(cases))
        finally:
            self.animation_case_selector.blockSignals(False)

    def _animation_case_selection_changed(self, _index: int) -> None:
        case_id = self.animation_case_selector.currentData()
        if isinstance(case_id, str) and case_id:
            self._configure_animation_result(case_id)

    def _configure_animation_result(self, case_id: str) -> bool:
        panel = self.results_panel
        if self.model is None or panel is None:
            return False
        if self.model.results_stale or case_id not in panel.results:
            self._show_error(
                "Animation result unavailable",
                "Solve the current model and select an available result.",
            )
            return False
        if not self.model.members:
            self._show_error(
                "Animation unavailable",
                "The model needs at least one member to display a deformed shape.",
            )
            return False
        try:
            displacements, _ = panel._selected_vectors(case_id)
            if (
                self._animation_viewer_model_dirty
                or self.animation_viewer.model_view is None
            ):
                self.animation_viewer.set_model(self.model)
                self._animation_viewer_model_dirty = False
            scale = self.animation_controls.exaggeration.value()
            self.animation_viewer.show_deformed_shape(
                displacements,
                case_id=case_id,
                scale_factor=scale,
            )
            kind = self._animation_kind_for_case(case_id)
            drift_ratio = self._maximum_story_drift_ratio(displacements)
            self.animation_controls.configure(
                displacements,
                case_id,
                kind,
                base_drift_ratio=drift_ratio,
            )
            wind_pressure = self._animation_wind_pressure_by_case.get(case_id)
            if wind_pressure is not None:
                rows, direction = wind_pressure
                self.animation_viewer.show_wind_pressure_arrows(rows, direction)
            if self.animation_dialog.isVisible():
                self.animation_controls.play()
            return True
        except (KeyError, RuntimeError, ValueError) as error:
            self._show_error("Animation result unavailable", str(error))
            return False

    def _register_animation_case_scope(
        self,
        case_ids: Iterable[str],
        kind: str,
    ) -> None:
        scope = tuple(dict.fromkeys(case_ids))
        for case_id in scope:
            self._animation_case_scope_by_case[case_id] = scope
            self._animation_kind_by_case[case_id] = kind

    def _animation_kind_for_case(self, case_id: str) -> str:
        if (
            self.results_panel is not None
            and isinstance(self.results_panel.results.get(case_id), CombinedResult)
        ):
            return "combination"
        known_kind = self._animation_kind_by_case.get(case_id)
        if known_kind is not None:
            return known_kind
        normalized_case = case_id.casefold()
        if "wind" in normalized_case:
            return "wind"
        if "seismic" in normalized_case or "earthquake" in normalized_case:
            return "seismic"
        return "gravity"

    def _show_embedded_results(self) -> None:
        if self.results_panel is None:
            return
        self.results_panel.show()
        self.results_toggle_button.setText("↓")
        self.results_toggle_button.setToolTip("Hide results table")
        self.results_toggle_button.setAccessibleName("Hide results table")
        self.viewport_stack.setCurrentWidget(self.viewport_results_view)

    def _hide_embedded_results(self) -> None:
        if self.results_panel is not None:
            self.results_panel.hide()
        if hasattr(self, "results_toggle_button"):
            self.results_toggle_button.setText("↑")
            self.results_toggle_button.setToolTip("Show results table")
            self.results_toggle_button.setAccessibleName("Show results table")
        if hasattr(self, "viewport_stack"):
            self.viewport_stack.setCurrentWidget(self.viewport_model_view)

    def _toggle_embedded_results(self) -> None:
        if self.results_panel is None or not self.results_panel.results:
            return
        if self.results_panel.isHidden():
            self._show_workspace_tab(0)
            self._show_embedded_results()
        else:
            self._hide_embedded_results()

    def _update_results_toggle_button(self) -> None:
        if self.results_panel is None:
            return
        self.results_toggle_button.setEnabled(bool(self.results_panel.results))
        if not self.results_panel.results:
            self._hide_embedded_results()

    def _sync_viewport_result_overlay(self) -> None:
        if self._pending_load_animation is not None:
            self.viewer.clear_result_overlay()
            return
        self.animation_controls.clear()
        panel = self.results_panel
        if (
            panel is None
            or self.model is None
            or self.model.results_stale
        ):
            self.viewer.clear_result_overlay()
            return
        case_id = panel.case_selector.currentText()
        if case_id not in panel.results:
            self.viewer.clear_result_overlay()
            return
        try:
            if panel.result_mode == "Deflection":
                displacements, _ = panel._selected_vectors(case_id)
                self.viewer.show_deformed_shape(
                    displacements,
                    case_id=case_id,
                    scale_factor=panel.plot_scale,
                )
            elif panel.result_mode in {"Axial", "Shear", "Moment"}:
                recovery = self._member_force_recovery_cache.get(case_id)
                if recovery is None:
                    displacements, _ = panel._selected_vectors(case_id)
                    recovery = recover_member_force_diagram_data(
                        self.model, displacements
                    )
                    self._member_force_recovery_cache[case_id] = recovery
                self.viewer.show_member_force_diagram(
                    panel.result_mode,
                    recovery,
                    case_id=case_id,
                )
            else:
                self.viewer.clear_result_overlay()
        except (ValueError, RuntimeError) as error:
            self.viewer.clear_result_overlay()
            self.statusBar().showMessage(
                f"{panel.result_mode} results unavailable: {error}",
                10000,
            )

    def _clear_view_results(self) -> None:
        self.viewer.clear_result_overlay()
        self._hide_embedded_results()
        for button in self.viewport_result_buttons:
            button.setChecked(False)

    def _save_camera_view(self) -> None:
        if self.viewer.model_view is None:
            self._show_error("No model view", "Open a model before saving a camera view.")
            return
        name, accepted = QInputDialog.getText(self, "Save camera view", "View name:")
        if accepted and name.strip():
            axes = self.viewer.model_view.axes
            self._saved_views[name.strip()] = (float(axes.elev), float(axes.azim))

    def _restore_camera_view(self) -> None:
        if not self._saved_views:
            QMessageBox.information(self, "Saved views", "No camera views have been saved.")
            return
        names = sorted(self._saved_views)
        name, accepted = QInputDialog.getItem(
            self, "Restore camera view", "Saved view:", names, 0, False
        )
        if accepted and name:
            elevation, azimuth = self._saved_views[name]
            self.viewer._set_view(elevation, azimuth)

    def _capture_view(self) -> None:
        if self.viewer.canvas is None:
            self._show_error("No view", "There is no viewer canvas to capture.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Capture model view", "model-view.png", "PNG images (*.png)"
        )
        if not path:
            return
        destination = Path(path)
        if destination.suffix.lower() != ".png":
            destination = destination.with_suffix(".png")
        try:
            self.viewer.canvas.figure.savefig(destination, dpi=180)
        except (OSError, ValueError, RuntimeError) as error:
            self._show_error("View capture failed", str(error))

    def _edit_supports(self) -> None:
        if self.model is None:
            self._show_error("No model", "Open a model before editing supports.")
            return
        supports = {
            node_id: support.restraints
            for node_id, support in self.model.supports.items()
        }
        dialog = SupportEditorDialog(
            sorted(self.model.nodes),
            supports,
            self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if dialog.supports == supports:
            return
        self._record_undo_state()
        for node_id in set(supports) - set(dialog.supports):
            self.model.supports.pop(node_id)
        for node_id, restraints in dialog.supports.items():
            if node_id in self.model.supports:
                self.model.supports[node_id].restraints = restraints
            else:
                self.model.add_support(Support(node_id, tuple(restraints)))
        self.model.mark_stale()
        self._mark_model_edited()
        self.viewer.set_model(self.model)
        self.refresh_model_checks()
        self._refresh_dashboard_info()

    def _open_explorer_category(self, category: str) -> None:
        if category == "Model Checks":
            self.refresh_model_checks()
        if self.model is None:
            self._show_error("No model", "Open a model to explore its data.")
            return
        try:
            headers, rows, action_text, action = self._explorer_data(category)
        except (OSError, ValueError, TypeError) as error:
            self._show_error(f"{category} unavailable", str(error))
            return
        dialog = ExplorerTableDialog(
            category,
            headers,
            rows,
            self,
            action_text=action_text,
            action_callback=action,
        )
        if category == "Load Cases":
            status_column = headers.index("Status")
            for row in range(dialog.table.rowCount()):
                item = dialog.table.item(row, status_column)
                if item is not None:
                    item.setToolTip(
                        "Illustrative Results: load-case source and verification metadata "
                        "are not retained. Force totals are diagnostic checks, "
                        "not evidence that the applied loads are correct."
                    )
        dialog.exec()

    def _explorer_data(
        self, category: str
    ) -> Tuple[Tuple[str, ...], Tuple[Tuple[object, ...], ...], str, Optional[Callable[[], None]]]:
        if self.model is None:
            raise ValueError("No model is open.")
        if category == "Project Grid":
            groups: Dict[str, list[Node]] = {}
            for node in self.model.nodes.values():
                groups.setdefault(node.grid or "Unassigned", []).append(node)
            length_unit = self.display_units.unit("Length").symbol
            headers = (
                "Grid",
                "Nodes",
                f"X min ({length_unit})",
                f"X max ({length_unit})",
                f"Y min ({length_unit})",
                f"Y max ({length_unit})",
            )
            rows = tuple(
                (
                    label,
                    len(nodes),
                    f"{self.display_units.from_si(min(node.x for node in nodes), 'Length'):.6g}",
                    f"{self.display_units.from_si(max(node.x for node in nodes), 'Length'):.6g}",
                    f"{self.display_units.from_si(min(node.y for node in nodes), 'Length'):.6g}",
                    f"{self.display_units.from_si(max(node.y for node in nodes), 'Length'):.6g}",
                )
                for label, nodes in sorted(groups.items())
            )
            return headers, rows, "", None
        if category == "Nodes":
            length_unit = self.display_units.unit("Length").symbol
            headers = (
                "Node",
                f"X ({length_unit})",
                f"Y ({length_unit})",
                f"Z ({length_unit})",
                "Story",
                "Grid",
            )
            rows = tuple(
                (
                    node.id,
                    f"{self.display_units.from_si(node.x, 'Length'):.6g}",
                    f"{self.display_units.from_si(node.y, 'Length'):.6g}",
                    f"{self.display_units.from_si(node.z, 'Length'):.6g}",
                    "" if node.story is None else node.story,
                    node.grid or "",
                )
                for node in sorted(self.model.nodes.values(), key=lambda item: item.id)
            )
            return headers, rows, "", None
        if category == "Members":
            headers = (
                "Member", "Type", "Start", "End", "Section", "Material",
                "Beta (deg)", "Start releases", "End releases",
            )
            rows = tuple(
                (
                    member.id,
                    member.member_type,
                    member.start,
                    member.end,
                    member.section_label or "",
                    member.material_label or "",
                    f"{member.beta_deg:g}",
                    "".join("1" if flag else "0" for flag in member.releases_start),
                    "".join("1" if flag else "0" for flag in member.releases_end),
                )
                for member in sorted(self.model.members.values(), key=lambda item: item.id)
            )
            return headers, rows, "", None
        if category == "Member Groups":
            grouped: Dict[str, list[Member]] = {}
            for member in self.model.members.values():
                grouped.setdefault(member.member_type, []).append(member)
            headers = ("Member type", "Section set(s)", "Material(s)")
            rows = tuple(
                (
                    member_type,
                    ", ".join(sorted({
                        member.section_label or "Unassigned"
                        for member in members
                    })),
                    ", ".join(sorted({
                        member.material_label or "Unassigned"
                        for member in members
                    })),
                )
                for member_type, members in sorted(grouped.items())
            )
            return headers, rows, "Assign section/material...", self._open_section_editor
        if category == "Supports":
            headers = ("Node", "UX", "UY", "UZ", "RX", "RY", "RZ")
            rows = tuple(
                (node_id, *("Fixed" if value else "Free" for value in support.restraints))
                for node_id, support in sorted(self.model.supports.items())
            )
            return headers, rows, "Edit supports...", self._edit_supports
        if category == "Diaphragms":
            headers = ("ID", "Name", "Tower", "Floor", "Master node", "Nodes", "DOFs")
            rows = tuple(
                (
                    item.id, item.name, item.tower, item.floor, item.master_node,
                    len(item.node_ids), ", ".join(item.dofs),
                )
                for item in sorted(self.model.diaphragms.values(), key=lambda item: item.id)
            )
            return headers, rows, "", None
        if category == "Materials":
            catalog = Path(__file__).resolve().parents[1] / "data" / "materials" / "materials.csv"
            with catalog.open("r", newline="", encoding="utf-8-sig") as handle:
                labels = sorted({
                    (row.get("Label") or "").strip()
                    for row in csv.DictReader(handle)
                    if (row.get("Label") or "").strip()
                })
            stiffness_unit = self.display_units.unit("Material Stiffness").symbol
            density_unit = self.display_units.unit("Weight Densities").symbol
            stress_unit = self.display_units.unit("Stresses").symbol
            headers = (
                "Material",
                f"E ({stiffness_unit})",
                f"G ({stiffness_unit})",
                f"Density ({density_unit})",
                f"Fy ({stress_unit})",
                f"Fu ({stress_unit})",
                "Status",
                "Source",
            )
            rows = tuple(
                (
                    material.label,
                    f"{self.display_units.from_si(material.E_pa, 'Material Stiffness'):g}",
                    f"{self.display_units.from_si(material.G_pa, 'Material Stiffness'):g}",
                    f"{self.display_units.from_si(material.density_kg_m3, 'Weight Densities'):g}",
                    f"{self.display_units.from_si(material.Fy_pa, 'Stresses'):g}",
                    f"{self.display_units.from_si(material.Fu_pa, 'Stresses'):g}",
                    material.status,
                    material.source,
                )
                for material in (load_material(label) for label in labels)
            )
            return headers, rows, "Assign by member type...", self._open_section_editor
        if category == "Section Sets":
            labels = sorted(load_section_labels())
            dimension_unit = self.display_units.unit("Dimensions")
            area_unit = f"{dimension_unit.symbol}²"
            inertia_unit = f"{dimension_unit.symbol}⁴"
            headers = (
                "Section",
                f"Area ({area_unit})",
                f"Iy ({inertia_unit})",
                f"Iz ({inertia_unit})",
                f"J ({inertia_unit})",
                "Status",
                "Source",
            )
            rows = tuple(
                (
                    section.label,
                    f"{section.A_m2 / dimension_unit.scale**2:g}",
                    f"{section.Iy_m4 / dimension_unit.scale**4:g}",
                    f"{section.Iz_m4 / dimension_unit.scale**4:g}",
                    f"{section.J_m4 / dimension_unit.scale**4:g}",
                    section.status,
                    section.source,
                )
                for section in (load_section(label) for label in labels)
            )
            return headers, rows, "Assign by member type...", self._open_section_editor
        if category == "Load Cases":
            headers = (
                "Case",
                "Status",
                "Loaded nodes",
                "Σ FX",
                "Σ FY",
                "Σ FZ",
                "Force unit",
            )
            load_case_rows = []
            for case, loads in sorted(self.model.load_cases.items()):
                case_profile = self._load_case_unit_profile(case)
                load_case_rows.append(
                    (
                        case,
                        _ILLUSTRATIVE_RESULT_STATUS,
                        len(loads),
                        *(
                            f"{case_profile.from_si(sum(values[index] for values in loads.values()), 'Forces'):g}"
                            for index in range(3)
                        ),
                        case_profile.unit("Forces").symbol,
                    )
                )
            rows = tuple(load_case_rows)
            return headers, rows, "Edit load cases...", lambda: self._show_input_editor(self.load_page)
        if category == "Load Combinations":
            headers = ("ID", "Name", "Category", "Status", "Factors", "Source")
            rows = tuple(
                (
                    definition.id,
                    definition.name,
                    definition.category,
                    (
                        _ILLUSTRATIVE_RESULT_STATUS
                        if definition.status == "UNVERIFIED"
                        else definition.status
                    ),
                    ", ".join(
                        f"{case}:{term.direction:+d}*"
                        f"{'UNSET' if term.factor is None else f'{term.factor:g}'}"
                        for case, term in sorted(definition.factors.items())
                    ),
                    definition.source,
                )
                for definition in sorted(
                    self.combination_definitions.values(),
                    key=lambda item: item.id,
                )
            )
            return headers, rows, "Add combination...", self.add_combination
        if category == "Nodal Loads":
            headers = (
                "Case",
                "Node",
                "FX",
                "FY",
                "FZ",
                "Force unit",
                "MX",
                "MY",
                "MZ",
                "Moment unit",
            )
            load_rows = []
            for case, loads in sorted(self.model.load_cases.items()):
                case_profile = self._load_case_unit_profile(case)
                for node_id, values in sorted(loads.items()):
                    load_rows.append(
                        (
                            case,
                            node_id,
                            *(
                                f"{case_profile.from_si(value, 'Forces'):g}"
                                for value in values[:3]
                            ),
                            case_profile.unit("Forces").symbol,
                            *(
                                f"{case_profile.from_si(value, 'Moment'):g}"
                                for value in values[3:]
                            ),
                            case_profile.unit("Moment").symbol,
                        )
                    )
            rows = tuple(load_rows)
            return headers, rows, "Edit nodal loads...", lambda: self._show_input_editor(self.load_page)
        if category == "Analysis Limits":
            headers = ("Limit", "Value")
            rows = tuple(sorted(self.model.analysis_limits.items()))
            return headers, rows, "", None
        if category == "Unit System":
            headers = ("Quantity", "Display unit")
            rows = (
                ("Model storage", self.model.unit_system_name),
                *(
                    (category, self.display_units.unit(category).symbol)
                    for category in UNIT_CHOICES
                ),
            )
            return headers, rows, "", None
        if category == "Results":
            displacement_unit = self.display_units.unit("Deflections").symbol
            force_unit = self.display_units.unit("Forces").symbol
            headers = (
                "Case",
                f"Max displacement ({displacement_unit})",
                f"Max reaction ({force_unit})",
                "State",
            )
            rows = ()
            if self.solver_result is not None:
                rows = tuple(
                    (
                        case,
                        f"{self.display_units.from_si(max((float(np.linalg.norm(result.displacements[index:index + 3])) for index in range(0, len(result.displacements), 6)), default=0.0), 'Deflections'):g}",
                        f"{self.display_units.from_si(max((float(np.linalg.norm(result.reactions[index:index + 3])) for index in range(0, len(result.reactions), 6)), default=0.0), 'Forces'):g}",
                        "STALE" if self.model.results_stale else "CURRENT",
                    )
                    for case, result in sorted(self.solver_result.load_cases.items())
                )
            return headers, rows, "Open results...", lambda: self._show_results("Deflection")
        if category == "Model Checks":
            issues = run_model_checks(self.model)
            headers = ("Severity", "Code", "Message")
            rows = tuple((issue.severity, issue.code, issue.message) for issue in issues)
            return headers, rows, "Open diagnostics...", self._toggle_diagnostics
        raise ValueError(f"Unknown explorer category {category!r}.")

    def _toggle_diagnostics(self) -> None:
        visible = not self.checks_dock.isVisible()
        self.checks_dock.setVisible(visible)
        self.diagnostics_toggle.setText(
            "Hide Warnings" if visible else "Warnings"
        )

    def _log_diagnostic(self, level: str, message: str) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        self._diagnostic_lines.append((timestamp, level.upper(), message))
        lines = [
            f"[{time}] {kind:7} {text}"
            for time, kind, text in self._diagnostic_lines[-300:]
        ]
        self.diagnostics_output.setPlainText("\n".join(lines))
        self.diagnostics_output.verticalScrollBar().setValue(
            self.diagnostics_output.verticalScrollBar().maximum()
        )

    def _build_dashboard_header(self) -> QWidget:
        # HEADER BANNER.
        header = DashboardHeader(self)
        self.dashboard_title = header.title_label
        return header

    def _show_input_editor(self, page: Optional[QWidget] = None) -> None:
        if not hasattr(self, "input_editor_dialog"):
            self.input_editor_dialog = QDialog(self)
            self.input_editor_dialog.setWindowTitle(
                "Twinfinity — Input Editor"
            )
            dialog_layout = QVBoxLayout(self.input_editor_dialog)
            dialog_layout.addWidget(self.edit_tabs)
            self.input_editor_dialog.resize(620, 720)
        if page is not None:
            self.edit_tabs.setCurrentWidget(page)
        self.input_editor_dialog.show()
        self.input_editor_dialog.raise_()
        self.input_editor_dialog.activateWindow()

    def _build_input_column(self) -> QWidget:
        project = QWidget()
        project.setObjectName("ProjectInformationBody")
        project_layout = QFormLayout(project)
        project_layout.setContentsMargins(8, 4, 8, 8)
        project_layout.setHorizontalSpacing(8)
        project_layout.setVerticalSpacing(4)
        for key, label in (
            ("project_name", "Project name"),
            ("company", "Company"),
            ("designer", "Designer"),
            ("project_no", "Project number"),
            ("project_notes", "Project notes"),
            ("checked_by", "Checked by"),
        ):
            field = QLineEdit()
            field.setReadOnly(True)
            field.setPlaceholderText(
                "Not stored in model JSON" if key != "project_name" else "—"
            )
            field.setToolTip(
                "Display-only: this project field is not stored in the model file."
            )
            self._project_fields[key] = field
            project_layout.addRow(label, field)

        content = QWidget()
        content.setObjectName("PropertiesContent")
        cards = QVBoxLayout(content)
        cards.setContentsMargins(6, 6, 6, 6)
        cards.setSpacing(8)
        controls = QHBoxLayout()
        controls.addWidget(self.inputs_toggle)
        controls.addWidget(self.focus_button)
        cards.addLayout(controls)

        self.project_info_toggle = QToolButton()
        self.project_info_toggle.setText("Project Information")
        self.project_info_toggle.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.project_info_toggle.setIcon(
            make_icon_chip("layers-outline", 22, "section")
        )
        self.project_info_toggle.setIconSize(QSize(22, 22))
        self.project_info_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.project_info_toggle.setCheckable(True)
        self.project_info_toggle.setChecked(False)
        self.project_info_body = project
        project.setVisible(False)
        self.project_info_toggle.toggled.connect(
            lambda checked: self._toggle_collapsible(
                self.project_info_toggle, self.project_info_body, checked
            )
        )
        cards.addWidget(self.project_info_toggle)
        cards.addWidget(project)

        self.selection_toggle = QToolButton()
        self.selection_toggle.setText("Selection")
        self.selection_toggle.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.selection_toggle.setIcon(
            make_icon_chip("crosshairs", 22, "section")
        )
        self.selection_toggle.setIconSize(QSize(22, 22))
        self.selection_toggle.setArrowType(Qt.ArrowType.DownArrow)
        self.selection_toggle.setCheckable(True)
        self.selection_toggle.setChecked(True)
        selection = QWidget()
        selection.setObjectName("SelectionBody")
        selection_layout = QVBoxLayout(selection)
        selection_layout.setContentsMargins(6, 2, 6, 6)
        self.selection_title = QLabel("Nothing selected")
        self.selection_title.setObjectName("DashboardMeta")
        self.selection_details = QLabel(
            "Click a node or analytical member in the 3D view to inspect its "
            "model properties."
        )
        self.selection_details.setWordWrap(True)
        selection_layout.addWidget(self.selection_title)
        selection_layout.addWidget(self.selection_details)
        self.selection_body = selection
        self.selection_toggle.toggled.connect(
            lambda checked: self._toggle_collapsible(
                self.selection_toggle, self.selection_body, checked
            )
        )
        cards.addWidget(self.selection_toggle)
        cards.addWidget(selection)

        cards.addStretch(1)
        scroll = scroll_widget(content)
        scroll.setObjectName("PropertiesScrollArea")
        scroll.setMinimumWidth(210)
        scroll.setMaximumWidth(350)

        # GLASS PROPERTIES PANEL.
        panel = GlassPanel()
        panel.setObjectName("GlassPropertiesPanel")
        panel.setAccessibleName("Properties panel")
        panel.setStyleSheet(
            GLASS_EXPLORER_STYLESHEET + GLASS_PROPERTIES_STYLESHEET
        )
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(5, 5, 5, 5)
        panel_layout.setSpacing(0)
        panel_layout.addWidget(scroll)
        return panel

    @staticmethod
    def _toggle_collapsible(
        button: QToolButton, body: QWidget, expanded: bool
    ) -> None:
        body.setVisible(expanded)
        button.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )

    def _build_explorer_column(self) -> QWidget:
        # GLASS EXPLORER.
        panel = GlassPanel()
        panel.setStyleSheet(GLASS_EXPLORER_STYLESHEET)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        title = QLabel("Explorer")
        title.setObjectName("ExplorerHeading")
        layout.addWidget(title)

        self.explorer_tree = QTreeWidget()
        self.explorer_tree.setObjectName("DataEntryTree")
        self.explorer_tree.setStyleSheet(GLASS_EXPLORER_STYLESHEET)
        self.explorer_tree.setHeaderHidden(True)
        self.explorer_tree.setIndentation(14)
        self.explorer_tree.setIconSize(QSize(24, 24))
        self.explorer_tree.setMouseTracking(True)
        self.explorer_tree.viewport().setMouseTracking(True)
        self.explorer_tree.setItemDelegate(ExplorerItemDelegate(self.explorer_tree))
        self.explorer_tree.setUniformRowHeights(False)
        section_icons = {
            "Geometry": "cube-outline",
            "Properties": "tune-variant",
            "Loads": "arrow-down-bold-outline",
            "Settings": "cog-outline",
        }
        item_icons = {
            "Project Grid": "grid",
            "Node Coordinates": "crosshairs",
            "Node Boundary Conditions": "triangle-outline",
            "Members": "vector-line",
            "Diaphragms": "view-dashboard-outline",
            "Materials": "layers-outline",
            "Section Sets": "ruler-square",
            "Member Groups": "group",
            "Basic Load Cases": "arrow-down",
            "Nodal Loads": "arrow-collapse-down",
            "Load Combinations": "plus-circle-outline",
            "Unit System": "ruler",
        }
        entries = (
            ("Geometry", (
                ("Project Grid", "Project Grid"),
                ("Node Coordinates", "Nodes"),
                ("Node Boundary Conditions", "Supports"),
                ("Members", "Members"),
                ("Diaphragms", "Diaphragms"),
            )),
            ("Properties", (
                ("Materials", "Materials"),
                ("Section Sets", "Section Sets"),
                ("Member Groups", "Member Groups"),
            )),
            ("Loads", (
                ("Basic Load Cases", "Load Cases"),
                ("Nodal Loads", "Nodal Loads"),
                ("Load Combinations", "Load Combinations"),
            )),
            ("Settings", (
                ("Unit System", "Unit System"),
            )),
        )
        for group_name, group_entries in entries:
            group = QTreeWidgetItem((group_name,))
            group.setFlags(group.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            group.setData(0, ExplorerItemDelegate.SECTION_ROLE, True)
            group.setIcon(0, make_icon_chip(section_icons[group_name], 22, "section"))
            group.setSizeHint(0, QSize(0, 38))
            self.explorer_tree.addTopLevelItem(group)
            for label, category in group_entries:
                item = QTreeWidgetItem((label,))
                item.setData(0, Qt.ItemDataRole.UserRole, category)
                item.setToolTip(0, f"Open {label}")
                item.setIcon(0, make_icon_chip(item_icons[label], 24, "item"))
                item.setSizeHint(0, QSize(0, 38))
                group.addChild(item)
                self._explorer_items[category] = item
            group.setExpanded(True)
        self.explorer_tree.itemClicked.connect(self._open_explorer_tree_item)
        layout.addWidget(self.explorer_tree, 1)
        panel.setMinimumWidth(230)
        panel.setMaximumWidth(360)
        self._update_explorer_enabled()
        return panel

    def _open_explorer_tree_item(
        self, item: QTreeWidgetItem, column: int
    ) -> None:
        category = item.data(0, Qt.ItemDataRole.UserRole)
        if not category:
            return
        self._open_explorer_category(category)

    def _update_explorer_enabled(self) -> None:
        has_model = self.model is not None
        for category, item in self._explorer_items.items():
            available = has_model
            if category == "Load Combinations":
                available = (
                    has_model
                    and self.solver_result is not None
                    and not self.model.results_stale
                )
            item.setDisabled(not available)

    def _display_selection(self, title: str, details: str) -> None:
        self.selection_title.setText(title)
        self.selection_details.setText(details)

    def _build_center_column(self) -> QWidget:
        center = QWidget()
        center.setMinimumWidth(550)
        layout = QVBoxLayout(center)
        layout.setContentsMargins(0, 0, 0, 0)
        tab_bar = QTabBar()
        for label in ("3D VIEW", "LOAD CASES"):
            tab_bar.addTab(label)
        stack = QStackedWidget()
        viewport_workspace = QWidget()
        viewport_workspace.setObjectName("ViewportWorkspace")
        viewport_workspace.setStyleSheet(
            "QWidget#ViewportWorkspace {"
            f"background-color: {PALETTE['background']};"
            "}"
        )
        viewport_workspace_layout = QVBoxLayout(viewport_workspace)
        viewport_workspace_layout.setContentsMargins(0, 0, 0, 0)
        self.viewport_stack = QStackedWidget()
        self.viewport_model_view = QWidget()
        model_view_layout = QVBoxLayout(self.viewport_model_view)
        model_view_layout.setContentsMargins(0, 0, 0, 0)
        model_view_layout.addWidget(self.viewer, 1)
        self.viewport_results_view = QWidget()
        results_view_layout = QVBoxLayout(self.viewport_results_view)
        results_view_layout.setContentsMargins(0, 0, 0, 0)
        results_view_layout.addWidget(self.results_panel, 1)
        self.viewport_stack.addWidget(self.viewport_model_view)
        self.viewport_stack.addWidget(self.viewport_results_view)
        self.results_panel.hide()
        self.results_panel.display_changed.connect(
            self._update_results_toggle_button
        )
        viewport_workspace_layout.addWidget(self.viewport_stack)
        stack.addWidget(viewport_workspace)
        stack.addWidget(self._build_load_workspace_page())
        tab_bar.currentChanged.connect(self._workspace_tab_changed)
        tab_bar.setCurrentIndex(0)
        self.dashboard_tabs = tab_bar
        self.workspace_stack = stack
        layout.addWidget(tab_bar)
        layout.addWidget(stack, 1)
        self.viewport_result_bar = QWidget()
        self.viewport_result_bar.setObjectName("ViewportResultBar")
        self.viewport_result_bar.setStyleSheet(
            "QWidget#ViewportResultBar {"
            f"background-color: {PALETTE['background']};"
            "}"
        )
        result_layout = QHBoxLayout(self.viewport_result_bar)
        result_layout.setContentsMargins(4, 2, 4, 2)
        result_layout.setSpacing(4)
        result_layout.addWidget(QLabel("RESULTS"))
        self.results_toggle_button = QPushButton("↑")
        self.results_toggle_button.setFixedSize(36, 26)
        self.results_toggle_button.setToolTip("Show results table")
        self.results_toggle_button.setAccessibleName("Show results table")
        self.results_toggle_button.setEnabled(False)
        self.results_toggle_button.clicked.connect(self._toggle_embedded_results)
        result_layout.addWidget(self.results_toggle_button)
        self.viewport_result_buttons: list[QPushButton] = []
        self._viewport_result_modes: Dict[str, str] = {}
        self._viewport_result_group = QButtonGroup(self.viewport_result_bar)
        self._viewport_result_group.setExclusive(True)
        for label, mode in (
            ("Deflected", "Deflection"),
            ("Axial", "Axial"),
            ("Shear", "Shear"),
            ("Moment", "Moment"),
        ):
            button = QPushButton(label)
            button.setCheckable(True)
            button.setToolTip(f"Show {label.lower()} response")
            self._viewport_result_group.addButton(button)
            button.clicked.connect(
                lambda checked=False, selected=mode: self._show_results(selected)
            )
            result_layout.addWidget(button)
            self.viewport_result_buttons.append(button)
            self._viewport_result_modes[label] = mode
        self.viewport_diagram_buttons = self.viewport_result_buttons[1:]
        self.clear_results_button = QPushButton("Clear results")
        self.clear_results_button.setToolTip(
            "Clear the displayed result overlay and hide result details; "
            "solved data remains available."
        )
        self.clear_results_button.clicked.connect(self._clear_view_results)
        result_layout.addWidget(self.clear_results_button)
        result_layout.addStretch(1)
        layout.addWidget(self.viewport_result_bar)
        self.viewport_result_bar.setVisible(True)
        return center

    def _workspace_tab_changed(self, index: int) -> None:
        self.workspace_stack.setCurrentIndex(index)
        self.viewport_result_bar.setVisible(index == 0)

    def _build_load_workspace_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("Basic load case:"))
        self.workspace_load_case = QComboBox()
        self.workspace_load_case.setObjectName("LoadCaseField")
        self.workspace_load_case.setMinimumContentsLength(24)
        self.workspace_load_case.setMinimumWidth(260)
        self.workspace_load_case.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.workspace_load_case.setMaxVisibleItems(20)
        self.workspace_load_case.setToolTip(
            "Select a basic load case to view its equivalent nodal loads"
        )
        self.workspace_load_case.currentTextChanged.connect(
            self._load_workspace_case_changed
        )
        self.viewer.load_case_selector.currentTextChanged.connect(
            self._sync_workspace_case_from_viewer
        )
        toolbar.addWidget(self.workspace_load_case)
        toolbar.addStretch(1)
        self.export_load_case_csv_button = QPushButton("Export CSV...")
        self.export_load_case_csv_button.setToolTip(
            "Export the basic load case currently shown in this table."
        )
        self.export_load_case_csv_button.clicked.connect(
            self._export_load_workspace_case_csv
        )
        toolbar.addWidget(self.export_load_case_csv_button)
        layout.addLayout(toolbar)
        self.load_workspace_summary = QLabel(
            "Equivalent nodal loads; forces in "
            f"{self.display_units.unit('Forces').symbol} and moments in "
            f"{self.display_units.unit('Moment').symbol}."
        )
        self.load_workspace_summary.setObjectName("CanvasStatus")
        self.load_workspace_summary.setWordWrap(True)
        layout.addWidget(self.load_workspace_summary)
        self.load_workspace_table = QTableWidget()
        self.load_workspace_table.setColumnCount(7)
        self.load_workspace_table.setHorizontalHeaderLabels(
            self._load_table_headers()
        )
        self.load_workspace_table.horizontalHeader().setMinimumHeight(34)
        self.load_workspace_table.verticalHeader().setDefaultSectionSize(26)
        self.load_workspace_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        self.load_workspace_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.load_workspace_table.setAlternatingRowColors(True)
        self.load_workspace_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.load_workspace_table, 1)
        return page

    def _refresh_workspace_pages(self) -> None:
        if self.model is None or not hasattr(self, "workspace_load_case"):
            return
        current = self.workspace_load_case.currentText()
        cases = sorted(self.model.load_cases)
        self.workspace_load_case.blockSignals(True)
        self.workspace_load_case.clear()
        self.workspace_load_case.addItems(cases)
        if current in cases:
            self.workspace_load_case.setCurrentText(current)
        elif cases:
            self.workspace_load_case.setCurrentText(cases[0])
        self.workspace_load_case.blockSignals(False)
        self.export_load_case_csv_button.setEnabled(bool(cases))
        self._populate_load_workspace_table(self.workspace_load_case.currentText())
        if self.viewer.load_case_selector.findText(
            self.workspace_load_case.currentText()
        ) >= 0:
            self.viewer.load_case_selector.setCurrentText(
                self.workspace_load_case.currentText()
            )

    def _load_workspace_case_changed(self, case_name: str) -> None:
        self._populate_load_workspace_table(case_name)
        if self.viewer.load_case_selector.findText(case_name) >= 0:
            self.viewer.load_case_selector.setCurrentText(case_name)

    def _sync_workspace_case_from_viewer(self, case_name: str) -> None:
        if not hasattr(self, "workspace_load_case"):
            return
        if self.workspace_load_case.findText(case_name) < 0:
            return
        self.workspace_load_case.blockSignals(True)
        self.workspace_load_case.setCurrentText(case_name)
        self.workspace_load_case.blockSignals(False)
        self._populate_load_workspace_table(case_name)

    def _populate_load_workspace_table(self, case_name: str) -> None:
        if not hasattr(self, "load_workspace_table"):
            return
        if hasattr(self, "export_load_case_csv_button"):
            self.export_load_case_csv_button.setEnabled(bool(case_name))
        nodal_loads = (
            self.model.load_cases.get(case_name, {})
            if self.model is not None and case_name
            else {}
        )
        case_profile = self._load_case_unit_profile(case_name)
        self.load_workspace_table.setHorizontalHeaderLabels(
            self._load_table_headers(case_profile)
        )
        self.load_workspace_table.setRowCount(len(nodal_loads))
        for row, (node_id, components) in enumerate(sorted(nodal_loads.items())):
            values = (
                node_id,
                *(
                    f"{case_profile.from_si(value, 'Forces' if index < 3 else 'Moment'):g}"
                    for index, value in enumerate(components)
                ),
            )
            for column, value in enumerate(values):
                self.load_workspace_table.setItem(
                    row, column, QTableWidgetItem(str(value))
                )
                if column > 0:
                    self.load_workspace_table.item(row, column).setTextAlignment(
                        Qt.AlignmentFlag.AlignRight
                        | Qt.AlignmentFlag.AlignVCenter
                    )
        self.load_workspace_table.resizeColumnsToContents()
        if case_name:
            loaded_nodes = len(nodal_loads)
            summary = (
                f"{case_name} | {loaded_nodes} loaded node"
                f"{'' if loaded_nodes == 1 else 's'} | "
                "Equivalent nodal loads: forces in "
                f"{case_profile.unit('Forces').symbol} and moments in "
                f"{case_profile.unit('Moment').symbol}."
            )
            is_demo_model = (
                self.model_path is not None
                and self.model_path.resolve() == _PETRONAS_DEMO_MODEL.resolve()
            )
            if is_demo_model and case_name in _PETRONAS_DEMO_CASES:
                summary += (
                    " Illustrative demonstration case; source review required."
                )
            self.load_workspace_summary.setText(summary)
        else:
            self.load_workspace_summary.setText(
                "No load cases in the current model."
            )

    def _export_load_workspace_case_csv(self) -> None:
        case_name = self.workspace_load_case.currentText()
        if self.model is None or not case_name:
            self._show_error("No load case", "There is no basic load case to export.")
            return
        safe_case_name = re.sub(r'[<>:"/\\|?*]+', "_", case_name).strip(" .")
        default_name = f"{safe_case_name or 'load-case'}-loads.csv"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export basic load case",
            default_name,
            "CSV files (*.csv)",
        )
        if not path:
            return
        destination = Path(path)
        if destination.suffix.lower() != ".csv":
            destination = destination.with_suffix(".csv")
        table = self.load_workspace_table
        try:
            with destination.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    table.horizontalHeaderItem(column).text()
                    for column in range(table.columnCount())
                )
                for row in range(table.rowCount()):
                    writer.writerow(
                        table.item(row, column).text()
                        if table.item(row, column) is not None
                        else ""
                        for column in range(table.columnCount())
                    )
        except OSError as error:
            self._show_error("CSV export failed", f"Could not write {destination}: {error}")
            return
        self.statusBar().showMessage(
            f"Load case {case_name} exported to {destination}", 8000
        )

    def _show_selected_load_case_in_3d(self) -> None:
        case_name = self.workspace_load_case.currentText()
        if not case_name:
            self._show_error("No load case", "The model has no load case to display.")
            return
        self.viewer.load_case_selector.setCurrentText(case_name)
        self.viewer.loads_toggle.setChecked(True)
        self._show_workspace_tab(0)

    def _refresh_dashboard_info(self) -> None:
        if self.model is None:
            self.status_summary.setText("No model open")
            self.dashboard_header.set_context(
                "No model open",
                "Model ready",
                0,
                0,
            )
            self._update_explorer_enabled()
            self._update_ribbon_availability()
            return

        model_name = self.model.project_name.strip() or (
            self.model_path.stem if self.model_path is not None else "Untitled model"
        )
        self._project_fields["project_name"].setText(model_name)
        self.setWindowTitle(f"Twinfinity — {model_name}")

        restrained_dof = sum(
            sum(support.restraints) for support in self.model.supports.values()
        )
        active_dof = max(0, 6 * len(self.model.nodes) - restrained_dof)
        if self.model.results_stale:
            model_state = "Stale"
        elif self.solver_result is not None:
            model_state = "Solved"
        else:
            model_state = "Model ready"
        status_parts = [
            model_state,
            f"{len(self.model.nodes):,} nodes",
            f"{len(self.model.members):,} members",
            f"{len(self.model.supports):,} supports",
            f"{active_dof:,} active DOF",
            f"{self.model.unit_system_name}",
            "Vertical axis: Z",
        ]
        if (
            self.solver_result is not None
            and not self.model.results_stale
            and self.results_panel is not None
            and self.results_panel.results
        ):
            displacement = self.results_panel.max_displacement.text()
            reaction = self.results_panel.max_reaction.text()
            status_parts.extend((displacement, reaction))
        self.status_summary.setText("  |  ".join(status_parts))
        self.dashboard_header.set_context(
            model_name,
            model_state,
            len(self.model.nodes),
            len(self.model.members),
        )
        self._refresh_workspace_pages()
        self._update_explorer_enabled()
        self._update_ribbon_availability()

    def _toggle_focus_mode(self, enabled: bool) -> None:
        if enabled:
            self._focus_previous_inputs_hidden = self.inputs_toggle.isChecked()
            self._focus_previous_dock_visible = self.checks_dock.isVisible()
            self.dashboard_header.hide()
            self.checks_dock.hide()
            self.main_splitter.widget(0).hide()
            self.main_splitter.widget(2).hide()
            self.main_splitter.setSizes((0, max(1, self.width()), 0))
        else:
            self.dashboard_header.show()
            self.main_splitter.widget(0).setVisible(
                not getattr(self, "_focus_previous_inputs_hidden", False)
            )
            self.main_splitter.widget(2).show()
            if getattr(self, "_focus_previous_dock_visible", False):
                self.checks_dock.show()
            self._toggle_inputs(self.inputs_toggle.isChecked())

    def _toggle_viewport_fullscreen(self, enabled: bool) -> None:
        if enabled:
            if self._viewport_fullscreen_state is not None:
                return
            widgets = (
                self.dashboard_header,
                self.command_ribbon,
                self.main_splitter.widget(0),
                self.main_splitter.widget(2),
                self.dashboard_tabs,
                self.checks_dock,
                self.statusBar(),
            )
            self._viewport_fullscreen_state = {
                "geometry": self.saveGeometry(),
                "maximized": self.isMaximized(),
                "fullscreen": self.isFullScreen(),
                "splitter_sizes": self.main_splitter.sizes(),
                "workspace_index": self.workspace_stack.currentIndex(),
                "tab_index": self.dashboard_tabs.currentIndex(),
                "widget_visibility": tuple(
                    (widget, not widget.isHidden()) for widget in widgets
                ),
            }
            self.workspace_stack.setCurrentIndex(0)
            self.dashboard_tabs.setCurrentIndex(0)
            for widget, _was_visible in self._viewport_fullscreen_state[
                "widget_visibility"
            ]:
                widget.hide()
            self.viewer.set_fullscreen_active(True)
            self.viewer.reset_view()
            self.main_splitter.setSizes((0, max(1, self.width()), 0))
            self.showFullScreen()
            self.viewer._fit_timer.start(0)
            if self.viewer.canvas is not None:
                QTimer.singleShot(0, self.viewer.canvas.draw_idle)
            return
        state = self._viewport_fullscreen_state
        if state is None:
            return
        self.showNormal()
        self.restoreGeometry(state["geometry"])
        for widget, was_visible in state["widget_visibility"]:
            widget.setVisible(was_visible)
        self.main_splitter.setSizes(state["splitter_sizes"])
        self.workspace_stack.setCurrentIndex(state["workspace_index"])
        self.dashboard_tabs.setCurrentIndex(state["tab_index"])
        if state["fullscreen"]:
            self.showFullScreen()
        elif state["maximized"]:
            self.showMaximized()
        self.viewer.set_fullscreen_active(False)
        self._viewport_fullscreen_state = None
        self.viewer._fit_timer.start(0)
        if self.viewer.canvas is not None:
            QTimer.singleShot(0, self.viewer.canvas.draw_idle)

    def keyPressEvent(self, event) -> None:
        if (
            event.key() == Qt.Key.Key_Escape
            and self._viewport_fullscreen_state is not None
        ):
            self.viewer.fullscreen_toggle.setChecked(False)
            event.accept()
            return
        if (
            event.key() == Qt.Key.Key_Escape
            and self.focus_button.isChecked()
        ):
            self.focus_button.setChecked(False)
            event.accept()
            return
        super().keyPressEvent(event)

    def _connect_actions(self) -> None:
        self.open_button.clicked.connect(self.open_model_dialog)
        self.open_csv_button.clicked.connect(self.open_csv_dialog)
        self.save_button.clicked.connect(self.save_current_model)
        self.save_as_button.clicked.connect(self.save_model_as_dialog)
        self.undo_button.clicked.connect(self.undo)
        self.redo_button.clicked.connect(self.redo)
        self.load_add_button.clicked.connect(self.add_or_update_nodal_load)
        self.load_remove_button.clicked.connect(self.remove_selected_load)
        self.load_apply_button.clicked.connect(self.apply_load_case)
        self.generate_gravity_button.clicked.connect(
            lambda _checked=False: self._run_demo_generator(
                self.generate_gravity_loads
            )
        )
        self.generate_wind_button.clicked.connect(
            lambda _checked=False: self._run_demo_generator(
                self.generate_wind_loads
            )
        )
        self.generate_seismic_button.clicked.connect(
            lambda _checked=False: self._run_demo_generator(
                self.generate_seismic_loads
            )
        )
        self.bridge_mode.currentTextChanged.connect(self.set_bridge_mode)
        self.diaphragm_toggle.toggled.connect(self._settings_changed)
        self.use_diaphragms_toggle.toggled.connect(self._settings_changed)
        self.solve_button.clicked.connect(self.start_solve)
        self.add_combination_button.clicked.connect(self.add_combination)
        self.checks_button.clicked.connect(self.refresh_model_checks)
        self._history_shortcuts = []
        for sequence, callback in (
            (QKeySequence.StandardKey.Undo, self.undo),
            (QKeySequence.StandardKey.Redo, self.redo),
        ):
            shortcut = QShortcut(sequence, self)
            shortcut.activated.connect(callback)
            self._history_shortcuts.append(shortcut)
        self._print_shortcut = QShortcut(QKeySequence("Ctrl+P"), self)
        self._print_shortcut.activated.connect(self._open_print_dialog)
        self._help_shortcut = QShortcut(QKeySequence("F1"), self)
        self._help_shortcut.activated.connect(self._open_context_help)

    def _export_unity_design_template(self) -> None:
        if self.model is None:
            self._show_error("No model open", "Open a model before exporting design inputs.")
            return
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export AISC design-input template",
            "aisc_member_design_inputs.csv",
            "CSV files (*.csv)",
        )
        if not filename:
            return
        try:
            path = write_member_design_input_template(self.model, filename)
        except OSError as error:
            self._show_error("Design-input export failed", str(error))
            return
        self.statusBar().showMessage(f"Design-input template saved to {path}", 8000)

    def _import_unity_design_inputs(self) -> None:
        if self.model is None:
            self._show_error("No model open", "Open a model before importing design inputs.")
            return
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Import AISC member design inputs",
            "",
            "CSV files (*.csv)",
        )
        if not filename:
            return
        try:
            design_inputs = load_member_design_inputs(filename)
        except (OSError, ValueError) as error:
            self._show_error("Design-input import failed", str(error))
            return
        unknown_ids = sorted(set(design_inputs) - set(self.model.members))
        if unknown_ids:
            self._show_error(
                "Design-input import failed",
                f"The CSV contains member IDs not in this model: {unknown_ids[:20]}",
            )
            return
        self._unity_design_inputs = design_inputs
        self.statusBar().showMessage(
            f"Loaded design inputs for {len(design_inputs):,} members. "
            "Missing Kx, Ky, Kz, or Lb values will be marked incomplete.",
            10000,
        )

    def _run_unity_check(self) -> None:
        if self.model is None:
            self._show_error("No model open", "Open a model before running a unity check.")
            return
        try:
            report = run_aisc_unity_checks(
                self.model,
                self.results_panel.results if self.results_panel is not None else {},
                self._unity_design_inputs,
            )
        except (OSError, ValueError) as error:
            self._show_error("Unity check could not be completed", str(error))
            return
        dialog = UnityCheckDialog(
            self.model,
            report,
            self._unity_design_inputs,
            self,
        )
        dialog.exec()

    def _run_ribbon_action(
        self,
        label: str,
        callback: Callable[[], None],
    ) -> None:
        self._current_help_topic = ribbon_tool_help(label).topic_id
        callback()

    def _help_menu_callbacks(self) -> Dict[str, Callable[[], None]]:
        return {
            "contents": self._open_help_contents,
            "quick_start": lambda: self._show_help_topic("quick_start"),
            "shortcuts": lambda: self._show_help_topic("keyboard_shortcuts"),
            "samples": self._open_sample_projects,
            "theory": lambda: self._show_help_topic("theory"),
            "errors": lambda: self._show_help_topic("troubleshooting"),
            "about": self._show_about,
            "whats_this": QWhatsThis.enterWhatsThisMode,
        }

    def _open_help_contents(self) -> None:
        self._show_help_topic(self._current_help_topic)

    def _open_context_help(self) -> None:
        self._show_help_topic(self._current_help_topic)

    def _show_help_topic(self, topic_id: str) -> None:
        self._current_help_topic = topic_id
        HelpContentsDialog(topic_id, self).exec()

    def _open_sample_projects(self) -> None:
        dialog = SampleProjectsDialog(self)
        if (
            dialog.exec() == QDialog.DialogCode.Accepted
            and dialog.selected_project_path is not None
        ):
            self.open_model(dialog.selected_project_path)

    def _show_about(self) -> None:
        AboutDialog(self).exec()

    def _toggle_inputs(self, hidden: bool) -> None:
        left = self.main_splitter.widget(0)
        left.setVisible(not hidden)
        self.inputs_toggle.setText("Show Properties" if hidden else "Hide Properties")
        total_width = max(self.main_splitter.width(), self.width())
        right_width = self.main_splitter.sizes()[2] or 230
        if hidden:
            self.main_splitter.setSizes(
                (0, max(1, total_width - right_width), right_width)
            )
        else:
            left_width = 220
            self.main_splitter.setSizes(
                (
                    left_width,
                    max(1, total_width - left_width - right_width),
                    right_width,
                )
            )

    def _restore_layout_settings(self) -> None:
        settings = QSettings("Petronas", "StructuralSolver")
        geometry = settings.value("window/geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)
        main_state = settings.value("layout/mainSplitterV3")
        if main_state is not None:
            self.main_splitter.restoreState(main_state)
        dock_state = settings.value("layout/checksDockVisible")
        if dock_state is not None:
            dock_visible = (
                dock_state is True
                or str(dock_state).strip().lower() in {"1", "true", "yes"}
            )
            self.checks_dock.setVisible(dock_visible)
            self.diagnostics_toggle.setText(
                "Hide Warnings" if dock_visible else "Warnings"
            )
        inputs_state = settings.value("layout/inputsHidden")
        inputs_hidden = (
            inputs_state is not None
            and str(inputs_state).strip().lower() in {"1", "true", "yes"}
        )
        if inputs_hidden:
            self.inputs_toggle.setChecked(True)
        splitter_sizes = self.main_splitter.sizes()
        restore_columns = (
            len(splitter_sizes) != 3
            or splitter_sizes[1] <= 0
            or splitter_sizes[2] <= 0
            or (not inputs_hidden and splitter_sizes[0] <= 0)
        )
        if restore_columns:
            total_width = max(self.main_splitter.width(), self.width())
            right_width = 230
            left_width = 220
            if inputs_hidden:
                self.main_splitter.setSizes(
                    (0, max(1, total_width - right_width), right_width)
                )
            else:
                self.main_splitter.setSizes(
                    (
                        left_width,
                        max(1, total_width - left_width - right_width),
                        right_width,
                    )
                )
        tab_index = settings.value("layout/workspaceTabV4")
        if tab_index is None:
            previous_index = settings.value("layout/workspaceTabV3")
            if previous_index is not None:
                tab_index = {0: 0, 1: 0, 2: 1}.get(int(previous_index), 0)
            else:
                legacy_index = settings.value("layout/workspaceTabV2")
                legacy_indexes = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1}
                if legacy_index is not None:
                    tab_index = legacy_indexes.get(int(legacy_index), 0)
        if tab_index is not None:
            restored_index = int(tab_index)
            if 0 <= restored_index < self.dashboard_tabs.count():
                self.dashboard_tabs.setCurrentIndex(restored_index)

    def closeEvent(self, event) -> None:
        if self._export_worker is not None:
            self._show_error(
                "Export in progress",
                "Wait for the current export to finish before closing the editor.",
            )
            event.ignore()
            return
        if not self._resolve_pending_editor_changes("close the application"):
            event.ignore()
            return
        for worker in self._archive_workers:
            worker.wait()
        settings = QSettings("Petronas", "StructuralSolver")
        settings.setValue("window/geometry", self.saveGeometry())
        settings.setValue("layout/mainSplitterV3", self.main_splitter.saveState())
        settings.setValue("layout/checksDockVisible", self.checks_dock.isVisible())
        settings.setValue("layout/inputsHidden", self.inputs_toggle.isChecked())
        settings.setValue("layout/workspaceTabV4", self.dashboard_tabs.currentIndex())
        super().closeEvent(event)

    def set_model(
        self,
        model: StructuralModel,
        path: Optional[Path] = None,
        *,
        bridge_mode: Optional[str] = None,
    ) -> None:
        if not isinstance(model, StructuralModel):
            raise TypeError("model must be a StructuralModel")
        if self._export_worker is not None and model is not self.model:
            self._show_error(
                "Export in progress",
                "Wait for the current export to finish before opening another model.",
            )
            return
        if (
            self.model is not None
            and model is not self.model
            and not self._restoring_history
            and not self._resolve_unsaved_model_changes(
                "replace the current project"
            )
        ):
            return
        self.animation_controls.clear()
        self.animation_dialog.hide()
        self.animation_case_selector.clear()
        self.animation_case_selector.setEnabled(False)
        self._animation_kind_by_case.clear()
        self._animation_case_scope_by_case.clear()
        self._animation_wind_pressure_by_case.clear()
        self._animation_viewer_model_dirty = True
        self.model = model
        if model.display_unit_profile:
            try:
                self.display_units = UnitProfile.from_mapping(
                    model.display_unit_profile
                )
            except ValueError as error:
                self.display_units = self.input_units
                self._show_error(
                    "Invalid Saved Display Units",
                    f"The project unit profile is invalid:\n{error}\n"
                    "The application default will be used.",
                )
        self._has_completed_analysis = False
        self._member_force_recovery_cache.clear()
        self._member_response_cache.clear()
        self._unity_design_inputs.clear()
        self.model_path = path
        if not self._restoring_history:
            self._saved_model_snapshot = (
                self._snapshot_model() if path is not None else None
            )
        removed_duplicate_load_case = _remove_duplicate_service_lumped_case(model)
        if not self._restoring_history:
            self._undo_stack.clear()
            self._redo_stack.clear()
            self._update_history_buttons()
        self.solver_result = None
        self.combination_results.clear()
        self.combination_definitions.clear()
        self._refresh_combination_list()
        self._capture_bridge_connection_ends()
        self._populate_section_table()
        self._pending_section_edits = False
        self._pending_load_edits = False
        if bridge_mode is None:
            if path is None or not self._bridge_connection_ends:
                bridge_mode = "Pinned"
            else:
                bridge_mode = (
                    "Pinned"
                    if all(
                        (
                            model.members[member_id].releases_start
                            if is_start
                            else model.members[member_id].releases_end
                        )[4:6]
                        == (True, True)
                        for member_id, is_start in self._bridge_connection_ends
                    )
                    else "Rigid"
                )
        self._loading_controls = True
        self.bridge_mode.setCurrentText(bridge_mode)
        self.diaphragm_toggle.setChecked(False)
        self.use_diaphragms_toggle.setChecked(True)
        self._loading_controls = False
        self._apply_bridge_mode(bridge_mode, mark_stale=True)
        self._refresh_case_choices()
        self._populate_load_table(self.case_selector.currentText())
        self.viewer.set_model(model)
        self.viewer.set_axes_visible(self.global_axes_toggle.isChecked())
        self._apply_default_model_view_settings()

        assert self.results_panel is not None
        self.results_panel.set_model(model)
        self.results_panel.set_unit_profile(self.display_units)
        self._hide_embedded_results()
        for button in getattr(self, "viewport_result_buttons", ()):
            button.setChecked(False)
        self._pending_viewport_result_mode = None
        self.refresh_model_checks()
        self._update_stale_banner()
        self._refresh_dashboard_info()
        if removed_duplicate_load_case:
            self.statusBar().showMessage(
                "Removed duplicate Service Lumped Dead Load case.",
                8000,
            )
        source = str(path) if path is not None else "in-memory model"
        self._log_diagnostic(
            "INFO",
            f"Model opened: {source}; {len(model.nodes)} nodes, "
            f"{len(model.members)} members, {len(model.supports)} supports; "
            f"units={model.unit_system_name}",
        )

    def _snapshot_model(self) -> dict[str, object]:
        """Capture editable model state using only solver-independent values."""
        if self.model is None:
            return {}
        return {
            "project_name": self.model.project_name,
            "unit_system_name": self.model.unit_system_name,
            "nodes": [
                (node.id, node.x, node.y, node.z, node.story, node.grid)
                for node in sorted(
                    self.model.nodes.values(), key=lambda item: item.id
                )
            ],
            "members": [
                (
                    member.id,
                    member.start,
                    member.end,
                    member.member_type,
                    member.section_label,
                    member.material_label,
                    member.beta_deg,
                    tuple(member.releases_start),
                    tuple(member.releases_end),
                )
                for member in sorted(
                    self.model.members.values(), key=lambda item: item.id
                )
            ],
            "supports": [
                (support.node_id, tuple(support.restraints))
                for support in sorted(
                    self.model.supports.values(), key=lambda item: item.node_id
                )
            ],
            "diaphragms": [
                (
                    diaphragm.id,
                    diaphragm.name,
                    diaphragm.tower,
                    diaphragm.floor,
                    diaphragm.master_node,
                    tuple(diaphragm.node_ids),
                    tuple(diaphragm.dofs),
                )
                for diaphragm in sorted(
                    self.model.diaphragms.values(), key=lambda item: item.id
                )
            ],
            "load_cases": {
                name: {
                    node_id: tuple(values)
                    for node_id, values in sorted(nodal_loads.items())
                }
                for name, nodal_loads in sorted(self.model.load_cases.items())
            },
            "display_unit_profile": dict(self.model.display_unit_profile),
            "load_case_unit_profiles": {
                name: dict(units)
                for name, units in sorted(
                    self.model.load_case_unit_profiles.items()
                )
            },
            "analysis_assumptions": tuple(
                sorted(self.model.analysis_assumptions.items())
            ),
            "analysis_limits": tuple(sorted(self.model.analysis_limits.items())),
        }

    @staticmethod
    def _model_from_snapshot(snapshot: dict[str, object]) -> StructuralModel:
        nodes = {
            values[0]: Node(*values)
            for values in snapshot["nodes"]
        }
        members = {
            values[0]: Member(
                values[0],
                values[1],
                values[2],
                values[3],
                values[4],
                values[5],
                values[6],
                values[7],
                values[8],
            )
            for values in snapshot["members"]
        }
        supports = {
            values[0]: Support(values[0], values[1])
            for values in snapshot["supports"]
        }
        diaphragms = {
            values[0]: Diaphragm(
                values[0],
                values[1],
                values[2],
                values[3],
                values[4],
                values[5],
                values[6],
            )
            for values in snapshot["diaphragms"]
        }
        return StructuralModel(
            project_name=snapshot["project_name"],
            unit_system_name=snapshot["unit_system_name"],
            nodes=nodes,
            members=members,
            supports=supports,
            diaphragms=diaphragms,
            load_cases=snapshot["load_cases"],
            display_unit_profile=dict(snapshot["display_unit_profile"]),
            load_case_unit_profiles={
                name: dict(units)
                for name, units in snapshot["load_case_unit_profiles"].items()
            },
            analysis_assumptions=dict(snapshot["analysis_assumptions"]),
            analysis_limits=dict(snapshot["analysis_limits"]),
        )

    def _update_history_buttons(self) -> None:
        self.undo_button.setEnabled(bool(self._undo_stack))
        self.redo_button.setEnabled(bool(self._redo_stack))

    def _record_undo_state(self) -> None:
        if self.model is None or self._restoring_history:
            return
        self._undo_stack.append(self._snapshot_model())
        self._redo_stack.clear()
        self._update_history_buttons()

    def _restore_history_state(self, snapshot: dict[str, object]) -> None:
        self._restoring_history = True
        try:
            self.set_model(self._model_from_snapshot(snapshot), self.model_path)
        finally:
            self._restoring_history = False
        self._update_history_buttons()

    def undo(self) -> None:
        if self.model is None or not self._undo_stack:
            return
        self._redo_stack.append(self._snapshot_model())
        self._restore_history_state(self._undo_stack.pop())

    def redo(self) -> None:
        if self.model is None or not self._redo_stack:
            return
        self._undo_stack.append(self._snapshot_model())
        self._restore_history_state(self._redo_stack.pop())

    def _capture_bridge_connection_ends(self) -> None:
        assert self.model is not None
        bridge_ids = {
            member.id
            for member in self.model.members.values()
            if member.member_type.startswith(_BRIDGE_TYPE_PREFIX)
        }
        bridge_nodes = {
            node_id
            for member_id in bridge_ids
            for node_id in (
                self.model.members[member_id].start,
                self.model.members[member_id].end,
            )
        }
        nonbridge_nodes = {
            node_id
            for member in self.model.members.values()
            if member.id not in bridge_ids
            for node_id in (member.start, member.end)
        }
        connection_nodes = bridge_nodes & nonbridge_nodes
        ends = []
        for member_id in sorted(bridge_ids):
            member = self.model.members[member_id]
            if member.start in connection_nodes:
                ends.append((member_id, True))
            if member.end in connection_nodes:
                ends.append((member_id, False))
        self._bridge_connection_ends = tuple(ends)

    def _apply_bridge_mode(self, mode: str, *, mark_stale: bool) -> None:
        if self.model is None:
            return
        if not self._bridge_connection_ends:
            self.bridge_help.setText(
                "No bridge-to-tower shared member ends were detected; the "
                "connection toggle cannot alter this model."
            )
            return
        pinned = mode == "Pinned"
        for member_id, is_start in self._bridge_connection_ends:
            member = self.model.members[member_id]
            attribute = "releases_start" if is_start else "releases_end"
            releases = list(getattr(member, attribute))
            for dof in _ROTATIONAL_RELEASE_DOFS:
                releases[dof] = pinned
            setattr(member, attribute, tuple(releases))
        if mark_stale:
            self.model.mark_stale()
            self.solver_result = None
            self.combination_results.clear()
            self._member_response_cache.clear()
            if self.results_panel is not None:
                self.results_panel.set_results({})
            self._update_stale_banner()

    def set_bridge_mode(self, mode: str) -> None:
        if self._loading_controls:
            return
        self._record_undo_state()
        self._apply_bridge_mode(mode, mark_stale=True)

    def _settings_changed(self, _checked: bool) -> None:
        if self._loading_controls or self.model is None:
            return
        self.model.mark_stale()
        self.solver_result = None
        self.combination_results.clear()
        self._member_response_cache.clear()
        if self.results_panel is not None:
            self.results_panel.set_results({})
        self._update_stale_banner()

    def _populate_section_table(self) -> None:
        if self.model is None:
            return
        assignments: Dict[str, set[str]] = {}
        for member in self.model.members.values():
            assignments.setdefault(member.member_type, set()).add(
                member.section_label or ""
            )
        self.section_table.blockSignals(True)
        try:
            self.section_table.setRowCount(len(assignments))
            for row, (member_type, labels) in enumerate(sorted(assignments.items())):
                type_item = QTableWidgetItem(member_type)
                type_item.setFlags(
                    type_item.flags() & ~Qt.ItemFlag.ItemIsEditable
                )
                self.section_table.setItem(row, 0, type_item)
                section = next(iter(labels)) if len(labels) == 1 else ""
                section_item = QTableWidgetItem(section)
                self.section_table.setItem(row, 1, section_item)
                material_labels = {
                    member.material_label or ""
                    for member in self.model.members.values()
                    if member.member_type == member_type
                }
                material_label = (
                    next(iter(material_labels)) if len(material_labels) == 1 else ""
                )
                self.section_table.setItem(
                    row, 2, QTableWidgetItem(material_label)
                )
        finally:
            self.section_table.blockSignals(False)
        self.section_table.resizeColumnsToContents()

    def apply_sections_by_type(self) -> bool:
        if self.model is None:
            return False
        self._record_undo_state()
        try:
            known_sections = load_section_labels()
            assignments = {}
            material_assignments = {}
            for row in range(self.section_table.rowCount()):
                member_type = self.section_table.item(row, 0).text()
                section_label = self.section_table.item(row, 1).text().strip()
                if not section_label:
                    raise ValueError(f"{member_type}: section label is required")
                if section_label not in known_sections:
                    raise ValueError(
                        f"Unknown section {section_label!r} for {member_type}"
                    )
                load_section(section_label)
                assignments[member_type] = section_label
                material_item = self.section_table.item(row, 2)
                material_label = material_item.text().strip() if material_item else ""
                if material_label:
                    load_material(material_label)
                    material_assignments[member_type] = material_label
            for member in self.model.members.values():
                if member.member_type in assignments:
                    member.section_label = assignments[member.member_type]
                if member.member_type in material_assignments:
                    member.material_label = material_assignments[member.member_type]
        except (OSError, ValueError, TypeError) as error:
            self._show_error("Section assignment failed", str(error))
            return False
        self._pending_section_edits = False
        self._mark_model_edited()
        self.viewer.set_model(self.model)
        self.refresh_model_checks()
        return True

    def _refresh_case_choices(self) -> None:
        if self.model is None:
            return
        selected = self.case_selector.currentText()
        names = sorted(set(_BASIC_CASES) | set(self.model.load_cases))
        self.case_selector.blockSignals(True)
        self.case_selector.clear()
        self.case_selector.addItems(names)
        self.case_selector.setCurrentText(selected if selected in names else "D")
        self.case_selector.blockSignals(False)
        if getattr(self, "viewer", None) is not None:
            if self.viewer.model is self.model:
                self.viewer.refresh_load_case_choices()

    def _populate_load_table(self, case_name: str) -> None:
        case_profile = self._load_case_unit_profile(case_name)
        self.load_table.setHorizontalHeaderLabels(
            self._load_table_headers(case_profile)
        )
        if self.model is None or not case_name:
            self.load_table.setRowCount(0)
            self._displayed_load_case = case_name
            return
        loads = self.model.load_cases.get(case_name, {})
        self.load_table.blockSignals(True)
        try:
            self.load_table.setRowCount(len(loads))
            for row, (node_id, components) in enumerate(sorted(loads.items())):
                self.load_table.setItem(row, 0, QTableWidgetItem(str(node_id)))
                for dof, value in enumerate(components):
                    category = "Forces" if dof < 3 else "Moment"
                    self.load_table.setItem(
                        row,
                        dof + 1,
                        QTableWidgetItem(
                            f"{case_profile.from_si(value, category):.6g}"
                        ),
                    )
        finally:
            self.load_table.blockSignals(False)
        self.load_table.resizeColumnsToContents()
        self._displayed_load_case = case_name
        self._pending_load_edits = False

    def _load_case_selection_changed(self, case_name: str) -> None:
        if (
            self._pending_load_edits
            and self._displayed_load_case
            and case_name != self._displayed_load_case
        ):
            previous = self._displayed_load_case
            self.case_selector.blockSignals(True)
            self.case_selector.setCurrentText(previous)
            self.case_selector.blockSignals(False)
            if not self._resolve_pending_editor_changes(
                f"switch from {previous} to {case_name}"
            ):
                return
            self.case_selector.blockSignals(True)
            self.case_selector.setCurrentText(case_name)
            self.case_selector.blockSignals(False)
            self._populate_load_table(case_name)
            return
        self._populate_load_table(case_name)

    def _resolve_pending_editor_changes(self, action: str) -> bool:
        """Ask before applying or discarding staged load/section table edits."""
        if not (self._pending_load_edits or self._pending_section_edits):
            return True
        pending = []
        if self._pending_load_edits:
            pending.append("nodal load edits")
        if self._pending_section_edits:
            pending.append("section/material assignments")
        message = (
            f"You have unapplied {' and '.join(pending)}. "
            f"What would you like to do before you {action}?"
        )
        box = QMessageBox(self)
        box.setWindowTitle("Unapplied model edits")
        box.setText(message)
        box.setIcon(QMessageBox.Icon.Warning)
        apply_button = box.addButton(
            "Apply changes", QMessageBox.ButtonRole.AcceptRole
        )
        discard_button = box.addButton(
            "Discard changes", QMessageBox.ButtonRole.DestructiveRole
        )
        cancel_button = box.addButton(
            "Cancel", QMessageBox.ButtonRole.RejectRole
        )
        box.setDefaultButton(cancel_button)
        box.exec()
        clicked = box.clickedButton()
        if clicked is cancel_button or clicked is None:
            return False
        if clicked is apply_button:
            if self._pending_section_edits:
                self.apply_sections_by_type()
                if self._pending_section_edits:
                    return False
            if self._pending_load_edits and not self.apply_load_case():
                return False
            return True
        if clicked is discard_button:
            self._pending_section_edits = False
            self._pending_load_edits = False
            self._populate_section_table()
            self._populate_load_table(
                self._displayed_load_case or self.case_selector.currentText()
            )
            return True
        return False

    def _model_has_unsaved_changes(self) -> bool:
        if self.model is None:
            return False
        if self._pending_load_edits or self._pending_section_edits:
            return True
        return (
            self._saved_model_snapshot is None
            or self._snapshot_model() != self._saved_model_snapshot
        )

    def _resolve_unsaved_model_changes(self, action: str) -> bool:
        if not self._resolve_pending_editor_changes(action):
            return False
        if not self._model_has_unsaved_changes():
            return True

        box = QMessageBox(self)
        box.setWindowTitle("Unsaved Project Changes")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(
            "The current project has changes that have not been saved. "
            f"Save them before you {action}?"
        )
        save_button = box.addButton("Save", QMessageBox.ButtonRole.AcceptRole)
        discard_button = box.addButton(
            "Discard", QMessageBox.ButtonRole.DestructiveRole
        )
        cancel_button = box.addButton(
            "Cancel", QMessageBox.ButtonRole.RejectRole
        )
        box.setDefaultButton(cancel_button)
        box.exec()
        clicked = box.clickedButton()
        if clicked is save_button:
            return self.save_current_model()
        if clicked is discard_button:
            return True
        return False

    def _editor_table_edited(self, _item: QTableWidgetItem) -> None:
        if self.sender() is self.section_table:
            self._pending_section_edits = True
        elif self.sender() is self.load_table:
            self._pending_load_edits = True
            self._mark_model_edited()

    def _load_selected_row(self) -> None:
        if self.model is None:
            return
        selected_rows = sorted(
            {index.row() for index in self.load_table.selectedIndexes()}
        )
        if not selected_rows:
            return
        row = selected_rows[0]
        case_profile = self._load_case_unit_profile(
            self.case_selector.currentText()
        )
        try:
            self.node_input.setValue(int(self.load_table.item(row, 0).text()))
            for index, field in enumerate(self.force_inputs + self.moment_inputs):
                category = "Forces" if index < 3 else "Moment"
                displayed = float(self.load_table.item(row, index + 1).text())
                si_value = case_profile.to_si(displayed, category)
                field.setValue(self.input_units.from_si(si_value, category))
        except (ValueError, AttributeError):
            self._show_error(
                "Invalid load row",
                "The selected table row has an invalid node or load value.",
            )

    def add_or_update_nodal_load(self) -> None:
        if self.model is None:
            return
        node_id = self.node_input.value()
        if node_id not in self.model.nodes:
            self._show_error("Unknown node", f"Node {node_id} is not in the model.")
            return
        self._record_undo_state()
        input_values = [
            field.value() for field in self.force_inputs + self.moment_inputs
        ]
        case_profile = self._load_case_unit_profile(
            self.case_selector.currentText()
        )
        selected_rows = sorted(
            {index.row() for index in self.load_table.selectedIndexes()}
        )
        existing_row = next(
            (
                row
                for row in range(self.load_table.rowCount())
                if self.load_table.item(row, 0).text() == str(node_id)
            ),
            None,
        )
        row = (
            selected_rows[0]
            if selected_rows
            else existing_row
            if existing_row is not None
            else self.load_table.rowCount()
        )
        if row == self.load_table.rowCount():
            self.load_table.insertRow(row)
        self.load_table.setItem(row, 0, QTableWidgetItem(str(node_id)))
        for index, value in enumerate(input_values):
            category = "Forces" if index < 3 else "Moment"
            si_value = self.input_units.to_si(value, category)
            displayed = case_profile.from_si(si_value, category)
            self.load_table.setItem(
                row, index + 1, QTableWidgetItem(f"{displayed:.6g}")
            )
        self._pending_load_edits = True
        self._mark_model_edited()

    def remove_selected_load(self) -> None:
        rows = sorted(
            {index.row() for index in self.load_table.selectedIndexes()},
            reverse=True,
        )
        for row in rows:
            self.load_table.removeRow(row)
        if rows:
            self._record_undo_state()
            self._pending_load_edits = True
            self._mark_model_edited()

    def apply_load_case(self) -> bool:
        if self.model is None:
            return False
        case_name = self.case_selector.currentText().strip()
        if not case_name:
            self._show_error("Load case required", "Enter a load case ID.")
            return False
        case_profile = self._load_case_unit_profile(case_name)
        nodal_loads = {}
        try:
            for row in range(self.load_table.rowCount()):
                node_id = int(self.load_table.item(row, 0).text())
                if node_id not in self.model.nodes:
                    raise ValueError(f"Node {node_id} is not in the model.")
                if node_id in nodal_loads:
                    raise ValueError(f"Node {node_id} appears more than once.")
                display_values = [
                    float(self.load_table.item(row, column).text())
                    for column in range(1, 7)
                ]
                if any(not np.isfinite(value) for value in display_values):
                    raise ValueError(f"Node {node_id} has a non-finite load.")
                nodal_loads[node_id] = tuple(
                    case_profile.to_si(
                        value,
                        "Forces" if index < 3 else "Moment",
                    )
                    for index, value in enumerate(display_values)
                )
            self._record_undo_state()
            self.model.set_load_case(case_name, nodal_loads)
            self.model.set_load_case_unit_profile(
                case_name,
                dict(case_profile.units),
            )
        except (ValueError, TypeError, AttributeError) as error:
            self._show_error("Load case was not applied", str(error))
            return False
        self._pending_load_edits = False
        self._refresh_case_choices()
        self.case_selector.setCurrentText(case_name)
        self._mark_model_edited()
        self._displayed_load_case = case_name
        return True

    def generate_gravity_loads(self) -> bool:
        """Generate the three named gravity cases from entered floor pressures."""
        if self.model is None:
            return False
        dialog = GravityLoadDialog(self.model, self, self.input_units)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        try:
            from petronas_solver.loads.cases import generate_gravity_load_cases

            cases = generate_gravity_load_cases(self.model, dialog.build_inputs())
            self._record_undo_state()
            generated_cases = (cases.dead, cases.super_dead, cases.live)
            for case in generated_cases:
                case.store_on_model(self.model)
                self.model.set_load_case_unit_profile(
                    case.load_case.name,
                    dict(self.input_units.units),
                )
            self._refresh_case_choices()
            animation_cases = tuple(
                case.load_case.name for case in generated_cases
            )
            self._register_animation_case_scope(animation_cases, "gravity")
            animation_case = animation_cases[0]
            self.case_selector.setCurrentText(animation_case)
            self._populate_load_table(animation_case)
            self._mark_model_edited()
            LoadGeneratorReportDialog(
                "Gravity loads generated",
                gravity_report_tables(cases),
                gravity_calculation_sheet(cases),
                self,
            ).exec()
            self._pending_load_animation = (animation_case, "gravity")
            self._pending_wind_pressure = None
            self.start_solve()
            if self._worker is None:
                self._pending_load_animation = None
            self.statusBar().showMessage(
                "Gravity load cases generated; solving D, SDL, and LL.",
                8000,
            )
            return True
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            self._show_error("Gravity load generation failed", str(error))
            return False

    def generate_wind_loads(self) -> bool:
        """Generate X/Y wind cases and queue the selected direction for animation."""
        if self.model is None:
            return False
        dialog = WindLoadDialog(self.model, self, self.input_units)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        try:
            from petronas_solver.loads.wind import calculate_wind_loads

            analysis = calculate_wind_loads(self.model, dialog.build_inputs())
            self._record_undo_state()
            analysis.wind_x.store_on_model(self.model)
            analysis.wind_y.store_on_model(self.model)
            for case in (analysis.wind_x, analysis.wind_y):
                self.model.set_load_case_unit_profile(
                    case.load_case.name,
                    dict(self.input_units.units),
                )
            self._refresh_case_choices()
            selected_case = (
                analysis.wind_x
                if dialog.direction.currentData() == "WindX"
                else analysis.wind_y
            )
            animation_cases = (
                analysis.wind_x.load_case.name,
                analysis.wind_y.load_case.name,
            )
            self._register_animation_case_scope(animation_cases, "wind")
            for wind_case in (analysis.wind_x, analysis.wind_y):
                self._animation_wind_pressure_by_case[
                    wind_case.load_case.name
                ] = (wind_case.rows, wind_case.load_case.category)
            animation_case = selected_case.load_case.name
            self.case_selector.setCurrentText(animation_case)
            self._populate_load_table(animation_case)
            self._mark_model_edited()
            LoadGeneratorReportDialog(
                "Wind loads generated",
                wind_report_tables(analysis),
                wind_calculation_sheet(analysis),
                self,
            ).exec()
            self._pending_load_animation = (animation_case, "wind")
            self._pending_wind_pressure = (
                selected_case.rows,
                selected_case.load_case.category,
            )
            self.start_solve()
            if self._worker is None:
                self._pending_load_animation = None
                self._pending_wind_pressure = None
            self.statusBar().showMessage(
                "Wind X and Y cases generated; solving selected wind direction.",
                8000,
            )
            return True
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            self._show_error("Wind load generation failed", str(error))
            return False

    def generate_seismic_loads(self) -> bool:
        """Generate X/Y equivalent-static cases from stored gravity loads."""
        if self.model is None:
            return False
        dialog = SeismicLoadDialog(self.model, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        try:
            from petronas_solver.loads.cases import gravity_cases_from_model
            from petronas_solver.loads.seismic import calculate_seismic_loads

            gravity = gravity_cases_from_model(self.model)
            analysis = calculate_seismic_loads(self.model, gravity, dialog.build_inputs())
            self._record_undo_state()
            analysis.seismic_x.store_on_model(self.model)
            analysis.seismic_y.store_on_model(self.model)
            _store_load_vector(
                self.model,
                "Seismic Load -X",
                -analysis.seismic_x.vector,
            )
            _store_load_vector(
                self.model,
                "Seismic Load -Y",
                -analysis.seismic_y.vector,
            )
            animation_cases = (
                analysis.seismic_x.load_case.name,
                analysis.seismic_y.load_case.name,
                "Seismic Load -X",
                "Seismic Load -Y",
            )
            self._register_animation_case_scope(animation_cases, "seismic")
            for case_name in (
                analysis.seismic_x.load_case.name,
                analysis.seismic_y.load_case.name,
                "Seismic Load -X",
                "Seismic Load -Y",
            ):
                self.model.set_load_case_unit_profile(
                    case_name,
                    dict(self.input_units.units),
                )
            self._refresh_case_choices()
            seismic_x_case = analysis.seismic_x.load_case.name
            self.case_selector.setCurrentText(seismic_x_case)
            self._populate_load_table(seismic_x_case)
            self._mark_model_edited()
            LoadGeneratorReportDialog(
                "Seismic loads generated",
                seismic_report_tables(analysis),
                seismic_calculation_sheet(analysis),
                self,
            ).exec()
            self._pending_load_animation = (seismic_x_case, "seismic")
            self._pending_wind_pressure = None
            self.start_solve()
            if self._worker is None:
                self._pending_load_animation = None
            self.statusBar().showMessage(
                "Seismic X and Y cases generated; solving Seismic X.",
                8000,
            )
            return True
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            self._show_error("Seismic load generation failed", str(error))
            return False

    def _mark_model_edited(self) -> None:
        if self.model is None:
            return
        self.animation_controls.clear()
        self._animation_viewer_model_dirty = True
        self.animation_case_selector.clear()
        self.animation_case_selector.setEnabled(False)
        self.model.mark_stale()
        self.solver_result = None
        self.combination_results.clear()
        self._member_response_cache.clear()
        if self.results_panel is not None:
            self.results_panel.set_results({})
        self._update_stale_banner()

    def _update_stale_banner(self) -> None:
        stale = self.model is None or self.model.results_stale
        self.stale_banner.setText(
            "STALE — edit or solver settings changed; run SOLVE before relying "
            "on any displayed results."
            if stale
            else "CURRENT — results match the current model and solver settings."
        )
        set_style_state(self.stale_banner, "stale" if stale else "current")
        if self.results_panel is not None:
            self.results_panel.refresh_stale_state()
        self._refresh_dashboard_info()

    def refresh_model_checks(self) -> None:
        if self.model is None:
            self.checks_output.setPlainText("No model is open.")
            return
        issues = run_model_checks(self.model)
        errors = sum(issue.severity == "ERROR" for issue in issues)
        warnings = sum(issue.severity == "WARNING" for issue in issues)
        lines = [
            f"Model checks: {errors} errors, {warnings} warnings; "
            f"{len(issues)} total issues.",
        ]
        lines.extend(
            f"{issue.severity} [{issue.code}] {issue.message}"
            for issue in issues[:200]
        )
        if len(issues) > 200:
            lines.append(f"... {len(issues) - 200} additional issues omitted.")
        if not issues:
            lines.append("No model-check issues found.")
        self.checks_output.setPlainText("\n".join(lines))
        self._log_diagnostic(
            "INFO" if not issues else ("ERROR" if errors else "WARNING"),
            f"Model checks: {errors} errors, {warnings} warnings, "
            f"{len(issues)} total issues",
        )
        if hasattr(self, "check_summary"):
            self.check_summary.setText(
                "OK" if not issues else f"{errors} ERR / {warnings} WARN"
            )

    def start_skybridge_lab(self) -> None:
        """Preview, configure, and run bridge scenarios without editing the project."""
        if self.model is None:
            self._show_error("No model", "Open a model before starting Skybridge Lab.")
            return
        if self._worker is not None and self._worker.isRunning():
            self._show_error(
                "Analysis in progress",
                "Wait for the current Solve operation to finish before starting a study.",
            )
            return
        if self._skybridge_worker is not None and self._skybridge_worker.isRunning():
            return
        if self._pending_load_edits or self._pending_section_edits:
            self._show_error(
                "Unapplied model edits",
                "Apply or discard staged load and section edits before Skybridge Lab. "
                "The study will not commit or discard editor changes for you.",
            )
            return
        if not self.model.load_cases:
            self._show_error(
                "No load cases",
                "Add and apply at least one nodal load case before running a study.",
            )
            return

        try:
            detection = detect_bridge_members(self.model)
        except (ValueError, TypeError) as error:
            self._show_error("Bridge detection failed", str(error))
            return
        if not detection.member_ids:
            self._show_error(
                "No bridge members found",
                "No BRIDGE_* members or geometrically detectable inter-tower "
                "members were found. Add member type assignments or review the "
                "tower geometry before running Skybridge Lab.",
            )
            return

        selection = MemberSelectionDialog(self.model, detection, self)
        if selection.exec() != QDialog.DialogCode.Accepted:
            return
        definition = self._select_skybridge_combination()
        if definition is None:
            return
        case_aliases = self._available_combination_case_aliases(
            self.model.load_cases.keys()
        )
        try:
            load_vector = combination_load_vector(
                self.model, definition, case_aliases
            )
            scenarios = build_scenarios(
                self.model,
                selection.selected_member_ids,
                release_rotations=(4, 5),
            )
        except (ValueError, TypeError, KeyError) as error:
            self._show_error("Skybridge study setup failed", str(error))
            return

        self._skybridge_worker = SkybridgeStudyWorker(
            self.model,
            scenarios,
            load_vector,
            selection.selected_member_ids,
            selection.bridge_member_ids & selection.selected_member_ids,
            use_diaphragms=self.use_diaphragms_toggle.isChecked(),
            use_skybridge_diaphragms=self.diaphragm_toggle.isChecked(),
            parent=self,
        )
        self._skybridge_display_model = scenarios[2].model
        progress = QProgressDialog(
            "Preparing scenarios...", "Cancel", 0, 100, self
        )
        progress.setWindowTitle("Skybridge Lab")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.canceled.connect(self._skybridge_worker.cancel)
        self._skybridge_combination_name = definition.name
        self._skybridge_member_ids = tuple(sorted(selection.selected_member_ids))
        self._skybridge_worker.progress.connect(self._skybridge_progress_update)
        self._skybridge_worker.completed.connect(self._on_skybridge_completed)
        self._skybridge_worker.finished.connect(self._skybridge_worker_finished)
        self._skybridge_progress = progress
        self._skybridge_worker.start()
        self._set_editing_enabled(False)
        self._update_ribbon_availability()
        progress.exec()

    def _skybridge_progress_update(self, value: int, message: str) -> None:
        if self._skybridge_progress is None:
            return
        self._skybridge_progress.setLabelText(message)
        self._skybridge_progress.setValue(value)

    def _on_skybridge_completed(self, outcomes, cancelled: bool) -> None:
        self._skybridge_study_completed(
            outcomes,
            cancelled,
            self._skybridge_combination_name,
            self._skybridge_member_ids,
        )

    def _skybridge_worker_finished(self) -> None:
        self._skybridge_worker = None
        self._set_editing_enabled(True)
        self._update_ribbon_availability()

    def _select_skybridge_combination(self) -> Optional[CombinationDefinition]:
        """Select a session combination or create one using existing controls."""
        if self.model is None:
            return None
        definitions = self.combination_definitions
        sorted_definitions = sorted(
            definitions.values(), key=lambda value: value.id
        )
        labels = [f"{item.id} | {item.name}" for item in sorted_definitions]
        definitions_by_label = dict(zip(labels, sorted_definitions))
        create_label = "Create a combination..."
        choices = labels + [create_label]
        active = (
            self.results_panel.case_selector.currentText()
            if self.results_panel is not None
            else ""
        )
        active_index = next(
            (
                index
                for index, item in enumerate(sorted_definitions)
                if item.id == active
            ),
            0,
        )
        choice, accepted = QInputDialog.getItem(
            self,
            "Skybridge Lab — Load combination",
            "Select the combination to apply to all three scenarios:",
            choices,
            active_index if labels else 0,
            False,
        )
        if not accepted:
            return None
        if choice == create_label:
            aliases = self._available_combination_case_aliases(
                self.model.load_cases.keys()
            )
            if not aliases:
                self._show_error(
                    "No combination-compatible load cases",
                    "This project has no load case matching the supported "
                    "combination aliases (D, SD, L, WX, WY, EX, EY).",
                )
                return None
            dialog = CombinationDialog(aliases.keys(), self)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            definition = dialog.definition
            if definition is None:
                self._show_error(
                    "Combination was not created",
                    "The combination dialog returned no valid definition.",
                )
                return None
            if definition.id in self.combination_definitions:
                self._show_error(
                    "Duplicate combination ID",
                    f"Combination ID {definition.id!r} already exists.",
                )
                return None
            self.combination_definitions[definition.id] = definition
            self._refresh_combination_list()
            return definition
        return definitions_by_label.get(choice)

    def _skybridge_study_completed(
        self,
        outcomes,
        cancelled: bool,
        combination_name: str,
        selected_member_ids: Iterable[int],
    ) -> None:
        if self._skybridge_progress is not None:
            self._skybridge_progress.close()
            self._skybridge_progress = None
        self._update_ribbon_availability()
        if not outcomes:
            if cancelled:
                self.statusBar().showMessage(
                    "Skybridge Lab cancelled before a scenario finished.", 8000
                )
            return
        if cancelled:
            self.statusBar().showMessage(
                "Skybridge Lab cancelled; completed scenarios are shown.", 8000
            )
        if self.model is None:
            self._show_error(
                "Study results unavailable",
                "The project was closed before Skybridge Lab results could be shown.",
            )
            return
        results_model = self._skybridge_display_model
        if results_model is None:
            self._show_error(
                "Study results unavailable",
                "The copied scenario model is no longer available.",
            )
            return
        results = SkybridgeResultsDialog(
            results_model,
            outcomes,
            combination_name,
            selected_member_ids,
            self,
            cancelled=cancelled,
        )
        results.exec()

    def start_solve(self, *, background_precompute: bool = False) -> None:
        if self.model is None:
            self._show_error("No model", "Open a model before solving.")
            return
        if self._export_worker is not None:
            self._show_error(
                "Export in progress",
                "Wait for the current export to finish before starting analysis.",
            )
            return
        if self._skybridge_worker is not None and self._skybridge_worker.isRunning():
            self._show_error(
                "Skybridge Lab in progress",
                "Wait for or cancel the current Skybridge Lab study before solving.",
            )
            return
        if not self._resolve_pending_editor_changes("run the solver"):
            return
        if not self.model.load_cases:
            self._show_error(
                "No load cases",
                "Add and apply at least one named nodal load case before solving.",
            )
            return
        if self._worker is not None and self._worker.isRunning():
            return
        self.animation_controls.clear()
        deflection_requested = (
            self._pending_viewport_result_mode == "Deflection"
            or self._pending_load_animation is not None
        )
        if self._pending_load_animation is not None:
            self._pending_viewport_result_mode = "Deflection"
        elif self._pending_viewport_result_mode is None and not background_precompute:
            self._pending_viewport_result_mode = "Deflection"
        self.viewer.clear_result_overlay()
        self.model.mark_stale()
        self._log_diagnostic("INFO", "Solve started")
        self._update_stale_banner()
        self._set_editing_enabled(False)
        self.solve_button.setEnabled(False)
        self.progress.setRange(0, 0)
        self.progress_label.setText("Starting analysis...")
        case_aliases = self._available_combination_case_aliases(
            self.model.load_cases
        )
        self._member_response_cache.clear()
        self._worker = SolveWorker(
            self.model,
            use_diaphragms=self.use_diaphragms_toggle.isChecked(),
            use_skybridge_diaphragms=self.diaphragm_toggle.isChecked(),
            precompute_force_diagrams=(
                background_precompute or not deflection_requested
            ),
            combination_definitions=self.combination_definitions,
            case_aliases=case_aliases,
            cache_results_on_success=background_precompute,
            parent=self,
        )
        self._worker.progress.connect(self._solve_progress)
        self._worker.succeeded.connect(self._solve_succeeded)
        self._worker.failed.connect(self._solve_failed)
        self._update_ribbon_availability()
        self._worker.finished.connect(self._solve_finished)
        self._worker.start()

    def _solve_progress(self, _percent: int, message: str) -> None:
        self.progress_label.setText(message)
        self._log_diagnostic("INFO", message)

    def _solve_succeeded(self, result: SolverResult) -> None:
        if self.model is None:
            return
        self._member_force_recovery_cache.clear()
        self.solver_result = result
        self.model._mark_results_current()
        self._has_completed_analysis = True
        case_results = {name: result for name in result.load_cases}
        case_aliases = self._available_combination_case_aliases(
            result.load_cases
        )
        worker = self._worker
        if (
            worker is not None
            and getattr(worker, "prepared_solver_result", None) is result
        ):
            self.combination_results = dict(worker.combination_results)
            combination_errors = list(worker.combination_errors)
            envelope_warnings = list(worker.envelope_warnings)
            self._member_response_cache = dict(worker.member_response_cache)
            self._member_force_recovery_cache = dict(
                worker.member_force_diagram_cache
            )
        else:
            preparation = prepare_combination_results(
                self.model,
                result,
                self.combination_definitions,
                case_aliases,
                disabled_diaphragm_floors=(
                    ()
                    if self.diaphragm_toggle.isChecked()
                    else (41, 42)
                ),
            )
            self.combination_results = preparation.results
            combination_errors = list(preparation.combination_errors)
            envelope_warnings = list(preparation.envelope_warnings)
            self._member_response_cache = preparation.member_response_cache
        for message in combination_errors:
            self._log_diagnostic("WARNING", message)
        for message in envelope_warnings:
            self._log_diagnostic("WARNING", message)
        displayed: Dict[str, object] = dict(case_results)
        displayed.update(self.combination_results)
        assert self.results_panel is not None
        self.results_panel.set_results(displayed)
        self._log_diagnostic(
            "INFO",
            f"Solve finished: {len(result.load_cases)} load case result(s)",
        )
        self._update_stale_banner()
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        if combination_errors or envelope_warnings:
            self.progress_label.setText(
                "Analysis completed; review combination and envelope "
                "warnings in diagnostics."
            )
        elif not self.combination_results or len(displayed) == len(case_results):
            self.progress_label.setText("Analysis completed.")
        if envelope_warnings:
            self.statusBar().showMessage(envelope_warnings[0], 12000)
        self.refresh_model_checks()

    @staticmethod
    def _available_combination_case_aliases(
        case_names: Iterable[str],
    ) -> Dict[str, str]:
        available = set(case_names)
        aliases: Dict[str, str] = {}
        for alias, candidates in _COMBINATION_CASE_CANDIDATES.items():
            case_name = next(
                (candidate for candidate in candidates if candidate in available),
                None,
            )
            if case_name is not None:
                aliases[alias] = case_name
        return aliases

    def _refresh_combination_list(self) -> None:
        if self.results_panel is not None:
            self.results_panel.set_combination_definitions(
                tuple(self.combination_definitions.values())
            )
        if not hasattr(self, "combination_list"):
            return
        definitions = sorted(
            self.combination_definitions.values(), key=lambda item: item.id
        )
        self.combination_list.setRowCount(len(definitions))
        for row, definition in enumerate(definitions):
            values = [
                definition.id,
                definition.name,
                definition.category,
            ]
            for case in _COMBINATION_CASES:
                term = definition.factors.get(case)
                if term is None:
                    values.append("-")
                elif term.factor is None:
                    values.append(f"{term.direction:+d}*UNSET")
                else:
                    values.append(f"{term.direction * term.factor:+g}")
            values.extend((definition.status, definition.source))
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if column == len(values) - 1 and definition.source:
                    item.setToolTip(definition.source)
                self.combination_list.setItem(row, column, item)

    def _solve_failed(self, message: str) -> None:
        self._pending_viewport_result_mode = None
        self._pending_load_animation = None
        self._pending_wind_pressure = None
        self.animation_controls.clear()
        self._hide_result_loading()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress_label.setText("Analysis failed.")
        self._log_diagnostic("ERROR", f"Solve failed: {message}")
        self._show_error("Analysis failed", message)
        self._update_stale_banner()

    def _solve_finished(self) -> None:
        worker = self._worker
        cache_results = bool(
            worker is not None and worker.cache_results_on_success
        )
        cache_model = self.model
        cache_path = self.model_path
        if cache_results and cache_model is not None and cache_path is not None:
            QTimer.singleShot(
                0,
                lambda model=cache_model, path=cache_path: (
                    self._save_precomputed_results(model, path)
                ),
            )
        self.solve_button.setEnabled(True)
        self._set_editing_enabled(True)
        self._worker = None
        self._update_ribbon_availability()
        pending_mode = self._pending_viewport_result_mode
        self._pending_viewport_result_mode = None
        pending_animation = self._pending_load_animation
        pending_wind_pressure = self._pending_wind_pressure
        self._pending_wind_pressure = None
        if (
            pending_mode is not None
            and self.model is not None
            and not self.model.results_stale
            and self.solver_result is not None
        ):
            if pending_animation is not None and self.results_panel is not None:
                self.results_panel.case_selector.setCurrentText(
                    pending_animation[0]
                )
            self._show_results(pending_mode)
            self._pending_load_animation = None
            if pending_animation is not None and self.solver_result is not None:
                case_name, kind = pending_animation
                self._animation_kind_by_case[case_name] = kind
                if pending_wind_pressure is not None:
                    self._animation_wind_pressure_by_case[case_name] = (
                        pending_wind_pressure
                    )
                self._hide_embedded_results()
                self._open_animation_dialog(case_name)
        else:
            self._pending_load_animation = None
            self._hide_result_loading()

    def _save_precomputed_results(
        self, model: StructuralModel, path: Path
    ) -> None:
        if (
            self.model is not model
            or self.model_path != path
            or model.results_stale
            or self.solver_result is None
        ):
            return
        if self._save_model_to(path):
            self.progress_label.setText(
                "Analysis results cached for instant viewing next time."
            )

    def _set_editing_enabled(self, enabled: bool) -> None:
        self.edit_tabs.setEnabled(enabled)
        self.section_page.setEnabled(enabled)
        self.section_apply_button.setEnabled(enabled)
        self.open_button.setEnabled(enabled)
        self.open_csv_button.setEnabled(enabled)
        self.save_button.setEnabled(enabled)
        self.save_as_button.setEnabled(enabled)
        self.undo_button.setEnabled(enabled and bool(self._undo_stack))
        self.redo_button.setEnabled(enabled and bool(self._redo_stack))

    def add_combination(self) -> None:
        if self.solver_result is None:
            self._show_error(
                "Solve basic cases first",
                "Combinations are superposed only from solved basic cases.",
            )
            return
        case_aliases = self._available_combination_case_aliases(
            self.solver_result.load_cases
        )
        dialog = CombinationDialog(case_aliases, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        definition = dialog.definition
        if definition is None:
            self._show_error("Combination error", "No combination was created.")
            return
        if definition.id in self.combination_definitions:
            self._show_error(
                "Duplicate combination ID",
                f"Combination {definition.id!r} already exists.",
            )
            return
        self.combination_definitions[definition.id] = definition
        try:
            combine_solver_results(
                definition,
                {
                    alias: self.solver_result
                    for alias in definition.factors
                    if alias in case_aliases
                },
                case_aliases=case_aliases,
            )
        except CombinationError as error:
            del self.combination_definitions[definition.id]
            self._show_error("Combination was not evaluated", str(error))
            return
        preparation = prepare_combination_results(
            self.model,
            self.solver_result,
            self.combination_definitions,
            case_aliases,
            disabled_diaphragm_floors=(
                () if self.diaphragm_toggle.isChecked() else (41, 42)
            ),
            member_response_cache=self._member_response_cache,
        )
        if definition.id not in preparation.results:
            del self.combination_definitions[definition.id]
            message = next(
                (
                    error
                    for error in preparation.combination_errors
                    if definition.id in error
                ),
                f"Combination {definition.id!r} could not be evaluated.",
            )
            self._show_error("Combination was not evaluated", message)
            return
        self.combination_results = preparation.results
        self._member_response_cache = preparation.member_response_cache
        for message in preparation.combination_errors:
            self._log_diagnostic("WARNING", message)
        for message in preparation.envelope_warnings:
            self._log_diagnostic("WARNING", message)
        if preparation.envelope_warnings:
            self.statusBar().showMessage(
                preparation.envelope_warnings[0], 12000
            )
        self._refresh_combination_list()
        displayed: Dict[str, object] = {
            name: self.solver_result for name in self.solver_result.load_cases
        }
        displayed.update(self.combination_results)
        assert self.results_panel is not None
        self.results_panel.set_results(displayed)
        self._update_ribbon_availability()

    def open_model_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open structural model", "", "Model JSON (*.json)"
        )
        if path:
            self.open_model(Path(path))

    def open_model(self, path: Path) -> bool:
        try:
            model = load_model(path)
        except (OSError, ValueError, TypeError) as error:
            self._log_diagnostic("ERROR", f"Could not open model: {error}")
            self._show_error("Could not open model", str(error))
            return False
        self.set_model(model, path)
        if self.model is not model:
            return False
        self._record_recent_project(path)
        self._generate_petronas_demo_load_cases(path)
        self._load_saved_results(path, model)
        return True

    def _analysis_settings(self) -> tuple[bool, bool]:
        return (
            self.use_diaphragms_toggle.isChecked(),
            self.diaphragm_toggle.isChecked(),
        )

    def _load_saved_results(self, path: Path, model: StructuralModel) -> None:
        companion = results_path(path)
        if not companion.is_file():
            self._start_background_precompute()
            return
        try:
            results_id = read_results_id(path)
            if results_id is None:
                self._start_background_precompute()
                return
            fingerprint = model_fingerprint(model, results_id)
        except (OSError, TypeError, ValueError) as error:
            self._log_diagnostic("WARNING", f"Could not check saved results: {error}")
            self._start_background_precompute()
            return
        worker = SavedResultsWorker(
            companion, model, results_id, fingerprint, self._analysis_settings(),
            self.combination_definitions, self,
        )
        self._saved_results_worker = worker
        self._archive_workers.add(worker)
        worker.finished.connect(self._restore_saved_results)
        worker.finished.connect(worker.deleteLater)
        self.progress_label.setText("Loading saved analysis results...")
        worker.start()

    def _start_background_precompute(self) -> None:
        if self.model is None or not self.model.load_cases:
            return
        if self._worker is not None and self._worker.isRunning():
            return
        self.statusBar().showMessage(
            "No matching saved results found; precomputing all result views.",
            10000,
        )
        self.start_solve(background_precompute=True)

    def _restore_saved_results(self) -> None:
        worker = self.sender()
        self._archive_workers.discard(worker)
        if worker is not self._saved_results_worker:
            return
        self._saved_results_worker = None
        if worker.model is not self.model:
            return
        self._hide_result_loading()
        if self._worker is not None or self.solver_result is not None:
            if worker.pending_mode is not None:
                self._show_results(worker.pending_mode)
            return
        try:
            if (
                worker.fingerprint != model_fingerprint(self.model, worker.results_id)
                or worker.initial_settings != self._analysis_settings()
                or worker.initial_definitions != self.combination_definitions
            ):
                raise ValueError("model or analysis inputs changed while loading")
            saved = worker.results
            if saved is None:
                raise ValueError(worker.error)
            displayed = {case: saved.solver_result for case in saved.solver_result.load_cases}
            displayed.update(saved.combinations)
            if set(saved.solver_result.load_cases) != set(self.model.load_cases):
                raise ValueError("saved load cases do not match the model")
            member_ids = np.asarray(sorted(self.model.members), dtype=np.int64)
            if set(saved.diagrams) != set(displayed) or any(
                not np.array_equal(diagram.member_ids, member_ids)
                for diagram in saved.diagrams.values()
            ):
                raise ValueError("saved force diagrams do not match the model")
        except (AttributeError, OSError, TypeError, ValueError) as error:
            self.progress_label.setText("Saved results unavailable. Run Solve for current results.")
            self._log_diagnostic("WARNING", f"Saved results unavailable: {error}")
            self._start_background_precompute()
        else:
            self._loading_controls = True
            try:
                self.use_diaphragms_toggle.setChecked(saved.use_diaphragms)
                self.diaphragm_toggle.setChecked(saved.use_skybridge_diaphragms)
            finally:
                self._loading_controls = False
            self.combination_definitions = saved.definitions
            self.solver_result = saved.solver_result
            self.combination_results = saved.combinations
            self._member_response_cache = saved.member_responses
            self._member_force_recovery_cache = saved.diagrams
            self.model._mark_results_current()
            self._refresh_combination_list()
            self.results_panel.set_results(displayed)
            self._update_stale_banner()
            self.progress_label.setText("Saved analysis results loaded.")
        if worker.pending_mode is not None:
            self._show_results(worker.pending_mode)

    def _generate_petronas_demo_load_cases(self, path: Path) -> None:
        if (
            self.model is None
            or path.resolve() != _PETRONAS_DEMO_MODEL.resolve()
        ):
            return
        from petronas_solver.loads.demo_inputs import demo_combination_table

        if all(name in self.model.load_cases for name in _PETRONAS_DEMO_CASES):
            self.combination_definitions = dict(
                demo_combination_table().definitions
            )
            self._refresh_combination_list()
            return
        try:
            from petronas_solver.loads.cases import generate_gravity_load_cases
            from petronas_solver.loads.demo_inputs import (
                demo_gravity_inputs,
                demo_seismic_inputs,
                demo_wind_inputs,
            )
            from petronas_solver.loads.seismic import calculate_seismic_loads
            from petronas_solver.loads.wind import calculate_wind_loads

            model = self.model
            gravity = generate_gravity_load_cases(
                model, demo_gravity_inputs(model)
            )
            wind = calculate_wind_loads(model, demo_wind_inputs(model))
            seismic = calculate_seismic_loads(
                model,
                gravity,
                demo_seismic_inputs(),
            )
            service_dead = gravity.dead.vector + gravity.super_dead.vector
            vectors = {
                "Dead Load": gravity.dead.vector,
                "SUPER DEAD - floor finish, ceiling, services, partitions": (
                    gravity.super_dead.vector
                ),
                "Service Dead Load": service_dead,
                "Live Load": gravity.live.vector,
                "Wind Load +X": wind.wind_x.vector,
                "Wind Load -X": -wind.wind_x.vector,
                "Wind Load +Y": wind.wind_y.vector,
                "Wind Load -Y": -wind.wind_y.vector,
                "Seismic Load +X": seismic.seismic_x.vector,
                "Seismic Load -X": -seismic.seismic_x.vector,
                "Seismic Load +Y": seismic.seismic_y.vector,
                "Seismic Load -Y": -seismic.seismic_y.vector,
            }
            for case_name, vector in vectors.items():
                if case_name not in model.load_cases:
                    _store_load_vector(model, case_name, vector)

            self.combination_definitions = dict(
                demo_combination_table().definitions
            )
            self._refresh_combination_list()
            _remove_duplicate_service_lumped_case(model)
            self._refresh_case_choices()
            self.case_selector.setCurrentText("Dead Load")
            self._populate_load_table("Dead Load")
            self._mark_model_edited()
            self.statusBar().showMessage(
                "Demo gravity, wind, and seismic cases generated from illustrative, "
                "UNVERIFIED inputs. Review before analysis.",
                12000,
            )
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            self._show_error("Demo load-case generation failed", str(error))

    def open_csv_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Petronas node CSV", "", "CSV files (*.csv)"
        )
        if not path:
            return
        nodes_path = Path(path)
        members_path = nodes_path.with_name("member_incidences.csv")
        try:
            model = load_petronas_csv(nodes_path, members_path)
        except (OSError, ValueError, TypeError) as error:
            self._log_diagnostic("ERROR", f"Could not open CSV model: {error}")
            self._show_error("Could not open Petronas CSV model", str(error))
            return
        self.set_model(model, bridge_mode="Pinned")

    def save_current_model(self) -> bool:
        if self.model is None:
            self._show_error("No model", "There is no model to save.")
            return False
        if self.model_path is None:
            return self.save_model_as_dialog()
        return self._save_model_to(self.model_path)

    def save_model_as_dialog(self) -> bool:
        if self.model is None:
            self._show_error("No model", "There is no model to save.")
            return False
        path, _ = QFileDialog.getSaveFileName(
            self, "Save structural model", "", "Model JSON (*.json)"
        )
        if not path:
            return False
        destination = Path(path)
        if destination.suffix.lower() != ".json":
            destination = destination.with_suffix(".json")
        if not self._save_model_to(destination):
            return False
        self.model_path = destination
        return True

    def _save_model_to(self, path: Path) -> bool:
        assert self.model is not None
        if not self._resolve_pending_editor_changes("save the model"):
            return False
        results_id = (
            uuid4().hex
            if self.solver_result is not None and not self.model.results_stale
            else None
        )
        try:
            save_model(self.model, path, results_id=results_id)
        except (OSError, ValueError, TypeError) as error:
            self._show_error("Could not save model", str(error))
            return False
        self._saved_model_snapshot = self._snapshot_model()
        self._record_recent_project(path)
        self.progress_label.setText(f"Saved {path}")
        if results_id is not None:
            try:
                self._save_current_results(path, results_id)
            except (OSError, TypeError, ValueError, RuntimeError) as error:
                self._show_error(
                    "Model saved without updated results",
                    f"Could not save the analysis companion file: {error}",
                )
            else:
                self.progress_label.setText(f"Saved model and analysis results for {path.name}")
        return True

    def _save_current_results(self, path: Path, results_id: str) -> None:
        displacements = {
            name: case.displacements
            for name, case in self.solver_result.load_cases.items()
        }
        displacements.update(
            {name: case.displacements for name, case in self.combination_results.items()}
        )
        self._member_force_recovery_cache.update(
            recover_member_force_diagrams(
                self.model,
                {name: vector for name, vector in displacements.items()
                 if name not in self._member_force_recovery_cache},
            )
        )
        use_diaphragms, use_skybridge_diaphragms = self._analysis_settings()
        saved = SavedResults(
            use_diaphragms, use_skybridge_diaphragms,
            self.combination_definitions, self.solver_result,
            self.combination_results, self._member_response_cache,
            {name: self._member_force_recovery_cache[name] for name in displacements},
        )
        save_results(results_path(path), model_fingerprint(self.model, results_id), saved)

    def _show_error(self, title: str, message: str) -> None:
        self._log_diagnostic("ERROR", f"{title}: {message}")
        QMessageBox.warning(self, title, message)


def run_editor(model: Optional[StructuralModel] = None) -> int:
    """Start the Qt application, creating QApplication only when needed."""
    application = QApplication.instance()
    if application is None:
        application = QApplication([])
    window = EditorWindow(model)
    window.show()
    return application.exec()
