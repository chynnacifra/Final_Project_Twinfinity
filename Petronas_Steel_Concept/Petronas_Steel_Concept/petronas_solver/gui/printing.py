"""Print preview and report printing for the structural model editor."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import io
import json
from pathlib import Path
import re
from typing import Mapping, Optional, Sequence, Tuple

from PySide6.QtCore import QMarginsF, QRectF, QSettings, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QImage,
    QPageLayout,
    QPageSize,
    QPainter,
    QPen,
    QStandardItem,
    QStandardItemModel,
)
from PySide6.QtPrintSupport import (
    QPrintPreviewWidget,
    QPrinter,
    QPrinterInfo,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from petronas_solver.core.model import StructuralModel
from petronas_solver.core.solver import SolverResult
from petronas_solver.gui.exporters import (
    ExportTable,
    IMPERIAL,
    METRIC,
    _get_result,
    _model_tables,
    _profile,
    _result_tables,
)
from petronas_solver.loads.combinations import CombinedResult


class PrintError(ValueError):
    """Raised when print settings or report content cannot be rendered."""


@dataclass(frozen=True)
class PrintOptions:
    printer: str
    content: str
    case_id: Optional[str]
    paper_size: str
    orientation: str
    margin_mode: str
    custom_margins: Tuple[float, float, float, float]
    font_family: str
    font_size: int
    page_selection: str
    page_range: str
    scale: str
    color: str
    unit_key: str
    decimals: int
    copies: int
    header: str
    footer: str
    show_header: bool
    show_footer: bool
    show_page_numbers: bool
    project_title: str
    prepared_by: str
    show_date: bool
    repeat_table_headers: bool


@dataclass(frozen=True)
class PrintPage:
    title: str
    units: str = ""
    headers: Tuple[str, ...] = ()
    rows: Tuple[Tuple[object, ...], ...] = ()
    image: Optional[QImage] = None
    segments: Tuple[
        Tuple[Tuple[float, float], Tuple[float, float], str], ...
    ] = ()
    support_points: Tuple[Tuple[float, float], ...] = ()


_PAPER_SIZES = {
    "A4": QPageSize.PageSizeId.A4,
    "A3": QPageSize.PageSizeId.A3,
    "A2": QPageSize.PageSizeId.A2,
    "A1": QPageSize.PageSizeId.A1,
    "Letter": QPageSize.PageSizeId.Letter,
    "Legal": QPageSize.PageSizeId.Legal,
    "Tabloid": QPageSize.PageSizeId.Tabloid,
}
_PAGE_SIZE_LOOKUP = {value: key for key, value in _PAPER_SIZES.items()}
_MARGIN_PRESETS = {
    "Normal": (15.0, 15.0, 15.0, 15.0),
    "Narrow": (6.35, 6.35, 6.35, 6.35),
    "Wide": (25.4, 25.4, 25.4, 25.4),
}
_CONTENT_OPTIONS = (
    ("model_view", "Model view"),
    ("input_tables", "Input tables"),
    ("results_tables", "Results tables"),
    ("diagrams", "Diagrams"),
    ("full_report", "Full report"),
)
_DIAGRAM_MODES = ("Reactions", "Axial", "Shear", "Moment")
_PRINT_SETTINGS_KEY = "print/default-options"
_PAGE_RANGE_RE = re.compile(r"^\d+(?:\s*-\s*\d+)?(?:\s*,\s*\d+(?:\s*-\s*\d+)?)*$")


class PrintPreviewDialog(QDialog):
    """Modal print settings dialog with a live Qt print preview."""

    def __init__(
        self,
        model: StructuralModel,
        solver_result: Optional[SolverResult],
        combinations: Mapping[str, CombinedResult],
        results: Mapping[str, object],
        member_force_cache: Mapping[str, object],
        *,
        has_current_results: bool,
        last_analysis_is_stale: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        if not isinstance(model, StructuralModel):
            raise TypeError("model must be a StructuralModel")
        self.model = model
        self.solver_result = solver_result
        self.combinations = dict(combinations)
        self.results = dict(results)
        self.member_force_cache = dict(member_force_cache)
        self.has_current_results = has_current_results
        self._pages_cache: dict[Tuple[object, ...], Tuple[PrintPage, ...]] = {}
        self._render_error = ""
        self._printer_infos = {
            info.printerName(): info
            for info in QPrinterInfo.availablePrinters()
        }
        self._printer_names = tuple(self._printer_infos)
        self.printer = QPrinter(QPrinter.PrinterMode.ScreenResolution)
        self.printer.setResolution(300)
        self.settings = QSettings("Petronas", "StructuralSolver")
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(160)
        self._preview_timer.timeout.connect(self._refresh_preview)

        self.setWindowTitle("Print Preview")
        self.setModal(True)
        self.resize(1240, 820)
        self.setMinimumSize(980, 650)

        outer = QVBoxLayout(self)
        content = QHBoxLayout()
        outer.addLayout(content, 1)

        settings_scroll = QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setMinimumWidth(350)
        settings_panel = QWidget()
        settings_layout = QVBoxLayout(settings_panel)
        settings_layout.setContentsMargins(6, 6, 6, 6)
        settings_scroll.setWidget(settings_panel)
        content.addWidget(settings_scroll)

        self._build_controls(settings_layout)
        self.preview = QPrintPreviewWidget(self.printer, self)
        self.preview.setZoomMode(QPrintPreviewWidget.ZoomMode.FitInView)
        self.preview.paintRequested.connect(self._paint_preview)
        content.addWidget(self.preview, 1)
        self._update_custom_margin_controls(self.margin_combo.currentText())
        self._update_page_range_controls(
            self.page_selection_combo.currentText()
        )

        self.status_label = QLabel("Preview is ready.")
        self.status_label.setWordWrap(True)
        outer.addWidget(self.status_label)
        buttons = QHBoxLayout()
        self.reset_button = QPushButton("Reset")
        self.save_default_button = QPushButton("Save as default")
        buttons.addWidget(self.reset_button)
        buttons.addWidget(self.save_default_button)
        buttons.addStretch(1)
        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel
        )
        self.print_button = self.button_box.addButton(
            "Print", QDialogButtonBox.ButtonRole.AcceptRole
        )
        buttons.addWidget(self.button_box)
        outer.addLayout(buttons)
        self.button_box.accepted.connect(self._print)
        self.button_box.rejected.connect(self.reject)
        self.reset_button.clicked.connect(self._reset_defaults)
        self.save_default_button.clicked.connect(self._save_defaults)

        self._load_defaults()
        if last_analysis_is_stale:
            self.status_label.setText(
                "The model changed after its last analysis. Results tables, "
                "diagrams, and the full report are disabled until analysis is rerun."
            )
        elif not has_current_results:
            self.status_label.setText(
                "Run analysis to enable results tables, diagrams, and the full report."
            )
        self._update_printer_capabilities()
        self._schedule_preview()

    def _build_controls(self, parent_layout: QVBoxLayout) -> None:
        printer_group = QGroupBox("Printer and page")
        printer_form = QFormLayout(printer_group)
        self.printer_combo = QComboBox()
        self.printer_combo.addItem("Save as PDF", "pdf")
        for printer_name in self._printer_names:
            self.printer_combo.addItem(printer_name, printer_name)
        printer_form.addRow("Printer:", self.printer_combo)

        self.paper_combo = QComboBox()
        printer_form.addRow("Paper size:", self.paper_combo)
        self.orientation_combo = QComboBox()
        self.orientation_combo.addItems(("Portrait", "Landscape"))
        printer_form.addRow("Orientation:", self.orientation_combo)
        parent_layout.addWidget(printer_group)

        margin_group = QGroupBox("Margins")
        margin_layout = QVBoxLayout(margin_group)
        self.margin_combo = QComboBox()
        self.margin_combo.addItems(("Normal", "Narrow", "Wide", "Custom"))
        margin_layout.addWidget(self.margin_combo)
        self.custom_margin_widget = QWidget()
        custom_layout = QGridLayout(self.custom_margin_widget)
        custom_layout.setContentsMargins(0, 0, 0, 0)
        self.margin_spins = {}
        for index, (label, row, column) in enumerate(
            (
                ("Top (mm)", 0, 0),
                ("Right (mm)", 0, 2),
                ("Bottom (mm)", 1, 0),
                ("Left (mm)", 1, 2),
            )
        ):
            spin = QDoubleSpinBox()
            spin.setRange(0.0, 100.0)
            spin.setDecimals(1)
            spin.setSingleStep(1.0)
            spin.setValue(15.0)
            self.margin_spins[index] = spin
            custom_layout.addWidget(QLabel(label), row, column)
            custom_layout.addWidget(spin, row, column + 1)
        margin_layout.addWidget(self.custom_margin_widget)
        parent_layout.addWidget(margin_group)

        content_group = QGroupBox("Content and pages")
        content_form = QFormLayout(content_group)
        self.content_combo = QComboBox()
        self.content_model = QStandardItemModel(self.content_combo)
        self.content_combo.setModel(self.content_model)
        for key, label in _CONTENT_OPTIONS:
            item = QStandardItem(label)
            item.setData(key, Qt.ItemDataRole.UserRole)
            if key in {"results_tables", "diagrams", "full_report"} and not self.has_current_results:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                item.setToolTip("Run analysis before printing analysis results.")
            self.content_model.appendRow(item)
        content_form.addRow("Content:", self.content_combo)

        self.case_combo = QComboBox()
        self.case_combo.addItems(
            sorted(
                set(self.results)
                | set(self.combinations)
                | (
                    set(self.solver_result.load_cases)
                    if self.solver_result is not None
                    else set()
                )
            )
        )
        self.case_combo.setEnabled(self.has_current_results)
        content_form.addRow("Load case or combination:", self.case_combo)

        self.page_selection_combo = QComboBox()
        self.page_selection_combo.addItems(("All", "Current", "Custom range"))
        content_form.addRow("Pages:", self.page_selection_combo)
        self.page_range_edit = QLineEdit()
        self.page_range_edit.setPlaceholderText("Example: 1-3, 5")
        self.page_range_edit.setEnabled(False)
        content_form.addRow("Custom page range:", self.page_range_edit)

        self.scale_combo = QComboBox()
        self.scale_combo.addItems(
            ("Fit to page", "1:100", "1:200", "1:500", "1:1000")
        )
        content_form.addRow("Scale:", self.scale_combo)
        parent_layout.addWidget(content_group)

        typography_group = QGroupBox("Typography and output")
        typography_form = QFormLayout(typography_group)
        self.font_combo = QComboBox()
        self.font_combo.addItems(QFontDatabase.families())
        if not self.font_combo.count():
            self.font_combo.addItem("Arial")
        self.font_size_spin = QSpinBox()
        self.font_size_spin.setRange(8, 16)
        self.font_size_spin.setValue(10)
        font_row = QWidget()
        font_layout = QHBoxLayout(font_row)
        font_layout.setContentsMargins(0, 0, 0, 0)
        font_layout.addWidget(self.font_combo, 1)
        font_layout.addWidget(self.font_size_spin)
        typography_form.addRow("Font family / size (pt):", font_row)

        self.color_combo = QComboBox()
        typography_form.addRow("Color:", self.color_combo)
        self.unit_combo = QComboBox()
        self.unit_combo.addItem("Metric", METRIC.key)
        self.unit_combo.addItem("Imperial", IMPERIAL.key)
        typography_form.addRow("Units:", self.unit_combo)
        self.decimal_spin = QSpinBox()
        self.decimal_spin.setRange(0, 10)
        self.decimal_spin.setValue(3)
        typography_form.addRow("Decimal places:", self.decimal_spin)
        self.copies_spin = QSpinBox()
        self.copies_spin.setRange(1, 99)
        self.copies_spin.setValue(1)
        self.copies_label = QLabel("Copies:")
        typography_form.addRow(self.copies_label, self.copies_spin)
        parent_layout.addWidget(typography_group)

        header_group = QGroupBox("Header and footer")
        header_form = QFormLayout(header_group)
        self.project_title_edit = QLineEdit(self.model.project_name)
        header_form.addRow("Project title:", self.project_title_edit)
        self.prepared_by_edit = QLineEdit()
        header_form.addRow("Prepared by:", self.prepared_by_edit)
        self.header_edit = QLineEdit("Petronas Structural Solver")
        header_form.addRow("Header text:", self.header_edit)
        self.footer_edit = QLineEdit(
            "Academic concept model - not for actual design."
        )
        header_form.addRow("Footer text:", self.footer_edit)
        self.show_header_checkbox = QCheckBox("Print header")
        self.show_header_checkbox.setChecked(True)
        self.show_footer_checkbox = QCheckBox("Print footer")
        self.show_footer_checkbox.setChecked(True)
        self.show_page_numbers_checkbox = QCheckBox("Print page numbers")
        self.show_page_numbers_checkbox.setChecked(True)
        self.show_date_checkbox = QCheckBox("Print date")
        self.show_date_checkbox.setChecked(True)
        self.repeat_headers_checkbox = QCheckBox(
            "Repeat table headers on each page"
        )
        self.repeat_headers_checkbox.setChecked(True)
        checks = QGridLayout()
        for index, checkbox in enumerate(
            (
                self.show_header_checkbox,
                self.show_footer_checkbox,
                self.show_page_numbers_checkbox,
                self.show_date_checkbox,
                self.repeat_headers_checkbox,
            )
        ):
            checks.addWidget(checkbox, index // 2, index % 2)
        header_form.addRow(checks)
        parent_layout.addWidget(header_group)

        self.capabilities_label = QLabel()
        self.capabilities_label.setWordWrap(True)
        parent_layout.addWidget(self.capabilities_label)
        parent_layout.addStretch(1)

        for combo in (
            self.printer_combo,
            self.paper_combo,
            self.orientation_combo,
            self.margin_combo,
            self.content_combo,
            self.case_combo,
            self.page_selection_combo,
            self.scale_combo,
            self.font_combo,
            self.color_combo,
            self.unit_combo,
        ):
            combo.currentIndexChanged.connect(self._settings_changed)
        for spin in (
            *self.margin_spins.values(),
            self.font_size_spin,
            self.decimal_spin,
            self.copies_spin,
        ):
            spin.valueChanged.connect(self._settings_changed)
        for checkbox in (
            self.show_header_checkbox,
            self.show_footer_checkbox,
            self.show_page_numbers_checkbox,
            self.show_date_checkbox,
            self.repeat_headers_checkbox,
        ):
            checkbox.toggled.connect(self._settings_changed)
        for line_edit in (
            self.page_range_edit,
            self.project_title_edit,
            self.prepared_by_edit,
            self.header_edit,
            self.footer_edit,
        ):
            line_edit.textChanged.connect(self._settings_changed)
        self.printer_combo.currentIndexChanged.connect(
            self._update_printer_capabilities
        )
        self.margin_combo.currentTextChanged.connect(
            self._update_custom_margin_controls
        )
        self.page_selection_combo.currentTextChanged.connect(
            self._update_page_range_controls
        )

    def _load_defaults(self) -> None:
        self._update_printer_capabilities()
        stored = self.settings.value(_PRINT_SETTINGS_KEY)
        if not stored:
            default_name = QPrinterInfo.defaultPrinterName()
            if default_name and default_name in self._printer_names:
                self.printer_combo.setCurrentIndex(
                    self.printer_combo.findData(default_name)
                )
            return
        try:
            values = json.loads(str(stored))
            if not isinstance(values, dict):
                raise ValueError("Saved print defaults are not a settings object.")
            printer = values.get("printer", "pdf")
            printer_index = self.printer_combo.findData(printer)
            if printer_index < 0:
                raise ValueError(
                    f"Saved printer {printer!r} is no longer available."
                )
            self.printer_combo.setCurrentIndex(printer_index)
            self._update_printer_capabilities()
            self._set_combo_text(self.paper_combo, values.get("paper_size", "A4"))
            self._set_combo_text(
                self.orientation_combo, values.get("orientation", "Portrait")
            )
            self._set_combo_text(
                self.margin_combo, values.get("margin_mode", "Normal")
            )
            content_index = self.content_combo.findData(
                values.get("content", "model_view")
            )
            if (
                content_index >= 0
                and self.content_model.item(content_index).isEnabled()
            ):
                self.content_combo.setCurrentIndex(content_index)
            self._set_combo_text(
                self.page_selection_combo, values.get("page_selection", "All")
            )
            self._set_combo_text(self.scale_combo, values.get("scale", "Fit to page"))
            self._set_combo_data(
                self.color_combo, values.get("color", self.color_combo.currentData())
            )
            self._set_combo_data(self.unit_combo, values.get("unit_key", "metric"))
            case_id = values.get("case_id")
            if case_id and self.case_combo.findText(case_id) >= 0:
                self._set_combo_text(self.case_combo, case_id)
            self.page_range_edit.setText(str(values.get("page_range", "")))
            self.font_combo.setCurrentText(
                str(values.get("font_family", self.font_combo.currentText()))
            )
            self.font_size_spin.setValue(int(values.get("font_size", 10)))
            self.decimal_spin.setValue(int(values.get("decimals", 3)))
            self.copies_spin.setValue(int(values.get("copies", 1)))
            self.header_edit.setText(
                str(values.get("header", self.header_edit.text()))
            )
            self.footer_edit.setText(
                str(values.get("footer", self.footer_edit.text()))
            )
            self.show_header_checkbox.setChecked(
                bool(values.get("show_header", True))
            )
            self.show_footer_checkbox.setChecked(
                bool(values.get("show_footer", True))
            )
            self.show_page_numbers_checkbox.setChecked(
                bool(values.get("show_page_numbers", True))
            )
            self.show_date_checkbox.setChecked(bool(values.get("show_date", True)))
            self.repeat_headers_checkbox.setChecked(
                bool(values.get("repeat_table_headers", True))
            )
            self.project_title_edit.setText(
                str(values.get("project_title", self.model.project_name))
            )
            self.prepared_by_edit.setText(str(values.get("prepared_by", "")))
            margins = values.get("custom_margins", (15.0, 15.0, 15.0, 15.0))
            if not isinstance(margins, (tuple, list)) or len(margins) != 4:
                raise ValueError("Saved custom margins must have four values.")
            for spin, margin in zip(self.margin_spins.values(), margins):
                spin.setValue(float(margin))
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            QMessageBox.warning(
                self,
                "Print Defaults",
                f"Saved print defaults could not be loaded: {error}",
            )
            self._reset_defaults()

    @staticmethod
    def _set_combo_text(combo: QComboBox, value: str) -> None:
        index = combo.findText(str(value))
        if index < 0:
            raise ValueError(f"Saved option {value!r} is not available.")
        combo.setCurrentIndex(index)

    @staticmethod
    def _set_combo_data(combo: QComboBox, value: str) -> None:
        index = combo.findData(value)
        if index < 0:
            raise ValueError(f"Saved option {value!r} is not available.")
        combo.setCurrentIndex(index)

    def _update_printer_capabilities(self, *_args) -> None:
        printer_name = self.printer_combo.currentData()
        if printer_name == "pdf":
            supported_sizes = set(_PAPER_SIZES.values())
            color_modes = (
                QPrinter.ColorMode.Color,
                QPrinter.ColorMode.GrayScale,
            )
            self.printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
            self.printer.setPrinterName("")
            self.printer.setResolution(300)
            self.capabilities_label.setText(
                "PDF output supports all listed paper sizes, orientations, and "
                "rendered color modes."
            )
        else:
            info = self._printer_infos.get(str(printer_name))
            if info is None:
                self._disable_printing("The selected printer is unavailable.")
                return
            supported_sizes = {
                page_size.id()
                for page_size in info.supportedPageSizes()
                if page_size.id() in _PAGE_SIZE_LOOKUP
            }
            color_modes = tuple(info.supportedColorModes())
            self.printer.setOutputFormat(QPrinter.OutputFormat.NativeFormat)
            self.printer.setPrinterName(str(printer_name))
            resolutions = info.supportedResolutions()
            self.printer.setResolution(
                300 if 300 in resolutions else max(resolutions, default=300)
            )
            self.capabilities_label.setText(
                f"Showing paper sizes and color modes supported by {printer_name}."
            )

        selected_size = self.paper_combo.currentText()
        self.paper_combo.blockSignals(True)
        self.paper_combo.clear()
        for paper_name, page_id in _PAPER_SIZES.items():
            if page_id in supported_sizes:
                self.paper_combo.addItem(paper_name, page_id)
        self.paper_combo.blockSignals(False)
        if not self.paper_combo.count():
            self._disable_printing(
                "This printer does not report support for the requested paper sizes."
            )
            return
        selected_index = self.paper_combo.findText(selected_size)
        self.paper_combo.setCurrentIndex(
            selected_index if selected_index >= 0 else 0
        )

        selected_color = self.color_combo.currentData()
        self.color_combo.blockSignals(True)
        self.color_combo.clear()
        if QPrinter.ColorMode.Color in color_modes:
            self.color_combo.addItem("Color", "color")
        if QPrinter.ColorMode.GrayScale in color_modes:
            self.color_combo.addItem("Grayscale", "grayscale")
        if color_modes:
            self.color_combo.addItem("Black and White", "black_white")
        self.color_combo.blockSignals(False)
        if self.color_combo.count():
            color_index = self.color_combo.findData(selected_color)
            self.color_combo.setCurrentIndex(
                color_index if color_index >= 0 else 0
            )
        else:
            self._disable_printing(
                "This printer does not report support for a color mode."
            )
            return

        self.preview.setEnabled(True)
        supports_copies = self.printer.supportsMultipleCopies()
        self.copies_spin.setVisible(supports_copies)
        self.copies_label.setVisible(supports_copies)
        self.copies_spin.setEnabled(supports_copies)
        if not supports_copies:
            self.copies_spin.setValue(1)
            self.copies_spin.setToolTip(
                "The selected printer does not support multiple copies."
            )
        else:
            self.copies_spin.setToolTip("")
        self.print_button.setEnabled(True)
        self._apply_printer_page_layout()
        self._schedule_preview()

    def _disable_printing(self, message: str) -> None:
        self.capabilities_label.setText(message)
        self.print_button.setEnabled(False)
        self.preview.setEnabled(False)

    def _update_custom_margin_controls(self, mode: str) -> None:
        self.custom_margin_widget.setEnabled(mode == "Custom")
        self._settings_changed()

    def _update_page_range_controls(self, mode: str) -> None:
        self.page_range_edit.setEnabled(mode == "Custom range")
        self._settings_changed()

    def _settings_changed(self, *_args) -> None:
        self._pages_cache.clear()
        self._apply_printer_page_layout()
        self._schedule_preview()

    def _schedule_preview(self) -> None:
        self._preview_timer.start()

    def _refresh_preview(self) -> None:
        self.preview.updatePreview()

    def _margin_values(self) -> Tuple[float, float, float, float]:
        mode = self.margin_combo.currentText()
        if mode == "Custom":
            return tuple(spin.value() for spin in self.margin_spins.values())
        return _MARGIN_PRESETS[mode]

    def _apply_printer_page_layout(self) -> None:
        if not self.paper_combo.count():
            return
        layout = self.printer.pageLayout()
        page_id = self.paper_combo.currentData()
        if page_id is None:
            return
        layout.setPageSize(QPageSize(page_id))
        layout.setOrientation(
            QPageLayout.Orientation.Portrait
            if self.orientation_combo.currentText() == "Portrait"
            else QPageLayout.Orientation.Landscape
        )
        top, right, bottom, left = self._margin_values()
        if not layout.setMargins(QMarginsF(left, top, right, bottom)):
            self.capabilities_label.setText(
                "The selected printer cannot apply these margins. Increase the "
                "custom margin values or choose a preset."
            )
            self.print_button.setEnabled(False)
            return
        elif self.printer_combo.currentData() == "pdf":
            self.capabilities_label.setText(
                "PDF output supports all listed paper sizes, orientations, and "
                "rendered color modes."
            )
        if not self.printer.setPageLayout(layout):
            self.capabilities_label.setText(
                "The selected printer rejected the current page layout."
            )
            self.print_button.setEnabled(False)
            return
        self.printer.setColorMode(
            QPrinter.ColorMode.Color
            if self.color_combo.currentData() == "color"
            else QPrinter.ColorMode.GrayScale
        )

    def _options(self) -> PrintOptions:
        content_item = self.content_model.item(self.content_combo.currentIndex())
        if content_item is None or not content_item.isEnabled():
            raise PrintError("Choose an available print content option.")
        return PrintOptions(
            printer=str(self.printer_combo.currentData()),
            content=str(content_item.data(Qt.ItemDataRole.UserRole)),
            case_id=self.case_combo.currentText().strip() or None,
            paper_size=self.paper_combo.currentText(),
            orientation=self.orientation_combo.currentText(),
            margin_mode=self.margin_combo.currentText(),
            custom_margins=self._margin_values(),
            font_family=self.font_combo.currentText(),
            font_size=self.font_size_spin.value(),
            page_selection=self.page_selection_combo.currentText(),
            page_range=self.page_range_edit.text().strip(),
            scale=self.scale_combo.currentText(),
            color=str(self.color_combo.currentData()),
            unit_key=str(self.unit_combo.currentData()),
            decimals=self.decimal_spin.value(),
            copies=self.copies_spin.value(),
            header=self.header_edit.text().strip(),
            footer=self.footer_edit.text().strip(),
            show_header=self.show_header_checkbox.isChecked(),
            show_footer=self.show_footer_checkbox.isChecked(),
            show_page_numbers=self.show_page_numbers_checkbox.isChecked(),
            project_title=(
                self.project_title_edit.text().strip()
                or self.model.project_name
            ),
            prepared_by=self.prepared_by_edit.text().strip(),
            show_date=self.show_date_checkbox.isChecked(),
            repeat_table_headers=self.repeat_headers_checkbox.isChecked(),
        )

    def _current_page_dimensions(
        self, options: PrintOptions
    ) -> Tuple[float, float]:
        size = QPageSize(_PAPER_SIZES[options.paper_size]).size(
            QPageSize.Unit.Point
        )
        width, height = size.width(), size.height()
        if options.orientation == "Landscape":
            return max(width, height), min(width, height)
        return min(width, height), max(width, height)

    def _page_margins_points(
        self, options: PrintOptions
    ) -> Tuple[float, float, float, float]:
        top, right, bottom, left = options.custom_margins
        if options.margin_mode != "Custom":
            top, right, bottom, left = _MARGIN_PRESETS[options.margin_mode]
        factor = 72.0 / 25.4
        return top * factor, right * factor, bottom * factor, left * factor

    def _table_pages(
        self,
        title: str,
        table: ExportTable,
        options: PrintOptions,
    ) -> Tuple[PrintPage, ...]:
        width, height = self._current_page_dimensions(options)
        top, _right, bottom, _left = self._page_margins_points(options)
        line_height = options.font_size * 1.55
        heading_height = options.font_size * 5.2
        available_height = height - top - bottom - heading_height
        first_rows = max(1, int(available_height / line_height) - 1)
        continuation_rows = max(1, int(available_height / line_height))
        rows = table.rows or (("No entries",),)
        pages = []
        offset = 0
        page_index = 0
        while offset < len(rows):
            capacity = first_rows if page_index == 0 else continuation_rows
            chunk = rows[offset : offset + capacity]
            pages.append(
                PrintPage(
                    title=title if page_index == 0 else f"{title} (continued)",
                    units=table.units,
                    headers=table.headers
                    if page_index == 0 or options.repeat_table_headers
                    else (),
                    rows=tuple(chunk),
                )
            )
            offset += len(chunk)
            page_index += 1
        return tuple(pages)

    def _model_view_page(
        self, options: PrintOptions, units_key: str
    ) -> PrintPage:
        units = _profile(units_key)
        projected = {
            node_id: (
                (node.x - node.y) * 0.8660254037844386 * units.length_factor,
                (node.z + 0.5 * (node.x + node.y)) * units.length_factor,
            )
            for node_id, node in self.model.nodes.items()
        }
        colors = {
            "COLUMN": "#263746",
            "BEAM": "#687782",
            "BRACE": "#176B87",
        }
        segments = []
        for member in self.model.members.values():
            member_type = member.member_type.upper()
            category = (
                "BRACE"
                if "BRACE" in member_type
                or "DIAGONAL" in member_type
                or "CROSS" in member_type
                else "COLUMN"
                if "COLUMN" in member_type
                or "LEG" in member_type
                or "MAST" in member_type
                else "BEAM"
            )
            segments.append(
                (
                    projected[member.start],
                    projected[member.end],
                    colors[category],
                )
            )
        return PrintPage(
            title="3D Model View",
            units=f"Geometry: {units.length_unit}",
            segments=tuple(segments),
            support_points=tuple(
                projected[node_id] for node_id in self.model.supports
            ),
        )

    def _model_table_pages(
        self, options: PrintOptions
    ) -> Tuple[PrintPage, ...]:
        units = _profile(options.unit_key)
        tables = _model_tables(
            self.model,
            ("nodes", "members", "sections", "materials", "supports", "loads"),
            units,
            options.decimals,
        )
        return tuple(
            page
            for key, table in tables.items()
            for page in self._table_pages(
                f"Input Table: {key.replace('_', ' ').title()}",
                table,
                options,
            )
        )

    def _result_table_pages(
        self, options: PrintOptions
    ) -> Tuple[PrintPage, ...]:
        if not self.has_current_results:
            raise PrintError(
                "Run analysis again before printing analysis results."
            )
        result = _get_result(
            self.model,
            self.solver_result,
            self.combinations,
            options.case_id,
        )
        units = _profile(options.unit_key)

        def update_progress(message: str) -> None:
            self.status_label.setText(message)
            self.status_label.repaint()

        tables, warnings = _result_tables(
            self.model,
            result,
            options.case_id or "",
            ("displacements", "reactions", "member_end_forces", "drift", "summary"),
            units,
            options.decimals,
            update_progress,
        )
        pages = tuple(
            page
            for _key, table in tables.items()
            for page in self._table_pages(
                f"{options.case_id}: {table.headers[0]}",
                table,
                options,
            )
        )
        if warnings:
            pages += (
                PrintPage(
                    title="Analysis Notes",
                    units=units.description,
                    rows=tuple((warning,) for warning in warnings),
                ),
            )
        return pages

    def _diagram_pages(self, options: PrintOptions) -> Tuple[PrintPage, ...]:
        if not self.has_current_results:
            raise PrintError("Run analysis before printing diagrams.")
        if not options.case_id:
            raise PrintError("Select a solved load case or combination.")
        from petronas_solver.gui.results_panel import _build_result_figure

        pages = []
        for mode in _DIAGRAM_MODES:
            self.status_label.setText(f"Preparing {mode.lower()} diagram preview...")
            self.status_label.repaint()
            figure = _build_result_figure(
                self.model,
                self.results,
                options.case_id,
                mode,
                self.member_force_cache,
            )
            stream = io.BytesIO()
            try:
                figure.savefig(
                    stream,
                    format="png",
                    dpi=140,
                    bbox_inches="tight",
                )
            finally:
                import matplotlib.pyplot as plt

                plt.close(figure)
            image = QImage.fromData(stream.getvalue(), "PNG")
            if image.isNull():
                raise PrintError(f"Could not render the {mode} diagram.")
            pages.append(
                PrintPage(
                    title=f"{mode} Diagram — {options.case_id}",
                    units=f"Output units: {_profile(options.unit_key).description}",
                    image=image,
                )
            )
        return tuple(pages)

    def _build_pages(self, options: PrintOptions) -> Tuple[PrintPage, ...]:
        cache_key = (
            options.content,
            options.case_id,
            options.unit_key,
            options.decimals,
            options.repeat_table_headers,
            options.paper_size,
            options.orientation,
            options.margin_mode,
            options.custom_margins,
            options.font_size,
            options.scale,
        )
        cached = self._pages_cache.get(cache_key)
        if cached is not None:
            return cached

        if options.content == "model_view":
            pages = (self._model_view_page(options, options.unit_key),)
        elif options.content == "input_tables":
            pages = self._model_table_pages(options)
        elif options.content == "results_tables":
            pages = self._result_table_pages(options)
        elif options.content == "diagrams":
            pages = self._diagram_pages(options)
        elif options.content == "full_report":
            pages = (
                PrintPage(
                    title=options.project_title,
                    units=(
                        f"Prepared by: {options.prepared_by or 'Not specified'}"
                    ),
                    rows=(
                        ("Project", self.model.project_name),
                        ("Print date", date.today().isoformat()),
                        ("Units", _profile(options.unit_key).description),
                        ("Load case or combination", options.case_id or "N/A"),
                        (
                            "Notice",
                            "Academic concept model - not for actual design.",
                        ),
                    ),
                ),
                self._model_view_page(options, options.unit_key),
                *self._model_table_pages(options),
                *self._result_table_pages(options),
                *self._diagram_pages(options),
            )
        else:
            raise PrintError(f"Unsupported print content {options.content!r}.")
        self._pages_cache[cache_key] = tuple(pages)
        return tuple(pages)

    def _paint_preview(self, printer: QPrinter) -> None:
        try:
            options = self._options()
            pages = self._build_pages(options)
            self._render_pages(printer, pages, options, range(len(pages)))
            self.status_label.setText(
                f"Preview: {len(pages)} page(s) — {options.content.replace('_', ' ')}."
            )
        except (
            PrintError,
            OSError,
            ValueError,
            TypeError,
            RuntimeError,
            KeyError,
        ) as error:
            self._render_error = str(error)
            self.status_label.setText(f"Preview unavailable: {error}")

    def _render_pages(
        self,
        printer: QPrinter,
        pages: Sequence[PrintPage],
        options: PrintOptions,
        indexes: Sequence[int],
    ) -> None:
        if not indexes:
            raise PrintError("The selected page range contains no pages.")
        if not printer.setPageLayout(self.printer.pageLayout()):
            raise PrintError(
                "The selected printer rejected the paper size, orientation, "
                "or margins."
            )
        painter = QPainter()
        if not painter.begin(printer):
            raise PrintError("Could not start the printer or PDF output.")
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            for output_index, page_index in enumerate(indexes):
                if output_index:
                    if not printer.newPage():
                        raise PrintError("The printer could not start a new page.")
                self.status_label.setText(
                    f"Printing page {output_index + 1} of {len(indexes)}..."
                )
                self.status_label.repaint()
                self._draw_page(
                    painter,
                    printer,
                    pages[page_index],
                    options,
                    page_index + 1,
                    len(pages),
                )
        finally:
            painter.end()
        if printer.printerState() == QPrinter.PrinterState.Error:
            raise PrintError("The selected printer reported an output error.")

    def _draw_page(
        self,
        painter: QPainter,
        printer: QPrinter,
        page: PrintPage,
        options: PrintOptions,
        page_number: int,
        page_count: int,
    ) -> None:
        resolution = max(printer.resolution(), 72)
        painter.save()
        painter.scale(resolution / 72.0, resolution / 72.0)
        rect = printer.pageLayout().paintRect(QPageLayout.Unit.Point)
        painter.setClipRect(rect)
        left, top, right, bottom = (
            rect.left(),
            rect.top(),
            rect.right(),
            rect.bottom(),
        )
        font = QFont(options.font_family)
        font.setPointSize(options.font_size)
        painter.setFont(font)
        painter.setPen(QColor("#263746"))
        if options.show_header and options.header:
            painter.drawText(
                left,
                top + options.font_size,
                options.header,
            )
        title_font = QFont(options.font_family)
        title_font.setBold(True)
        title_font.setPointSize(options.font_size + 2)
        painter.setFont(title_font)
        title_y = top + options.font_size * (
            3.0 if options.show_header and options.header else 1.5
        )
        painter.drawText(left, title_y, page.title)
        painter.setFont(font)
        y = title_y + options.font_size * 1.5
        note_parts = [
            part
            for part in (
                options.project_title,
                page.units,
                f"Scale: {options.scale}",
                f"Load case: {options.case_id}" if options.case_id else "",
                f"Prepared by: {options.prepared_by}" if options.prepared_by else "",
                f"Date: {date.today().isoformat()}" if options.show_date else "",
            )
            if part
        ]
        painter.setPen(QColor("#52616B"))
        painter.drawText(left, y, " | ".join(note_parts))
        y += options.font_size * 1.5
        content_bottom = bottom - options.font_size * 2.5

        if page.image is not None:
            image = page.image
            if options.color == "black_white":
                image = image.convertToFormat(QImage.Format.Format_Mono)
            available = rect.adjusted(
                6.0,
                y - rect.top() + 5.0,
                -6.0,
                -(rect.bottom() - content_bottom),
            )
            image_rect = image.rect()
            if image_rect.width() and image_rect.height():
                scale = min(
                    available.width() / image_rect.width(),
                    available.height() / image_rect.height(),
                )
                target = QRectF(
                    available.center().x() - image_rect.width() * scale / 2.0,
                    available.center().y() - image_rect.height() * scale / 2.0,
                    image_rect.width() * scale,
                    image_rect.height() * scale,
                )
                painter.drawImage(target, image)
        elif page.segments or page.support_points:
            self._draw_structure(
                painter,
                page,
                options,
                QRectF(left, y, right - left, content_bottom - y),
            )
        elif page.headers:
            self._draw_table(
                painter,
                page,
                options,
                left,
                y,
                right - left,
                content_bottom,
            )
        elif page.rows:
            row_height = options.font_size * 1.8
            for row in page.rows:
                if y + row_height > content_bottom:
                    break
                painter.drawText(
                    QRectF(left, y, right - left, row_height),
                    Qt.AlignmentFlag.AlignLeft
                    | Qt.AlignmentFlag.AlignVCenter,
                    " | ".join(str(value) for value in row),
                )
                y += row_height

        if options.show_footer and options.footer:
            painter.setPen(QColor("#52616B"))
            painter.drawText(
                left,
                bottom - options.font_size * 1.4,
                options.footer,
            )
        if options.show_page_numbers:
            painter.drawText(
                QRectF(left, bottom - options.font_size * 1.4, right - left, options.font_size * 1.5),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"Page {page_number} of {page_count}",
            )
        painter.restore()

    def _draw_table(
        self,
        painter: QPainter,
        page: PrintPage,
        options: PrintOptions,
        left: float,
        top: float,
        width: float,
        bottom: float,
    ) -> None:
        row_height = options.font_size * 1.55
        headers = page.headers
        columns = max(len(headers), max((len(row) for row in page.rows), default=1))
        column_width = width / columns
        if headers:
            painter.setFont(QFont(options.font_family, options.font_size, QFont.Weight.Bold))
            painter.setPen(QColor("#1F4E79"))
            for index, header in enumerate(headers):
                cell = QRectF(left + index * column_width, top, column_width, row_height)
                painter.drawText(
                    cell,
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    _elide_text(painter, header, cell.width() - 3.0),
                )
            top += row_height
            painter.setPen(QPen(QColor("#AAB4BC"), 0.5))
            painter.drawLine(left, top, left + width, top)
            painter.setFont(QFont(options.font_family, options.font_size))
        painter.setPen(QColor("#263746"))
        for row in page.rows:
            if top + row_height > bottom:
                break
            for index in range(columns):
                value = row[index] if index < len(row) else ""
                cell = QRectF(left + index * column_width, top, column_width, row_height)
                painter.drawText(
                    cell,
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    _elide_text(painter, str(value), cell.width() - 3.0),
                )
            top += row_height
            painter.setPen(QPen(QColor("#D7DEE3"), 0.25))
            painter.drawLine(left, top, left + width, top)
            painter.setPen(QColor("#263746"))

    def _draw_structure(
        self,
        painter: QPainter,
        page: PrintPage,
        options: PrintOptions,
        area: "QRectF",
    ) -> None:
        all_points = [
            point
            for start, end, _color in page.segments
            for point in (start, end)
        ] + list(page.support_points)
        if not all_points:
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, "No model geometry.")
            return
        xs = [point[0] for point in all_points]
        ys = [point[1] for point in all_points]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span_x = max(max_x - min_x, 1e-9)
        span_y = max(max_y - min_y, 1e-9)
        if options.scale == "Fit to page":
            draw_scale = min(
                area.width() / span_x,
                area.height() / span_y,
            )
        else:
            denominator = int(options.scale.split(":", 1)[1])
            units = _profile(options.unit_key)
            real_mm_per_unit = 1000.0 / units.length_factor
            draw_scale = real_mm_per_unit / denominator * 72.0 / 25.4
            if (
                span_x * draw_scale > area.width()
                or span_y * draw_scale > area.height()
            ):
                raise PrintError(
                    f"The model view does not fit at {options.scale}. "
                    "Choose Fit to page or a smaller drawing scale."
                )
        origin_x = area.center().x() - span_x * draw_scale / 2.0
        origin_y = area.center().y() + span_y * draw_scale / 2.0

        def map_point(point: Tuple[float, float]) -> Tuple[float, float]:
            return (
                origin_x + (point[0] - min_x) * draw_scale,
                origin_y - (point[1] - min_y) * draw_scale,
            )

        for start, end, color in page.segments:
            line_color = (
                QColor("#000000")
                if options.color == "black_white"
                else QColor(color)
            )
            painter.setPen(QPen(line_color, 0.8))
            x1, y1 = map_point(start)
            x2, y2 = map_point(end)
            painter.drawLine(round(x1), round(y1), round(x2), round(y2))
        painter.setPen(
            QPen(
                QColor("#000000")
                if options.color == "black_white"
                else QColor("#C0392B"),
                0.8,
            )
        )
        radius = max(2.0, options.font_size * 0.35)
        for point in page.support_points:
            x, y = map_point(point)
            painter.drawEllipse(QRectF(x - radius, y - radius, radius * 2, radius * 2))
        painter.setPen(QColor("#52616B"))
        painter.setFont(QFont(options.font_family, options.font_size - 1))
        painter.drawText(
            QRectF(area.left(), area.bottom() - options.font_size * 1.5, area.width(), options.font_size * 1.5),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "Columns   Beams   Braces   Supports",
        )

    def _selected_page_indexes(
        self, options: PrintOptions, page_count: int
    ) -> Tuple[int, ...]:
        if options.page_selection == "All":
            return tuple(range(page_count))
        if options.page_selection == "Current":
            page = max(1, min(self.preview.currentPage(), page_count))
            return (page - 1,)
        if not _PAGE_RANGE_RE.fullmatch(options.page_range):
            raise PrintError(
                "Enter a custom page range such as 1-3 or 1, 3-5."
            )
        selected = set()
        for part in options.page_range.split(","):
            bounds = [int(value.strip()) for value in part.split("-")]
            start = bounds[0]
            end = bounds[-1]
            if start < 1 or end > page_count or start > end:
                raise PrintError(
                    f"Page range {part.strip()!r} is outside 1-{page_count}."
                )
            selected.update(range(start - 1, end))
        return tuple(sorted(selected))

    def _print(self) -> None:
        try:
            options = self._options()
            if (
                options.content in {"results_tables", "diagrams", "full_report"}
                and not self.has_current_results
            ):
                raise PrintError("Run analysis before printing results.")
            if options.content in {"results_tables", "diagrams", "full_report"} and not options.case_id:
                raise PrintError("Select a solved load case or combination.")
            pages = self._build_pages(options)
            indexes = self._selected_page_indexes(options, len(pages))
            if options.printer == "pdf":
                path, _ = QFileDialog.getSaveFileName(
                    self,
                    "Save print output as PDF",
                    f"{_safe_stem(options.project_title)}.pdf",
                    "PDF files (*.pdf)",
                )
                if not path:
                    return
                if not path.lower().endswith(".pdf"):
                    path += ".pdf"
                if Path(path).exists():
                    answer = QMessageBox.question(
                        self,
                        "Overwrite PDF",
                        f"{path} already exists. Overwrite it?",
                        QMessageBox.StandardButton.Yes
                        | QMessageBox.StandardButton.Cancel,
                        QMessageBox.StandardButton.Cancel,
                    )
                    if answer != QMessageBox.StandardButton.Yes:
                        return
                self.printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
                self.printer.setOutputFileName(path)
            else:
                self.printer.setOutputFormat(QPrinter.OutputFormat.NativeFormat)
                self.printer.setPrinterName(options.printer)
            self.printer.setCopyCount(options.copies)
            self.printer.setColorMode(
                QPrinter.ColorMode.Color
                if options.color == "color"
                else QPrinter.ColorMode.GrayScale
            )
            self._render_pages(self.printer, pages, options, indexes)
            self.status_label.setText(
                f"Print completed: {len(indexes)} page(s)."
            )
            if options.printer == "pdf":
                QMessageBox.information(
                    self,
                    "Print complete",
                    f"PDF saved to {self.printer.outputFileName()}",
                )
        except (
            PrintError,
            OSError,
            ValueError,
            TypeError,
            RuntimeError,
            KeyError,
        ) as error:
            QMessageBox.critical(self, "Print failed", str(error))

    def _save_defaults(self) -> None:
        options = self._options()
        values = {
            "printer": options.printer,
            "paper_size": options.paper_size,
            "orientation": options.orientation,
            "margin_mode": options.margin_mode,
            "custom_margins": options.custom_margins,
            "content": options.content,
            "case_id": options.case_id,
            "page_selection": options.page_selection,
            "page_range": options.page_range,
            "scale": options.scale,
            "font_family": options.font_family,
            "font_size": options.font_size,
            "color": options.color,
            "unit_key": options.unit_key,
            "decimals": options.decimals,
            "copies": options.copies,
            "header": options.header,
            "footer": options.footer,
            "show_header": options.show_header,
            "show_footer": options.show_footer,
            "show_page_numbers": options.show_page_numbers,
            "project_title": options.project_title,
            "prepared_by": options.prepared_by,
            "show_date": options.show_date,
            "repeat_table_headers": options.repeat_table_headers,
        }
        self.settings.setValue(_PRINT_SETTINGS_KEY, json.dumps(values))
        self.settings.sync()
        self.status_label.setText("Current print settings saved as default.")

    def _reset_defaults(self) -> None:
        self.settings.remove(_PRINT_SETTINGS_KEY)
        default_name = QPrinterInfo.defaultPrinterName()
        default_data = (
            default_name
            if default_name in self._printer_names
            else "pdf"
        )
        self.printer_combo.setCurrentIndex(
            max(0, self.printer_combo.findData(default_data))
        )
        paper_index = self.paper_combo.findText("A4")
        self.paper_combo.setCurrentIndex(
            paper_index if paper_index >= 0 else 0
        )
        self._set_combo_text(self.orientation_combo, "Portrait")
        self._set_combo_text(self.margin_combo, "Normal")
        self._set_combo_data(self.content_combo, "model_view")
        self._set_combo_text(self.page_selection_combo, "All")
        self._set_combo_text(self.scale_combo, "Fit to page")
        self._set_combo_data(self.unit_combo, "metric")
        self.font_size_spin.setValue(10)
        general_font = QFontDatabase.systemFont(
            QFontDatabase.SystemFont.GeneralFont
        ).family()
        if general_font and self.font_combo.findText(general_font) >= 0:
            self.font_combo.setCurrentText(general_font)
        else:
            self.font_combo.setCurrentIndex(0)
        self.decimal_spin.setValue(3)
        self.copies_spin.setValue(1)
        color_index = self.color_combo.findData("color")
        self.color_combo.setCurrentIndex(
            color_index if color_index >= 0 else 0
        )
        self.page_range_edit.clear()
        self.project_title_edit.setText(self.model.project_name)
        self.prepared_by_edit.clear()
        self.header_edit.setText("Petronas Structural Solver")
        self.footer_edit.setText(
            "Academic concept model - not for actual design."
        )
        self.show_header_checkbox.setChecked(True)
        self.show_footer_checkbox.setChecked(True)
        self.show_page_numbers_checkbox.setChecked(True)
        self.show_date_checkbox.setChecked(True)
        self.repeat_headers_checkbox.setChecked(True)
        for spin in self.margin_spins.values():
            spin.setValue(15.0)
        self._update_printer_capabilities()
        self.status_label.setText("Print settings reset to defaults.")


def _elide_text(painter: QPainter, text: str, width: float) -> str:
    metrics = painter.fontMetrics()
    return metrics.elidedText(
        text,
        Qt.TextElideMode.ElideRight,
        max(0, int(width)),
    )


def _safe_stem(value: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value).strip(" .")
    return cleaned or "petronas"


__all__ = ["PrintError", "PrintOptions", "PrintPreviewDialog"]
