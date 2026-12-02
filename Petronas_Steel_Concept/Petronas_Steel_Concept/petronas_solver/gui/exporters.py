"""Export dialogs and file writers for model and analysis data."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
import math
from pathlib import Path
import re
from typing import Callable, Mapping, Optional, Sequence, Tuple

import numpy as np
from numpy.linalg import LinAlgError
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from petronas_solver.core.model import StructuralModel
from petronas_solver.core.results import (
    DisplacementDriftResult,
    MemberForceRecovery,
    displacement_drift_report,
    member_end_forces,
)
from petronas_solver.core.solver import SolverResult
from petronas_solver.loads.combinations import CombinedResult
from petronas_solver.properties.libraries import load_material, load_section


class ExportError(ValueError):
    """Raised when requested export data cannot be produced."""


@dataclass(frozen=True)
class UnitProfile:
    key: str
    label: str
    description: str
    length_factor: float
    length_unit: str
    section_length_factor: float
    section_length_unit: str
    area_factor: float
    area_unit: str
    inertia_factor: float
    inertia_unit: str
    force_factor: float
    force_unit: str
    moment_factor: float
    moment_unit: str
    stress_factor: float
    stress_unit: str
    density_factor: float
    density_unit: str
    unit_weight_factor: float
    unit_weight_unit: str
    mass_per_length_factor: float
    mass_per_length_unit: str


METRIC = UnitProfile(
    key="metric",
    label="Metric",
    description=(
        "Geometry: m; section dimensions: mm; area: mm^2; inertias: mm^4; "
        "forces: kN; moments: kN*m; stress: MPa; density: kg/m^3"
    ),
    length_factor=1.0,
    length_unit="m",
    section_length_factor=1.0e3,
    section_length_unit="mm",
    area_factor=1.0e6,
    area_unit="mm^2",
    inertia_factor=1.0e12,
    inertia_unit="mm^4",
    force_factor=1.0e-3,
    force_unit="kN",
    moment_factor=1.0e-3,
    moment_unit="kN*m",
    stress_factor=1.0e-6,
    stress_unit="MPa",
    density_factor=1.0,
    density_unit="kg/m^3",
    unit_weight_factor=1.0,
    unit_weight_unit="kN/m^3",
    mass_per_length_factor=1.0,
    mass_per_length_unit="kg/m",
)

IMPERIAL = UnitProfile(
    key="imperial",
    label="Imperial",
    description=(
        "Geometry: ft; section dimensions: in; area: in^2; inertias: in^4; "
        "forces: kip; moments: kip*ft; stress: ksi; density: lbm/ft^3"
    ),
    length_factor=1.0 / 0.3048,
    length_unit="ft",
    section_length_factor=1.0 / 0.0254,
    section_length_unit="in",
    area_factor=1.0 / (0.0254**2),
    area_unit="in^2",
    inertia_factor=1.0 / (0.0254**4),
    inertia_unit="in^4",
    force_factor=1.0 / 4448.2216152605,
    force_unit="kip",
    moment_factor=1.0 / (4448.2216152605 * 0.3048),
    moment_unit="kip*ft",
    stress_factor=1.0 / 6894757.293168361,
    stress_unit="ksi",
    density_factor=0.0624279605761,
    density_unit="lbm/ft^3",
    unit_weight_factor=0.006365880,
    unit_weight_unit="kip/ft^3",
    mass_per_length_factor=0.6719689751,
    mass_per_length_unit="lbm/ft",
)

UNIT_PROFILES = {METRIC.key: METRIC, IMPERIAL.key: IMPERIAL}

_MODEL_CONTENT = {
    "nodes": "Nodes",
    "members": "Members",
    "sections": "Sections",
    "materials": "Materials",
    "supports": "Supports",
    "loads": "Loads",
}
_RESULT_CONTENT = {
    "displacements": "Displacements",
    "reactions": "Reactions",
    "member_end_forces": "Member end forces",
    "drift": "Floor displacements and drift",
    "summary": "Maximum-value summary",
}
_DXF_CONTENT = {
    "wireframe": "3D wireframe",
    "plans": "Plans at all levels",
    "elevations": "Front and side elevations",
}
_PDF_CONTENT = {
    "plans": "Plans at all levels",
    "elevations": "Front and side elevations",
    "3d": "3D view",
    "deformed_shape": "Deformed shape at true scale (1.0x)",
}
_EXTENSIONS = {
    "excel_model": ".xlsx",
    "excel_results": ".xlsx",
    "csv_model": ".csv",
    "csv_results": ".csv",
    "dxf": ".dxf",
    "pdf": ".pdf",
}
_SHEET_NAMES = {
    "nodes": "Nodes",
    "members": "Members",
    "sections": "Sections",
    "materials": "Materials",
    "supports": "Supports",
    "loads": "Loads",
    "displacements": "Displacements",
    "reactions": "Reactions",
    "member_end_forces": "Member End Forces",
    "drift": "Drift",
    "summary": "Summary",
}
_SAFE_STEM = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_DOFS_PER_NODE = 6
_FORCE_COMPONENTS = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")
_MEMBER_FORCE_NAMES = (
    ("Axial", "force"),
    ("Shear Y", "force"),
    ("Shear Z", "force"),
    ("Torsion", "moment"),
    ("Moment Y", "moment"),
    ("Moment Z", "moment"),
)


@dataclass(frozen=True)
class ExportOptions:
    """Validated options returned by :class:`ExportOptionsDialog`."""

    kind: str
    content: Tuple[str, ...]
    destination: Path
    base_name: str
    unit_key: str
    decimals: int
    case_id: Optional[str] = None
    paper_size: str = "A3"
    orientation: str = "Landscape"
    scale: str = "Fit to page"


@dataclass(frozen=True)
class ExportTable:
    headers: Tuple[str, ...]
    rows: Tuple[Tuple[object, ...], ...]
    units: str


@dataclass(frozen=True)
class ExportOutcome:
    files: Tuple[Path, ...]
    warnings: Tuple[str, ...] = ()


class ExportOptionsDialog(QDialog):
    """Modal options dialog shared by all File-tab exports."""

    def __init__(
        self,
        kind: str,
        project_name: str,
        *,
        result_cases: Sequence[str] = (),
        parent=None,
    ) -> None:
        super().__init__(parent)
        if kind not in _EXTENSIONS:
            raise ValueError(f"unsupported export kind {kind!r}")
        self.kind = kind
        self._is_csv = kind.startswith("csv_")
        self._requires_case = kind.endswith("_results")
        self._is_pdf = kind == "pdf"
        self._result_cases = tuple(result_cases)
        self._accepted_options: Optional[ExportOptions] = None
        self._content_checks: dict[str, QCheckBox] = {}

        title = {
            "excel_model": "Export Excel Model Data",
            "excel_results": "Export Excel Analysis Results",
            "csv_model": "Export CSV Model Data",
            "csv_results": "Export CSV Analysis Results",
            "dxf": "Export DXF Drawings",
            "pdf": "Export PDF Drawings",
        }[kind]
        self.setWindowTitle(title)
        self.setMinimumWidth(570)

        layout = QVBoxLayout(self)
        content_options = (
            _MODEL_CONTENT
            if kind in {"excel_model", "csv_model"}
            else _RESULT_CONTENT
            if kind in {"excel_results", "csv_results"}
            else _DXF_CONTENT
            if kind == "dxf"
            else _PDF_CONTENT
        )
        content_group = QGroupBox("Content to include")
        content_layout = QGridLayout(content_group)
        for index, (key, label) in enumerate(content_options.items()):
            checkbox = QCheckBox(label)
            default_checked = not (
                key == "deformed_shape" and not self._result_cases
            )
            checkbox.setChecked(default_checked)
            if key == "deformed_shape" and not self._result_cases:
                checkbox.setEnabled(False)
                checkbox.setToolTip(
                    "Run an analysis before exporting a deformed shape."
                )
            self._content_checks[key] = checkbox
            content_layout.addWidget(checkbox, index // 2, index % 2)
        layout.addWidget(content_group)

        form = QFormLayout()
        self.unit_combo = QComboBox()
        self.unit_combo.addItem("Metric (m, kN, MPa; sections in mm)", METRIC.key)
        self.unit_combo.addItem("Imperial (ft, kip, ksi; sections in inches)", IMPERIAL.key)
        form.addRow("Units:", self.unit_combo)

        self.decimal_spin = QSpinBox()
        self.decimal_spin.setRange(0, 10)
        self.decimal_spin.setValue(3)
        form.addRow("Decimal places:", self.decimal_spin)

        self.case_combo = QComboBox()
        self.case_combo.addItems(self._result_cases)
        for checkbox in self._content_checks.values():
            checkbox.toggled.connect(self._update_case_enabled)
        form.addRow("Load case or combination:", self.case_combo)
        self._update_case_enabled()

        if self._is_pdf:
            self.paper_combo = QComboBox()
            self.paper_combo.addItems(
                ("A4", "A3", "A2", "A1", "Letter", "Legal", "Tabloid")
            )
            self.paper_combo.setCurrentText("A3")
            form.addRow("Paper size:", self.paper_combo)

            self.orientation_combo = QComboBox()
            self.orientation_combo.addItems(("Landscape", "Portrait"))
            form.addRow("Orientation:", self.orientation_combo)

            self.scale_combo = QComboBox()
            self.scale_combo.addItems(
                ("Fit to page", "1:200", "1:500", "1:1000", "1:2000")
            )
            form.addRow("Drawing scale:", self.scale_combo)

        self._path_label = QLabel(
            "Output folder:" if self._is_csv else "File name and location:"
        )
        path_row = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.browse_button = QPushButton("Browse...")
        self.browse_button.clicked.connect(self._browse_destination)
        path_row.addWidget(self.path_edit, 1)
        path_row.addWidget(self.browse_button)

        default_stem = _safe_file_stem(project_name or "petronas")
        extension = _EXTENSIONS[kind]
        if self._is_csv:
            self.path_edit.setText(str(Path.home()))
            self.base_name_edit = QLineEdit(f"{default_stem}_{kind[4:]}")
            self.base_name_edit.setPlaceholderText("CSV file name prefix")
            form.addRow(self._path_label, path_row)
            form.addRow("File name prefix:", self.base_name_edit)
        else:
            self.path_edit.setText(
                str(Path.home() / f"{default_stem}_{kind}{extension}")
            )
            form.addRow(self._path_label, path_row)
        layout.addLayout(form)

        self.warning_label = QLabel(
            "Results are exported for one selected load case or combination. "
            "Units are written in the exported tables."
        )
        self.warning_label.setWordWrap(True)
        layout.addWidget(self.warning_label)

        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel
        )
        self.export_button = self.button_box.addButton(
            "Export", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box)

    def _browse_destination(self) -> None:
        if self._is_csv:
            selected = QFileDialog.getExistingDirectory(
                self, "Select CSV output folder", self.path_edit.text()
            )
            if selected:
                self.path_edit.setText(selected)
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            self.windowTitle(),
            self.path_edit.text(),
            f"{self.kind.upper()} files (*{_EXTENSIONS[self.kind]})",
        )
        if path:
            self.path_edit.setText(path)

    def _selected_content(self) -> Tuple[str, ...]:
        return tuple(
            key
            for key, checkbox in self._content_checks.items()
            if checkbox.isChecked()
        )

    def _update_case_enabled(self, _checked: bool = False) -> None:
        needs_case = self._requires_case or (
            self._is_pdf
            and self._content_checks["deformed_shape"].isChecked()
        )
        self.case_combo.setEnabled(needs_case and bool(self._result_cases))

    def _output_paths(self, content: Sequence[str]) -> Tuple[Path, ...]:
        if self._is_csv:
            directory = Path(self.path_edit.text().strip()).expanduser()
            name = self.base_name_edit.text().strip()
            stem = _csv_file_stem(name)
            return tuple(
                directory / f"{stem}_{key}.csv" for key in content
            )
        destination = Path(self.path_edit.text().strip()).expanduser()
        extension = _EXTENSIONS[self.kind]
        if destination.suffix.lower() != extension:
            destination = destination.with_suffix(extension)
        return (destination,)

    def accept(self) -> None:
        content = self._selected_content()
        if not content:
            QMessageBox.warning(
                self, "Export Options", "Select at least one content item."
            )
            return
        case_id = self.case_combo.currentText().strip() or None
        case_required = self._requires_case or (
            self._is_pdf and "deformed_shape" in content
        )
        if case_required and case_id is None:
            QMessageBox.warning(
                self,
                "Export Options",
                "Select a solved load case or combination.",
            )
            return
        if self._is_csv:
            prefix = self.base_name_edit.text().strip()
            if not prefix or not Path(prefix).name:
                QMessageBox.warning(
                    self, "Export Options", "Enter a valid CSV file name prefix."
                )
                return
            directory = Path(self.path_edit.text().strip()).expanduser()
            if not directory.is_dir():
                QMessageBox.warning(
                    self,
                    "Export Options",
                    "Choose an existing folder for the CSV files.",
                )
                return
        else:
            target = Path(self.path_edit.text().strip()).expanduser()
            if not self.path_edit.text().strip() or not target.name:
                QMessageBox.warning(
                    self, "Export Options", "Enter a valid file name and location."
                )
                return
            if not target.parent.is_dir():
                QMessageBox.warning(
                    self,
                    "Export Options",
                    "The selected parent folder does not exist.",
                )
                return

        paths = self._output_paths(content)
        existing = tuple(path for path in paths if path.exists())
        if existing:
            message = "The following output file(s) already exist:\n" + "\n".join(
                str(path) for path in existing[:5]
            )
            if len(existing) > 5:
                message += f"\n...and {len(existing) - 5} more"
            message += "\n\nOverwrite them?"
            choice = QMessageBox.question(
                self,
                "Confirm Overwrite",
                message,
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if choice != QMessageBox.StandardButton.Yes:
                return

        destination = (
            Path(self.path_edit.text().strip()).expanduser()
            if self._is_csv
            else paths[0]
        )
        self._accepted_options = ExportOptions(
            kind=self.kind,
            content=content,
            destination=destination,
            base_name=(
                _csv_file_stem(self.base_name_edit.text().strip())
                if self._is_csv
                else destination.stem
            ),
            unit_key=str(self.unit_combo.currentData()),
            decimals=self.decimal_spin.value(),
            case_id=case_id,
            paper_size=(
                self.paper_combo.currentText() if self._is_pdf else "A3"
            ),
            orientation=(
                self.orientation_combo.currentText()
                if self._is_pdf
                else "Landscape"
            ),
            scale=(
                self.scale_combo.currentText()
                if self._is_pdf
                else "Fit to page"
            ),
        )
        super().accept()

    @property
    def export_options(self) -> ExportOptions:
        if self._accepted_options is None:
            raise RuntimeError("export options are available only after acceptance")
        return self._accepted_options


class ExportProgressDialog(QDialog):
    """Modal progress display with a Close action enabled at completion."""

    def __init__(self, title: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(440)
        self.setModal(True)
        layout = QVBoxLayout(self)
        self.status_label = QLabel("Preparing export...")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        layout.addWidget(self.progress_bar)
        self.close_button = QPushButton("Close")
        self.close_button.setEnabled(False)
        self.close_button.clicked.connect(self.accept)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)

    def set_status(self, text: str) -> None:
        self.status_label.setText(text)

    def mark_finished(self) -> None:
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(1)
        self.close_button.setEnabled(True)


class ExportWorker(QThread):
    """Run a file writer away from the editor thread."""

    progress = Signal(str)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        task: Callable[[Callable[[str], None]], ExportOutcome],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._task = task

    def run(self) -> None:
        try:
            outcome = self._task(self.progress.emit)
        except (
            ExportError,
            ImportError,
            OSError,
            ValueError,
            TypeError,
            RuntimeError,
            IndexError,
            KeyError,
            LinAlgError,
        ) as error:
            self.failed.emit(str(error))
            return
        self.succeeded.emit(outcome)


def _safe_file_stem(value: str) -> str:
    cleaned = _SAFE_STEM.sub("_", value).strip(" .")
    return cleaned or "petronas"


def _csv_file_stem(value: str) -> str:
    name = Path(value).name
    if name.lower().endswith(".csv"):
        name = name[:-4]
    return _safe_file_stem(name)


def _profile(key: str) -> UnitProfile:
    try:
        return UNIT_PROFILES[key]
    except KeyError as error:
        raise ExportError(f"unsupported output unit system {key!r}") from error


def _rounded(value: object, decimals: int) -> object:
    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric = float(value)
        if math.isfinite(numeric):
            return round(numeric, decimals)
        return str(numeric)
    return value


def _release_mask(values: Sequence[bool]) -> str:
    return "".join("1" if value else "0" for value in values)


def _model_tables(
    model: StructuralModel,
    content: Sequence[str],
    units: UnitProfile,
    decimals: int,
) -> Mapping[str, ExportTable]:
    tables: dict[str, ExportTable] = {}
    if "nodes" in content:
        tables["nodes"] = ExportTable(
            headers=(
                "Node ID",
                f"X ({units.length_unit})",
                f"Y ({units.length_unit})",
                f"Z ({units.length_unit})",
                "Story",
                "Grid",
            ),
            rows=tuple(
                (
                    node.id,
                    _rounded(node.x * units.length_factor, decimals),
                    _rounded(node.y * units.length_factor, decimals),
                    _rounded(node.z * units.length_factor, decimals),
                    node.story,
                    node.grid or "",
                )
                for node in sorted(model.nodes.values(), key=lambda item: item.id)
            ),
            units=f"Coordinates: {units.length_unit}",
        )

    if "members" in content:
        tables["members"] = ExportTable(
            headers=(
                "Member ID",
                "Start Node ID",
                "End Node ID",
                "Member Type",
                "Section",
                "Material",
                "Beta (deg)",
                "Start Releases (UX, UY, UZ, RX, RY, RZ)",
                "End Releases (UX, UY, UZ, RX, RY, RZ)",
            ),
            rows=tuple(
                (
                    member.id,
                    member.start,
                    member.end,
                    member.member_type,
                    member.section_label or "",
                    member.material_label or "",
                    _rounded(member.beta_deg, decimals),
                    _release_mask(member.releases_start),
                    _release_mask(member.releases_end),
                )
                for member in sorted(
                    model.members.values(), key=lambda item: item.id
                )
            ),
            units="Member beta angle: deg; release flags: 1=free, 0=restrained",
        )

    if "sections" in content:
        labels = sorted(
            {member.section_label for member in model.members.values()}
            - {None, ""}
        )
        rows = []
        for label in labels:
            try:
                section = load_section(label)
            except (OSError, ValueError, TypeError) as error:
                raise ExportError(
                    f"Cannot export section {label!r}: {error}"
                ) from error
            rows.append(
                (
                    section.label,
                    _rounded(section.A_m2 * units.area_factor, decimals),
                    _rounded(section.Iy_m4 * units.inertia_factor, decimals),
                    _rounded(section.Iz_m4 * units.inertia_factor, decimals),
                    _rounded(section.J_m4 * units.inertia_factor, decimals),
                    _rounded(
                        section.depth_m * units.section_length_factor, decimals
                    ),
                    _rounded(
                        section.flange_width_m * units.section_length_factor,
                        decimals,
                    ),
                    _rounded(
                        section.web_thickness_m * units.section_length_factor,
                        decimals,
                    ),
                    _rounded(
                        section.flange_thickness_m * units.section_length_factor,
                        decimals,
                    ),
                    _rounded(
                        section.mass_kg_per_m * units.mass_per_length_factor,
                        decimals,
                    ),
                    section.status,
                    section.source,
                )
            )
        tables["sections"] = ExportTable(
            headers=(
                "Section",
                f"Area ({units.area_unit})",
                f"Iy ({units.inertia_unit})",
                f"Iz ({units.inertia_unit})",
                f"J ({units.inertia_unit})",
                f"Depth ({units.section_length_unit})",
                f"Flange Width ({units.section_length_unit})",
                f"Web Thickness ({units.section_length_unit})",
                f"Flange Thickness ({units.section_length_unit})",
                f"Mass per Length ({units.mass_per_length_unit})",
                "Status",
                "Source",
            ),
            rows=tuple(rows),
            units=(
                f"Area: {units.area_unit}; inertias: {units.inertia_unit}; "
                f"dimensions: {units.section_length_unit}; "
                f"mass per length: {units.mass_per_length_unit}"
            ),
        )

    if "materials" in content:
        labels = sorted(
            {member.material_label for member in model.members.values()}
            - {None, ""}
        )
        rows = []
        for label in labels:
            try:
                material = load_material(label)
            except (OSError, ValueError, TypeError) as error:
                raise ExportError(
                    f"Cannot export material {label!r}: {error}"
                ) from error
            rows.append(
                (
                    material.label,
                    _rounded(material.E_pa * units.stress_factor, decimals),
                    _rounded(material.G_pa * units.stress_factor, decimals),
                    _rounded(
                        material.density_kg_m3 * units.density_factor, decimals
                    ),
                    _rounded(material.Fy_pa * units.stress_factor, decimals),
                    _rounded(material.Fu_pa * units.stress_factor, decimals),
                    (
                        None
                        if material.unit_weight_kN_m3 is None
                        else _rounded(
                            material.unit_weight_kN_m3
                            * units.unit_weight_factor,
                            decimals,
                        )
                    ),
                    material.poisson,
                    material.status,
                    material.source,
                    material.notes,
                )
            )
        tables["materials"] = ExportTable(
            headers=(
                "Material",
                f"E ({units.stress_unit})",
                f"G ({units.stress_unit})",
                f"Density ({units.density_unit})",
                f"Fy ({units.stress_unit})",
                f"Fu ({units.stress_unit})",
                f"Unit Weight ({units.unit_weight_unit})",
                "Poisson Ratio",
                "Status",
                "Source",
                "Notes",
            ),
            rows=tuple(rows),
            units=(
                f"Stress: {units.stress_unit}; density: {units.density_unit}; "
                f"unit weight: {units.unit_weight_unit}"
            ),
        )

    if "supports" in content:
        tables["supports"] = ExportTable(
            headers=(
                "Node ID",
                "UX",
                "UY",
                "UZ",
                "RX",
                "RY",
                "RZ",
            ),
            rows=tuple(
                (node_id, *support.restraints)
                for node_id, support in sorted(model.supports.items())
            ),
            units="Restraints: 1=fixed, 0=free; DOF order: UX, UY, UZ, RX, RY, RZ",
        )

    if "loads" in content:
        rows = []
        for case_name, nodal_loads in sorted(model.load_cases.items()):
            for node_id, values in sorted(nodal_loads.items()):
                converted = [
                    _rounded(value * units.force_factor, decimals)
                    for value in values[:3]
                ] + [
                    _rounded(value * units.moment_factor, decimals)
                    for value in values[3:]
                ]
                rows.append((case_name, node_id, *converted))
        tables["loads"] = ExportTable(
            headers=(
                "Load Case",
                "Node ID",
                f"Fx ({units.force_unit})",
                f"Fy ({units.force_unit})",
                f"Fz ({units.force_unit})",
                f"Mx ({units.moment_unit})",
                f"My ({units.moment_unit})",
                f"Mz ({units.moment_unit})",
            ),
            rows=tuple(rows),
            units=(
                f"Forces: {units.force_unit}; moments: {units.moment_unit}"
            ),
        )
    return tables


def _get_result(
    model: StructuralModel,
    solver_result: Optional[SolverResult],
    combinations: Mapping[str, CombinedResult],
    case_id: Optional[str],
) -> object:
    if model.results_stale:
        raise ExportError(
            "Analysis results are stale because the model or analysis settings "
            "changed. Run the analysis again before exporting results."
        )
    if not case_id:
        raise ExportError("Select a solved load case or combination.")
    if case_id in combinations:
        return combinations[case_id]
    if solver_result is not None and case_id in solver_result.load_cases:
        return solver_result.load_cases[case_id]
    raise ExportError(f"No current analysis result is available for {case_id!r}.")


def _result_tables(
    model: StructuralModel,
    result: object,
    case_id: str,
    content: Sequence[str],
    units: UnitProfile,
    decimals: int,
    progress: Callable[[str], None],
) -> Tuple[Mapping[str, ExportTable], Tuple[str, ...]]:
    displacement = np.asarray(getattr(result, "displacements"), dtype=float)
    reactions = np.asarray(getattr(result, "reactions"), dtype=float)
    expected_size = len(model.nodes) * _DOFS_PER_NODE
    if (
        displacement.shape != (expected_size,)
        or reactions.shape != (expected_size,)
        or not np.all(np.isfinite(displacement))
        or not np.all(np.isfinite(reactions))
    ):
        raise ExportError(
            "The selected analysis result does not match the current model."
        )

    tables: dict[str, ExportTable] = {}
    warnings = []
    node_ids = sorted(model.nodes)
    if "displacements" in content:
        rows = []
        for position, node_id in enumerate(node_ids):
            start = position * _DOFS_PER_NODE
            rows.append(
                (
                    case_id,
                    node_id,
                    *(
                        _rounded(displacement[start + index] * units.length_factor, decimals)
                        for index in range(3)
                    ),
                    *(
                        _rounded(displacement[start + index], decimals)
                        for index in range(3, 6)
                    ),
                )
            )
        tables["displacements"] = ExportTable(
            headers=(
                "Load Case or Combination",
                "Node ID",
                f"UX ({units.length_unit})",
                f"UY ({units.length_unit})",
                f"UZ ({units.length_unit})",
                "RX (rad)",
                "RY (rad)",
                "RZ (rad)",
            ),
            rows=tuple(rows),
            units=f"Translations: {units.length_unit}; rotations: rad",
        )

    if "reactions" in content:
        positions = {node_id: index for index, node_id in enumerate(node_ids)}
        rows = []
        for node_id in sorted(model.supports):
            start = positions[node_id] * _DOFS_PER_NODE
            values = reactions[start : start + _DOFS_PER_NODE]
            rows.append(
                (
                    case_id,
                    node_id,
                    *(
                        _rounded(value * units.force_factor, decimals)
                        for value in values[:3]
                    ),
                    *(
                        _rounded(value * units.moment_factor, decimals)
                        for value in values[3:]
                    ),
                )
            )
        tables["reactions"] = ExportTable(
            headers=(
                "Load Case or Combination",
                "Support Node ID",
                f"Fx ({units.force_unit})",
                f"Fy ({units.force_unit})",
                f"Fz ({units.force_unit})",
                f"Mx ({units.moment_unit})",
                f"My ({units.moment_unit})",
                f"Mz ({units.moment_unit})",
            ),
            rows=tuple(rows),
            units=f"Forces: {units.force_unit}; moments: {units.moment_unit}",
        )

    member_recovery: Optional[MemberForceRecovery] = None
    need_member_recovery = "member_end_forces" in content or "summary" in content
    if need_member_recovery:
        progress("Recovering member end forces...")
        try:
            member_recovery = member_end_forces(
                model, displacement, stations=2
            )
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            raise ExportError(
                f"Member end forces could not be recovered: {error}"
            ) from error
    if "member_end_forces" in content:
        assert member_recovery is not None
        rows = []
        for member_id, member_forces in sorted(
            member_recovery.end_forces.items()
        ):
            values = member_forces.local_end_forces
            for end_name, offset in (("Start", 0), ("End", 6)):
                rows.append(
                    (
                        case_id,
                        member_id,
                        end_name,
                        *(
                            _rounded(
                                values[offset + index] * units.force_factor,
                                decimals,
                            )
                            for index in range(3)
                        ),
                        *(
                            _rounded(
                                values[offset + index] * units.moment_factor,
                                decimals,
                            )
                            for index in range(3, 6)
                        ),
                    )
                )
        tables["member_end_forces"] = ExportTable(
            headers=(
                "Load Case or Combination",
                "Member ID",
                "End",
                f"Axial ({units.force_unit})",
                f"Shear Y ({units.force_unit})",
                f"Shear Z ({units.force_unit})",
                f"Torsion ({units.moment_unit})",
                f"Moment Y ({units.moment_unit})",
                f"Moment Z ({units.moment_unit})",
            ),
            rows=tuple(rows),
            units=(
                f"Local end actions; forces: {units.force_unit}; "
                f"moments: {units.moment_unit}"
            ),
        )

    drift_report: Optional[DisplacementDriftResult] = None
    need_drift = "drift" in content or "summary" in content
    if need_drift:
        progress("Calculating floor displacement and drift...")
        try:
            drift_report = displacement_drift_report(
                model,
                {case_id: displacement},
                disabled_floors=(41, 42),
            )[case_id]
        except (OSError, ValueError, TypeError, RuntimeError, KeyError) as error:
            warnings.append(f"Drift is unavailable: {error}")
    if "drift" in content:
        headers = (
            "Record Type",
            "Tower",
            "Lower Floor or Floor",
            "Upper Floor or Master Node",
            f"Elevation or Story Height ({units.length_unit})",
            f"UX or Delta X ({units.length_unit})",
            f"UY or Delta Y ({units.length_unit})",
            "Drift X (ratio)",
            "Drift Y (ratio)",
            "Resultant Drift (ratio)",
            "Adjusted Drift X (ratio)",
            "Adjusted Drift Y (ratio)",
            "Adjusted Resultant Drift (ratio)",
            "Governing Axis",
            "Criterion Status",
        )
        if drift_report is None:
            rows = (
                (
                    "Unavailable",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    warnings[-1],
                ),
            )
        else:
            rows = tuple(
                (
                    "Floor",
                    row.tower,
                    row.floor,
                    row.master_node,
                    _rounded(
                        row.elevation_m * units.length_factor, decimals
                    ),
                    _rounded(row.ux_m * units.length_factor, decimals),
                    _rounded(row.uy_m * units.length_factor, decimals),
                    "",
                    "",
                    "",
                    _rounded(
                        row.adjusted_ux_m * units.length_factor, decimals
                    )
                    if row.adjusted_ux_m is not None
                    else "",
                    _rounded(
                        row.adjusted_uy_m * units.length_factor, decimals
                    )
                    if row.adjusted_uy_m is not None
                    else "",
                    "",
                    "",
                    row.adjustment_status,
                )
                for row in drift_report.floor_displacements
            ) + tuple(
                (
                    "Story Drift",
                    row.tower,
                    row.lower_floor,
                    row.upper_floor,
                    _rounded(row.story_height_m * units.length_factor, decimals),
                    _rounded(row.delta_x_m * units.length_factor, decimals),
                    _rounded(row.delta_y_m * units.length_factor, decimals),
                    _rounded(row.drift_x, decimals),
                    _rounded(row.drift_y, decimals),
                    _rounded(row.resultant_drift, decimals),
                    _rounded(row.adjusted_drift_x, decimals)
                    if row.adjusted_drift_x is not None
                    else "",
                    _rounded(row.adjusted_drift_y, decimals)
                    if row.adjusted_drift_y is not None
                    else "",
                    _rounded(row.adjusted_resultant_drift, decimals)
                    if row.adjusted_resultant_drift is not None
                    else "",
                    row.governing_axis,
                    row.criterion_status,
                )
                for row in drift_report.inter_story_drifts
            )
        tables["drift"] = ExportTable(
            headers=headers,
            rows=rows,
            units=(
                f"Coordinates and movements: {units.length_unit}; "
                "drift ratios: dimensionless"
            ),
        )

    if "summary" in content:
        summary_rows = []
        translation_max = 0.0
        translation_node = "None"
        for position, node_id in enumerate(node_ids):
            start = position * _DOFS_PER_NODE
            magnitude = float(np.linalg.norm(displacement[start : start + 3]))
            if magnitude > translation_max:
                translation_max = magnitude
                translation_node = str(node_id)
        summary_rows.append(
            (
                "Maximum translation magnitude",
                _rounded(translation_max * units.length_factor, decimals),
                units.length_unit,
                f"Node {translation_node}",
            )
        )

        reaction_positions = {node_id: index for index, node_id in enumerate(node_ids)}
        for component in range(6):
            candidates = [
                (
                    abs(float(reactions[reaction_positions[node_id] * 6 + component])),
                    node_id,
                )
                for node_id in model.supports
            ]
            if not candidates:
                summary_rows.append(
                    (f"Maximum absolute support { _FORCE_COMPONENTS[component] }", "N/A", "", "No supports")
                )
                continue
            value, node_id = max(candidates)
            is_moment = component >= 3
            factor = units.moment_factor if is_moment else units.force_factor
            unit = units.moment_unit if is_moment else units.force_unit
            summary_rows.append(
                (
                    f"Maximum absolute support {_FORCE_COMPONENTS[component]}",
                    _rounded(value * factor, decimals),
                    unit,
                    f"Node {node_id}",
                )
            )

        if member_recovery is not None:
            for quantity_index, (quantity, response_kind) in enumerate(
                _MEMBER_FORCE_NAMES
            ):
                factor = (
                    units.force_factor if response_kind == "force"
                    else units.moment_factor
                )
                unit = (
                    units.force_unit if response_kind == "force"
                    else units.moment_unit
                )
                maximum = (0.0, None, "")
                for member_id, end_forces in member_recovery.end_forces.items():
                    values = end_forces.local_end_forces
                    for end_index, end_name in ((0, "Start"), (6, "End")):
                        value = abs(float(values[end_index + quantity_index]))
                        if value > maximum[0]:
                            maximum = (value, member_id, end_name)
                summary_rows.append(
                    (
                        f"Maximum absolute member {quantity}",
                        _rounded(maximum[0] * factor, decimals),
                        unit,
                        (
                            "No members"
                            if maximum[1] is None
                            else f"Member {maximum[1]}, {maximum[2]}"
                        ),
                    )
                )
        if drift_report is not None:
            drift_values = [
                (row.resultant_drift, row)
                for row in drift_report.inter_story_drifts
            ]
            if drift_values:
                value, row = max(drift_values, key=lambda item: item[0])
                summary_rows.append(
                    (
                        "Maximum resultant inter-story drift",
                        _rounded(value, decimals),
                        "dimensionless",
                        (
                            f"Tower {row.tower}, floors "
                            f"{row.lower_floor}-{row.upper_floor}"
                        ),
                    )
                )
        elif need_drift:
            summary_rows.append(
                ("Maximum resultant inter-story drift", "Unavailable", "", warnings[-1])
            )
        tables["summary"] = ExportTable(
            headers=("Quantity", "Maximum Absolute Value", "Units", "Location"),
            rows=tuple(summary_rows),
            units=f"Values are reported in the units shown per row; {units.label}",
        )
    return tables, tuple(warnings)


def _write_excel(
    path: Path,
    project_name: str,
    units: UnitProfile,
    tables: Mapping[str, ExportTable],
    *,
    case_id: Optional[str],
    progress: Callable[[str], None],
) -> Path:
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill

        workbook = Workbook()
        info = workbook.active
        info.title = "Export Info"
        for row in (
            ("Project", project_name),
            ("Export date", date.today().isoformat()),
            ("Units", units.description),
            ("Load case or combination", case_id or "Not applicable"),
            ("Scope", "Academic concept model; not for actual design."),
        ):
            info.append(row)
        info.column_dimensions["A"].width = 28
        info.column_dimensions["B"].width = 100

        for key, table in tables.items():
            progress(f"Writing Excel sheet: {_SHEET_NAMES[key]}...")
            worksheet = workbook.create_sheet(_SHEET_NAMES[key])
            worksheet.append((f"Units: {table.units}",))
            worksheet.append(table.headers)
            for cell in worksheet[2]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(
                    fill_type="solid", fgColor="1F4E79"
                )
            for row in table.rows:
                worksheet.append(row)
            worksheet.freeze_panes = "A3"
            worksheet.auto_filter.ref = (
                f"A2:{worksheet.cell(2, len(table.headers)).coordinate}"
            )
            for column_index, header in enumerate(table.headers, start=1):
                worksheet.column_dimensions[
                    worksheet.cell(2, column_index).column_letter
                ].width = min(max(len(str(header)) + 2, 12), 42)

        path.parent.mkdir(parents=True, exist_ok=True)
        workbook.save(path)
    except (ImportError, OSError, ValueError, TypeError) as error:
        raise ExportError(f"Could not write Excel file {path}: {error}") from error
    return path


def export_excel_model(
    model: StructuralModel,
    options: ExportOptions,
    progress: Callable[[str], None] = lambda _message: None,
) -> ExportOutcome:
    if not isinstance(model, StructuralModel):
        raise TypeError("model must be a StructuralModel")
    units = _profile(options.unit_key)
    tables = _model_tables(model, options.content, units, options.decimals)
    path = _write_excel(
        options.destination,
        model.project_name,
        units,
        tables,
        case_id=None,
        progress=progress,
    )
    return ExportOutcome((path,))


def export_excel_results(
    model: StructuralModel,
    solver_result: Optional[SolverResult],
    combinations: Mapping[str, CombinedResult],
    options: ExportOptions,
    progress: Callable[[str], None] = lambda _message: None,
) -> ExportOutcome:
    result = _get_result(model, solver_result, combinations, options.case_id)
    units = _profile(options.unit_key)
    tables, warnings = _result_tables(
        model,
        result,
        options.case_id or "",
        options.content,
        units,
        options.decimals,
        progress,
    )
    path = _write_excel(
        options.destination,
        model.project_name,
        units,
        tables,
        case_id=options.case_id,
        progress=progress,
    )
    return ExportOutcome((path,), warnings)


def _write_csv_tables(
    folder: Path,
    base_name: str,
    project_name: str,
    units: UnitProfile,
    tables: Mapping[str, ExportTable],
    *,
    case_id: Optional[str],
    progress: Callable[[str], None],
) -> Tuple[Path, ...]:
    folder.mkdir(parents=True, exist_ok=True)
    outputs = []
    stem = _safe_file_stem(base_name)
    for key, table in tables.items():
        path = folder / f"{stem}_{key}.csv"
        progress(f"Writing CSV file: {path.name}...")
        try:
            with path.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.writer(stream)
                writer.writerow(("Project", project_name))
                writer.writerow(("Export date", date.today().isoformat()))
                writer.writerow(("Units", units.description))
                writer.writerow(
                    ("Load case or combination", case_id or "Not applicable")
                )
                writer.writerow(("Table units", table.units))
                writer.writerow(table.headers)
                writer.writerows(table.rows)
        except (OSError, ValueError, TypeError) as error:
            raise ExportError(f"Could not write CSV file {path}: {error}") from error
        outputs.append(path)
    return tuple(outputs)


def export_csv_model(
    model: StructuralModel,
    options: ExportOptions,
    progress: Callable[[str], None] = lambda _message: None,
) -> ExportOutcome:
    if not isinstance(model, StructuralModel):
        raise TypeError("model must be a StructuralModel")
    units = _profile(options.unit_key)
    tables = _model_tables(model, options.content, units, options.decimals)
    paths = _write_csv_tables(
        options.destination,
        options.base_name,
        model.project_name,
        units,
        tables,
        case_id=None,
        progress=progress,
    )
    return ExportOutcome(paths)


def export_csv_results(
    model: StructuralModel,
    solver_result: Optional[SolverResult],
    combinations: Mapping[str, CombinedResult],
    options: ExportOptions,
    progress: Callable[[str], None] = lambda _message: None,
) -> ExportOutcome:
    result = _get_result(model, solver_result, combinations, options.case_id)
    units = _profile(options.unit_key)
    tables, warnings = _result_tables(
        model,
        result,
        options.case_id or "",
        options.content,
        units,
        options.decimals,
        progress,
    )
    paths = _write_csv_tables(
        options.destination,
        options.base_name,
        model.project_name,
        units,
        tables,
        case_id=options.case_id,
        progress=progress,
    )
    return ExportOutcome(paths, warnings)


def _member_category(member_type: str) -> str:
    name = member_type.upper()
    if "BRACE" in name or "DIAGONAL" in name or "CROSS" in name:
        return "BRACES"
    if "COLUMN" in name or "LEG" in name or "MAST" in name:
        return "COLUMNS"
    return "BEAMS"


def _level_members(
    model: StructuralModel,
) -> Tuple[Tuple[float, Tuple[object, ...]], ...]:
    levels: dict[float, list[object]] = {}
    for member in model.members.values():
        start = model.nodes[member.start]
        end = model.nodes[member.end]
        if math.isclose(start.z, end.z, rel_tol=0.0, abs_tol=1e-6):
            levels.setdefault(round((start.z + end.z) / 2.0, 6), []).append(
                member
            )
    return tuple(
        (level, tuple(sorted(members, key=lambda item: item.id)))
        for level, members in sorted(levels.items())
    )


def _layer_name(view: str, category: str) -> str:
    return f"{view}_{category}".upper()


def export_dxf(
    model: StructuralModel,
    options: ExportOptions,
    progress: Callable[[str], None] = lambda _message: None,
) -> ExportOutcome:
    if not isinstance(model, StructuralModel):
        raise TypeError("model must be a StructuralModel")
    if not model.nodes or not model.members:
        raise ExportError("DXF export requires at least one node and one member.")
    try:
        import ezdxf

        units = _profile(options.unit_key)
        drawing = ezdxf.new("R2013")
        drawing.header["$INSUNITS"] = 6 if units.key == "metric" else 2
        drawing.header["$MEASUREMENT"] = 1 if units.key == "metric" else 0
        modelspace = drawing.modelspace()
        colors = {
            "COLUMNS": 7,
            "BEAMS": 8,
            "BRACES": 5,
            "SUPPORTS": 1,
            "LABELS": 2,
        }

        def ensure_layer(name: str) -> None:
            if name not in drawing.layers:
                drawing.layers.new(name, dxfattribs={"color": colors.get(name.split("_")[-1], 7)})

        for view, content_key in (
            ("WIRE", "wireframe"),
            ("PLAN", "plans"),
            ("ELEV_X", "elevations"),
            ("ELEV_Y", "elevations"),
        ):
            if content_key in options.content:
                for category in ("COLUMNS", "BEAMS", "BRACES", "SUPPORTS"):
                    ensure_layer(_layer_name(view, category))
        ensure_layer("LABELS")

        point_map = {
            node_id: (
                node.x * units.length_factor,
                node.y * units.length_factor,
                node.z * units.length_factor,
            )
            for node_id, node in model.nodes.items()
        }
        x_values = [point[0] for point in point_map.values()]
        y_values = [point[1] for point in point_map.values()]
        z_values = [point[2] for point in point_map.values()]
        x_span = max(max(x_values) - min(x_values), 1.0)
        y_span = max(max(y_values) - min(y_values), 1.0)
        z_span = max(max(z_values) - min(z_values), 1.0)
        gap = max(x_span, y_span, z_span) * 0.15
        text_height = max(x_span, y_span, z_span) * 0.012

        def add_text(text: str, point: Tuple[float, float, float]) -> None:
            ensure_layer("LABELS")
            modelspace.add_text(
                text,
                dxfattribs={"layer": "LABELS", "height": text_height},
            ).set_placement(point)

        def add_line(
            view: str,
            category: str,
            start: Tuple[float, float, float],
            end: Tuple[float, float, float],
        ) -> None:
            layer = _layer_name(view, category)
            ensure_layer(layer)
            modelspace.add_line(start, end, dxfattribs={"layer": layer})

        def add_support(view: str, point: Tuple[float, float, float]) -> None:
            layer = _layer_name(view, "SUPPORTS")
            ensure_layer(layer)
            modelspace.add_circle(
                point,
                radius=text_height * 0.55,
                dxfattribs={"layer": layer},
            )

        if "wireframe" in options.content:
            progress("Writing 3D wireframe...")
            add_text(
                f"3D FRAME | Units: {units.length_unit}",
                (min(x_values), max(y_values) + gap, max(z_values) + gap),
            )
            for member in model.members.values():
                add_line(
                    "WIRE",
                    _member_category(member.member_type),
                    point_map[member.start],
                    point_map[member.end],
                )
            for node_id in model.supports:
                add_support("WIRE", point_map[node_id])

        if "plans" in options.content:
            progress("Writing plans at each level...")
            level_data = _level_members(model)
            if not level_data:
                raise ExportError(
                    "No horizontal member levels were found for DXF plans."
                )
            plan_x_offset = max(x_values) + gap
            for index, (level, members) in enumerate(level_data):
                row_offset = min(y_values) - index * (y_span + gap)
                add_text(
                    f"PLAN Z={level * units.length_factor:.{options.decimals}f} "
                    f"{units.length_unit}",
                    (plan_x_offset, row_offset + y_span + gap * 0.25, 0.0),
                )
                for member in members:
                    start = model.nodes[member.start]
                    end = model.nodes[member.end]
                    add_line(
                        "PLAN",
                        _member_category(member.member_type),
                        (
                            start.x * units.length_factor + plan_x_offset,
                            start.y * units.length_factor + row_offset,
                            0.0,
                        ),
                        (
                            end.x * units.length_factor + plan_x_offset,
                            end.y * units.length_factor + row_offset,
                            0.0,
                        ),
                    )
                for node_id in model.supports:
                    node = model.nodes[node_id]
                    if math.isclose(node.z, level, rel_tol=0.0, abs_tol=1e-6):
                        add_support(
                            "PLAN",
                            (
                                node.x * units.length_factor + plan_x_offset,
                                node.y * units.length_factor + row_offset,
                                0.0,
                            ),
                        )

        if "elevations" in options.content:
            progress("Writing front and side elevations...")
            elevation_y = min(y_values) - len(_level_members(model)) * (
                y_span + gap
            ) - gap
            add_text(
                f"FRONT ELEVATION | Units: {units.length_unit}",
                (min(x_values), elevation_y + z_span + gap * 0.25, 0.0),
            )
            add_text(
                f"SIDE ELEVATION | Units: {units.length_unit}",
                (
                    max(x_values) + x_span + 2 * gap,
                    elevation_y + z_span + gap * 0.25,
                    0.0,
                ),
            )
            for member in model.members.values():
                start = model.nodes[member.start]
                end = model.nodes[member.end]
                category = _member_category(member.member_type)
                add_line(
                    "ELEV_X",
                    category,
                    (
                        start.x * units.length_factor,
                        start.z * units.length_factor + elevation_y,
                        0.0,
                    ),
                    (
                        end.x * units.length_factor,
                        end.z * units.length_factor + elevation_y,
                        0.0,
                    ),
                )
                add_line(
                    "ELEV_Y",
                    category,
                    (
                        start.y * units.length_factor
                        + max(x_values)
                        + x_span
                        + 2 * gap,
                        start.z * units.length_factor + elevation_y,
                        0.0,
                    ),
                    (
                        end.y * units.length_factor
                        + max(x_values)
                        + x_span
                        + 2 * gap,
                        end.z * units.length_factor + elevation_y,
                        0.0,
                    ),
                )
            for node_id in model.supports:
                node = model.nodes[node_id]
                add_support(
                    "ELEV_X",
                    (
                        node.x * units.length_factor,
                        node.z * units.length_factor + elevation_y,
                        0.0,
                    ),
                )
                add_support(
                    "ELEV_Y",
                    (
                        node.y * units.length_factor
                        + max(x_values)
                        + x_span
                        + 2 * gap,
                        node.z * units.length_factor + elevation_y,
                        0.0,
                    ),
                )

        destination = options.destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        progress("Saving DXF drawing...")
        drawing.saveas(destination)
    except (ImportError, OSError, ValueError, TypeError, RuntimeError) as error:
        if isinstance(error, ExportError):
            raise
        raise ExportError(f"Could not write DXF file: {error}") from error
    return ExportOutcome((destination,))


def _pdf_page_size(name: str, orientation: str) -> Tuple[float, float]:
    from reportlab.lib import pagesizes

    mapping = {
        "A4": pagesizes.A4,
        "A3": pagesizes.A3,
        "A2": pagesizes.A2,
        "A1": pagesizes.A1,
        "Letter": pagesizes.LETTER,
        "Legal": pagesizes.LEGAL,
        "Tabloid": pagesizes.TABLOID,
    }
    try:
        width, height = mapping[name]
    except KeyError as error:
        raise ExportError(f"Unsupported PDF paper size {name!r}") from error
    if orientation == "Landscape":
        return max(width, height), min(width, height)
    if orientation == "Portrait":
        return min(width, height), max(width, height)
    raise ExportError(f"Unsupported PDF orientation {orientation!r}")


def _pdf_member_color(member_type: str) -> str:
    category = _member_category(member_type)
    return {
        "COLUMNS": "#263746",
        "BEAMS": "#687782",
        "BRACES": "#176B87",
    }[category]


def _project_3d(point: Tuple[float, float, float]) -> Tuple[float, float]:
    x, y, z = point
    return (0.8660254037844386 * (x - y), z + 0.5 * (x + y))


def _pdf_views(
    model: StructuralModel,
    options: ExportOptions,
    units: UnitProfile,
    result: Optional[object],
) -> Tuple[Tuple[str, str, Tuple[tuple, ...]], ...]:
    views = []
    point_map = {
        node_id: (
            node.x * units.length_factor,
            node.y * units.length_factor,
            node.z * units.length_factor,
        )
        for node_id, node in model.nodes.items()
    }
    if "plans" in options.content:
        levels = _level_members(model)
        if not levels:
            raise ExportError(
                "No horizontal member levels were found for PDF plans."
            )
        for index, (level, members) in enumerate(levels, start=1):
            segments = tuple(
                (
                    (
                        point_map[member.start][0],
                        point_map[member.start][1],
                    ),
                    (
                        point_map[member.end][0],
                        point_map[member.end][1],
                    ),
                    _pdf_member_color(member.member_type),
                    False,
                )
                for member in members
            )
            views.append(
                (
                    f"S-101-{index:02d}",
                    f"Plan at elevation {level * units.length_factor:.{options.decimals}f} "
                    f"{units.length_unit}",
                    segments,
                )
            )
    if "elevations" in options.content:
        views.append(
            (
                "S-201",
                "Front Elevation (Global X and Z)",
                tuple(
                    (
                        (point_map[member.start][0], point_map[member.start][2]),
                        (point_map[member.end][0], point_map[member.end][2]),
                        _pdf_member_color(member.member_type),
                        False,
                    )
                    for member in model.members.values()
                ),
            )
        )
        views.append(
            (
                "S-202",
                "Side Elevation (Global Y and Z)",
                tuple(
                    (
                        (point_map[member.start][1], point_map[member.start][2]),
                        (point_map[member.end][1], point_map[member.end][2]),
                        _pdf_member_color(member.member_type),
                        False,
                    )
                    for member in model.members.values()
                ),
            )
        )
    if "3d" in options.content:
        views.append(
            (
                "S-301",
                "3D Structural Wireframe",
                tuple(
                    (
                        _project_3d(point_map[member.start]),
                        _project_3d(point_map[member.end]),
                        _pdf_member_color(member.member_type),
                        False,
                    )
                    for member in model.members.values()
                ),
            )
        )
    if "deformed_shape" in options.content:
        if result is None:
            raise ExportError(
                "Run an analysis before exporting a deformed shape."
            )
        displacements = np.asarray(
            getattr(result, "displacements"), dtype=float
        )
        if (
            displacements.shape != (len(model.nodes) * _DOFS_PER_NODE,)
            or not np.all(np.isfinite(displacements))
        ):
            raise ExportError(
                "The selected analysis result does not match the current model."
            )
        positions = {
            node_id: index for index, node_id in enumerate(sorted(model.nodes))
        }
        deformed = {}
        for node_id, original in point_map.items():
            offset = positions[node_id] * _DOFS_PER_NODE
            deformed[node_id] = (
                original[0]
                + displacements[offset] * units.length_factor,
                original[1]
                + displacements[offset + 1] * units.length_factor,
                original[2]
                + displacements[offset + 2] * units.length_factor,
            )
        segments = []
        for member in model.members.values():
            segments.append(
                (
                    _project_3d(point_map[member.start]),
                    _project_3d(point_map[member.end]),
                    "#AAB4BC",
                    True,
                )
            )
            segments.append(
                (
                    _project_3d(deformed[member.start]),
                    _project_3d(deformed[member.end]),
                    "#C0392B",
                    False,
                )
            )
        views.append(
            (
                "S-302",
                f"Deformed Shape (true scale 1.0x) - {options.case_id}",
                tuple(segments),
            )
        )
    if not views:
        raise ExportError("Select at least one drawing view.")
    return tuple(views)


def export_pdf_drawings(
    model: StructuralModel,
    solver_result: Optional[SolverResult],
    combinations: Mapping[str, CombinedResult],
    options: ExportOptions,
    progress: Callable[[str], None] = lambda _message: None,
) -> ExportOutcome:
    if not isinstance(model, StructuralModel):
        raise TypeError("model must be a StructuralModel")
    if not model.nodes or not model.members:
        raise ExportError("PDF drawings require at least one node and one member.")
    result = None
    if "deformed_shape" in options.content:
        result = _get_result(
            model, solver_result, combinations, options.case_id
        )
    units = _profile(options.unit_key)
    views = _pdf_views(model, options, units, result)
    width, height = _pdf_page_size(options.paper_size, options.orientation)
    margin = 30.0
    title_height = 66.0
    available_width = width - 2 * margin
    available_height = height - title_height - 2 * margin

    if options.scale == "Fit to page":
        fixed_scale = None
        scale_label = "Fit to page"
    else:
        try:
            denominator = int(options.scale.split(":", 1)[1])
        except (IndexError, ValueError) as error:
            raise ExportError(f"Invalid drawing scale {options.scale!r}") from error
        paper_length_factor = (
            1000.0 if units.key == "metric" else 12.0
        )
        fixed_scale = (
            paper_length_factor
            / denominator
            * 72.0
            / 25.4
        )
        scale_label = options.scale

    try:
        from reportlab.lib import colors
        from reportlab.pdfgen import canvas

        options.destination.parent.mkdir(parents=True, exist_ok=True)
        document = canvas.Canvas(
            str(options.destination), pagesize=(width, height)
        )
        document.setTitle(f"{model.project_name} Structural Drawings")
        document.setAuthor("Petronas Structural Solver")
        document.setSubject(
            "Academic concept model; not for actual structural design."
        )
        total = len(views)
        for page_number, (sheet, title, segments) in enumerate(views, start=1):
            progress(f"Rendering PDF sheet {page_number} of {total}: {title}")
            all_x = [point[0] for start, end, _color, _dash in segments for point in (start, end)]
            all_y = [point[1] for start, end, _color, _dash in segments for point in (start, end)]
            if not all_x or not all_y:
                raise ExportError(f"Drawing sheet {sheet} has no geometry.")
            min_x, max_x = min(all_x), max(all_x)
            min_y, max_y = min(all_y), max(all_y)
            span_x = max(max_x - min_x, 1e-9)
            span_y = max(max_y - min_y, 1e-9)
            if fixed_scale is None:
                draw_scale = min(
                    available_width / span_x,
                    available_height / span_y,
                )
            else:
                draw_scale = fixed_scale
                if (
                    span_x * draw_scale > available_width
                    or span_y * draw_scale > available_height
                ):
                    raise ExportError(
                        f"Drawing sheet {sheet} does not fit at {scale_label}. "
                        "Choose Fit to page or a smaller drawing scale."
                    )
            origin_x = margin + (available_width - span_x * draw_scale) / 2.0
            origin_y = (
                margin
                + title_height
                + (available_height - span_y * draw_scale) / 2.0
            )

            document.setFillColor(colors.HexColor("#1F2933"))
            document.setFont("Helvetica-Bold", 14)
            document.drawString(margin, height - margin, title)
            document.setFont("Helvetica", 8)
            document.setFillColor(colors.HexColor("#64727C"))
            document.drawString(
                margin,
                height - margin - 14,
                f"Project coordinates and output units: {units.length_unit}",
            )
            document.setStrokeColor(colors.HexColor("#C7D0D7"))
            document.setLineWidth(0.5)
            document.rect(
                margin,
                margin,
                available_width,
                available_height + title_height,
                stroke=1,
                fill=0,
            )
            for start, end, color, dashed in segments:
                x1 = origin_x + (start[0] - min_x) * draw_scale
                y1 = origin_y + (start[1] - min_y) * draw_scale
                x2 = origin_x + (end[0] - min_x) * draw_scale
                y2 = origin_y + (end[1] - min_y) * draw_scale
                document.setStrokeColor(colors.HexColor(color))
                document.setLineWidth(0.4 if dashed else 0.65)
                document.setDash(2, 2) if dashed else document.setDash()
                document.line(x1, y1, x2, y2)
            document.setDash()

            document.setFillColor(colors.HexColor("#263746"))
            document.setFont("Helvetica-Bold", 8)
            document.drawString(
                margin,
                margin + 35,
                f"{model.project_name} | {sheet} | {title}",
            )
            document.setFont("Helvetica", 7)
            document.drawString(
                margin,
                margin + 23,
                f"Scale: {scale_label} | Units: {units.description}",
            )
            document.drawString(
                margin,
                margin + 11,
                f"Date: {date.today().isoformat()} | "
                "Conceptual academic model - not for actual design",
            )
            document.drawRightString(
                width - margin, margin + 11, f"Sheet {page_number} of {total}"
            )
            document.showPage()
        document.save()
    except (
        ImportError,
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
    ) as error:
        if isinstance(error, ExportError):
            raise
        raise ExportError(
            f"Could not write PDF drawings to {options.destination}: {error}"
        ) from error
    return ExportOutcome((options.destination,))


__all__ = [
    "ExportError",
    "ExportOptions",
    "ExportOptionsDialog",
    "ExportOutcome",
    "ExportProgressDialog",
    "ExportWorker",
    "export_csv_model",
    "export_csv_results",
    "export_dxf",
    "export_excel_model",
    "export_excel_results",
    "export_pdf_drawings",
]
