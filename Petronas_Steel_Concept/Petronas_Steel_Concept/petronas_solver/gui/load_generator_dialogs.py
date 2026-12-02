"""Input and report dialogs for gravity, wind, and seismic generators."""

import csv
import math
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHeaderView,
    QHBoxLayout,
    QAbstractItemView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from petronas_solver.core.model import StructuralModel
from petronas_solver.gui.unit_selection import METRIC_PROFILE, UnitProfile
from petronas_solver.loads.cases import (
    FloorAreaLoad,
    GravityLoadCases,
    GravityLoadInputs,
    GravityPressureInput,
)
from petronas_solver.loads.seismic import (
    SeismicAnalysis,
    SeismicInputs,
    SeismicLoadCase,
    SeismicParameter,
    nscp2015_spectral_coefficients,
)
from petronas_solver.loads.tributary import skybridge_nodal_tributary_areas
from petronas_solver.loads.wind import (
    WindAnalysis,
    WindInputs,
    WindLoadCase,
    WindParameter,
    wind_exposure_coefficient,
)


def _number_field(
    value: float,
    suffix: str,
    *,
    minimum: float = 0.0,
    maximum: float = 1_000_000.0,
    decimals: int = 3,
) -> QDoubleSpinBox:
    field = QDoubleSpinBox()
    field.setRange(minimum, maximum)
    field.setDecimals(decimals)
    field.setSingleStep(0.1)
    field.setValue(value)
    field.setSuffix(suffix)
    return field


def _dialog_buttons(dialog: QDialog) -> QDialogButtonBox:
    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok
        | QDialogButtonBox.StandardButton.Cancel
    )
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    return buttons


class GravityLoadDialog(QDialog):
    """Collect one uniform DL, SDL, and LL pressure and bridge deck areas."""

    def __init__(
        self,
        model: StructuralModel,
        parent=None,
        unit_profile: UnitProfile = METRIC_PROFILE,
    ) -> None:
        super().__init__(parent)
        self.model = model
        self.unit_profile = unit_profile
        self.setWindowTitle("Generate gravity floor loads")
        self.setModal(True)
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "DL is added to steel member self-weight in D. The same floor "
                "pressures are used at office, roof, and skybridge levels. "
                "Skybridge areas start from the modeled deck outline; verify "
                "or edit them for your project."
            )
        )
        form = QFormLayout()
        pressure_unit = unit_profile.unit("Surface/Area Loads")
        length_unit = unit_profile.unit("Length")
        self.dead_pressure = _number_field(
            pressure_unit.from_si(3_000.0),
            f" {pressure_unit.symbol}",
            decimals=6,
        )
        self.super_dead_pressure = _number_field(
            pressure_unit.from_si(1_000.0),
            f" {pressure_unit.symbol}",
            decimals=6,
        )
        self.live_pressure = _number_field(
            pressure_unit.from_si(2_400.0),
            f" {pressure_unit.symbol}",
            decimals=6,
        )
        self.bridge_area_fields: Dict[int, QDoubleSpinBox] = {}
        form.addRow("Additional floor DL", self.dead_pressure)
        form.addRow("Superimposed dead load", self.super_dead_pressure)
        form.addRow("Live load", self.live_pressure)
        for floor in (41, 42):
            try:
                default_area = sum(
                    skybridge_nodal_tributary_areas(model, floor).values()
                )
            except ValueError:
                default_area = 0.0
            area_field = _number_field(
                default_area / length_unit.scale**2,
                f" {length_unit.symbol}²",
                minimum=0.0,
                maximum=100_000.0 / length_unit.scale**2,
                decimals=6,
            )
            self.bridge_area_fields[floor] = area_field
            form.addRow(f"Skybridge floor {floor} deck area", area_field)
        layout.addLayout(form)
        layout.addWidget(
            QLabel(
                "Defaults are educational starting values, not project "
                "specifications. Nodal loads use geometric tributary areas."
            )
        )
        layout.addWidget(_dialog_buttons(self))

    def build_inputs(self) -> GravityLoadInputs:
        floor_types = ("office", "roof", "skybridge")

        def pressure(value: float) -> GravityPressureInput:
            pressure_pa = self.unit_profile.to_si(
                float(value), "Surface/Area Loads"
            )
            return GravityPressureInput(pressure_pa / 1_000.0)

        dl = {
            floor_type: pressure(self.dead_pressure.value())
            for floor_type in floor_types
        }
        sdl_value = self.super_dead_pressure.value()
        super_dead = {
            component: {
                floor_type: pressure(
                    sdl_value if component == "floor_finish" else 0.0
                )
                for floor_type in floor_types
            }
            for component in ("floor_finish", "ceiling", "services", "partitions")
        }
        live = {
            floor_type: pressure(self.live_pressure.value())
            for floor_type in floor_types
        }
        bridge_areas = {
            floor: skybridge_nodal_tributary_areas(
                self.model,
                floor,
                total_area_m2=(
                    self.bridge_area_fields[floor].value()
                    * self.unit_profile.unit("Length").scale**2
                ),
            )
            for floor in self.bridge_area_fields
        }
        return GravityLoadInputs(
            super_dead_kpa_by_component_and_floor_type=super_dead,
            live_kpa_by_floor_type=live,
            skybridge_nodal_tributary_areas_m2_by_floor=bridge_areas,
            floor_dead_kpa_by_floor_type=dl,
        )


class WindLoadDialog(QDialog):
    """Collect NSCP 2015-style wind pressure inputs and assumptions."""

    def __init__(
        self,
        model: StructuralModel,
        parent=None,
        unit_profile: UnitProfile = METRIC_PROFILE,
    ) -> None:
        super().__init__(parent)
        self.model = model
        self.unit_profile = unit_profile
        self.setWindowTitle("Generate NSCP-style wind loads")
        self.setModal(True)
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "Select the NSCP risk category used to choose V, then enter "
                "that map speed. NSCP 2015 does not apply a separate wind "
                "importance multiplier. Check Cp and G for the building."
            )
        )
        form = QFormLayout()
        self.risk_category = QComboBox()
        self.risk_category.addItems(("I", "II", "III", "IV"))
        self.risk_category.setCurrentText("II")
        self.wind_speed = _number_field(
            35.0, " m/s", minimum=0.1, maximum=150.0
        )
        self.exposure = QComboBox()
        self.exposure.addItems(("B", "C", "D"))
        self.exposure.setCurrentText("C")
        self.topographic_factor = _number_field(
            1.0, "", minimum=0.1, maximum=5.0
        )
        self.directionality_factor = _number_field(
            0.85, "", minimum=0.1, maximum=1.0
        )
        self.gust_factor = _number_field(
            0.85, "", minimum=0.1, maximum=5.0
        )
        self.enclosure = QComboBox()
        self.enclosure.addItems(("Enclosed", "Partially enclosed", "Open"))
        self.windward_cp = _number_field(
            0.8, "", minimum=-5.0, maximum=5.0
        )
        self.leeward_cp = _number_field(
            -0.5, "", minimum=-5.0, maximum=5.0
        )
        length_unit = unit_profile.unit("Length")
        self.spire_area = _number_field(
            0.5 / length_unit.scale**2,
            f" {length_unit.symbol}²/node",
            minimum=0.001 / length_unit.scale**2,
            maximum=100_000.0 / length_unit.scale**2,
            decimals=6,
        )
        self.direction = QComboBox()
        self.direction.addItem("X", "WindX")
        self.direction.addItem("Y", "WindY")
        form.addRow("Risk category", self.risk_category)
        form.addRow("Basic wind speed V", self.wind_speed)
        form.addRow("Exposure", self.exposure)
        form.addRow("Topographic factor Kzt", self.topographic_factor)
        form.addRow("Directionality factor Kd", self.directionality_factor)
        form.addRow("Overall gust factor G", self.gust_factor)
        form.addRow("Enclosure", self.enclosure)
        form.addRow("Windward Cp", self.windward_cp)
        form.addRow("Leeward Cp", self.leeward_cp)
        form.addRow("Spire projected area", self.spire_area)
        form.addRow("Animate direction", self.direction)
        layout.addLayout(form)
        layout.addWidget(
            QLabel(
                "The windward/leeward Cp defaults and uniform spire area are "
                "illustrative. Kz is calculated by NSCP 2015 Table 207B.3-1; "
                "floor forces use the two modeled tower outlines."
            )
        )
        layout.addWidget(_dialog_buttons(self))

    def build_inputs(self) -> WindInputs:
        risk = self.risk_category.currentText()
        exposure = self.exposure.currentText()
        elevations = {float(floor * 3) for floor in range(1, 89)}
        spire_nodes = {
            node_id: node
            for node_id, node in self.model.nodes.items()
            if node.z > 264.0
        }
        elevations.update(node.z for node in spire_nodes.values())
        exposure_values = {
            z: WindParameter(
                wind_exposure_coefficient(z, exposure),
                "dimensionless",
                status="VERIFIED",
                source="NSCP 2015 Table 207B.3-1 and Table 207A.9-1",
            )
            for z in elevations
        }
        eccentricities = {
            (direction, floor): WindParameter(
                0.0,
                "m",
                source="Centered diaphragm load assumption",
            )
            for direction in ("WindX", "WindY")
            for floor in range(1, 89)
        }
        spire_area = (
            self.spire_area.value() * self.unit_profile.unit("Length").scale**2
        )
        spire_areas = {
            direction: {
                node_id: WindParameter(
                    spire_area,
                    "m^2",
                    source="Uniform user-entered projected area per spire node",
                )
                for node_id in spire_nodes
            }
            for direction in ("WindX", "WindY")
        }
        internal_pressure = {
            "Enclosed": 0.18,
            "Partially enclosed": 0.55,
            "Open": 0.0,
        }[self.enclosure.currentText()]
        source_cpi = "NSCP 2015 Table 207A.11-1"
        return WindInputs(
            basic_wind_speed=WindParameter(
                self.wind_speed.value(),
                "m/s",
                source=(
                    f"User-selected V for risk category {risk}; "
                    "NSCP 2015 Figure 207A.5-1"
                ),
            ),
            risk_category=WindParameter(
                risk,
                source="NSCP 2015 Figure 207A.5-1",
            ),
            exposure_category=WindParameter(
                exposure,
                source="NSCP 2015 Section 207A.7.3",
            ),
            topographic_factor=WindParameter(
                self.topographic_factor.value(),
                "dimensionless",
                source="User input; NSCP 2015 Section 207A.8",
            ),
            directionality_factor=WindParameter(
                self.directionality_factor.value(),
                "dimensionless",
                status=(
                    "VERIFIED"
                    if math.isclose(self.directionality_factor.value(), 0.85)
                    else "UNVERIFIED"
                ),
                source="NSCP 2015 Table 207A.6-1 (MWFRS)",
            ),
            enclosure_classification=WindParameter(
                self.enclosure.currentText(),
                source="NSCP 2015 Section 207A.10",
            ),
            velocity_pressure_coefficient=WindParameter(
                0.613,
                "Pa/(m/s)^2",
                status="VERIFIED",
                source="NSCP 2015 Section 207B.3.2",
            ),
            exposure_coefficient_by_z=exposure_values,
            overall_gust_factor=WindParameter(
                self.gust_factor.value(),
                "dimensionless",
                source="User-entered overall gust factor; verify rigid/flexible applicability",
            ),
            windward_pressure_coefficient=WindParameter(
                self.windward_cp.value(),
                "dimensionless",
                source="User-selected Cp from NSCP 2015 Figure 207B.4-1",
            ),
            leeward_pressure_coefficient=WindParameter(
                self.leeward_cp.value(),
                "dimensionless",
                source="User-selected Cp from NSCP 2015 Figure 207B.4-1",
            ),
            side_pressure_coefficient=WindParameter(
                -0.7,
                "dimensionless",
                source="Illustrative side-wall coefficient",
            ),
            internal_pressure_coefficient=WindParameter(
                internal_pressure,
                "dimensionless",
                status="VERIFIED",
                source=source_cpi,
            ),
            eccentricity_m_by_direction_and_floor=eccentricities,
            spire_projected_area_m2_by_direction_and_node=spire_areas,
        )

    @property
    def animation_case_name(self) -> str:
        return "Wind X" if self.direction.currentData() == "WindX" else "Wind Y"


class SeismicLoadDialog(QDialog):
    """Collect site and structural choices for the NSCP equivalent-static case."""

    def __init__(self, model: StructuralModel, parent=None) -> None:
        super().__init__(parent)
        self.model = model
        self.setWindowTitle("Generate NSCP-style seismic loads")
        self.setModal(True)
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "Equivalent-static forces are shown for teaching only. NSCP "
                "2015 requires dynamic analysis at 75 m or taller; this model "
                "is 264 m. Soil, source, I, R, and live-load participation "
                "must match the project."
            )
        )
        form = QFormLayout()
        self.zone = QComboBox()
        self.zone.addItem("Zone 2 (Z = 0.20)", 0.2)
        self.zone.addItem("Zone 4 (Z = 0.40)", 0.4)
        self.zone.setCurrentIndex(1)
        self.soil_profile = QComboBox()
        self.soil_profile.addItems(("SA", "SB", "SC", "SD", "SE", "SF"))
        self.soil_profile.setCurrentText("SD")
        self.na = _number_field(1.0, "", minimum=0.1, maximum=3.0)
        self.nv = _number_field(1.0, "", minimum=0.1, maximum=3.0)
        self.importance = _number_field(1.0, "", minimum=0.1, maximum=5.0)
        self.response_factor = _number_field(
            5.0, "", minimum=0.1, maximum=20.0
        )
        self.period_method = QComboBox()
        self.period_method.addItem("Approximate from Ct × h^x", "approximate")
        self.period_method.addItem("Enter period T", "user")
        self.ct = _number_field(0.0488, " s/m^x", minimum=0.0001, maximum=1.0)
        self.period_exponent = _number_field(
            0.75, "", minimum=0.1, maximum=2.0
        )
        self.user_period = _number_field(
            2.0, " s", minimum=0.01, maximum=20.0
        )
        self.live_fraction = _number_field(
            0.25, "", minimum=0.0, maximum=1.0
        )
        self.period_method.currentIndexChanged.connect(
            self._update_period_fields
        )
        form.addRow("Seismic zone", self.zone)
        form.addRow("Soil profile", self.soil_profile)
        form.addRow("Near-source Na", self.na)
        form.addRow("Near-source Nv", self.nv)
        form.addRow("Importance factor I", self.importance)
        form.addRow("Response factor R", self.response_factor)
        form.addRow("Period method", self.period_method)
        form.addRow("Ct", self.ct)
        form.addRow("Period exponent x", self.period_exponent)
        form.addRow("User period T", self.user_period)
        form.addRow("Live-load fraction in W", self.live_fraction)
        layout.addLayout(form)
        layout.addWidget(
            QLabel(
                "Ca and Cv are derived from NSCP 2015 Tables 208-7 and 208-8. "
                "The design system determines R and the period coefficient."
            )
        )
        layout.addWidget(_dialog_buttons(self))
        self._update_period_fields()

    def _update_period_fields(self) -> None:
        use_user_period = self.period_method.currentData() == "user"
        self.ct.setEnabled(not use_user_period)
        self.period_exponent.setEnabled(not use_user_period)
        self.user_period.setEnabled(use_user_period)

    def build_inputs(self) -> SeismicInputs:
        zone_factor = float(self.zone.currentData())
        soil = self.soil_profile.currentText()
        na = self.na.value()
        nv = self.nv.value()
        ca, cv = nscp2015_spectral_coefficients(zone_factor, soil, na, nv)
        source_table = "NSCP 2015 Tables 208-7 and 208-8"
        zone_source = "NSCP 2015 Table 208-3"
        period_limit = 1.3 if zone_factor == 0.4 else 1.4
        period_source = "NSCP 2015 Section 208.5.2.2"
        override = (
            SeismicParameter(
                self.user_period.value(),
                "s",
                source="User-entered fundamental period",
            )
            if self.period_method.currentData() == "user"
            else SeismicParameter()
        )
        eccentricities = _accidental_eccentricities(self.model)
        return SeismicInputs(
            zone_factor=SeismicParameter(
                zone_factor,
                "dimensionless",
                status="VERIFIED",
                source=zone_source,
            ),
            soil_profile=SeismicParameter(soil, source="User-selected site profile"),
            near_source_factor_na=SeismicParameter(
                na, "dimensionless", source="User-selected from NSCP Table 208-5"
            ),
            near_source_factor_nv=SeismicParameter(
                nv, "dimensionless", source="User-selected from NSCP Table 208-6"
            ),
            importance_factor=SeismicParameter(
                self.importance.value(),
                "dimensionless",
                source="User-selected occupancy importance factor",
            ),
            response_modification_factor_r=SeismicParameter(
                self.response_factor.value(),
                "dimensionless",
                source="User-selected structural system R",
            ),
            overstrength_factor=SeismicParameter(
                3.0, "dimensionless", source="Recorded demo assumption"
            ),
            period_coefficient_ct=SeismicParameter(
                self.ct.value(),
                "s/m^x",
                status=(
                    "VERIFIED"
                    if self.period_method.currentData() == "approximate"
                    else "UNVERIFIED"
                ),
                source=period_source,
            ),
            period_exponent=SeismicParameter(
                self.period_exponent.value(),
                "dimensionless",
                status=(
                    "VERIFIED"
                    if self.period_method.currentData() == "approximate"
                    else "UNVERIFIED"
                ),
                source=period_source,
            ),
            period_override_s=override,
            spectral_coefficient_ca=SeismicParameter(
                ca,
                "dimensionless",
                status="VERIFIED",
                source=source_table,
            ),
            spectral_coefficient_cv=SeismicParameter(
                cv,
                "s",
                status="VERIFIED",
                source=source_table,
            ),
            period_upper_limit_multiplier=SeismicParameter(
                period_limit,
                "dimensionless",
                status="VERIFIED",
                source=period_source,
            ),
            base_shear_cv_multiplier=SeismicParameter(
                1.0,
                "dimensionless",
                status="VERIFIED",
                source="NSCP 2015 Section 208.5.2.1",
            ),
            base_shear_max_ca_multiplier=SeismicParameter(
                2.5,
                "dimensionless",
                status="VERIFIED",
                source="NSCP 2015 Section 208.5.2.1",
            ),
            base_shear_min_ca_multiplier=SeismicParameter(
                0.11,
                "dimensionless",
                status="VERIFIED",
                source="NSCP 2015 Section 208.5.2.1",
            ),
            base_shear_min_zone_multiplier=SeismicParameter(
                0.8,
                "dimensionless",
                status="VERIFIED",
                source="NSCP 2015 Section 208.5.2.1",
            ),
            live_load_fraction=SeismicParameter(
                self.live_fraction.value(),
                "dimensionless",
                source="User-selected seismic live-load fraction",
            ),
            vertical_k_low_period_s=SeismicParameter(
                0.5, "s", status="VERIFIED", source="NSCP 2015 Eq. 208-17"
            ),
            vertical_k_high_period_s=SeismicParameter(
                2.5, "s", status="VERIFIED", source="NSCP 2015 Eq. 208-17"
            ),
            vertical_k_low_period_exponent=SeismicParameter(
                1.0,
                "dimensionless",
                status="VERIFIED",
                source="NSCP 2015 Eq. 208-17",
            ),
            vertical_k_high_period_exponent=SeismicParameter(
                2.0,
                "dimensionless",
                status="VERIFIED",
                source="NSCP 2015 Eq. 208-17",
            ),
            equivalent_static_height_limit_m=SeismicParameter(
                75.0,
                "m",
                status="VERIFIED",
                source="NSCP 2015 Section 208.4.8.3",
            ),
            eccentricity_m_by_direction_and_floor=eccentricities,
        )


def _accidental_eccentricities(
    model: StructuralModel,
) -> Dict[Tuple[str, int], SeismicParameter]:
    result: Dict[Tuple[str, int], SeismicParameter] = {}
    tower_node_ids: Dict[Tuple[int, str], set[int]] = {
        (floor, tower): set()
        for floor in range(1, 89)
        for tower in ("A", "B")
    }
    for member in model.members.values():
        if member.member_type.startswith("BRIDGE_"):
            continue
        for node_id in (member.start, member.end):
            node = model.nodes[node_id]
            floor = int(round(node.z / 3.0))
            if 1 <= floor <= 88 and math.isclose(
                node.z,
                floor * 3.0,
                rel_tol=0.0,
                abs_tol=1e-6,
            ):
                tower = "A" if node.x < 0.0 else "B"
                tower_node_ids[(floor, tower)].add(node_id)
    for floor in range(1, 89):
        tower_dimensions: Dict[str, list[float]] = {
            "SeismicX": [],
            "SeismicY": [],
        }
        for tower in ("A", "B"):
            node_ids = tower_node_ids[(floor, tower)]
            if not node_ids:
                raise ValueError(
                    f"cannot derive seismic torsion width at floor {floor}, "
                    f"tower {tower}"
                )
            x_values = [model.nodes[node_id].x for node_id in node_ids]
            y_values = [model.nodes[node_id].y for node_id in node_ids]
            tower_dimensions["SeismicX"].append(max(y_values) - min(y_values))
            tower_dimensions["SeismicY"].append(max(x_values) - min(x_values))
        for direction, dimensions in tower_dimensions.items():
            result[(direction, floor)] = SeismicParameter(
                0.05 * max(dimensions),
                "m",
                status="VERIFIED",
                source=(
                    "NSCP 2015 Section 208.5.1.4; 5% of the larger "
                    "per-tower plan dimension"
                ),
            )
    return result


@dataclass(frozen=True)
class SpreadsheetSheet:
    """One read-only, spreadsheet-style calculation page."""

    name: str
    headers: Tuple[str, ...]
    rows: Tuple[Tuple[str, ...], ...]
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.headers:
            raise ValueError("spreadsheet sheets need a name and column headers")
        if any(len(row) != len(self.headers) for row in self.rows):
            raise ValueError(f"rows in spreadsheet sheet {self.name!r} must match its columns")


def _cell(value: object, decimals: int = 6) -> str:
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


class SpreadsheetTableWidget(QWidget):
    """Display one calculation table and allow exporting it as a CSV sheet."""

    def __init__(self, sheet: SpreadsheetSheet, parent=None) -> None:
        super().__init__(parent)
        self.sheet = sheet
        layout = QVBoxLayout(self)
        if sheet.description:
            description = QLabel(sheet.description)
            description.setWordWrap(True)
            layout.addWidget(description)

        export_row = QHBoxLayout()
        export_row.addStretch(1)
        export_button = QPushButton("Export this sheet to CSV")
        export_button.clicked.connect(self.export_csv)
        export_row.addWidget(export_button)
        layout.addLayout(export_row)

        self.table = QTableWidget(len(sheet.rows), len(sheet.headers), self)
        self.table.setHorizontalHeaderLabels(list(sheet.headers))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setSortingEnabled(False)
        for row_index, row in enumerate(sheet.rows):
            for column_index, value in enumerate(row):
                self.table.setItem(
                    row_index,
                    column_index,
                    QTableWidgetItem(value),
                )
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        layout.addWidget(self.table)

    def export_csv(self) -> None:
        suggested_name = self.sheet.name.replace("/", "-") + ".csv"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export calculation sheet",
            suggested_name,
            "CSV spreadsheet (*.csv)",
        )
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as output:
                writer = csv.writer(output)
                writer.writerow(self.sheet.headers)
                writer.writerows(self.sheet.rows)
        except OSError as error:
            QMessageBox.critical(
                self,
                "Spreadsheet export failed",
                f"Could not save {path}:\n{error}",
            )


class _SpreadsheetDialog(QDialog):
    """Tabbed spreadsheet viewer shared by generator reports and calculations."""

    def __init__(
        self,
        title: str,
        sheets: Sequence[SpreadsheetSheet],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1120, 700)
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget(self)
        for sheet in sheets:
            self.tabs.addTab(SpreadsheetTableWidget(sheet, self.tabs), sheet.name)
        layout.addWidget(self.tabs)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        layout.addWidget(close)


class CalculationSheetDialog(_SpreadsheetDialog):
    pass


class LoadGeneratorReportDialog(QDialog):
    """Show generated schedules in tables and formulas in a separate tabbed view."""

    def __init__(
        self,
        title: str,
        report_sheets: Sequence[SpreadsheetSheet],
        calculation_sheets: Sequence[SpreadsheetSheet],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1120, 700)
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget(self)
        for sheet in report_sheets:
            self.tabs.addTab(SpreadsheetTableWidget(sheet, self.tabs), sheet.name)
        layout.addWidget(self.tabs)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        sheet_button = QPushButton("Show calculation sheet")
        buttons.addButton(sheet_button, QDialogButtonBox.ButtonRole.ActionRole)
        sheet_button.clicked.connect(
            lambda: CalculationSheetDialog(
                f"{title} — Calculation sheet",
                calculation_sheets,
                self,
            ).exec()
        )
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Close).clicked.connect(
            self.accept
        )
        layout.addWidget(buttons)


def _gravity_floor_rows(
    cases: GravityLoadCases,
) -> Tuple[Tuple[str, ...], ...]:
    rows = []
    for result in (cases.dead, cases.super_dead, cases.live):
        floor_loads = [
            load
            for load in result.load_case.loads
            if isinstance(load, FloorAreaLoad)
        ]
        area_load_total_kn = 0.0
        for load in floor_loads:
            area_m2 = sum(load.nodal_tributary_areas_m2.values())
            pressure_kpa = load.intensity / 1000.0
            floor_load_kn = pressure_kpa * area_m2
            area_load_total_kn += floor_load_kn
            rows.append(
                (
                    result.load_case.name,
                    str(load.floor),
                    _cell(pressure_kpa),
                    _cell(area_m2),
                    _cell(floor_load_kn),
                    str(len(load.nodal_tributary_areas_m2)),
                    load.direction,
                )
            )
        if result is cases.dead:
            rows.append(
                (
                    result.load_case.name,
                    "All floors",
                    "—",
                    "—",
                    _cell(result.total_vertical_load_kN - area_load_total_kn),
                    "—",
                    "Steel self-weight",
                )
            )
    return tuple(rows)


def gravity_report_tables(
    cases: GravityLoadCases,
) -> Tuple[SpreadsheetSheet, ...]:
    summary_rows = []
    for result in (cases.dead, cases.super_dead, cases.live):
        applied_kn = (
            -float(result.vector.reshape((-1, 6))[:, 2].sum()) / 1000.0
        )
        summary_rows.append(
            (
                result.load_case.name,
                _cell(result.total_vertical_load_kN),
                str(result.loaded_member_count),
                result.input_status.replace("UNVERIFIED", "SOURCE REVIEW REQUIRED"),
                _cell(applied_kn),
                "PASS"
                if math.isclose(
                    applied_kn,
                    result.total_vertical_load_kN,
                    rel_tol=1e-9,
                    abs_tol=1e-6,
                )
                else "FAIL",
            )
        )
    return (
        SpreadsheetSheet(
            "Summary",
            (
                "Load case",
                "Total downward load (kN)",
                "Loaded members",
                "Input status",
                "Applied vertical load (kN)",
                "Equilibrium",
            ),
            tuple(summary_rows),
            "Unfactored downward load magnitudes. D includes member self-weight and floor DL.",
        ),
        SpreadsheetSheet(
            "Floor loads",
            (
                "Load case",
                "Floor",
                "Pressure (kPa)",
                "Tributary area (m²)",
                "Floor load (kN)",
                "Loaded nodes",
                "Direction / source",
            ),
            _gravity_floor_rows(cases),
            "Floor load is pressure × the sum of tributary nodal areas.",
        ),
    )


def gravity_calculation_sheet(
    cases: GravityLoadCases,
) -> Tuple[SpreadsheetSheet, ...]:
    equations = (
        (
            "Floor-area force",
            "Fz = -p × Atrib",
            "p (kPa) × Atrib (m²); 1 kPa·m² = 1 kN",
            "Nodal forces in N",
        ),
        (
            "Dead load D",
            "D = steel self-weight + floor DL",
            f"Total D = {_cell(cases.dead.total_vertical_load_kN)} kN",
            "Downward",
        ),
        (
            "Superimposed dead load",
            "SDL = floor-finish pressure × tributary area",
            f"Total SDL = {_cell(cases.super_dead.total_vertical_load_kN)} kN",
            "Separate case",
        ),
        (
            "Live load",
            "L = live pressure × tributary area",
            f"Total L = {_cell(cases.live.total_vertical_load_kN)} kN",
            "Separate case",
        ),
    )
    return (
        SpreadsheetSheet(
            "Equations",
            ("Calculation", "Formula", "Substituted values / result", "Notes"),
            equations,
            "Tributary areas come from the model's clipped-Voronoi floor-area method.",
        ),
        SpreadsheetSheet(
            "Floor calculations",
            (
                "Load case",
                "Floor",
                "Pressure (kPa)",
                "Tributary area (m²)",
                "Calculation",
                "Floor load (kN)",
                "Loaded nodes",
            ),
            tuple(
                (
                    case,
                    floor,
                    pressure,
                    area,
                    "Member self-weight"
                    if _direction == "Steel self-weight"
                    else "p × Atrib",
                    load,
                    nodes,
                )
                for case, floor, pressure, area, load, nodes, _direction
                in _gravity_floor_rows(cases)
            ),
            "The listed self-weight row is the difference between total D and its floor DL.",
        ),
    )


_WIND_HEADERS = (
    "Floor",
    "Tower",
    "Height (m)",
    "Kz",
    "Iz",
    "Q",
    "R",
    "qz (Pa)",
    "G",
    "Windward p (Pa)",
    "Leeward p (Pa)",
    "Side p (Pa)",
    "Width (m)",
    "Tributary height (m)",
    "Projected area (m²)",
    "Force (kN)",
    "Torsion (kN·m)",
)


def _wind_case_rows(case: WindLoadCase) -> Tuple[Tuple[str, ...], ...]:
    return tuple(
        (
            str(row.floor),
            row.tower,
            _cell(row.z_m, 3),
            _cell(row.exposure_coefficient_kz, 5),
            _cell(row.turbulence_intensity, 5),
            _cell(row.background_response_factor, 5),
            _cell(row.resonant_response_factor, 5),
            _cell(row.velocity_pressure_pa, 3),
            _cell(row.gust_effect_factor, 5),
            _cell(row.windward_pressure_pa, 3),
            _cell(row.leeward_pressure_pa, 3),
            _cell(row.side_pressure_pa, 3),
            _cell(row.exposed_width_m, 3),
            _cell(row.tributary_height_m, 3),
            _cell(row.projected_area_m2, 3),
            _cell(row.force_n / 1000.0),
            _cell(row.torsional_moment_nm / 1000.0),
        )
        for row in case.rows
    )


def _wind_applied_force_kn(case: WindAnalysis) -> float:
    force_component = 0 if case.load_case.category == "WindX" else 1
    return (
        float(case.vector.reshape((-1, 6))[:, force_component].sum()) / 1000.0
    )


def wind_report_tables(
    analysis: WindAnalysis,
) -> Tuple[SpreadsheetSheet, ...]:
    case_rows = []
    for case in (analysis.wind_x, analysis.wind_y):
        applied_kn = _wind_applied_force_kn(case)
        base_shear_kn = case.base_shear_n / 1000.0
        case_rows.append(
            (
                case.load_case.name,
                _cell(base_shear_kn),
                _cell(case.overturning_moment_nm / 1e6),
                _cell(applied_kn),
                "PASS"
                if math.isclose(
                    applied_kn, base_shear_kn, rel_tol=1e-9, abs_tol=1e-6
                )
                else "FAIL",
            )
        )
    inputs = analysis.inputs
    input_rows = (
        ("Risk category", _cell(inputs.risk_category.value), "NSCP map-speed category"),
        ("Basic wind speed V", _cell(inputs.basic_wind_speed.value), "m/s"),
        ("Exposure", _cell(inputs.exposure_category.value), "NSCP exposure category"),
        ("Kzt", _cell(inputs.topographic_factor.value), "dimensionless"),
        ("Kd", _cell(inputs.directionality_factor.value), "dimensionless"),
        ("G", _cell(inputs.overall_gust_factor.value), "dimensionless"),
        ("Enclosure", _cell(inputs.enclosure_classification.value), ""),
        ("Windward Cp", _cell(inputs.windward_pressure_coefficient.value), "dimensionless"),
        ("Leeward Cp", _cell(inputs.leeward_pressure_coefficient.value), "dimensionless"),
        ("Internal pressure coefficient", _cell(inputs.internal_pressure_coefficient.value), "dimensionless"),
        (
            "Procedure applicability",
            "PASS" if analysis.simple_procedure_allowed else "FLAGGED",
            "Review notes and code limitations before use",
        ),
        ("Input status", analysis.input_status.replace("UNVERIFIED", "SOURCE REVIEW REQUIRED"), ""),
    ) + tuple(("Applicability note", note, "") for note in analysis.applicability_notes)
    return (
        SpreadsheetSheet(
            "Summary",
            (
                "Wind case",
                "Base shear (kN)",
                "Overturning moment (kN·m)",
                "Applied horizontal force (kN)",
                "Equilibrium",
            ),
            tuple(case_rows),
            "Equilibrium compares the applied horizontal nodal load with the reported base shear.",
        ),
        SpreadsheetSheet(
            "Wind X schedule",
            _WIND_HEADERS,
            _wind_case_rows(analysis.wind_x),
            "Level-by-level pressure and force calculations for the X direction.",
        ),
        SpreadsheetSheet(
            "Wind Y schedule",
            _WIND_HEADERS,
            _wind_case_rows(analysis.wind_y),
            "Level-by-level pressure and force calculations for the Y direction.",
        ),
        SpreadsheetSheet(
            "Inputs and assumptions",
            ("Item", "Value", "Units / notes"),
            input_rows,
        ),
    )


def wind_calculation_sheet(
    analysis: WindAnalysis,
) -> Tuple[SpreadsheetSheet, ...]:
    inputs = analysis.inputs
    formula_rows = (
        (
            "Velocity pressure",
            "qz = 0.613 Kz Kzt Kd V²",
            f"0.613 × Kz(z) × {_cell(inputs.topographic_factor.value)} × "
            f"{_cell(inputs.directionality_factor.value)} × "
            f"{_cell(inputs.basic_wind_speed.value)}²",
            "See qz column in each wind schedule (Pa)",
        ),
        (
            "Windward pressure",
            "pw = qz G Cp,w − qh G Cpi",
            f"Cp,w = {_cell(inputs.windward_pressure_coefficient.value)}; "
            f"Cpi = {_cell(inputs.internal_pressure_coefficient.value)}",
            "See windward-pressure column (Pa)",
        ),
        (
            "Leeward pressure",
            "pl = qh G (Cp,l − Cpi)",
            f"Cp,l = {_cell(inputs.leeward_pressure_coefficient.value)}; "
            f"Cpi = {_cell(inputs.internal_pressure_coefficient.value)}",
            "See leeward-pressure column (Pa)",
        ),
        (
            "Story force",
            "F = (pw − pl) × width × tributary height",
            "Pressures (Pa) × projected area (m²)",
            "See force column (kN)",
        ),
        (
            "Overturning moment",
            "Mbase = Σ(Fi × zi)",
            "Level force multiplied by level height",
            "See summary (kN·m)",
        ),
    )
    return (
        SpreadsheetSheet(
            "Equations",
            ("Calculation", "Formula", "Substituted inputs", "Result / location"),
            formula_rows,
            "Based on the NSCP 2015 Section 207 pressure procedure. V is selected by risk category; there is no separate wind importance multiplier.",
        ),
        SpreadsheetSheet(
            "Wind X values",
            _WIND_HEADERS,
            _wind_case_rows(analysis.wind_x),
            "Calculated intermediate and final values by level for Wind X.",
        ),
        SpreadsheetSheet(
            "Wind Y values",
            _WIND_HEADERS,
            _wind_case_rows(analysis.wind_y),
            "Calculated intermediate and final values by level for Wind Y.",
        ),
    )


_SEISMIC_FORCE_HEADERS = (
    "Direction",
    "Floor",
    "Height (m)",
    "Floor weight (kN)",
    "Cvx",
    "Floor force Fx (kN)",
    "Top force Ft (kN)",
    "Story shear (kN)",
    "Overturning (kN·m)",
    "Torsion (kN·m)",
)


def _seismic_force_rows(analysis: SeismicAnalysis) -> Tuple[Tuple[str, ...], ...]:
    return tuple(
        (
            case.load_case.name,
            str(row.floor),
            _cell(row.height_m, 3),
            _cell(row.floor_weight_kn),
            _cell(row.vertical_distribution_factor, 7),
            _cell(row.floor_force_kn),
            _cell(row.top_force_kn),
            _cell(row.story_shear_kn),
            _cell(row.overturning_moment_kn_m),
            _cell(row.torsional_moment_kn_m),
        )
        for case in (analysis.seismic_x, analysis.seismic_y)
        for row in case.rows
    )


def _seismic_applied_force_kn(case: SeismicLoadCase) -> float:
    component = 0 if case.load_case.category == "SeismicX" else 1
    return float(case.vector.reshape((-1, 6))[:, component].sum()) / 1000.0


def seismic_report_tables(
    analysis: SeismicAnalysis,
) -> Tuple[SpreadsheetSheet, ...]:
    total_weight_kn = sum(
        row.total_weight_kn for row in analysis.floor_weights
    )
    summary_rows = []
    for case in (analysis.seismic_x, analysis.seismic_y):
        applied_kn = _seismic_applied_force_kn(case)
        summary_rows.append(
            (
                case.load_case.name,
                _cell(case.base_shear_kn),
                _cell(case.top_force_kn),
                _cell(applied_kn),
                "PASS"
                if math.isclose(
                    applied_kn,
                    case.base_shear_kn,
                    rel_tol=1e-9,
                    abs_tol=1e-6,
                )
                else "FAIL",
            )
        )
    inputs = analysis.inputs
    assumption_rows = (
        ("Zone factor Z", _cell(inputs.zone_factor.value), "dimensionless"),
        ("Soil profile", _cell(inputs.soil_profile.value), ""),
        ("Near-source Na", _cell(inputs.near_source_factor_na.value), "dimensionless"),
        ("Near-source Nv", _cell(inputs.near_source_factor_nv.value), "dimensionless"),
        ("Importance factor I", _cell(inputs.importance_factor.value), "dimensionless"),
        ("Response factor R", _cell(inputs.response_modification_factor_r.value), "dimensionless"),
        ("Ca", _cell(inputs.spectral_coefficient_ca.value), "dimensionless"),
        ("Cv", _cell(inputs.spectral_coefficient_cv.value), "s"),
        ("Live-load fraction", _cell(inputs.live_load_fraction.value), "dimensionless"),
        ("Total seismic weight W", _cell(total_weight_kn), "kN"),
        ("Approximate period Ta", _cell(analysis.approximate_period_s), "s"),
        ("Period upper limit", _cell(analysis.period_upper_limit_s), "s"),
        ("Design period T", _cell(analysis.design_period_s), "s"),
        ("Distribution exponent k", _cell(analysis.vertical_distribution_exponent), "dimensionless"),
        (
            "Equivalent-static applicability",
            "PASS" if analysis.equivalent_static_applicable else "FLAGGED",
            "This result is educational; dynamic analysis is required for tall structures.",
        ),
        ("Input status", analysis.input_status.replace("UNVERIFIED", "SOURCE REVIEW REQUIRED"), ""),
    ) + tuple(("Applicability note", note, "") for note in analysis.applicability_notes)
    return (
        SpreadsheetSheet(
            "Summary",
            (
                "Seismic case",
                "Base shear V (kN)",
                "Top force Ft (kN)",
                "Applied horizontal force (kN)",
                "Equilibrium",
            ),
            tuple(summary_rows),
            "Total floor weight used: " + _cell(total_weight_kn) + " kN.",
        ),
        SpreadsheetSheet(
            "Floor weights",
            (
                "Floor",
                "Height (m)",
                "Dead (kN)",
                "Super dead (kN)",
                "Included live (kN)",
                "Total Wfloor (kN)",
            ),
            tuple(
                (
                    str(row.floor),
                    _cell(row.height_m, 3),
                    _cell(row.dead_weight_kn),
                    _cell(row.super_dead_weight_kn),
                    _cell(row.live_weight_included_kn),
                    _cell(row.total_weight_kn),
                )
                for row in analysis.floor_weights
            ),
            "Floor seismic weights are reconstructed from stored D, SDL, and the selected live-load fraction.",
        ),
        SpreadsheetSheet(
            "Story forces",
            _SEISMIC_FORCE_HEADERS,
            _seismic_force_rows(analysis),
            "X and Y force distributions include the roof force Ft where applicable.",
        ),
        SpreadsheetSheet(
            "Inputs and assumptions",
            ("Item", "Value", "Units / notes"),
            assumption_rows,
        ),
    )


def seismic_calculation_sheet(
    analysis: SeismicAnalysis,
) -> Tuple[SpreadsheetSheet, ...]:
    inputs = analysis.inputs
    total_weight_kn = sum(
        row.total_weight_kn for row in analysis.floor_weights
    )
    height_m = max(row.height_m for row in analysis.floor_weights)
    sample_case = analysis.seismic_x
    equations = (
        (
            "Approximate period",
            "Ta = Ct × hn^x",
            f"Ct = {_cell(inputs.period_coefficient_ct.value)}; "
            f"hn = {_cell(height_m, 3)} m; x = {_cell(inputs.period_exponent.value)}",
            f"Ta = {_cell(analysis.approximate_period_s)} s; "
            f"design T = {_cell(analysis.design_period_s)} s",
        ),
        (
            "Base-shear coefficient",
            "Cs = Cv Nv I / (R T), bounded by NSCP limits",
            f"Cv = {_cell(inputs.spectral_coefficient_cv.value)}; "
            f"Nv = {_cell(inputs.near_source_factor_nv.value)}; "
            f"I = {_cell(inputs.importance_factor.value)}; "
            f"R = {_cell(inputs.response_modification_factor_r.value)}; "
            f"T = {_cell(analysis.design_period_s)} s",
            f"Raw = {_cell(sample_case.raw_base_shear_coefficient)}; "
            f"min = {_cell(sample_case.minimum_base_shear_coefficient)}; "
            f"max = {_cell(sample_case.maximum_base_shear_coefficient)}; "
            f"selected = {_cell(sample_case.selected_base_shear_coefficient)}",
        ),
        (
            "Base shear",
            "V = Cs × W",
            f"Cs = {_cell(sample_case.selected_base_shear_coefficient)}; "
            f"W = {_cell(total_weight_kn)} kN",
            f"V = {_cell(sample_case.base_shear_kn)} kN",
        ),
        (
            "Roof force",
            "Ft = 0.07 T V when T > 0.7 s; capped at 0.25 V",
            f"T = {_cell(analysis.design_period_s)} s; "
            f"V = {_cell(sample_case.base_shear_kn)} kN",
            f"Ft = {_cell(sample_case.top_force_kn)} kN",
        ),
        (
            "Floor force",
            "Fx = (V − Ft) wx hx^k / Σ(wi hi^k); add Ft at roof",
            f"V = {_cell(sample_case.base_shear_kn)} kN; "
            f"Ft = {_cell(sample_case.top_force_kn)} kN; "
            f"k = {_cell(analysis.vertical_distribution_exponent)}",
            "See Story forces schedule",
        ),
        (
            "Code limitation",
            "NSCP 2015 requires dynamic analysis above the stated height limit",
            "Model height = " + _cell(height_m, 3) + " m",
            "Equivalent-static results are educational only.",
        ),
    )
    return (
        SpreadsheetSheet(
            "Equations",
            ("Calculation", "Formula", "Substituted values", "Result"),
            equations,
            "NSCP 2015 Sections 208.5.2.1–208.5.2.3; Tables 208-7 and 208-8.",
        ),
        SpreadsheetSheet(
            "Floor weights",
            (
                "Floor",
                "Height (m)",
                "Dead (kN)",
                "Super dead (kN)",
                "Included live (kN)",
                "Total Wfloor (kN)",
            ),
            tuple(
                (
                    str(row.floor),
                    _cell(row.height_m, 3),
                    _cell(row.dead_weight_kn),
                    _cell(row.super_dead_weight_kn),
                    _cell(row.live_weight_included_kn),
                    _cell(row.total_weight_kn),
                )
                for row in analysis.floor_weights
            ),
        ),
        SpreadsheetSheet(
            "Force distribution",
            _SEISMIC_FORCE_HEADERS,
            _seismic_force_rows(analysis),
        ),
    )
