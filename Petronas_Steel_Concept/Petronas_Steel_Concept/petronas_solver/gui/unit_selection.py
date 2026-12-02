"""Editor unit profiles and the Unit Selection dialog."""

import json
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

from PySide6.QtCore import QSettings
from PySide6.QtGui import QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)


@dataclass(frozen=True)
class UnitSpec:
    symbol: str
    scale: float
    offset: float = 0.0
    system: str = "Metric"

    def to_si(self, value: float) -> float:
        return value * self.scale + self.offset

    def from_si(self, value: float) -> float:
        return (value - self.offset) / self.scale


UNIT_CHOICES: Dict[str, Tuple[UnitSpec, ...]] = {
    "Length": (
        UnitSpec("m", 1.0),
        UnitSpec("cm", 0.01),
        UnitSpec("mm", 0.001),
        UnitSpec("ft", 0.3048, system="Imperial"),
        UnitSpec("in", 0.0254, system="Imperial"),
    ),
    "Dimensions": (
        UnitSpec("m", 1.0),
        UnitSpec("cm", 0.01),
        UnitSpec("mm", 0.001),
        UnitSpec("ft", 0.3048, system="Imperial"),
        UnitSpec("in", 0.0254, system="Imperial"),
    ),
    "Material Stiffness": (
        UnitSpec("Pa", 1.0),
        UnitSpec("kPa", 1.0e3),
        UnitSpec("MPa", 1.0e6),
        UnitSpec("GPa", 1.0e9),
        UnitSpec("psi", 6894.757293168, system="Imperial"),
        UnitSpec("ksi", 6_894_757.293168, system="Imperial"),
    ),
    "Weight Densities": (
        UnitSpec("kg/m³", 1.0),
        UnitSpec("t/m³", 1.0e3),
        UnitSpec("lbm/ft³", 16.01846337396, system="Imperial"),
    ),
    "Forces": (
        UnitSpec("N", 1.0),
        UnitSpec("kN", 1.0e3),
        UnitSpec("lbf", 4.4482216152605, system="Imperial"),
        UnitSpec("kip", 4_448.2216152605, system="Imperial"),
    ),
    "Linear Forces": (
        UnitSpec("N/m", 1.0),
        UnitSpec("kN/m", 1.0e3),
        UnitSpec("lbf/ft", 14.59390293720636, system="Imperial"),
        UnitSpec("kip/ft", 14_593.90293720636, system="Imperial"),
    ),
    "Moment": (
        UnitSpec("N·m", 1.0),
        UnitSpec("kN·m", 1.0e3),
        UnitSpec("lbf·ft", 1.3558179483314, system="Imperial"),
        UnitSpec("kip·ft", 1_355.8179483314, system="Imperial"),
    ),
    "Surface/Area Loads": (
        UnitSpec("Pa", 1.0),
        UnitSpec("kPa", 1.0e3),
        UnitSpec("N/m²", 1.0),
        UnitSpec("kN/m²", 1.0e3),
        UnitSpec("psf", 47.88025898033688, system="Imperial"),
        UnitSpec("kip/ft²", 47_880.25898033688, system="Imperial"),
    ),
    "Translational Springs": (
        UnitSpec("N/m", 1.0),
        UnitSpec("kN/m", 1.0e3),
        UnitSpec("lbf/ft", 14.59390293720636, system="Imperial"),
        UnitSpec("kip/ft", 14_593.90293720636, system="Imperial"),
    ),
    "Rotational Springs": (
        UnitSpec("N·m/rad", 1.0),
        UnitSpec("kN·m/rad", 1.0e3),
        UnitSpec("lbf·ft/rad", 1.3558179483314, system="Imperial"),
        UnitSpec("kip·ft/rad", 1_355.8179483314, system="Imperial"),
    ),
    "Temperatures": (
        UnitSpec("°C", 1.0, 273.15),
        UnitSpec("°F", 5.0 / 9.0, 255.3722222222222, system="Imperial"),
        UnitSpec("K", 1.0),
    ),
    "Deflections": (
        UnitSpec("m", 1.0),
        UnitSpec("cm", 0.01),
        UnitSpec("mm", 0.001),
        UnitSpec("ft", 0.3048, system="Imperial"),
        UnitSpec("in", 0.0254, system="Imperial"),
    ),
    "Stresses": (
        UnitSpec("Pa", 1.0),
        UnitSpec("kPa", 1.0e3),
        UnitSpec("MPa", 1.0e6),
        UnitSpec("GPa", 1.0e9),
        UnitSpec("psi", 6894.757293168, system="Imperial"),
        UnitSpec("ksi", 6_894_757.293168, system="Imperial"),
    ),
}

_METRIC_UNITS = {
    "Length": "m",
    "Dimensions": "cm",
    "Material Stiffness": "MPa",
    "Weight Densities": "kg/m³",
    "Forces": "kN",
    "Linear Forces": "kN/m",
    "Moment": "kN·m",
    "Surface/Area Loads": "kN/m²",
    "Translational Springs": "kN/m",
    "Rotational Springs": "kN·m/rad",
    "Temperatures": "°C",
    "Deflections": "mm",
    "Stresses": "MPa",
}
_IMPERIAL_UNITS = {
    "Length": "ft",
    "Dimensions": "in",
    "Material Stiffness": "ksi",
    "Weight Densities": "lbm/ft³",
    "Forces": "kip",
    "Linear Forces": "kip/ft",
    "Moment": "kip·ft",
    "Surface/Area Loads": "psf",
    "Translational Springs": "kip/ft",
    "Rotational Springs": "kip·ft/rad",
    "Temperatures": "°F",
    "Deflections": "in",
    "Stresses": "ksi",
}


@dataclass(frozen=True)
class UnitProfile:
    units: Tuple[Tuple[str, str], ...]

    def __post_init__(self) -> None:
        values = dict(self.units)
        if len(self.units) != len(UNIT_CHOICES) or set(values) != set(UNIT_CHOICES):
            raise ValueError("A unit must be selected for every quantity.")
        for category, symbol in values.items():
            if symbol not in {choice.symbol for choice in UNIT_CHOICES[category]}:
                raise ValueError(f"{symbol!r} is not a valid unit for {category}.")

    @classmethod
    def from_mapping(cls, units: Mapping[str, str]) -> "UnitProfile":
        if set(units) != set(UNIT_CHOICES):
            raise ValueError("A unit must be selected for every quantity.")
        return cls(tuple((category, units[category]) for category in UNIT_CHOICES))

    @classmethod
    def from_json(cls, value: str) -> "UnitProfile":
        try:
            data = json.loads(value)
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError("The saved unit profile is not valid JSON.") from error
        if not isinstance(data, dict) or not all(
            isinstance(key, str) and isinstance(unit, str)
            for key, unit in data.items()
        ):
            raise ValueError("The saved unit profile has an invalid structure.")
        return cls.from_mapping(data)

    def to_json(self) -> str:
        return json.dumps(dict(self.units), sort_keys=True)

    def unit(self, category: str) -> UnitSpec:
        selected = dict(self.units).get(category)
        if selected is None:
            raise ValueError(f"Unknown unit category: {category}")
        return next(
            choice for choice in UNIT_CHOICES[category]
            if choice.symbol == selected
        )

    def to_si(self, value: float, category: str) -> float:
        return self.unit(category).to_si(value)

    def from_si(self, value: float, category: str) -> float:
        return self.unit(category).from_si(value)

    @property
    def preset_name(self) -> str:
        values = dict(self.units)
        if values == _METRIC_UNITS:
            return "Standard Metric"
        if values == _IMPERIAL_UNITS:
            return "Standard Imperial"
        return "Custom"


METRIC_PROFILE = UnitProfile.from_mapping(_METRIC_UNITS)
IMPERIAL_PROFILE = UnitProfile.from_mapping(_IMPERIAL_UNITS)
_UNIT_SETTINGS_KEY = "units/default_profile"


def load_default_unit_profile(
    settings: Optional[QSettings] = None,
) -> UnitProfile:
    settings = settings or QSettings("Petronas", "StructuralSolver")
    raw = settings.value(_UNIT_SETTINGS_KEY)
    if raw is None or raw == "":
        return METRIC_PROFILE
    if not isinstance(raw, str):
        raise ValueError("The saved default unit profile is not text.")
    return UnitProfile.from_json(raw)


def save_default_unit_profile(
    profile: UnitProfile,
    settings: Optional[QSettings] = None,
) -> None:
    settings = settings or QSettings("Petronas", "StructuralSolver")
    settings.setValue(_UNIT_SETTINGS_KEY, profile.to_json())
    settings.sync()
    if settings.status() != QSettings.Status.NoError:
        raise OSError("The default unit profile could not be saved.")


class UnitSelectionDialog(QDialog):
    def __init__(
        self,
        profile: UnitProfile,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Unit Selection")
        self.setModal(True)
        self.resize(540, 690)
        self.profile: Optional[UnitProfile] = None

        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "Choose a standard profile or set each quantity's unit "
                "independently. Unit choices are grouped by Metric and "
                "Imperial. Model values remain stored in SI; changing display "
                "units does not change the analysis."
            )
        )
        form = QFormLayout()
        self.preset_selector = QComboBox()
        self.preset_selector.addItems(
            ("Standard Metric", "Standard Imperial", "Custom")
        )
        self.unit_selectors: Dict[str, QComboBox] = {}
        self.preset_selector.setCurrentText(profile.preset_name)
        self.preset_selector.currentTextChanged.connect(self._preset_changed)
        form.addRow("Preset:", self.preset_selector)

        selected = dict(profile.units)
        for category, choices in UNIT_CHOICES.items():
            selector = QComboBox()
            selector_model = QStandardItemModel(selector)
            selector.setModel(selector_model)
            for system in ("Metric", "Imperial"):
                system_choices = [
                    choice for choice in choices if choice.system == system
                ]
                if not system_choices:
                    continue
                heading = QStandardItem(f"{system} units")
                heading.setEnabled(False)
                heading.setSelectable(False)
                selector_model.appendRow(heading)
                for choice in system_choices:
                    selector_model.appendRow(QStandardItem(choice.symbol))
            selector.setCurrentText(selected[category])
            selector.currentTextChanged.connect(self._custom_unit_changed)
            self.unit_selectors[category] = selector
            form.addRow(f"{category}:", selector)
        layout.addLayout(form)

        self.convert_existing_checkbox = QCheckBox(
            "Convert existing data display to the selected units"
        )
        self.convert_existing_checkbox.setChecked(True)
        layout.addWidget(self.convert_existing_checkbox)
        self.default_checkbox = QCheckBox("Set as Default")
        layout.addWidget(self.default_checkbox)
        layout.addWidget(
            QLabel(
                "If conversion is unchecked, existing data keeps its current "
                "display units and the new units are used for future inputs."
            )
        )
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @property
    def convert_existing(self) -> bool:
        return self.convert_existing_checkbox.isChecked()

    @property
    def set_as_default(self) -> bool:
        return self.default_checkbox.isChecked()

    def _preset_changed(self, preset: str) -> None:
        if preset == "Standard Metric":
            self._set_profile(METRIC_PROFILE)
        elif preset == "Standard Imperial":
            self._set_profile(IMPERIAL_PROFILE)

    def _set_profile(self, profile: UnitProfile) -> None:
        selected = dict(profile.units)
        for category, selector in self.unit_selectors.items():
            selector.blockSignals(True)
            selector.setCurrentText(selected[category])
            selector.blockSignals(False)

    def _custom_unit_changed(self, _unit: str) -> None:
        if not _unit:
            return
        self.preset_selector.blockSignals(True)
        self.preset_selector.setCurrentText("Custom")
        self.preset_selector.blockSignals(False)

    def _validate_and_accept(self) -> None:
        try:
            self.profile = UnitProfile.from_mapping(
                {
                    category: selector.currentText()
                    for category, selector in self.unit_selectors.items()
                }
            )
        except (KeyError, ValueError) as error:
            QMessageBox.warning(self, "Invalid Unit Selection", str(error))
            return
        self.accept()


__all__ = [
    "IMPERIAL_PROFILE",
    "METRIC_PROFILE",
    "UNIT_CHOICES",
    "UnitProfile",
    "UnitSelectionDialog",
    "load_default_unit_profile",
    "save_default_unit_profile",
]
