import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QDialog

from petronas_solver.core.model import (
    Member,
    Node,
    StructuralModel,
    Support,
    load_model,
    save_model,
)
from petronas_solver.core.solver import solve
from petronas_solver.gui.editor import EditorWindow
from petronas_solver.gui.load_generator_dialogs import GravityLoadDialog
from petronas_solver.gui.results_panel import ResultsPanel
from petronas_solver.gui.unit_selection import (
    IMPERIAL_PROFILE,
    METRIC_PROFILE,
    UNIT_CHOICES,
    UnitProfile,
    UnitSelectionDialog,
    load_default_unit_profile,
    save_default_unit_profile,
)


@pytest.fixture(scope="module")
def qapp():
    application = QApplication.instance() or QApplication([])
    yield application


def _cantilever() -> StructuralModel:
    model = StructuralModel(project_name="Unit selection test")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, 0.0, 0.0, 3.0))
    model.add_member(
        Member(
            1,
            1,
            2,
            "COLUMN_CORE",
            section_label="W14X730",
            material_label="A992",
        )
    )
    model.add_support(Support(1, (True, True, True, True, True, True)))
    model.set_load_case("D", {2: (1_000.0, 0.0, 0.0, 0.0, 0.0, 0.0)})
    return model


def test_profiles_convert_to_and_from_si_and_reject_invalid_units() -> None:
    assert METRIC_PROFILE.from_si(1_000.0, "Forces") == pytest.approx(1.0)
    assert IMPERIAL_PROFILE.from_si(4_448.2216152605, "Forces") == pytest.approx(1.0)
    assert IMPERIAL_PROFILE.to_si(1.0, "Forces") == pytest.approx(4_448.2216152605)
    assert IMPERIAL_PROFILE.to_si(32.0, "Temperatures") == pytest.approx(273.15)

    with pytest.raises(ValueError, match="every quantity"):
        UnitProfile.from_mapping({"Length": "ft"})
    assert len(UNIT_CHOICES) == len(METRIC_PROFILE.units)


def test_profile_presets_dropdowns_and_default_persistence(qapp, tmp_path) -> None:
    dialog = UnitSelectionDialog(METRIC_PROFILE)
    dialog.preset_selector.setCurrentText("Standard Imperial")
    assert dialog.unit_selectors["Length"].currentText() == "ft"
    dialog.unit_selectors["Forces"].setCurrentText("lbf")
    dialog.convert_existing_checkbox.setChecked(False)
    dialog.default_checkbox.setChecked(True)
    dialog._validate_and_accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.profile is not None
    assert dialog.profile.preset_name == "Custom"
    assert not dialog.convert_existing
    assert dialog.set_as_default

    settings = QSettings(str(tmp_path / "units.ini"), QSettings.Format.IniFormat)
    save_default_unit_profile(dialog.profile, settings)
    assert load_default_unit_profile(settings) == dialog.profile


def test_each_unit_choice_is_selectable_under_its_system_group(qapp) -> None:
    dialog = UnitSelectionDialog(METRIC_PROFILE)
    try:
        for category, choices in UNIT_CHOICES.items():
            selector = dialog.unit_selectors[category]
            expected_items = []
            for system in ("Metric", "Imperial"):
                system_choices = [
                    choice for choice in choices if choice.system == system
                ]
                if system_choices:
                    expected_items.append(f"{system} units")
                    expected_items.extend(
                        choice.symbol for choice in system_choices
                    )

            assert [
                selector.itemText(index)
                for index in range(selector.count())
            ] == expected_items
            for choice in choices:
                selector.setCurrentText(choice.symbol)
                assert selector.currentText() == choice.symbol
    finally:
        dialog.close()


def test_unchecked_conversion_keeps_existing_display_and_uses_new_input_units(
    qapp, monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(
        "petronas_solver.gui.editor.load_default_unit_profile",
        lambda: METRIC_PROFILE,
    )
    model = _cantilever()
    window = EditorWindow(model)
    try:
        button = next(
            item
            for item in window._ribbon_buttons_by_tab["HOME"]
            if item.accessibleName() == "Unit Selection"
        )
        assert button.text() == "Unit Selection"
        window.case_selector.setCurrentText("D")
        original_loads = dict(model.load_cases["D"])
        original_stale_state = model.results_stale

        window._apply_unit_profile(IMPERIAL_PROFILE, convert_existing=False)

        assert window.display_units == METRIC_PROFILE
        assert window.input_units == IMPERIAL_PROFILE
        assert model.load_cases["D"] == original_loads
        assert model.results_stale == original_stale_state
        assert window.load_table.horizontalHeaderItem(1).text() == "FX (kN)"
        assert window.load_force_labels[0].text() == "FX (kip)"

        window.node_input.setValue(2)
        window.force_inputs[0].setValue(1.0)
        window.add_or_update_nodal_load()
        assert float(window.load_table.item(0, 1).text()) == pytest.approx(
            4.4482216152605, abs=1.0e-5
        )
        assert window.apply_load_case()
        assert model.load_cases["D"][2][0] == pytest.approx(4_448.2216152605)
        assert model.load_case_unit_profiles["D"]["Forces"] == "kN"

        window.case_selector.setCurrentText("Future")
        window.node_input.setValue(2)
        window.force_inputs[0].setValue(1.0)
        window.add_or_update_nodal_load()
        assert window.apply_load_case()
        assert model.load_case_unit_profiles["Future"]["Forces"] == "kip"
        assert window.load_table.horizontalHeaderItem(1).text() == "FX (kip)"
        assert float(window.load_table.item(0, 1).text()) == pytest.approx(1.0)

        project_path = tmp_path / "mixed-units.json"
        save_model(model, project_path)
        restored = load_model(project_path)
        assert restored.display_unit_profile == dict(METRIC_PROFILE.units)
        assert restored.load_case_unit_profiles["D"]["Forces"] == "kN"
        assert restored.load_case_unit_profiles["Future"]["Forces"] == "kip"
        assert restored.load_cases["Future"][2][0] == pytest.approx(
            4_448.2216152605
        )
        reopened_window = EditorWindow(restored)
        try:
            reopened_window.case_selector.setCurrentText("Future")
            assert (
                reopened_window.load_table.horizontalHeaderItem(1).text()
                == "FX (kip)"
            )
            assert float(reopened_window.load_table.item(0, 1).text()) == pytest.approx(
                1.0
            )
        finally:
            reopened_window.close()
    finally:
        window.close()


def test_checked_conversion_updates_display_without_changing_model_or_solver(
    qapp, monkeypatch
) -> None:
    monkeypatch.setattr(
        "petronas_solver.gui.editor.load_default_unit_profile",
        lambda: METRIC_PROFILE,
    )
    model = _cantilever()
    window = EditorWindow(model)
    try:
        original_loads = dict(model.load_cases["D"])
        original_stale_state = model.results_stale

        window._apply_unit_profile(IMPERIAL_PROFILE, convert_existing=True)

        assert window.display_units == IMPERIAL_PROFILE
        assert window.input_units == IMPERIAL_PROFILE
        assert model.display_unit_profile == dict(IMPERIAL_PROFILE.units)
        assert model.load_case_unit_profiles["D"] == dict(IMPERIAL_PROFILE.units)
        assert model.load_cases["D"] == original_loads
        assert model.results_stale == original_stale_state
        assert window.load_table.horizontalHeaderItem(1).text() == "FX (kip)"
        assert float(window.load_table.item(0, 1).text()) == pytest.approx(
            0.2248089431
        )
        node_headers, node_rows, _, _ = window._explorer_data("Nodes")
        assert node_headers[1] == "X (ft)"
        assert float(node_rows[1][3]) == pytest.approx(3.0 / 0.3048)
        unit_headers, unit_rows, _, _ = window._explorer_data("Unit System")
        assert unit_headers == ("Quantity", "Display unit")
        assert ("Length", "ft") in unit_rows

        solved = solve(model, use_diaphragms=False)
        panel = ResultsPanel(model)
        panel.set_unit_profile(IMPERIAL_PROFILE)
        panel.set_results({"D": solved})
        assert panel.displacement_table.horizontalHeaderItem(1).text() == "UX (in)"
        assert panel.reaction_table.horizontalHeaderItem(1).text() == "FX (kip)"
        panel.close()
    finally:
        window.close()


def test_gravity_generator_converts_selected_units_back_to_si(
    qapp, monkeypatch
) -> None:
    monkeypatch.setattr(
        "petronas_solver.gui.load_generator_dialogs.skybridge_nodal_tributary_areas",
        lambda _model, floor, total_area_m2=None: {
            floor: 2.0 if total_area_m2 is None else total_area_m2
        },
    )
    dialog = GravityLoadDialog(_cantilever(), unit_profile=IMPERIAL_PROFILE)
    try:
        assert dialog.dead_pressure.suffix() == " psf"
        assert dialog.dead_pressure.value() == pytest.approx(
            3_000.0 / IMPERIAL_PROFILE.unit("Surface/Area Loads").scale
        )
        inputs = dialog.build_inputs()
        assert inputs.floor_dead_kpa_by_floor_type["office"].value_kpa == pytest.approx(
            3.0
        )
        assert inputs.skybridge_nodal_tributary_areas_m2_by_floor[41][41] == pytest.approx(
            2.0
        )
    finally:
        dialog.close()
