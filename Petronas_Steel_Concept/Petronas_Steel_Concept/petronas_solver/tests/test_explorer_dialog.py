import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import csv

import numpy as np
import pytest
from matplotlib import colors
from PySide6.QtCore import QPoint, QTimer
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

qt_widgets = pytest.importorskip("PySide6.QtWidgets")
QApplication = qt_widgets.QApplication

from petronas_solver.core.model import Member, Node, StructuralModel, Support
from petronas_solver.core.solver import solve
from petronas_solver.loads.combinations import (
    CombinedResult,
    CombinationDefinition,
    CombinationTerm,
)
from petronas_solver.gui import explorer_dialog
from petronas_solver.gui import editor as editor_module
from petronas_solver.gui.editor import EditorWindow
from petronas_solver.gui.explorer_dialog import ExplorerTableDialog, SupportEditorDialog
from petronas_solver.gui.model_view_settings import ModelViewSettingsDialog
from petronas_solver.version import APP_VERSION


@pytest.fixture(scope="module")
def qapp():
    application = QApplication.instance() or QApplication([])
    yield application


def _small_model() -> StructuralModel:
    model = StructuralModel(project_name="Explorer test")
    model.add_node(Node(1, 0.0, 0.0, 0.0, story=0, grid="A/1"))
    model.add_node(Node(2, 0.0, 0.0, 3.0, story=1, grid="A/1"))
    model.add_member(Member(1, 1, 2, "COLUMN_CORE", "W14X730", "A992"))
    model.add_support(Support(1, (True, True, True, True, True, True)))
    model.set_load_case("D", {2: (0.0, 0.0, -1000.0, 0.0, 0.0, 0.0)})
    return model


def test_modal_dialog_uses_light_surface_for_readable_text(qapp):
    window = EditorWindow(_small_model())
    dialog = ExplorerTableDialog(
        "Modal theme test",
        ("Item",),
        (("Member",),),
        parent=window,
    )
    try:
        dialog.resize(500, 300)
        dialog.show()
        qapp.processEvents()
        snapshot = dialog.grab().toImage()
        assert not snapshot.isNull()
        assert snapshot.pixelColor(4, 4).lightness() > 200
    finally:
        dialog.close()
        window.close()


def test_demo_load_animation_opens_nonmodal_dialog_outside_properties_pane(qapp):
    model = _small_model()
    window = EditorWindow(model)
    try:
        window.demo_generators_dialog.show()
        generator_picker_states = []

        def record_picker_state():
            generator_picker_states.append(
                window.demo_generators_dialog.isVisible()
            )
            return True

        window._run_demo_generator(record_picker_state)
        assert generator_picker_states == [False]

        window._pending_load_animation = ("D", "gravity")
        window.start_solve()
        worker = window._worker
        assert worker is not None
        animate_button = next(
            button
            for button in window._ribbon_buttons_by_tab["ADVANCED"]
            if button.accessibleName() == "Animate Results"
        )
        assert animate_button.isEnabled()
        animate_button.click()
        assert "will open when it finishes" in (
            window.statusBar().currentMessage()
        )
        worker.wait()
        qapp.processEvents()

        properties_content = window.findChild(
            qt_widgets.QWidget, "PropertiesContent"
        )
        assert properties_content is not None
        assert window.animation_controls not in properties_content.findChildren(
            qt_widgets.QWidget
        )
        assert window.animation_controls.parentWidget() is window.animation_dialog
        assert window.animation_viewer.parentWidget() is window.animation_dialog
        assert window.viewer._deformed_overlay is None
        assert window.animation_viewer._deformed_overlay is not None
        assert window._animation_figure() is window.animation_viewer.model_view.figure
        assert window.animation_dialog.isVisible()
        assert not window.animation_dialog.isModal()
        assert window.animation_controls._timer.isActive()
        window.animation_controls._set_frame(30)
        assert window.viewer._deformed_overlay is None
        assert window.animation_viewer._deformed_overlay is not None
        solved_dead = window.solver_result.load_cases["D"]
        combination_id = "1.5D"
        window.results_panel.results[combination_id] = CombinedResult(
            CombinationDefinition(
                combination_id,
                "Scaled dead load",
                "Serviceability",
                {"D": CombinationTerm(1.5)},
            ),
            solved_dead.displacements * 1.5,
            solved_dead.reactions * 1.5,
            {},
            {},
            {},
        )
        window._open_animation_dialog(combination_id)
        assert window.animation_case_selector.currentData() == combination_id
        assert window.animation_controls._case_id == combination_id
        assert window.animation_controls._kind == "combination"
        window.animation_controls._set_frame(30)
        assert window.viewer._deformed_overlay is None
        assert window.animation_viewer._deformed_overlay is not None
        window.animation_case_selector.setCurrentIndex(
            window.animation_case_selector.findData("D")
        )
        assert window.animation_controls._case_id == "D"
        assert window.viewer._deformed_overlay is None
        assert animate_button.isEnabled()
        animate_button.click()
        qapp.processEvents()
        assert window.animation_dialog.isVisible()
        assert window.animation_controls._timer.isActive()
    finally:
        window.animation_dialog.reject()
        window.close()


def test_animation_result_choices_follow_the_selected_generator(qapp):
    window = EditorWindow(_small_model())
    try:
        window._solve_succeeded(
            solve(
                window.model,
                window.model.get_load_vectors(),
                use_diaphragms=False,
            )
        )
        solved = window.solver_result
        assert solved is not None
        for case_id in (
            "SD",
            "L",
            "Wind Load +X",
            "Wind Load +Y",
            "Seismic Load +X",
            "Seismic Load +Y",
        ):
            window.results_panel.results[case_id] = solved

        solved_dead = solved.load_cases["D"]

        def add_combination(case_id, factors):
            definition = CombinationDefinition(
                case_id,
                case_id,
                "Serviceability",
                {name: CombinationTerm(1.0) for name in factors},
            )
            window.results_panel.results[case_id] = CombinedResult(
                definition,
                solved_dead.displacements,
                solved_dead.reactions,
                {},
                {},
                {},
            )

        for case_id, factors in (
            ("Wind combination", ("D", "WX")),
            ("Seismic combination", ("D", "EX")),
            ("Gravity combination", ("SD", "L")),
            ("Wind-only combination", ("WX",)),
            ("Seismic-only combination", ("EX",)),
        ):
            add_combination(case_id, factors)

        generator_scopes = (
            (
                "gravity",
                ("D", "SD", "L"),
                {
                    "Gravity combination",
                    "Wind combination",
                    "Seismic combination",
                },
                {"Wind-only combination", "Seismic-only combination"},
            ),
            (
                "wind",
                ("Wind Load +X", "Wind Load +Y"),
                {"Wind combination", "Wind-only combination"},
                {"Seismic combination", "Seismic-only combination"},
            ),
            (
                "seismic",
                ("Seismic Load +X", "Seismic Load +Y"),
                {"Seismic combination", "Seismic-only combination"},
                {"Wind combination", "Wind-only combination"},
            ),
        )
        for kind, scope, included_combinations, excluded_combinations in generator_scopes:
            window._register_animation_case_scope(scope, kind)
            window._refresh_animation_case_choices(scope[0])
            choices = {
                window.animation_case_selector.itemData(index)
                for index in range(window.animation_case_selector.count())
            }
            assert included_combinations <= choices
            assert not excluded_combinations.intersection(choices)
    finally:
        window.close()


def test_explorer_categories_report_canonical_model_and_catalog_data(qapp):
    window = EditorWindow(_small_model())
    try:
        grid_headers, grid_rows, _, _ = window._explorer_data("Project Grid")
        node_headers, node_rows, _, _ = window._explorer_data("Nodes")
        support_headers, support_rows, _, support_action = window._explorer_data(
            "Supports"
        )
        load_headers, load_rows, _, _ = window._explorer_data("Nodal Loads")
        load_case_headers, load_case_rows, _, _ = window._explorer_data(
            "Load Cases"
        )
        material_headers, material_rows, _, _ = window._explorer_data("Materials")
        section_headers, section_rows, _, _ = window._explorer_data("Section Sets")
        group_headers, group_rows, _, _ = window._explorer_data("Member Groups")
        unit_headers, unit_rows, _, _ = window._explorer_data("Unit System")
        combination_headers, combination_rows, combination_action, add_action = (
            window._explorer_data("Load Combinations")
        )

        assert grid_headers[0] == "Grid"
        assert grid_rows == (("A/1", 2, "0", "0", "0", "0"),)
        assert node_headers[:4] == ("Node", "X (m)", "Y (m)", "Z (m)")
        assert node_rows[1][:4] == (2, "0", "0", "3")
        assert support_headers == ("Node", "UX", "UY", "UZ", "RX", "RY", "RZ")
        assert support_rows[0][1:] == ("Fixed",) * 6
        assert support_action is not None
        assert load_headers == (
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
        assert load_rows == (
            ("D", 2, "0", "0", "-1", "kN", "0", "0", "0", "kN·m"),
        )
        assert load_case_headers == (
            "Case",
            "Status",
            "Loaded nodes",
            "Σ FX",
            "Σ FY",
            "Σ FZ",
            "Force unit",
        )
        assert load_case_rows[0][:2] == ("D", "Illustrative Results")
        definition = CombinationDefinition(
            "C1",
            "Demo combination",
            "ASD",
            {"D": CombinationTerm(1.0)},
        )
        window.combination_definitions[definition.id] = definition
        _, illustrative_rows, _, _ = window._explorer_data("Load Combinations")
        assert illustrative_rows[0][3] == "Illustrative Results"
        assert definition.status == "UNVERIFIED"
        assert "Material" in material_headers
        assert any(row[0] == "A992" for row in material_rows)
        assert "Section" in section_headers
        assert any(row[0] == "W14X730" for row in section_rows)
        assert group_headers == ("Member type", "Section set(s)", "Material(s)")
        assert group_rows == (("COLUMN_CORE", "W14X730", "A992"),)
        assert unit_headers == ("Quantity", "Display unit")
        assert ("Forces", "kN") in unit_rows
        assert combination_headers[0] == "ID"
        assert combination_rows == ()
        assert combination_action == "Add combination..."
        assert add_action is not None
    finally:
        window.close()


def test_model_view_shows_only_model_by_default(qapp):
    viewer = editor_module.Viewer3D(_small_model())
    try:
        assert not viewer.axes_toggle.isChecked()
        assert not viewer.model_view.axes._axis3don

        viewer.set_axes_visible(True)
        assert viewer.model_view.axes._axis3don
        viewer.set_axes_visible(False)
        assert not viewer.model_view.axes._axis3don
    finally:
        viewer.close()


def test_support_editor_updates_and_removes_cancel_safe_rows(qapp, monkeypatch):
    monkeypatch.setattr(
        explorer_dialog.QMessageBox,
        "question",
        lambda *args, **kwargs: qt_widgets.QMessageBox.StandardButton.Discard,
    )
    dialog = SupportEditorDialog(
        (1, 2),
        {1: (True, True, True, True, True, True)},
    )
    try:
        dialog.node_input.setValue(2)
        dialog.restraint_checks[2].setChecked(True)
        dialog._apply_row()
        assert dialog.supports[2] == (False, False, True, False, False, False)

        dialog.table.selectRow(0)
        dialog._remove_selected()
        assert dialog.supports == {2: (False, False, True, False, False, False)}
    finally:
        dialog.close()


def test_editor_applies_support_changes_to_model(qapp, monkeypatch):
    window = EditorWindow(_small_model())

    def accept_with_new_support(dialog):
        dialog.supports[2] = (True, True, True, False, False, False)
        return qt_widgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(
        editor_module.SupportEditorDialog,
        "exec",
        accept_with_new_support,
    )
    try:
        window._edit_supports()
        assert window.model.supports[2].restraints == (
            True, True, True, False, False, False
        )
        assert window.model.results_stale
    finally:
        window.close()


def test_explorer_search_and_export_include_only_visible_rows(
    qapp, tmp_path, monkeypatch
):
    destination = tmp_path / "members.csv"
    monkeypatch.setattr(
        explorer_dialog.QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (str(destination), "CSV files (*.csv)"),
    )
    dialog = ExplorerTableDialog(
        "Members",
        ("ID", "Type"),
        ((1, "COLUMN"), (2, "BEAM")),
    )
    try:
        dialog.search_input.setText("beam")
        column_row = next(
            row
            for row in range(dialog.table.rowCount())
            if dialog.table.item(row, 1).text() == "COLUMN"
        )
        beam_row = next(
            row
            for row in range(dialog.table.rowCount())
            if dialog.table.item(row, 1).text() == "BEAM"
        )
        assert dialog.table.isRowHidden(column_row)
        assert not dialog.table.isRowHidden(beam_row)
        export_button = next(
            button
            for button in dialog.findChildren(qt_widgets.QPushButton)
            if button.text() == "Export CSV..."
        )
        export_button.click()
        with destination.open("r", newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))
        assert rows == [["ID", "Type"], ["2", "BEAM"]]
    finally:
        dialog.close()


def test_camera_presets_and_png_capture_work(qapp, tmp_path, monkeypatch):
    window = EditorWindow(_small_model())
    image_path = tmp_path / "view.png"
    monkeypatch.setattr(
        editor_module.QInputDialog,
        "getText",
        lambda *args, **kwargs: ("Saved", True),
    )
    monkeypatch.setattr(
        editor_module.QInputDialog,
        "getItem",
        lambda *args, **kwargs: ("Saved", True),
    )
    monkeypatch.setattr(
        editor_module.QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (str(image_path), "PNG images (*.png)"),
    )
    try:
        window.viewer._set_view(31, -42)
        window._save_camera_view()
        window.viewer._set_view(10, 10)
        window._restore_camera_view()
        assert window.viewer.model_view.axes.elev == pytest.approx(31)
        assert window.viewer.model_view.axes.azim == pytest.approx(-42)

        window.global_axes_toggle.setChecked(False)
        assert not window.viewer.model_view.axes._axis3don
        window.global_axes_toggle.setChecked(True)
        assert window.viewer.model_view.axes._axis3don

        window._capture_view()
        assert image_path.exists()
        assert image_path.stat().st_size > 0
    finally:
        window.close()


def test_editor_opens_with_file_ribbon_selected(qapp):
    window = EditorWindow(_small_model())
    try:
        assert window.ribbon_tabs.tabText(window.ribbon_tabs.currentIndex()) == "FILE"
        assert window.ribbon_stack.currentIndex() == 0
    finally:
        window.close()


def test_dashboard_header_uses_twinfinity_branding(qapp):
    window = EditorWindow(_small_model())
    try:
        assert window.dashboard_title.text() == "Twinfinity"
        assert (
            window.dashboard_header.tagline_label.text()
            == "Two towers. Infinite solutions."
        )
        assert not window.dashboard_header.logo_tile.isHidden()
        assert window.windowTitle() == "Twinfinity — Explorer test"
        assert window.dashboard_header.version_label.text() == (
            f"VERSION {APP_VERSION}"
        )
        assert "semantic version" in (
            window.dashboard_header.version_label.toolTip().lower()
        )
        window._refresh_dashboard_info()
        assert window.dashboard_title.text() == "Twinfinity"
    finally:
        window.close()


def test_reference_organized_ribbon_and_workspace_actions(qapp):
    window = EditorWindow(_small_model())
    try:
        ribbon_tabs = [
            window.ribbon_tabs.tabText(index)
            for index in range(window.ribbon_tabs.count())
        ]
        workspace_tabs = [
            window.dashboard_tabs.tabText(index)
            for index in range(window.dashboard_tabs.count())
        ]
        assert ribbon_tabs == [
            "FILE",
            "HOME",
            "MODIFY",
            "VIEW",
            "ADVANCED",
            "RESULTS",
        ]
        assert workspace_tabs == ["3D VIEW", "LOAD CASES"]
        assert window.project_info_body.isHidden()
        assert window.status_summary.text().startswith("Stale")
        assert not hasattr(window, "_kpi_values")
        assert "Detailed report" in {
            button.accessibleName()
            for button in window._ribbon_buttons_by_tab["RESULTS"]
        }
        ribbon_commands = {
            button.accessibleName()
            for buttons in window._ribbon_buttons_by_tab.values()
            for button in buttons
        }
        assert "Solve" not in ribbon_commands
        assert window.solve_button.text() == "SOLVE"
        assert window.solve_button.isEnabled()
        assert not ribbon_commands.intersection(
            {
                "Isometric",
                "XY",
                "XZ",
                "YZ",
                "Capture image",
                "Focus view",
                "Zoom extents",
            }
        )
        assert not ribbon_commands.intersection(
            {"Deflected", "Axial", "Shear", "Moment"}
        )
        assert [button.text() for button in window.viewport_result_buttons] == [
            "Deflected",
            "Axial",
            "Shear",
            "Moment",
        ]
        assert [button.text() for button in window.viewport_diagram_buttons] == [
            "Axial",
            "Shear",
            "Moment",
        ]
        assert window._input_shortcut.key().toString() == "Ctrl+B"
        window._input_shortcut.activated.emit()
        assert window.inputs_toggle.isChecked()
        window._input_shortcut.activated.emit()
        assert not window.inputs_toggle.isChecked()
        assert window.section_editor_dialog.isModal()
        section_button = next(
            button
            for button in window._ribbon_buttons_by_tab["MODIFY"]
            if button.accessibleName() == "Sections"
        )

        def edit_and_apply_section():
            window.section_table.item(0, 1).setText("W14X550")
            window.section_apply_button.click()

        QTimer.singleShot(0, edit_and_apply_section)
        section_button.click()
        assert window.model.members[1].section_label == "W14X550"
        assert not window.section_editor_dialog.isVisible()
        assert "GENERAL SECTION SETS" not in workspace_tabs
        member_categories = []
        window._open_explorer_category = member_categories.append
        member_button = next(
            button
            for button in window._ribbon_buttons_by_tab["MODIFY"]
            if button.accessibleName() == "Members"
        )
        member_button.click()
        assert member_categories == ["Members"]
        viewport_views = {
            button.text(): button
            for button in window.viewer.findChildren(qt_widgets.QPushButton)
            if button.text() in {"ISO", "XY", "XZ", "YZ"}
        }
        assert set(viewport_views) == {"ISO", "XY", "XZ", "YZ"}
        viewport_views["XY"].click()
        assert window.viewer.model_view.axes.elev == pytest.approx(90)
        assert window.viewer.model_view.axes.azim == pytest.approx(-90)
        assert all(button.isEnabled() for button in window.viewport_result_buttons)
        assert all(
            "Run the analysis" in button.toolTip()
            for button in window.viewport_result_buttons
        )
        assert [
            window.results_panel.tabs.tabText(index)
            for index in range(window.results_panel.tabs.count())
        ] == [
            "DISPLACEMENTS",
            "REACTIONS",
            "MEMBER ENVELOPE",
            "STORY ENVELOPE",
        ]
        diagram_button = next(
            button
            for button in window._ribbon_buttons_by_tab["VIEW"]
            if button.accessibleName() == "Diagram view"
        )
        assert not diagram_button.isEnabled()
        demo_button = next(
            button
            for button in window._ribbon_buttons_by_tab["ADVANCED"]
            if button.accessibleName() == "Demo generators"
        )
        assert window.animation_dialog.windowTitle() == "Animate Results"
        assert not window.animation_dialog.isModal()
        assert window.animation_controls.parentWidget() is window.animation_dialog
        assert {
            button.accessibleName()
            for button in window._ribbon_buttons_by_tab["ADVANCED"]
        } == {
            "Demo generators",
            "Animate Results",
            "Model checks",
            "Analysis limits",
        }
        assert any(
            label.text() == "GENERATORS"
            for label in window.ribbon_stack.widget(
                ribbon_tabs.index("ADVANCED")
            ).findChildren(qt_widgets.QLabel)
        )
        assert demo_button.isEnabled()
        assert all(
            generator.parentWidget() is window.demo_generators_dialog
            for generator in (
                window.generate_gravity_button,
                window.generate_wind_button,
                window.generate_seismic_button,
            )
        )
        assert all(
            generator not in window.load_page.findChildren(qt_widgets.QPushButton)
            for generator in (
                window.generate_gravity_button,
                window.generate_wind_button,
                window.generate_seismic_button,
            )
        )
        opened_demo_dialogs = []

        def inspect_demo_dialog():
            opened_demo_dialogs.append(window.demo_generators_dialog)
            assert window.demo_generators_dialog.isModal()
            return 0

        window.demo_generators_dialog.exec = inspect_demo_dialog
        demo_button.click()
        assert opened_demo_dialogs == [window.demo_generators_dialog]
        assert set(window._explorer_items) == {
            "Project Grid",
            "Nodes",
            "Supports",
            "Members",
            "Diaphragms",
            "Materials",
            "Section Sets",
            "Member Groups",
            "Load Cases",
            "Nodal Loads",
            "Load Combinations",
            "Unit System",
        }

        assert window.workspace_load_case.currentText() == "D"
        assert window.load_workspace_table.rowCount() == 1
        assert window.load_workspace_table.item(0, 3).text() == "-1"
        window._show_selected_load_case_in_3d()
        assert window.dashboard_tabs.currentIndex() == 0
        assert window.viewer.loads_toggle.isChecked()
        assert window.viewer.load_case_selector.currentText() == "D"
        assert window._explorer_data("Diaphragms")[0] == (
            "ID", "Name", "Tower", "Floor", "Master node", "Nodes", "DOFs"
        )

        window._display_selection("Node 2", "Coordinates: (0, 0, 3) m")
        assert window.selection_title.text() == "Node 2"
        assert "3) m" in window.selection_details.text()

        assert window._project_fields["company"].isReadOnly()
        window.model.supports[1].restraints = (
            True, True, True, False, False, False
        )
        window._refresh_dashboard_info()
        assert "9 active DOF" in window.status_summary.text()
        assert window._explorer_items["Load Combinations"].isDisabled()
    finally:
        window.close()


def test_ribbon_button_titles_fit_without_elision(qapp):
    window = EditorWindow(_small_model())
    try:
        window.show()
        qapp.processEvents()
        for index in range(window.ribbon_tabs.count()):
            window.ribbon_tabs.setCurrentIndex(index)
            qapp.processEvents()
            tab_name = window.ribbon_tabs.tabText(index)
            for button in window._ribbon_buttons_by_tab[tab_name]:
                required_width = (
                    button.fontMetrics().horizontalAdvance(button.text()) + 8
                )
                assert button.width() >= required_width, (
                    tab_name,
                    button.text(),
                    button.width(),
                    required_width,
                )
    finally:
        window.close()


def test_structural_ribbon_actions_have_distinct_icons(qapp):
    window = EditorWindow(_small_model())
    try:
        buttons = {
            button.accessibleName(): button
            for tab_buttons in window._ribbon_buttons_by_tab.values()
            for button in tab_buttons
        }
        action_labels = (
            "Sections",
            "Boundary conditions",
            "Members",
            "Edit loads",
            "Detailed report",
            "Import Design Inputs",
            "Restore view",
            "Skybridge Lab",
            "Design Input Template",
        )
        icons = [buttons[label].icon() for label in action_labels]
        assert all(not icon.isNull() for icon in icons)
        assert len({icon.cacheKey() for icon in icons}) == len(action_labels)
    finally:
        window.close()


def test_analysis_solve_button_still_runs_solver(qapp):
    window = EditorWindow(_small_model())
    try:
        window.use_diaphragms_toggle.setChecked(False)
        assert window.solve_button.isEnabled()
        window.solve_button.click()
        worker = window._worker
        assert worker is not None
        assert worker.wait(30_000)
        qapp.processEvents()
        assert window.solver_result is not None
        assert not window.model.results_stale
    finally:
        window.close()


def test_section_assignment_dialog_discards_unapplied_changes(qapp):
    window = EditorWindow(_small_model())
    try:
        window._solve_succeeded(
            solve(
                window.model,
                window.model.get_load_vectors(),
                use_diaphragms=False,
            )
        )
        assert not window.model.results_stale

        def edit_and_cancel_section():
            window.section_table.item(0, 1).setText("W14X550")
            buttons = window.section_editor_dialog.findChild(
                qt_widgets.QDialogButtonBox
            )
            buttons.button(
                qt_widgets.QDialogButtonBox.StandardButton.Cancel
            ).click()

        QTimer.singleShot(0, edit_and_cancel_section)
        window._open_section_editor()

        assert window.model.members[1].section_label == "W14X730"
        assert not window._pending_section_edits
        assert not window.model.results_stale
        assert window.solver_result is not None
    finally:
        window.close()


def test_viewport_selection_updates_properties_without_a_modal(qapp):
    window = EditorWindow(_small_model())
    try:
        window.viewer._inspect_pick(
            SimpleNamespace(
                artist=window.viewer.model_view.node_artist,
                ind=[1],
            )
        )

        assert window.selection_title.text() == "Node 2"
        assert "Coordinates: (0, 0, 3) m" in window.selection_details.text()
    finally:
        window.close()


def test_viewport_load_case_selector_is_explained_when_no_cases_exist(qapp):
    model = _small_model()
    model.load_cases.clear()
    window = EditorWindow(model)
    try:
        assert window.viewer.load_case_selector.currentText() == "No load cases"
        assert not window.viewer.load_case_selector.isEnabled()
        assert not window.export_load_case_csv_button.isEnabled()
    finally:
        window.close()


def test_load_workspace_exports_selected_case_table_to_csv(
    qapp, tmp_path, monkeypatch
):
    model = _small_model()
    model.set_load_case(
        "Wind Load +X",
        {2: (1250.0, 2500.0, -3750.0, 1000.0, -2000.0, 3000.0)},
    )
    window = EditorWindow(model)
    destination = tmp_path / "wind-loads.csv"
    dialog_arguments = []

    def choose_destination(*args, **kwargs):
        dialog_arguments.append(args)
        return str(destination), "CSV files (*.csv)"

    monkeypatch.setattr(
        editor_module.QFileDialog, "getSaveFileName", choose_destination
    )
    try:
        assert window.export_load_case_csv_button.isEnabled()
        window.workspace_load_case.setCurrentText("Wind Load +X")
        window.export_load_case_csv_button.click()

        assert destination.exists()
        assert "Wind Load +X-loads.csv" in dialog_arguments[0][2]
        with destination.open("r", newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))
        assert rows == [
            [
                "Node",
                "FX (kN)",
                "FY (kN)",
                "FZ (kN)",
                "MX (kN·m)",
                "MY (kN·m)",
                "MZ (kN·m)",
            ],
            ["2", "1.25", "2.5", "-3.75", "1", "-2", "3"],
        ]
    finally:
        window.close()


def test_discard_pending_load_edits_requires_explicit_choice(qapp, monkeypatch):
    window = EditorWindow(_small_model())
    try:
        window._populate_load_table("D")
        window.load_table.item(0, 3).setText("-9")
        assert window._pending_load_edits

        def cancel_prompt(box):
            button = next(
                item for item in box.buttons() if item.text() == "Cancel"
            )
            button.click()

        monkeypatch.setattr(qt_widgets.QMessageBox, "exec", cancel_prompt)
        assert not window._resolve_pending_editor_changes("switch cases")
        assert window._pending_load_edits

        def discard_prompt(box):
            button = next(
                item for item in box.buttons() if item.text() == "Discard changes"
            )
            button.click()

        monkeypatch.setattr(qt_widgets.QMessageBox, "exec", discard_prompt)
        assert window._resolve_pending_editor_changes("switch cases")
        assert not window._pending_load_edits
        assert window.load_table.item(0, 3).text() == "-1"
    finally:
        window.close()


def test_support_dialog_confirms_discard_and_keeps_editable_on_cancel(
    qapp, monkeypatch
):
    dialog = SupportEditorDialog(
        (1, 2),
        {1: (True, True, True, True, True, True)},
    )
    dialog.supports[2] = (True, True, True, False, False, False)
    answers = iter(
        (
            qt_widgets.QMessageBox.StandardButton.Cancel,
            qt_widgets.QMessageBox.StandardButton.Discard,
        )
    )
    reject_calls = []
    original_reject = qt_widgets.QDialog.reject

    def record_reject(base_dialog):
        reject_calls.append(base_dialog)
        original_reject(base_dialog)

    monkeypatch.setattr(
        explorer_dialog.QMessageBox,
        "question",
        lambda *args, **kwargs: next(answers),
    )
    monkeypatch.setattr(qt_widgets.QDialog, "reject", record_reject)
    try:
        dialog.reject()
        assert not reject_calls
        dialog.reject()
        assert reject_calls == [dialog]
    finally:
        dialog._initial_supports = dict(dialog.supports)
        dialog.close()


def test_model_view_settings_preview_cancel_restores_rendered_model(qapp):
    window = EditorWindow(_small_model())
    settings = window.viewer.capture_display_settings()
    dialog = ModelViewSettingsDialog(
        settings,
        window._apply_model_view_settings,
        window,
    )
    try:
        assert [
            dialog.tabs.tabText(index)
            for index in range(dialog.tabs.count())
        ] == ["Members", "Nodes", "Supports", "Loads"]
        assert dialog.members_check.isChecked()
        assert dialog.wireframe_check.isChecked()
        assert not dialog.rendered_check.isChecked()
        assert dialog.rendered_check.isEnabled()
        assert window.viewer.viewer_panel.layout().count() == 2

        camera = (
            window.viewer.model_view.axes.elev,
            window.viewer.model_view.axes.azim,
        )
        dialog.members_check.setChecked(False)
        dialog._preview()
        assert not any(
            artist.get_visible()
            for artist in window.viewer.model_view.member_metadata
        )
        assert (
            window.viewer.model_view.axes.elev,
            window.viewer.model_view.axes.azim,
        ) == pytest.approx(camera)
        dialog.members_check.setChecked(True)
        dialog.member_label_combo.setCurrentIndex(
            dialog.member_label_combo.findData("member_id")
        )
        dialog.member_label_location_combo.setCurrentIndex(
            dialog.member_label_location_combo.findData("end")
        )
        dialog.hide_member_labels_check.setChecked(False)
        dialog.member_color_combo.setCurrentIndex(
            dialog.member_color_combo.findData("member_type")
        )
        dialog.show_member_legend_check.setChecked(True)
        dialog.nodes_check.setChecked(False)
        dialog.supports_check.setChecked(False)
        dialog.member_opacity.setValue(50)
        dialog.rendered_check.setChecked(True)
        dialog.member_checks["COLUMN_CORE"].setChecked(False)
        dialog.loads_check.setChecked(True)
        dialog.load_labels_check.setChecked(True)
        dialog.load_scale.setValue(200)
        dialog._preview()
        assert not window.viewer.model_view.node_artist.get_visible()
        assert not window.viewer.model_view.support_artists[0].get_visible()
        assert window.viewer.model_view.member_metadata
        assert not window.viewer.model_view.visibility["Type: COLUMN_CORE"]
        assert all(
            artist.get_alpha() == pytest.approx(0.5)
            for artist in window.viewer.model_view.member_metadata
        )
        assert window.viewer.model_view.rendered_artists
        assert window.viewer.model_view.rendered_visible
        assert all(
            not artist.get_visible()
            for artist in window.viewer.model_view.rendered_artists
        )
        assert window.viewer.loads_toggle.isChecked()
        assert window.viewer.load_labels_toggle.isChecked()
        assert window.viewer.load_scale.value() == 200
        assert window.viewer._member_label == "member_id"
        assert window.viewer._member_label_location == "end"
        assert not window.viewer._hide_member_labels_when_zoomed_out
        assert window.viewer._member_color == "member_type"
        assert window.viewer._member_color_legend is not None
        assert not window.viewer.supports_toggle.isChecked()

        dialog.reject()
        assert (
            window.viewer.model_view.node_artist.get_visible()
            is settings["nodes"]
        )
        assert (
            window.viewer.model_view.support_artists[0].get_visible()
            is settings["supports"]
        )
        assert window.viewer._members_visible is settings["members_visible"]
        assert window.viewer.model_view.visibility["Type: COLUMN_CORE"]
        assert not window.viewer.loads_toggle.isChecked()
        assert not window.viewer.load_labels_toggle.isChecked()
        assert window.viewer.load_scale.value() == 100
        assert window.viewer._member_label == "none"
        assert window.viewer._member_color == "none"
        assert window.viewer._member_color_legend is None
        assert window.viewer.supports_toggle.isChecked()
        assert all(
            artist.get_alpha() == pytest.approx(1.0)
            for artist in window.viewer.model_view.member_metadata
        )
        assert all(
            not artist.get_visible()
            for artist in window.viewer.model_view.rendered_artists
        )
    finally:
        dialog.close()
        window.close()


def test_wireframe_and_rendered_views_toggle_independently(qapp):
    window = EditorWindow(_small_model())
    try:
        settings = window.viewer.capture_display_settings()
        camera = (
            window.viewer.model_view.axes.elev,
            window.viewer.model_view.axes.azim,
        )
        load_case = window.viewer.load_case_selector.currentText()
        results_stale = window.model.results_stale

        settings.update(wireframe_visible=False, rendered_visible=True)
        window.viewer.apply_display_settings(settings)
        window.viewer.canvas.draw()
        view = window.viewer.model_view
        assert view.rendered_visible
        assert view.rendered_artists
        assert all(not artist.get_visible() for artist in view.wireframe_artists)
        assert all(artist.get_visible() for artist in view.rendered_artists)
        rendered_artist = next(iter(view.rendered_artists))
        assert len(view.rendered_face_member_ids[rendered_artist]) == 12
        rendered_vertices = np.concatenate(
            [
                np.concatenate(artist._faces, axis=0)
                for artist in view.rendered_artists
            ]
        )
        limits = (
            view.axes.get_xlim3d(),
            view.axes.get_ylim3d(),
            view.axes.get_zlim3d(),
        )
        for axis, axis_limits in enumerate(limits):
            assert axis_limits[0] < rendered_vertices[:, axis].min()
            assert axis_limits[1] > rendered_vertices[:, axis].max()

        settings.update(wireframe_visible=True, rendered_visible=True)
        window.viewer.apply_display_settings(settings)
        assert all(artist.get_visible() for artist in view.wireframe_artists)
        assert all(artist.get_visible() for artist in view.rendered_artists)

        settings.update(wireframe_visible=False, rendered_visible=False)
        window.viewer.apply_display_settings(settings)
        assert all(not artist.get_visible() for artist in view.wireframe_artists)
        assert all(not artist.get_visible() for artist in view.rendered_artists)
        assert view.axes.elev == pytest.approx(camera[0])
        assert view.axes.azim == pytest.approx(camera[1])
        assert window.viewer.load_case_selector.currentText() == load_case
        assert window.model.results_stale is results_stale

        detail = view.member_details[rendered_artist][0]
        window.viewer._inspect_pick(SimpleNamespace(artist=rendered_artist, ind=[0]))
        assert window.selection_title.text() == f"Member {detail['member_id']}"
    finally:
        window.close()


def test_rendered_view_disabled_without_section_geometry(qapp):
    model = _small_model()
    model.members[1].section_label = None
    window = EditorWindow(model)
    try:
        settings = window.viewer.capture_display_settings()
        dialog = ModelViewSettingsDialog(
            settings,
            window._apply_model_view_settings,
            window,
        )
        try:
            assert not dialog.rendered_check.isEnabled()
            assert "Not defined in model" in dialog.rendered_check.toolTip()
        finally:
            dialog.close()
    finally:
        window.close()


def test_adding_rendered_geometry_preserves_zoomed_view(qapp):
    viewer = editor_module.Viewer3D(_small_model())
    try:
        axes = viewer.model_view.axes
        axes.set_xlim3d(-0.2, 0.2)
        axes.set_ylim3d(-0.2, 0.2)
        axes.set_zlim3d(0.5, 2.5)
        axes.view_init(elev=38, azim=-24)
        zoomed_limits = (
            axes.get_xlim3d(),
            axes.get_ylim3d(),
            axes.get_zlim3d(),
        )

        assert viewer._ensure_rendered_members()
        assert axes.get_xlim3d() == pytest.approx(zoomed_limits[0])
        assert axes.get_ylim3d() == pytest.approx(zoomed_limits[1])
        assert axes.get_zlim3d() == pytest.approx(zoomed_limits[2])
        assert axes.elev == pytest.approx(38)
        assert axes.azim == pytest.approx(-24)
    finally:
        viewer.close()


def test_viewport_legend_is_separate_collapsible_and_does_not_rebuild_scene(qapp):
    model = _small_model()
    model.add_node(Node(3, 3.0, 0.0, 3.0, story=1, grid="B/1"))
    model.add_member(Member(2, 2, 3, "BEAM_CORE", "W14X730", "A992"))
    window = EditorWindow(model)
    try:
        window.show()
        window.dashboard_tabs.setCurrentIndex(0)
        qapp.processEvents()
        settings = window.viewer.capture_display_settings()
        settings.update(member_color="section_set", show_member_legend=True)
        window.viewer.apply_display_settings(settings)
        view = window.viewer.model_view
        qapp.processEvents()
        assert window.viewer.legend_panel.isVisible()
        assert window.viewer.legend_title.text() == "Section Set (1)"
        assert window.viewer.legend_scroll is not None
        assert view.axes.get_legend() is None

        canvas = window.viewer.canvas
        panel = window.viewer.legend_panel
        window.viewer.legend_toggle.setChecked(False)
        assert window.viewer.legend_panel.isHidden()
        assert window.viewer.label_legend_panel.isHidden()
        window.viewer.legend_toggle.setChecked(True)
        assert window.viewer.model_view is view
        assert window.viewer.canvas is canvas
        assert window.viewer.legend_panel is panel
        assert window.viewer.label_legend_panel.isHidden()

        collapse = panel.findChild(qt_widgets.QToolButton)
        assert collapse is not None
        collapse.setChecked(True)
        assert window.viewer.legend_scroll.isHidden()
        collapse.setChecked(False)
        assert not window.viewer.legend_scroll.isHidden()
    finally:
        window.close()


@pytest.mark.parametrize("size", [(1366, 768), (1920, 1080)])
def test_viewport_canvas_expands_and_fit_extents_survive_resize(qapp, size):
    viewer = editor_module.Viewer3D(_small_model())
    try:
        viewer.resize(*size)
        viewer.show()
        qapp.processEvents()
        viewer._fit_axes_to_canvas()
        qapp.processEvents()

        axes = viewer.model_view.axes
        assert axes.get_position(original=True).bounds == pytest.approx(
            (0.0, 0.0, 1.0, 1.0)
        )
        assert axes.get_position().bounds == pytest.approx((0.0, 0.0, 1.0, 1.0))
        assert viewer.canvas.width() > viewer.legend_panel.width()
        assert viewer.legend_panel.parentWidget() is not viewer.canvas.parentWidget()

        home_limits = (
            viewer.model_view.axes.get_xlim3d(),
            viewer.model_view.axes.get_ylim3d(),
            viewer.model_view.axes.get_zlim3d(),
        )
        coordinates = np.asarray(
            [(node.x, node.y, node.z) for node in viewer.model.nodes.values()]
        )
        for axis, limits in enumerate(home_limits):
            assert limits[0] < coordinates[:, axis].min()
            assert limits[1] > coordinates[:, axis].max()
        viewer.model_view.axes.set_xlim3d(-100.0, 100.0)
        viewer.model_view.axes.set_ylim3d(-100.0, 100.0)
        viewer.model_view.axes.set_zlim3d(-100.0, 100.0)
        viewer.reset_view()
        assert viewer.model_view.axes.get_xlim3d() == pytest.approx(home_limits[0])
        assert viewer.model_view.axes.get_ylim3d() == pytest.approx(home_limits[1])
        assert viewer.model_view.axes.get_zlim3d() == pytest.approx(home_limits[2])
    finally:
        viewer.close()


def test_camera_navigation_keeps_limits_and_restores_interaction_detail(qapp):
    viewer = editor_module.Viewer3D(_small_model())
    try:
        viewer.resize(1366, 768)
        viewer.show()
        qapp.processEvents()
        axes = viewer.model_view.axes
        assert all(not artist.get_clip_on() for artist in axes.collections)
        home_limits = (
            axes.get_xlim3d(),
            axes.get_ylim3d(),
            axes.get_zlim3d(),
        )
        node_sizes = viewer.model_view.node_artist.get_sizes().copy()
        assert node_sizes[0] == pytest.approx(12.0)
        assert viewer.model_view.node_artist.get_linewidths()[0] == pytest.approx(0.5)
        member_artist = next(iter(viewer.model_view.member_metadata))
        line_widths = member_artist.get_linewidths().copy()

        viewer._zoom_camera(5.0, (0.25, -0.1))
        assert viewer._camera_zoom == pytest.approx(5.0)
        assert viewer.model_view.node_artist.get_sizes()[0] > node_sizes[0]
        assert all(
            axes_limits == pytest.approx(home)
            for axes_limits, home in zip(
                (axes.get_xlim3d(), axes.get_ylim3d(), axes.get_zlim3d()),
                home_limits,
            )
        )

        viewer._camera_button_press(
            SimpleNamespace(inaxes=axes, button=2, x=100, y=100)
        )
        assert not viewer.model_view.node_artist.get_visible()
        assert np.all(member_artist.get_linewidths() < line_widths)
        viewer._camera_motion(SimpleNamespace(x=130, y=120))
        viewer._camera_button_release(SimpleNamespace())
        assert viewer.model_view.node_artist.get_visible()
        assert member_artist.get_linewidths() == pytest.approx(line_widths)
        assert axes._camera_pan != (0.0, 0.0)
        assert axes.get_xlim3d() == pytest.approx(home_limits[0])
        assert axes.get_ylim3d() == pytest.approx(home_limits[1])
        assert axes.get_zlim3d() == pytest.approx(home_limits[2])

        viewer._zoom_at_pointer(
            SimpleNamespace(
                inaxes=axes,
                x=axes.bbox.x0 + axes.bbox.width / 2,
                y=axes.bbox.y0 + axes.bbox.height / 2,
                step=1,
                button="up",
            )
        )
        assert viewer._camera_zoom == pytest.approx(5.6)
        assert axes.get_xlim3d() == pytest.approx(home_limits[0])
        assert axes.get_ylim3d() == pytest.approx(home_limits[1])
        assert axes.get_zlim3d() == pytest.approx(home_limits[2])
        viewer._set_view(90, -90)
        assert viewer._camera_zoom == pytest.approx(1.0)
        assert axes._camera_pan == (0.0, 0.0)

        viewer._step_zoom(1)
        assert viewer._camera_zoom == pytest.approx(1.2)
        assert viewer.toolbar._actions["back"].isEnabled()
        viewer.toolbar.back()
        assert viewer._camera_zoom == pytest.approx(1.0)
        viewer.toolbar.forward()
        assert viewer._camera_zoom == pytest.approx(1.2)
        viewer.activate_pan()
        assert viewer._camera_mode == "pan"
        assert viewer.toolbar._actions["pan"].isChecked()

        assert not viewer.axes_toggle.isChecked()
        assert not viewer.model_view.axes._axis3don
        viewer.set_axes_visible(False)
        assert not viewer.model_view.axes._axis3don
        viewer.set_axes_visible(True)
        assert viewer.model_view.axes._axis3don

        viewer.activate_zoom()
        assert viewer._camera_mode == "zoom"
        assert viewer.toolbar._actions["zoom"].isChecked()
        viewer.toolbar.home()
        assert viewer._camera_zoom == pytest.approx(1.0)
        assert axes._camera_pan == (0.0, 0.0)
        assert viewer.model_view.node_artist.get_sizes()[0] == pytest.approx(
            node_sizes[0]
        )
        assert axes.get_xlim3d() == pytest.approx(home_limits[0])
        assert axes.get_ylim3d() == pytest.approx(home_limits[1])
        assert axes.get_zlim3d() == pytest.approx(home_limits[2])
    finally:
        viewer.close()


def test_zoom_tool_focuses_a_dragged_area_and_allows_deep_zoom(qapp):
    viewer = editor_module.Viewer3D(_small_model())
    try:
        viewer.resize(1000, 700)
        viewer.show()
        qapp.processEvents()
        axes = viewer.model_view.axes
        x0 = axes.bbox.x0 + axes.bbox.width * 0.25
        y0 = axes.bbox.y0 + axes.bbox.height * 0.35
        x1 = axes.bbox.x0 + axes.bbox.width * 0.55
        y1 = axes.bbox.y0 + axes.bbox.height * 0.65

        viewer.activate_zoom()
        viewer._camera_button_press(
            SimpleNamespace(inaxes=axes, button=1, x=x0, y=y0)
        )
        viewer._camera_motion(SimpleNamespace(x=x1, y=y1))
        qapp.processEvents()
        assert viewer._zoom_rubber_band.isVisible()
        canvas_image = viewer.canvas.grab().toImage()
        band = viewer._zoom_rubber_band.geometry()
        pixel_ratio = viewer.canvas.device_pixel_ratio
        assert band.x() == pytest.approx(round(min(x0, x1) / pixel_ratio))
        assert band.y() == pytest.approx(
            round(viewer.canvas.height() - max(y0, y1) / pixel_ratio)
        )
        border = canvas_image.pixelColor(
            band.x() + 1,
            band.y() + band.height() // 2,
        )
        fill = canvas_image.pixelColor(
            band.x() + band.width() // 2,
            band.y() + band.height() // 2,
        )
        assert border.lightness() < 100
        assert fill.lightness() > 100
        viewer._camera_button_release(SimpleNamespace(x=x1, y=y1))

        assert viewer._camera_zoom > 1.0
        assert viewer._camera_mode == "zoom"
        assert viewer.toolbar._actions["zoom"].isChecked()
        assert axes._camera_pan != (0.0, 0.0)
        assert not viewer._zoom_rubber_band.isVisible()

        previous_zoom = viewer._camera_zoom
        viewer._camera_button_press(
            SimpleNamespace(inaxes=axes, button=1, x=x0, y=y0)
        )
        viewer._camera_motion(SimpleNamespace(x=x1, y=y1))
        viewer._camera_button_release(SimpleNamespace(x=x1, y=y1))
        assert viewer._camera_zoom > previous_zoom
        assert viewer.toolbar._actions["zoom"].isChecked()

        viewer.reset_view()
        viewer._zoom_to_selection(x0, y0, x0, y0)
        assert viewer._camera_zoom == pytest.approx(viewer.rotate_step.value())
        assert axes._camera_pan != (0.0, 0.0)

        viewer._zoom_camera(5000.0)
        assert viewer._camera_zoom == pytest.approx(1000.0)
    finally:
        viewer.close()


def test_fullscreen_model_view_preserves_canvas_and_navigation(qapp):
    window = EditorWindow(_small_model())
    try:
        window.show()
        window.dashboard_tabs.setCurrentIndex(0)
        qapp.processEvents()
        initial_fullscreen = window.isFullScreen()
        initial_maximized = window.isMaximized()
        viewer = window.viewer
        canvas = viewer.canvas
        viewer._zoom_camera(2.0)

        viewer.fullscreen_toggle.setChecked(True)
        qapp.processEvents()
        assert window._viewport_fullscreen_state is not None
        assert window.isFullScreen()
        assert viewer.canvas is canvas
        assert viewer.parentWidget() is window.viewport_model_view
        assert window.viewport_stack.indexOf(window.viewport_model_view) == 0
        assert window.results_toggle_button.isVisible()
        assert viewer.isVisible()
        assert canvas.isVisible()
        canvas_snapshot = canvas.grab().toImage()
        assert not canvas_snapshot.isNull()
        assert canvas_snapshot.pixelColor(0, 0).lightness() > 0
        assert viewer._camera_zoom == pytest.approx(1.0)
        assert viewer.fullscreen_toggle.text() == "Exit full screen"

        viewer._step_zoom(1)
        assert viewer._camera_zoom == pytest.approx(1.2)
        viewer.fullscreen_toggle.setChecked(False)
        qapp.processEvents()

        assert window._viewport_fullscreen_state is None
        assert window.isFullScreen() is initial_fullscreen
        assert window.isMaximized() is initial_maximized
        assert viewer.parentWidget() is window.viewport_model_view
        assert window.viewport_stack.indexOf(window.viewport_model_view) == 0
        assert not window.results_toggle_button.isHidden()
        assert viewer.canvas is canvas
        assert viewer.isVisible()
        assert viewer._camera_zoom == pytest.approx(1.2)
        assert not viewer.fullscreen_toggle.isChecked()
        assert viewer.fullscreen_toggle.text() == "Full screen"
    finally:
        window.close()


def test_fullscreen_result_controls_remain_visible_and_functional(qapp):
    model = _small_model()
    model.set_load_case(
        "D",
        {2: (1000.0, 0.0, -1000.0, 0.0, 0.0, 0.0)},
    )
    window = EditorWindow(model)
    try:
        window.show()
        qapp.processEvents()
        window._solve_succeeded(
            solve(model, model.get_load_vectors(), use_diaphragms=False)
        )
        window._solve_finished()
        window._show_results("Deflection")
        window.viewer.fullscreen_toggle.setChecked(True)
        qapp.processEvents()

        assert window.viewport_result_bar.isVisible()
        assert (
            window.results_toggle_button.parentWidget()
            is window.viewport_result_bar
        )
        assert window.viewport_model_view.layout().count() == 1
        assert (
            window.viewport_stack.currentWidget()
            is window.viewport_results_view
        )
        assert not window.results_panel.isHidden()
        assert window.results_toggle_button.isVisible()
        assert window.results_toggle_button.text() == "↓"
        for label, mode in (
            ("Deflected", "Deflection"),
            ("Axial", "Axial"),
            ("Shear", "Shear"),
            ("Moment", "Moment"),
        ):
            button = next(
                item
                for item in window.viewport_result_buttons
                if item.text() == label
            )
            assert button.isVisible()
            assert button.isEnabled()
            button.click()
            assert window.results_panel.result_mode == mode
            assert button.isChecked()
            assert window.results_toggle_button.isVisible()
            assert window.results_toggle_button.text() == "↓"
            window.results_toggle_button.click()
            assert (
                window.viewport_stack.currentWidget()
                is window.viewport_model_view
            )
            assert window.viewer.isVisible()
            assert window.results_panel.isHidden()
            assert window.results_toggle_button.isVisible()
            assert window.results_toggle_button.text() == "↑"
            model_bottom = window.viewer.mapTo(
                window,
                QPoint(0, window.viewer.height()),
            ).y()
            controls_top = window.viewport_result_bar.mapTo(
                window,
                QPoint(0, 0),
            ).y()
            assert model_bottom <= controls_top
            window.results_toggle_button.click()
            assert (
                window.viewport_stack.currentWidget()
                is window.viewport_results_view
            )
            assert not window.results_panel.isHidden()
            assert window.results_toggle_button.text() == "↓"
            if mode == "Deflection":
                assert window.viewer._deformed_overlay is not None
                assert not window.viewer._force_overlay_artists
            else:
                assert window.viewer._deformed_overlay is None
                assert window.viewer._force_overlay_artists

        assert window.clear_results_button.isVisible()
        window.clear_results_button.click()
        assert window.viewer._deformed_overlay is None
        assert not window.viewer._force_overlay_artists
        assert window.results_panel.isHidden()
    finally:
        if window._viewport_fullscreen_state is not None:
            window.viewer.fullscreen_toggle.setChecked(False)
            qapp.processEvents()
        window.close()


def test_viewport_result_buttons_solve_then_show_requested_mode(qapp, monkeypatch):
    window = EditorWindow(_small_model())
    window.model.set_load_case(
        "D",
        {2: (1000.0, 0.0, -1000.0, 0.0, 0.0, 0.0)},
    )
    window.model.set_load_case(
        "L",
        {2: (0.0, 1000.0, -1000.0, 0.0, 0.0, 0.0)},
    )

    class RunningWorker:
        cache_results_on_success = False

        def isRunning(self):
            return True

    def request_solve():
        window._worker = RunningWorker()

    monkeypatch.setattr(window, "start_solve", request_solve)
    try:
        deflected_button = next(
            button for button in window.viewport_result_buttons
            if button.text() == "Deflected"
        )
        assert deflected_button.isEnabled()
        assert "Run the analysis" in deflected_button.toolTip()
        for button in window.viewport_diagram_buttons:
            assert button.isEnabled()
            assert "Run the analysis" in button.toolTip()
        deflected_button.click()
        assert window._pending_viewport_result_mode == "Deflection"
        loading_dialog = window._result_loading_dialog
        assert loading_dialog is not None
        assert not loading_dialog.isHidden()
        assert "Loading deflection" in loading_dialog.labelText()

        result = solve(
            window.model,
            window.model.get_load_vectors(),
            use_diaphragms=False,
        )
        window._solve_succeeded(result)
        window._solve_finished()
        assert loading_dialog.isHidden()
        assert window._pending_viewport_result_mode is None
        assert window.dashboard_tabs.currentIndex() == 0
        assert window.results_panel.result_mode == "Deflection"
        assert window.results_panel.status_label.text() == "Status: current"
        assert not window.results_panel.isHidden()
        assert window.results_toggle_button.text() == "↓"
        assert window.viewport_stack.currentWidget() is window.viewport_results_view
        assert window.viewer._deformed_overlay is not None
        assert window.viewer._deformed_colorbar is not None
        assert (
            window.viewer._deformed_colorbar.ax.get_ylabel()
            == "Max endpoint displacement (mm)"
        )
        assert (
            window.viewer._deformed_colorbar.mappable.get_cmap().name
            == "result_multihue_nonnegative"
        )
        deflection_cmap = window.viewer._deformed_colorbar.mappable.get_cmap()
        assert not np.allclose(deflection_cmap(0.0)[:3], (1.0, 1.0, 1.0))
        assert not np.allclose(deflection_cmap(1.0)[:3], (1.0, 1.0, 1.0))
        assert len(
            np.unique(
                np.round(
                    deflection_cmap(np.linspace(0.0, 1.0, 6))[:, :3],
                    decimals=3,
                ),
                axis=0,
            )
        ) >= 4
        assert isinstance(
            window.viewer._deformed_colorbar.mappable.norm,
            colors.PowerNorm,
        )
        max_translation_mm = float(
            np.max(
                np.linalg.norm(
                    result.load_cases["D"].displacements.reshape((-1, 6))[:, :3],
                    axis=1,
                )
            )
            * 1000.0
        )
        assert np.max(window.viewer._deformed_overlay.get_array()) == pytest.approx(
            max_translation_mm
        )
        assert len(window.viewport_diagram_buttons) == 3

        solved_results = dict(window.results_panel.results)
        deformed_colorbar_axes = window.viewer._deformed_colorbar.ax
        window.results_toggle_button.click()
        assert window.results_panel.isHidden()
        assert window.results_toggle_button.text() == "↑"
        assert window.viewport_stack.currentWidget() is window.viewport_model_view
        window.results_toggle_button.click()
        assert not window.results_panel.isHidden()
        assert window.results_toggle_button.text() == "↓"
        assert window.viewport_stack.currentWidget() is window.viewport_results_view

        window.clear_results_button.click()
        assert window.viewer._deformed_overlay is None
        assert window.viewer._deformed_overlay_label is None
        assert window.viewer._deformed_colorbar is None
        assert deformed_colorbar_axes not in window.viewer.model_view.axes.figure.axes
        assert window.results_panel.isHidden()
        assert window.results_toggle_button.text() == "↑"
        assert window.results_panel.results == solved_results

        window._show_results("Deflection")
        assert window.dashboard_tabs.currentIndex() == 0
        assert not window.results_panel.isHidden()
        window.results_panel.tabs.setCurrentWidget(
            window.results_panel.displacement_table
        )
        assert (
            window.results_panel.tabs.currentWidget()
            is window.results_panel.displacement_table
        )

        diagram_button = next(
            button
            for button in window._ribbon_buttons_by_tab["VIEW"]
            if button.accessibleName() == "Diagram view"
        )
        assert diagram_button.isEnabled()
        opened_dialogs = []

        def inspect_diagram_dialog(dialog):
            opened_dialogs.append(dialog)
            assert dialog.mode == "Reactions"
            assert dialog.plot_canvas is not None
            dialog._clear_plot()
            return 0

        monkeypatch.setattr(
            editor_module.ResultDiagramDialog, "exec", inspect_diagram_dialog
        )
        diagram_button.click()
        assert len(opened_dialogs) == 1
        assert opened_dialogs[0].mode == "Reactions"
        window.results_toggle_button.click()
        assert window.results_panel.isHidden()

        for mode, button in zip(
            ("Axial", "Shear", "Moment"),
            window.viewport_diagram_buttons,
        ):
            assert button.text() == mode
            assert button.isEnabled()
            button.click()
            assert window.results_panel.result_mode == mode
            assert not window.results_panel.isHidden()
            assert button.isChecked()
            assert all(
                other.isChecked() == (other is button)
                for other in window.viewport_result_buttons
            )
            assert window.viewer._force_overlay_label is not None
            assert mode.upper() in window.viewer._force_overlay_label.get_text()
            assert window.viewer._force_overlay_artists
            assert window.viewer._deformed_overlay is None
            values = next(
                array
                for artist in window.viewer._force_overlay_artists
                if hasattr(artist, "get_array")
                for array in (artist.get_array(),)
                if array is not None
            )
            assert values is not None
            assert np.max(np.abs(values)) > 0

            if mode == "Axial":
                colorbar = window.viewer._force_overlay_colorbar
                assert colorbar is not None
                assert (
                    colorbar.ax.get_ylabel()
                    == "Axial force (kN) — tension (+), compression (−)"
                )
                axial_values = np.asarray(values, dtype=float)
                nonzero_magnitudes = np.abs(
                    axial_values[np.abs(axial_values) > 0.0]
                )
                expected_limit = float(np.percentile(nonzero_magnitudes, 98.0))
                assert colorbar.mappable.norm.vmin == pytest.approx(-expected_limit)
                assert colorbar.mappable.norm.vmax == pytest.approx(expected_limit)
                assert colorbar.mappable.norm.vcenter == pytest.approx(0.0)
                assert 0.0 in colorbar.get_ticks()
                axial_cmap = colorbar.mappable.get_cmap()
                assert axial_cmap.name == "result_signed_diverging"
                assert axial_cmap(0.5)[:3] == pytest.approx(
                    (200 / 255, 200 / 255, 200 / 255), abs=0.001
                )
                assert {
                    text.get_text() for text in colorbar.ax.texts
                } == {"TENSION (+)", "COMPRESSION (−)"}
                assert "max tension" in window.viewer._force_overlay_label.get_text()
                assert (
                    "max compression"
                    in window.viewer._force_overlay_label.get_text()
                )
            elif mode in {"Shear", "Moment"}:
                colorbar = window.viewer._force_overlay_colorbar
                assert colorbar is not None
                expected_label = (
                    "Shear (kN); sign follows dominant local Y/Z"
                    if mode == "Shear"
                    else "Resultant bending moment (kN·m)"
                )
                assert colorbar.ax.get_ylabel() == expected_label
                cmap = colorbar.mappable.get_cmap()
                expected_cmap = (
                    "result_signed_diverging"
                    if mode == "Shear"
                    else "result_multihue_nonnegative"
                )
                assert cmap.name == expected_cmap
                assert not np.allclose(cmap(0.0)[:3], (1.0, 1.0, 1.0))
                assert not np.allclose(cmap(1.0)[:3], (1.0, 1.0, 1.0))
                assert len(
                    np.unique(
                        np.round(cmap(np.linspace(0.0, 1.0, 6))[:, :3], 3),
                        axis=0,
                    )
                ) >= 4
                if mode == "Shear":
                    assert colorbar.mappable.norm.vcenter == pytest.approx(0.0)
                    assert 0.0 in colorbar.get_ticks()
                    assert {
                        text.get_text() for text in colorbar.ax.texts
                    } == {"POSITIVE (+)", "NEGATIVE (−)"}
                else:
                    assert colorbar.mappable.norm.vmin >= 0.0
                    assert colorbar.mappable.norm.vmax > 0.0
            else:
                assert window.viewer._force_overlay_colorbar is None

            if mode == "Shear":
                window.results_panel.case_selector.setCurrentText("L")
                assert "L" in window.viewer._force_overlay_label.get_text()
                window.results_panel.case_selector.setCurrentText("D")

            window.results_toggle_button.click()
            assert window.results_panel.isHidden()
            assert window.viewport_stack.currentWidget() is window.viewport_model_view

        window.clear_results_button.click()
        assert not window.viewer._force_overlay_artists
        assert window.viewer._force_overlay_label is None
        assert window.viewer._force_overlay_colorbar is None
        assert window.results_panel.isHidden()
        assert window.results_panel.results == solved_results

        window._show_results("Deflection")
        assert not window.results_panel.isHidden()
        assert window.viewer._deformed_overlay is not None
        assert not window.viewer._force_overlay_artists
    finally:
        window._worker = None
        window.close()


def test_shear_and_moment_switches_draw_distinct_overlays_with_loading(
    qapp, monkeypatch
):
    model = _small_model()
    model.set_load_case(
        "D",
        {2: (1000.0, 0.0, -1000.0, 0.0, 0.0, 0.0)},
    )
    window = EditorWindow(model)
    window._solve_succeeded(
        solve(model, model.get_load_vectors(), use_diaphragms=False)
    )
    loading_labels = []
    sync_overlay = window._sync_viewport_result_overlay

    def observe_loading() -> None:
        dialog = window._result_loading_dialog
        assert dialog is not None
        assert not dialog.isHidden()
        progress_bar = dialog.findChild(qt_widgets.QProgressBar)
        assert progress_bar is not None
        assert (progress_bar.minimum(), progress_bar.maximum()) == (0, 0)
        loading_labels.append(dialog.labelText())
        sync_overlay()

    monkeypatch.setattr(window, "_sync_viewport_result_overlay", observe_loading)
    overlays = {}
    colorbar_axes = {}
    try:
        for mode in ("Shear", "Moment"):
            window._show_results(mode)
            collection = next(
                artist
                for artist in window.viewer._force_overlay_artists
                if hasattr(artist, "get_array") and artist.get_array() is not None
            )
            overlays[mode] = (
                np.asarray(collection.get_array(), dtype=float).copy(),
                np.asarray(collection._segments3d, dtype=float).copy(),
            )
            surfaces = [
                artist
                for artist in window.viewer._force_overlay_artists
                if isinstance(artist, Poly3DCollection)
            ]
            assert len(surfaces) == 1
            assert surfaces[0].get_facecolor().size > 0
            colorbar_axes[mode] = window.viewer._force_overlay_colorbar.ax
            assert window.viewer._force_overlay_label is not None
            assert mode.upper() in window.viewer._force_overlay_label.get_text()
            assert window._result_loading_dialog.isHidden()

        assert loading_labels == [
            "Loading shear 3D results...",
            "Loading moment 3D results...",
        ]
        assert overlays["Shear"][0] == pytest.approx(
            np.ones_like(overlays["Shear"][0])
        )
        assert np.all(np.diff(overlays["Moment"][0]) < 0.0)
        assert not np.allclose(overlays["Shear"][0], overlays["Moment"][0])
        assert not np.allclose(overlays["Shear"][1], overlays["Moment"][1])
        assert colorbar_axes["Shear"] not in window.viewer.model_view.axes.figure.axes
        assert colorbar_axes["Moment"] in window.viewer.model_view.axes.figure.axes
    finally:
        window.close()


def test_viewport_limits_include_plotted_support_geometry(qapp):
    model = StructuralModel(project_name="Viewport support bounds")
    for index, x in enumerate((-50.0, 50.0)):
        base_id = 2 * index + 1
        roof_id = base_id + 1
        model.add_node(Node(base_id, x, 0.0, 0.0))
        model.add_node(Node(roof_id, x, 0.0, 300.0))
        model.add_member(
            Member(index + 1, base_id, roof_id, "COLUMN_CORE", "W14X730", "A992")
        )
        model.add_support(
            Support(base_id, (True, True, True, True, True, True))
        )
    viewer = editor_module.Viewer3D(model)
    try:
        support_points = np.vstack(
            [
                np.asarray(segment, dtype=float)
                for artist in viewer.model_view.support_artists
                for segment in artist._segments3d
            ]
        )
        limits = (
            viewer.model_view.axes.get_xlim3d(),
            viewer.model_view.axes.get_ylim3d(),
            viewer.model_view.axes.get_zlim3d(),
        )
        for axis, axis_limits in enumerate(limits):
            assert axis_limits[0] < support_points[:, axis].min()
            assert axis_limits[1] > support_points[:, axis].max()
    finally:
        viewer.close()


def test_model_view_settings_default_callback_saves_supported_controls(qapp):
    window = EditorWindow(_small_model())
    initial_nodes_visible = window.viewer.capture_display_settings()["nodes"]
    saved_settings = []
    dialog = ModelViewSettingsDialog(
        window.viewer.capture_display_settings(),
        window._apply_model_view_settings,
        window,
        saved_settings.append,
    )
    try:
        dialog.nodes_check.setChecked(False)
        dialog.members_check.setChecked(False)
        dialog.member_label_combo.setCurrentIndex(
            dialog.member_label_combo.findData("member_id")
        )
        dialog.member_color_combo.setCurrentIndex(
            dialog.member_color_combo.findData("member_type")
        )
        dialog.supports_check.setChecked(False)
        dialog.show_member_legend_check.setChecked(True)
        dialog._set_as_default()
        assert saved_settings[0]["nodes"] is False
        assert saved_settings[0]["members_visible"] is False
        assert saved_settings[0]["member_label"] == "member_id"
        assert saved_settings[0]["member_color"] == "member_type"
        assert saved_settings[0]["supports"] is False
        assert saved_settings[0]["show_member_legend"] is True
        assert not window.viewer.model_view.node_artist.get_visible()
        dialog.reject()
        assert (
            window.viewer.model_view.node_artist.get_visible()
            is initial_nodes_visible
        )
    finally:
        dialog.close()
        window.close()


def test_member_labels_use_supported_data_and_draw_local_axes(qapp):
    window = EditorWindow(_small_model())
    try:
        settings = window.viewer.capture_display_settings()
        available_labels = {value for _, value in settings["member_label_options"]}
        assert {
            "member_id",
            "section_set",
            "section_shape",
            "material",
            "member_type",
            "length",
            "orientation",
            "node_numbers",
            "story",
        } <= available_labels

        settings.update(
            member_label="member_id",
            member_label_location="end",
            hide_member_labels_when_zoomed_out=False,
        )
        window.viewer.apply_display_settings(settings)
        window.viewer.canvas.draw()
        label = window.viewer._member_label_artists[1]
        assert label.get_text() == "1"
        assert label.get_position_3d() == pytest.approx((0.0, 0.0, 3.0))

        settings["member_label"] = "local_axes"
        window.viewer.apply_display_settings(settings)
        window.viewer.canvas.draw()
        assert window.viewer._local_axes_artist.get_visible()
        assert len(window.viewer._local_axes_artist.get_segments()) == 9
    finally:
        window.close()


def test_member_label_legend_tracks_selection_and_legend_visibility(qapp):
    model = _small_model()
    model.add_node(Node(3, 3.0, 0.0, 3.0, story=1, grid="B/1"))
    model.add_member(Member(2, 2, 3, "BEAM_CORE", "W14X730", "A992"))
    window = EditorWindow(model)
    try:
        window.show()
        settings = window.viewer.capture_display_settings()
        settings.update(member_label="member_type", show_member_legend=True)
        window.viewer.apply_display_settings(settings)
        qapp.processEvents()

        assert window.viewer.label_legend_panel.isVisible()
        assert window.viewer.label_legend_title.text() == "Member Type labels (2)"
        assert {
            label for label, _ in window.viewer._label_legend_entries
        } == {"BEAM_CORE (1 member)", "COLUMN_CORE (1 member)"}
        legend_colors = dict(window.viewer._label_legend_entries)
        assert len(set(legend_colors.values())) == 2
        for member_id, artist in window.viewer._member_label_artists.items():
            category = window.viewer._member_label_text(member_id)
            assert artist.get_color() == legend_colors[
                f"{category} (1 member)"
            ]

        settings["member_label"] = "local_axes"
        window.viewer.apply_display_settings(settings)
        assert [label for label, _ in window.viewer._label_legend_entries] == [
            "Local X axis",
            "Local Y axis",
            "Local Z axis",
        ]
        assert len(
            {color for _, color in window.viewer._label_legend_entries}
        ) == 3
        assert window.viewer.label_legend_title.text() == "Local Axes labels (3)"

        window.viewer._set_legend_visible(False)
        assert window.viewer.label_legend_panel.isHidden()
    finally:
        window.close()


def test_member_color_coding_and_legend_coexist_with_labels(qapp):
    model = _small_model()
    model.add_node(Node(3, 3.0, 0.0, 3.0, story=1, grid="B/1"))
    model.add_member(Member(2, 2, 3, "BEAM_CORE", "W14X730", "A992"))
    window = EditorWindow(model)
    try:
        settings = window.viewer.capture_display_settings()
        available = {value for _, value in settings["member_color_options"]}
        assert {
            "function",
            "member_type",
            "section_set",
            "material",
            "orientation",
            "length",
            "story",
        } <= available

        settings.update(
            member_label="section_set",
            member_color="member_type",
            show_member_legend=True,
        )
        window.viewer.apply_display_settings(settings)
        colors = {
            tuple(artist.get_colors()[0])
            for artist in window.viewer.model_view.member_metadata
        }
        assert len(colors) == 2
        assert window.viewer._member_color_legend is not None
        assert window.viewer._member_label_artists

        settings["member_color"] = "length"
        window.viewer.apply_display_settings(settings)
        assert window.viewer._member_color_legend is not None
        assert window.viewer._member_label_artists
    finally:
        window.close()


def test_default_member_type_legend_uses_distinct_member_colors(qapp):
    model = _small_model()
    model.add_node(Node(3, 3.0, 0.0, 3.0, story=1, grid="B/1"))
    model.add_member(Member(2, 2, 3, "BEAM_CORE", "W14X730", "A992"))
    window = EditorWindow(model)
    try:
        settings = window.viewer.capture_display_settings()
        settings["show_member_legend"] = True
        window.viewer.apply_display_settings(settings)

        legend_colors = dict(window.viewer._legend_entries)
        assert set(legend_colors) == {"BEAM_CORE", "COLUMN_CORE"}
        assert len(set(legend_colors.values())) == 2
        for artist, metadata in window.viewer.model_view.member_metadata.items():
            member_type = metadata[0][2]
            assert tuple(artist.get_colors()[0][:3]) == pytest.approx(
                tuple(int(legend_colors[member_type][index : index + 2], 16) / 255
                      for index in (1, 3, 5))
            )
    finally:
        window.close()


def test_model_settings_support_toggle_stays_synced_with_view_toolbar(qapp):
    window = EditorWindow(_small_model())
    dialog = ModelViewSettingsDialog(
        window.viewer.capture_display_settings(),
        window._apply_model_view_settings,
        window,
    )
    try:
        dialog.supports_check.setChecked(False)
        dialog._preview()
        assert not window.viewer.supports_toggle.isChecked()
        assert not window.viewer.model_view.support_artists[0].get_visible()
        dialog._apply_and_accept()

        window.viewer.supports_toggle.setChecked(True)
        assert window.viewer.model_view.support_artists[0].get_visible()
        reopened = ModelViewSettingsDialog(
            window.viewer.capture_display_settings(),
            window._apply_model_view_settings,
            window,
        )
        try:
            assert reopened.supports_check.isChecked()
        finally:
            reopened.close()
    finally:
        dialog.close()
        window.close()


def test_member_display_defaults_persist_to_next_window(qapp, monkeypatch):
    stored = {}

    class Settings:
        def __init__(self, *_args):
            pass

        def setValue(self, key, value):
            stored[key] = value

        def value(self, key, default=None):
            return stored.get(key, default)

    monkeypatch.setattr(editor_module, "QSettings", Settings)
    first = EditorWindow(_small_model())
    try:
        settings = first.viewer.capture_display_settings()
        settings.update(
            member_label="member_id",
            member_label_location="end",
            member_color="member_type",
            show_member_legend=True,
            supports=False,
            global_axes=True,
            wireframe_visible=False,
            rendered_visible=True,
        )
        first._save_default_model_view_settings(settings)
    finally:
        first.close()

    second = EditorWindow(_small_model())
    try:
        assert second.viewer.capture_display_settings()["member_label"] == "member_id"
        assert second.viewer.capture_display_settings()["member_label_location"] == "end"
        assert second.viewer.capture_display_settings()["member_color"] == "member_type"
        assert second.viewer.capture_display_settings()["show_member_legend"]
        assert not second.viewer.capture_display_settings()["global_axes"]
        assert not second.viewer.axes_toggle.isChecked()
        assert not second.viewer.capture_display_settings()["wireframe_visible"]
        assert second.viewer.capture_display_settings()["rendered_visible"]
        assert not second.viewer.supports_toggle.isChecked()
        assert second.viewer._member_color_legend is not None
        assert all(
            artist.get_visible()
            for artist in second.viewer.model_view.rendered_artists
        )
    finally:
        second.close()


def test_missing_member_attribute_falls_back_and_logs_warning(qapp):
    model = _small_model()
    model.members[1].section_label = None
    window = EditorWindow(model)
    try:
        settings = window.viewer.capture_display_settings()
        assert "section_set" not in {
            value for _, value in settings["member_label_options"]
        }
        settings["member_label"] = "section_set"
        window.viewer.apply_display_settings(settings)
        assert window.viewer._member_label == "none"
        assert "not defined in model" in window.diagnostics_output.toPlainText()
    finally:
        window.close()
