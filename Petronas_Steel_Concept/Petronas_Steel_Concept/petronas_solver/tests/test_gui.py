import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from PySide6.QtCore import Qt
qt_widgets = pytest.importorskip("PySide6.QtWidgets")
QApplication = qt_widgets.QApplication
QTableWidgetItem = qt_widgets.QTableWidgetItem

from petronas_solver.core.model import (
    Member,
    Node,
    StructuralModel,
    Support,
    save_model,
)
from petronas_solver.core.result_archive import results_path
from petronas_solver.core.solver import solve
from petronas_solver.gui.editor import EditorWindow
from petronas_solver.gui.results_panel import ResultsPanel
from petronas_solver.gui.skybridge_lab import (
    _bridge_focus_limits,
    _tower_shell_faces,
    _tower_shell_sections,
)
from petronas_solver.loads.combinations import (
    CombinedResult,
    CombinationDefinition,
    CombinationTerm,
    ResponseKey,
)


@pytest.fixture(scope="module")
def qapp():
    application = QApplication.instance() or QApplication([])
    yield application


def _portal_model() -> StructuralModel:
    model = StructuralModel(project_name="GUI portal test")
    for node in (
        Node(1, 0.0, 0.0, 0.0),
        Node(2, 0.0, 0.0, 3.0),
        Node(3, 4.0, 0.0, 3.0),
        Node(4, 4.0, 0.0, 0.0),
    ):
        model.add_node(node)
    for member in (
        Member(1, 1, 2, "COLUMN_CORE", "W14X730", "A992"),
        Member(2, 2, 3, "BRIDGE_CHORD", "W14X730", "A992"),
        Member(3, 4, 3, "COLUMN_CORE", "W14X730", "A992"),
    ):
        model.add_member(member)
    for node_id in (1, 4):
        model.add_support(Support(node_id, (True, True, True, True, True, True)))
    model.set_load_case("WindX", {2: (1000.0, 0.0, 0.0, 0.0, 0.0, 0.0)})
    return model


def _table_text(table, row: int, column: int) -> str:
    model = table.model()
    return model.data(
        model.index(row, column), Qt.ItemDataRole.DisplayRole
    )


def test_saved_results_restore_all_view_modes_without_solving(
    qapp, tmp_path, monkeypatch
) -> None:
    path = tmp_path / "portal.json"
    definition = CombinationDefinition(
        "Wind service", "Wind service", "Serviceability", {"WX": CombinationTerm(1.0)}
    )
    window = EditorWindow(_portal_model())
    try:
        window.use_diaphragms_toggle.setChecked(False)
        window.combination_definitions[definition.id] = definition
        window._show_results("Deflection")
        assert window._worker.wait(30_000)
        qapp.processEvents()
        assert definition.id in window.combination_results
        assert window._save_model_to(path)
        expected = window.combination_results[definition.id].displacements.copy()
    finally:
        window.close()

    reopened = EditorWindow()
    try:
        reopened.open_model(path)
        assert reopened._saved_results_worker.wait(30_000)
        qapp.processEvents()
        assert not reopened.model.results_stale
        assert not reopened.use_diaphragms_toggle.isChecked()
        assert reopened.combination_definitions[definition.id] == definition
        assert set(reopened._member_force_recovery_cache) == {"WindX", definition.id}
        np.testing.assert_array_equal(
            reopened.combination_results[definition.id].displacements, expected
        )
        reopened.results_panel.case_selector.setCurrentText(definition.id)
        reopened._show_results("Deflection")
        assert reopened.viewer._deformed_overlay is not None
        for mode in ("Axial", "Shear", "Moment"):
            reopened._show_results(mode)
            assert reopened.viewer._force_overlay_artists
        assert reopened._worker is None

        reopened.use_diaphragms_toggle.setChecked(True)
        assert reopened._save_model_to(path)
        precompute_requests = []
        monkeypatch.setattr(
            reopened,
            "start_solve",
            lambda **kwargs: precompute_requests.append(kwargs),
        )
        reopened.open_model(path)
        assert reopened._saved_results_worker is None
        assert reopened.model.results_stale
        assert precompute_requests == [{"background_precompute": True}]
    finally:
        reopened.close()


def test_open_model_precomputes_and_caches_results(qapp, tmp_path, monkeypatch) -> None:
    path = tmp_path / "portal.json"
    save_model(_portal_model(), path)
    window = EditorWindow()
    errors = []
    window._show_error = lambda title, message: errors.append((title, message))
    start_solve = window.start_solve

    def start_without_diaphragms(*, background_precompute=False):
        if background_precompute:
            window.use_diaphragms_toggle.setChecked(False)
        start_solve(background_precompute=background_precompute)

    monkeypatch.setattr(window, "start_solve", start_without_diaphragms)
    try:
        window.open_model(path)
        worker = window._worker
        assert worker is not None
        assert worker.cache_results_on_success
        assert worker.wait(30_000)
        for _ in range(20):
            qapp.processEvents()
            if results_path(path).is_file():
                break

        assert not errors, errors
        assert window.solver_result is not None
        assert not window.model.results_stale
        assert set(window._member_force_recovery_cache) == {"WindX"}
        assert results_path(path).is_file()
        assert window._worker is None

        reopened = EditorWindow()
        reopened_errors = []
        reopened._show_error = (
            lambda title, message: reopened_errors.append((title, message))
        )
        try:
            reopened.open_model(path)
            assert reopened._saved_results_worker is not None
            assert reopened._saved_results_worker.wait(30_000)
            qapp.processEvents()
            assert not reopened_errors, reopened_errors
            assert reopened._worker is None
            assert reopened.solver_result is not None
            assert set(reopened._member_force_recovery_cache) == {"WindX"}
        finally:
            reopened.close()
    finally:
        window.close()


def test_home_ribbon_exposes_skybridge_lab_in_study_group(qapp) -> None:
    window = EditorWindow(_portal_model())
    try:
        button = next(
            item
            for item in window._ribbon_buttons_by_tab["HOME"]
            if item.accessibleName() == "Skybridge Lab"
        )
        assert button.text() == "Skybridge Lab"
        assert any(
            label.text() == "STUDY"
            for label in button.parentWidget().findChildren(qt_widgets.QLabel)
        )
        assert button.isEnabled()
    finally:
        window.close()


def test_skybridge_view_builds_tower_envelopes_and_bridge_focus_window() -> None:
    model = StructuralModel(project_name="Tower envelope geometry test")
    member_id = 1
    for x_start in (-10.0, 10.0):
        for z in (0.0, 30.0, 60.0):
            for dx, y in ((0.0, -4.0), (0.0, 4.0), (8.0, 4.0), (8.0, -4.0)):
                model.add_node(Node(member_id, x_start + dx, y, z))
                member_id += 1
        base_ids = range(member_id - 12, member_id - 8)
        upper_ids = range(member_id - 8, member_id - 4)
        roof_ids = range(member_id - 4, member_id)
        for lower, upper in zip(base_ids, upper_ids):
            model.add_member(
                Member(member_id, lower, upper, "COLUMN_CORE")
            )
            member_id += 1
        for lower, upper in zip(upper_ids, roof_ids):
            model.add_member(
                Member(member_id, lower, upper, "COLUMN_CORE")
            )
            member_id += 1
        for level_ids in (base_ids, upper_ids, roof_ids):
            ordered = tuple(level_ids)
            for index in range(4):
                model.add_member(
                    Member(
                        member_id,
                        ordered[index],
                        ordered[(index + 1) % 4],
                        "BEAM_CORE",
                    )
                )
                member_id += 1
    model.add_node(Node(99, 9.0, 0.0, 30.0))
    model.add_node(Node(100, 1.0, 0.0, 30.0))
    model.add_member(Member(99, 99, 100, "BRIDGE_CHORD"))

    shells = _tower_shell_sections(model, (99,))
    assert set(shells) == {"Tower A", "Tower B"}
    assert all(len(sections) == 3 for sections in shells.values())
    assert all(len(_tower_shell_faces(sections)) > 0 for sections in shells.values())
    limits = _bridge_focus_limits(model, (99,), shells)
    assert limits is not None
    assert limits[2][1] - limits[2][0] < 60.0
    assert limits[0][0] < 1.0
    assert limits[0][1] > 9.0


def test_generated_case_names_resolve_to_basic_combination_aliases() -> None:
    aliases = EditorWindow._available_combination_case_aliases(
        (
            "DEAD - self-weight and floor DL",
            "SUPER DEAD - floor finish, ceiling, services, partitions",
            "LIVE - floor, roof, and skybridge",
            "Wind X",
            "Wind Y",
            "Seismic Load +X",
            "Seismic Load +Y",
        )
    )

    assert aliases == {
        "D": "DEAD - self-weight and floor DL",
        "SD": "SUPER DEAD - floor finish, ceiling, services, partitions",
        "L": "LIVE - floor, roof, and skybridge",
        "WX": "Wind X",
        "WY": "Wind Y",
        "EX": "Seismic Load +X",
        "EY": "Seismic Load +Y",
    }
    assert "SD" not in EditorWindow._available_combination_case_aliases(
        ("Service Dead Load",)
    )


def test_analysis_combinations_are_displayed_as_read_only_spreadsheet(qapp) -> None:
    model = _portal_model()
    original_load_cases = {
        name: dict(loads) for name, loads in model.load_cases.items()
    }
    window = EditorWindow(model)
    try:
        window.combination_definitions = {
            "C01": CombinationDefinition(
                "C01",
                "Seismic uplift +X",
                "LRFD",
                {
                    "D": CombinationTerm(0.9),
                    "EX": CombinationTerm(1.0, direction=-1),
                },
                status="VERIFIED",
                source="Approved code reference",
            ),
            "C02": CombinationDefinition(
                "C02",
                "Dead plus wind",
                "Serviceability",
                {"D": CombinationTerm(), "WY": CombinationTerm(0.5)},
            ),
        }
        window._refresh_combination_list()

        table = window.combination_list
        headers = tuple(
            table.horizontalHeaderItem(column).text()
            for column in range(table.columnCount())
        )
        assert headers == (
            "ID",
            "Combination",
            "Category",
            "D",
            "SD",
            "L",
            "WX",
            "WY",
            "EX",
            "EY",
            "Status",
            "Source",
        )
        assert table.rowCount() == 2
        assert tuple(table.item(0, column).text() for column in range(12)) == (
            "C01",
            "Seismic uplift +X",
            "LRFD",
            "+0.9",
            "-",
            "-",
            "-",
            "-",
            "-1",
            "-",
            "VERIFIED",
            "Approved code reference",
        )
        assert table.item(1, 3).text() == "+1*UNSET"
        assert table.item(1, 7).text() == "+0.5"
        assert table.editTriggers() == (
            qt_widgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        assert model.load_cases == original_load_cases
    finally:
        window.close()


def test_skybridge_pinned_rigid_toggle_changes_solver_response(
    qapp, tmp_path, monkeypatch
) -> None:
    model = _portal_model()
    window = EditorWindow(model)
    try:
        bridge = model.members[2]
        assert bridge.releases_start[4:6] == (True, True)
        assert bridge.releases_end[4:6] == (True, True)
        pinned = solve(model, model.get_load_vectors(), use_diaphragms=False)
        pinned_ux = pinned.load_cases["WindX"].displacements[6]

        window.bridge_mode.setCurrentText("Rigid")
        assert model.results_stale
        assert bridge.releases_start[4:6] == (False, False)
        assert bridge.releases_end[4:6] == (False, False)
        rigid = solve(model, model.get_load_vectors(), use_diaphragms=False)
        rigid_ux = rigid.load_cases["WindX"].displacements[6]
        assert rigid_ux != pytest.approx(pinned_ux, rel=1e-3)

        model_path = tmp_path / "rigid_bridge.json"
        assert window._save_model_to(model_path)
        monkeypatch.setattr(window, "_start_background_precompute", lambda: None)
        window.open_model(model_path)
        assert window.bridge_mode.currentText() == "Rigid"
        assert window.model.members[2].releases_start[4:6] == (False, False)
    finally:
        window.close()


def test_editor_load_units_stale_state_save_open_and_background_solve(
    qapp, tmp_path, monkeypatch
) -> None:
    model = _portal_model()
    window = EditorWindow(model)
    try:
        window.case_selector.setCurrentText("WindX")
        window.node_input.setValue(2)
        window.force_inputs[0].setValue(2.5)
        window.add_or_update_nodal_load()
        window.apply_load_case()
        assert model.load_cases["WindX"][2][0] == pytest.approx(2500.0)
        assert model.results_stale

        section_row = next(
            row
            for row in range(window.section_table.rowCount())
            if window.section_table.item(row, 0).text() == "COLUMN_CORE"
        )
        window.section_table.setItem(
            section_row, 1, QTableWidgetItem("W14X550")
        )
        window.apply_sections_by_type()
        assert model.members[1].section_label == "W14X550"
        assert model.results_stale

        path = tmp_path / "gui_model.json"
        assert window._save_model_to(path)
        monkeypatch.setattr(window, "_start_background_precompute", lambda: None)
        window.open_model(path)
        assert window.model is not None
        assert window.model.load_cases["WindX"][2][0] == pytest.approx(2500.0)
        assert window.model.members[1].section_label == "W14X550"

        window.use_diaphragms_toggle.setChecked(False)
        reference_result = solve(
            window.model,
            window.model.get_load_vectors(),
            use_diaphragms=False,
        )
        window.start_solve()
        worker = window._worker
        assert worker is not None
        assert worker.wait(30_000)
        QApplication.processEvents()
        assert window.solver_result is not None
        assert not window.model.results_stale
        np.testing.assert_array_equal(
            window.solver_result.load_cases["WindX"].displacements,
            reference_result.load_cases["WindX"].displacements,
        )
        np.testing.assert_array_equal(
            window.solver_result.load_cases["WindX"].reactions,
            reference_result.load_cases["WindX"].reactions,
        )
        assert "WindX" in [
            window.results_panel.case_selector.itemText(index)
            for index in range(window.results_panel.case_selector.count())
        ]
        displacement_item = window.results_panel.displacement_table.item(1, 1)
        assert displacement_item is not None
        assert np.isfinite(float(displacement_item.text()))
        edited_force = window.load_table.item(0, 1)
        edited_force.setText("3.0")
        assert window.model.results_stale
        window.apply_load_case()
        assert window.model.load_cases["WindX"][2][0] == pytest.approx(3000.0)
    finally:
        window.close()


def test_results_panel_displays_member_and_story_envelopes(qapp) -> None:
    model = _portal_model()
    member_key = ResponseKey("member", 2, "axial", "end i")
    story_key = ResponseKey("story", 1, "drift", "floor 1")
    definition = CombinationDefinition(
        "C1",
        "Envelope test",
        "Serviceability",
        {"D": CombinationTerm(1.0)},
    )
    result = CombinedResult(
        definition=definition,
        displacements=np.zeros(24),
        reactions=np.zeros(24),
        member_responses={member_key: 12.0},
        story_responses={story_key: 0.003},
        support_responses={},
    )
    panel = ResultsPanel(model)
    try:
        panel.set_results({"C1": result})
        assert panel.tabs.isTabEnabled(panel.tabs.indexOf(panel.member_envelope_table))
        assert panel.tabs.isTabEnabled(panel.tabs.indexOf(panel.story_envelope_table))
        assert panel.member_envelope_model.rowCount() == 0
        assert panel.story_envelope_model.rowCount() == 0
        panel.tabs.setCurrentWidget(panel.member_envelope_table)
        assert panel.member_envelope_model.rowCount() == 2
        assert _table_text(panel.member_envelope_table, 0, 0) == "C1"
        assert _table_text(panel.member_envelope_table, 0, 1) == "Member 2"
        assert _table_text(panel.member_envelope_table, 0, 2) == "axial (kN)"
        assert _table_text(panel.member_envelope_table, 0, 4) == "0.012"
        panel.tabs.setCurrentWidget(panel.story_envelope_table)
        assert panel.story_envelope_model.rowCount() == 2
        assert _table_text(panel.story_envelope_table, 0, 2) == "drift (ratio)"
        assert _table_text(panel.story_envelope_table, 0, 4) == "0.003"
        assert panel.displacement_table.alternatingRowColors()
        assert panel.displacement_table.verticalHeader().isHidden()
        assert panel.max_displacement.text().endswith(" mm")
        assert panel.reaction_table.rowCount() == len(model.supports)
    finally:
        panel.close()


def test_envelope_tabs_follow_selected_combination(qapp) -> None:
    model = _portal_model()
    member_key = ResponseKey("member", 2, "axial", "end i")
    story_key = ResponseKey("story", 1, "drift", "floor 1")
    results = {}
    for combination_id, member_value, story_value in (
        ("C1", 12.0, 0.003),
        ("C2", 24.0, 0.006),
    ):
        definition = CombinationDefinition(
            combination_id,
            combination_id,
            "Serviceability",
            {"D": CombinationTerm(1.0)},
        )
        results[combination_id] = CombinedResult(
            definition=definition,
            displacements=np.zeros(24),
            reactions=np.zeros(24),
            member_responses={member_key: member_value},
            story_responses={story_key: story_value},
            support_responses={},
        )
    results["WindX"] = solve(
        model,
        model.get_load_vectors(),
        use_diaphragms=False,
    )

    panel = ResultsPanel(model)
    try:
        panel.set_results(results)
        member_tab = panel.tabs.indexOf(panel.member_envelope_table)
        story_tab = panel.tabs.indexOf(panel.story_envelope_table)
        assert panel.tabs.isTabEnabled(member_tab)
        assert panel.tabs.isTabEnabled(story_tab)
        assert panel.member_envelope_model.rowCount() == 0
        assert panel.story_envelope_model.rowCount() == 0

        panel.tabs.setCurrentWidget(panel.member_envelope_table)
        assert _table_text(panel.member_envelope_table, 0, 4) == "0.012"
        panel.case_selector.setCurrentText("C2")
        assert _table_text(panel.member_envelope_table, 0, 0) == "C2"
        assert _table_text(panel.member_envelope_table, 0, 4) == "0.024"

        panel.tabs.setCurrentWidget(panel.story_envelope_table)
        assert _table_text(panel.story_envelope_table, 0, 4) == "0.006"
        assert _table_text(panel.story_envelope_table, 0, 0) == "C2"

        panel.tabs.setCurrentWidget(panel.member_envelope_table)
        panel.case_selector.setCurrentText("WindX")
        assert not panel.tabs.isTabEnabled(member_tab)
        assert not panel.tabs.isTabEnabled(story_tab)
        assert panel.tabs.currentWidget() is panel.displacement_table
    finally:
        panel.close()


def test_seismic_cases_are_available_for_3d_result_display(qapp) -> None:
    model = _portal_model()
    model.set_load_case(
        "Seismic Load +X", {2: (1000.0, 0.0, 0.0, 0.0, 0.0, 0.0)}
    )
    model.set_load_case(
        "Seismic Load -X", {2: (-1000.0, 0.0, 0.0, 0.0, 0.0, 0.0)}
    )
    model.set_load_case(
        "Seismic Load +Y", {2: (0.0, 1000.0, 0.0, 0.0, 0.0, 0.0)}
    )
    model.set_load_case(
        "Seismic Load -Y", {2: (0.0, -1000.0, 0.0, 0.0, 0.0, 0.0)}
    )
    window = EditorWindow(model)
    try:
        window.use_diaphragms_toggle.setChecked(False)
        result = solve(
            model,
            model.get_load_vectors(),
            use_diaphragms=False,
        )
        window._solve_succeeded(result)

        displayed_cases = {
            window.results_panel.case_selector.itemText(index)
            for index in range(window.results_panel.case_selector.count())
        }
        assert {
            "Seismic Load +X",
            "Seismic Load -X",
            "Seismic Load +Y",
            "Seismic Load -Y",
        } <= displayed_cases

        window.results_panel.case_selector.setCurrentText("Seismic Load +X")
        window._show_results("Deflection")
        assert window.viewer._deformed_overlay is not None
    finally:
        window.close()


def test_viewport_load_arrows_refresh_and_scale_with_load_cases(qapp) -> None:
    model = _portal_model()
    window = EditorWindow(model)
    try:
        viewer = window.viewer
        assert viewer.model_view is not None
        assert "WindX" in viewer.model_view.load_artists_by_case
        assert all(
            len(artists) == 1
            for artists in viewer.model_view.load_artists_by_case.values()
        )
        assert not viewer.model_view.load_label_artists
        viewer.loads_toggle.setChecked(True)
        wind_arrow = viewer.model_view.load_artists_by_case["WindX"][0]
        assert wind_arrow.get_visible()
        initial_length = np.linalg.norm(
            np.asarray(wind_arrow._segments3d[0][1])
            - np.asarray(wind_arrow._segments3d[0][0])
        )

        viewer.load_scale.setValue(300)
        scaled_length = np.linalg.norm(
            np.asarray(wind_arrow._segments3d[0][1])
            - np.asarray(wind_arrow._segments3d[0][0])
        )
        assert scaled_length == pytest.approx(initial_length * 3.0)

        model.set_load_case(
            "Seismic Load +X",
            {2: (2000.0, 0.0, 0.0, 0.0, 0.0, 0.0)},
        )
        viewer.refresh_load_case_choices()
        assert "Seismic Load +X" in viewer.model_view.load_artists_by_case
        viewer.load_case_selector.setCurrentText("Seismic Load +X")
        seismic_arrow = viewer.model_view.load_artists_by_case[
            "Seismic Load +X"
        ][0]
        assert seismic_arrow.get_visible()
        assert not any(
            arrow.get_visible()
            for arrow in viewer.model_view.load_artists_by_case["WindX"]
        )

        viewer.load_labels_toggle.setChecked(True)
        assert viewer.model_view.load_labels_by_case["Seismic Load +X"][
            0
        ].get_visible()
        assert viewer.model_view.load_label_artists
        assert not any(
            label.get_visible()
            for label in viewer.model_view.load_labels_by_case["WindX"]
        )
    finally:
        window.close()


def test_3d_view_load_case_selector_is_removed_from_view_toolbar(qapp) -> None:
    window = EditorWindow(_portal_model())
    try:
        window.show()
        qapp.processEvents()

        selector = window.viewer.load_case_selector
        assert selector.parentWidget() is window.viewer
        assert not selector.isVisible()
        assert selector.currentText() == "WindX"
        selector.setCurrentText("WindX")
        assert selector.currentText() == "WindX"
    finally:
        window.close()


def test_demo_wind_generation_uses_non_modal_success_message(
    qapp, monkeypatch
) -> None:
    model = _portal_model()
    window = EditorWindow(model)

    class Case:
        def __init__(self, name):
            self.name = name

        def store_on_model(self, target):
            target.set_load_case(
                self.name,
                {2: (100.0, 0.0, 0.0, 0.0, 0.0, 0.0)},
            )

    import petronas_solver.loads.demo_inputs as demo_inputs
    import petronas_solver.loads.wind as wind

    monkeypatch.setattr(demo_inputs, "demo_wind_inputs", lambda target: object())
    monkeypatch.setattr(
        wind,
        "calculate_wind_loads",
        lambda target, inputs: SimpleNamespace(
            wind_x=Case("WindX"),
            wind_y=Case("WindY"),
        ),
    )
    monkeypatch.setattr(
        "petronas_solver.gui.editor.QMessageBox.information",
        lambda *args, **kwargs: pytest.fail("Success should not open a modal dialog"),
    )
    try:
        assert window.generate_wind_loads()
        assert "WindX" in model.load_cases
        assert "WindY" in model.load_cases
        assert window.case_selector.currentText() == "WindX"
        assert "generated" in window.statusBar().currentMessage().lower()
    finally:
        window.close()


def test_opening_petronas_demo_adds_signed_cases_and_preserves_existing_user_case(
    qapp, monkeypatch
) -> None:
    model = _portal_model()
    existing_case_name = "Existing user load case"
    model.set_load_case(
        existing_case_name,
        {2: (10000.0, 0.0, 0.0, 0.0, 0.0, 0.0)},
    )
    dead = np.zeros(24)
    dead[2] = -1000.0
    super_dead = np.zeros(24)
    super_dead[8] = -2000.0
    live = np.zeros(24)
    live[14] = -500.0
    service_loads = {
        1: (0.0, 0.0, -1000.0, 0.0, 0.0, 0.0),
        2: (0.0, 0.0, -2000.0, 0.0, 0.0, 0.0),
    }
    model.set_load_case("Service Dead Load", service_loads)
    model.set_load_case("Service Lumped Dead Load", service_loads)
    wind_x = np.zeros(24)
    wind_x[12] = 300.0
    wind_y = np.zeros(24)
    wind_y[19] = 400.0
    gravity = SimpleNamespace(
        dead=SimpleNamespace(vector=dead),
        super_dead=SimpleNamespace(vector=super_dead),
        live=SimpleNamespace(vector=live),
    )
    wind = SimpleNamespace(
        wind_x=SimpleNamespace(vector=wind_x),
        wind_y=SimpleNamespace(vector=wind_y),
    )
    seismic_x = np.zeros(24)
    seismic_x[12] = 500.0
    seismic_y = np.zeros(24)
    seismic_y[19] = 600.0
    seismic = SimpleNamespace(
        seismic_x=SimpleNamespace(vector=seismic_x),
        seismic_y=SimpleNamespace(vector=seismic_y),
    )

    import petronas_solver.gui.editor as editor
    import petronas_solver.loads.cases as cases
    import petronas_solver.loads.demo_inputs as demo_inputs
    import petronas_solver.loads.seismic as seismic_module
    import petronas_solver.loads.wind as wind_module

    monkeypatch.setattr(editor, "load_model", lambda path: model)
    monkeypatch.setattr(cases, "generate_gravity_load_cases", lambda *args: gravity)
    monkeypatch.setattr(demo_inputs, "demo_gravity_inputs", lambda target: object())
    monkeypatch.setattr(demo_inputs, "demo_wind_inputs", lambda target: object())
    monkeypatch.setattr(wind_module, "calculate_wind_loads", lambda *args: wind)
    monkeypatch.setattr(demo_inputs, "demo_seismic_inputs", lambda: object())
    monkeypatch.setattr(
        seismic_module,
        "calculate_seismic_loads",
        lambda *args: seismic,
    )

    window = EditorWindow()
    monkeypatch.setattr(window, "_start_background_precompute", lambda: None)
    try:
        demo_path = editor._PETRONAS_DEMO_MODEL
        window.open_model(demo_path)

        assert model.load_cases[existing_case_name][2][0] == pytest.approx(10000.0)
        np.testing.assert_array_equal(model.get_load_vectors()["Dead Load"], dead)
        np.testing.assert_array_equal(
            model.get_load_vectors()[
                "SUPER DEAD - floor finish, ceiling, services, partitions"
            ],
            super_dead,
        )
        np.testing.assert_array_equal(
            model.get_load_vectors()["Service Dead Load"],
            dead + super_dead,
        )
        aliases = EditorWindow._available_combination_case_aliases(
            model.load_cases
        )
        assert aliases["SD"] == (
            "SUPER DEAD - floor finish, ceiling, services, partitions"
        )
        assert "Service Lumped Dead Load" not in model.load_cases
        np.testing.assert_array_equal(
            model.get_load_vectors()["Wind Load +X"],
            wind_x,
        )
        np.testing.assert_array_equal(
            np.asarray(model.get_load_vectors()["Wind Load -X"]),
            -np.asarray(model.get_load_vectors()["Wind Load +X"]),
        )
        np.testing.assert_array_equal(
            model.get_load_vectors()["Wind Load +Y"],
            wind_y,
        )
        np.testing.assert_array_equal(
            np.asarray(model.get_load_vectors()["Wind Load -Y"]),
            -np.asarray(model.get_load_vectors()["Wind Load +Y"]),
        )
        np.testing.assert_array_equal(model.get_load_vectors()["Live Load"], live)
        np.testing.assert_array_equal(
            model.get_load_vectors()["Seismic Load +X"],
            seismic_x,
        )
        np.testing.assert_array_equal(
            model.get_load_vectors()["Seismic Load -X"],
            -seismic_x,
        )
        np.testing.assert_array_equal(
            model.get_load_vectors()["Seismic Load +Y"],
            seismic_y,
        )
        np.testing.assert_array_equal(
            model.get_load_vectors()["Seismic Load -Y"],
            -seismic_y,
        )
        assert "Wind Load +X" in model.load_cases
        assert "Wind Load -X" in model.load_cases
        assert "Wind Load +Y" in model.load_cases
        assert "Wind Load -Y" in model.load_cases
        viewer_cases = {
            window.viewer.load_case_selector.itemText(index)
            for index in range(window.viewer.load_case_selector.count())
        }
        assert {
            "Dead Load",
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
            existing_case_name,
        }.issubset(viewer_cases)
        assert "Service Lumped Dead Load" not in viewer_cases
        assert window.case_selector.currentText() == "Dead Load"
        assert "UNVERIFIED" in window.statusBar().currentMessage()
        assert "D+WY" in window.combination_definitions

        window.use_diaphragms_toggle.setChecked(False)
        result = solve(
            model,
            model.get_load_vectors(),
            use_diaphragms=False,
        )
        window._solve_succeeded(result)
        result_choices = {
            window.results_panel.case_selector.itemText(index)
            for index in range(window.results_panel.case_selector.count())
        }
        assert set(window.combination_definitions) <= result_choices
        assert window.combination_results
        window.results_panel.case_selector.setCurrentText("D+EY")
        window._show_results("Deflection")
        assert window.viewer._deformed_overlay is not None
    finally:
        window.close()
