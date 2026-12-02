import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QDialog

from petronas_solver.core.model import Diaphragm, Member, Node, StructuralModel, Support
from petronas_solver.core.results import displacement_drift_report, member_end_forces
from petronas_solver.core.solver import solve
from petronas_solver.gui import editor as editor_module
from petronas_solver.gui import results_panel as results_panel_module
from petronas_solver.gui.editor import EditorWindow
from petronas_solver.gui.envelope_results import prepare_combination_results
from petronas_solver.loads.combinations import (
    CombinationDefinition,
    CombinationTerm,
    ResponseKey,
    build_envelope,
)


@pytest.fixture(scope="module")
def qapp():
    application = QApplication.instance() or QApplication([])
    yield application


def _two_story_model() -> StructuralModel:
    model = StructuralModel(project_name="Envelope response test")
    for node in (
        Node(1, 0.0, 0.0, 0.0),
        Node(2, 0.0, 0.0, 3.0),
        Node(3, 0.0, 0.0, 6.0),
    ):
        model.add_node(node)
    for member in (
        Member(1, 1, 2, "COLUMN_CORE", "W14X730", "A992"),
        Member(2, 2, 3, "COLUMN_CORE", "W14X730", "A992"),
    ):
        model.add_member(member)
    model.add_support(Support(1, (True, True, True, True, True, True)))
    for floor, node_id in ((1, 1), (2, 2), (3, 3)):
        model.add_diaphragm(
            Diaphragm(
                floor,
                f"Tower A floor {floor}",
                "A",
                floor,
                node_id,
                (node_id,),
            )
        )
    model.set_load_case("D", {3: (4_000.0, 0.0, 0.0, 0.0, 0.0, 0.0)})
    model.set_load_case("Wind X", {3: (0.0, 2_000.0, 0.0, 0.0, 0.0, 0.0)})
    model.set_load_case("L", {3: (0.0, 1_500.0, 0.0, 0.0, 0.0, 0.0)})
    return model


def test_preparation_populates_comparable_member_and_story_responses() -> None:
    model = _two_story_model()
    solver_result = solve(
        model,
        model.get_load_vectors(),
        use_diaphragms=False,
    )
    definitions = {
        "C1": CombinationDefinition(
            "C1",
            "Positive wind",
            "LRFD",
            {"D": CombinationTerm(1.0), "WX": CombinationTerm(1.0)},
        ),
        "C2": CombinationDefinition(
            "C2",
            "Negative wind",
            "LRFD",
            {"D": CombinationTerm(1.0), "WX": CombinationTerm(1.0, -1)},
        ),
    }

    preparation = prepare_combination_results(
        model,
        solver_result,
        definitions,
        {"D": "D", "WX": "Wind X"},
        disabled_diaphragm_floors=(),
    )

    assert not preparation.combination_errors
    assert not preparation.envelope_warnings
    assert set(preparation.results) == {"C1", "C2"}
    assert len(preparation.member_response_cache) == 2
    assert all(result.member_responses for result in preparation.results.values())
    assert all(result.story_responses for result in preparation.results.values())

    for combination_id, combination in preparation.results.items():
        recovery = member_end_forces(
            model,
            combination.displacements,
            stations=2,
        )
        for member_id, stations in recovery.stations.items():
            for location, station in zip(("end i", "end j"), stations):
                for quantity in (
                    "axial",
                    "shear_y",
                    "shear_z",
                    "torsion",
                    "moment_y",
                    "moment_z",
                ):
                    key = ResponseKey("member", member_id, quantity, location)
                    assert combination.member_responses[key] == pytest.approx(
                        station.value(quantity)
                    )

        report = displacement_drift_report(
            model,
            {combination_id: combination},
            disabled_floors=(),
        )[combination_id]
        for row in report.inter_story_drifts:
            location = (
                f"Tower {row.tower}, floors {row.lower_floor}-{row.upper_floor}"
            )
            for quantity, value in (
                ("drift_x", row.drift_x),
                ("drift_y", row.drift_y),
                ("resultant_drift", row.resultant_drift),
            ):
                key = ResponseKey("story", row.upper_floor, quantity, location)
                assert combination.story_responses[key] == pytest.approx(value)

    envelope = build_envelope(preparation.results)
    member_key = ResponseKey("member", 2, "moment_y", "end i")
    values = [
        result.member_responses[member_key]
        for result in preparation.results.values()
    ]
    assert envelope.maxima[member_key].value == pytest.approx(max(values))
    assert envelope.minima[member_key].value == pytest.approx(min(values))


def test_editor_solve_populates_member_and_story_envelope_tables(
    qapp, monkeypatch
) -> None:
    monkeypatch.setattr(
        editor_module,
        "recommended_worker_count",
        lambda _member_count, _task_count: 2,
    )
    model = _two_story_model()
    window = EditorWindow(model)
    window.combination_definitions = {
        "C1": CombinationDefinition(
            "C1",
            "Positive wind",
            "LRFD",
            {"D": CombinationTerm(1.0), "WX": CombinationTerm(1.0)},
        ),
        "C2": CombinationDefinition(
            "C2",
            "Negative wind",
            "LRFD",
            {"D": CombinationTerm(1.0), "WX": CombinationTerm(1.0, -1)},
        ),
    }
    window.use_diaphragms_toggle.setChecked(False)
    try:
        window.start_solve()
        worker = window._worker
        assert worker is not None
        assert worker.wait(30_000)
        qapp.processEvents()

        assert set(window.combination_results) == {"C1", "C2"}
        window.results_panel.tabs.setCurrentWidget(
            window.results_panel.member_envelope_table
        )
        assert window.results_panel.member_envelope_model.rowCount() > 0
        window.results_panel.tabs.setCurrentWidget(
            window.results_panel.story_envelope_table
        )
        assert window.results_panel.story_envelope_model.rowCount() > 0
        assert all(
            combination.member_responses
            and combination.story_responses
            for combination in window.combination_results.values()
        )
        assert set(window._member_force_recovery_cache) == set(
            window.results_panel.results
        )
        for mode in ("Axial", "Shear", "Moment"):
            window.results_panel._select_result_mode(mode)
            assert window.viewer._force_overlay_label is not None
            assert mode.upper() in window.viewer._force_overlay_label.get_text()

        def unexpected_force_recovery(*_args, **_kwargs):
            pytest.fail("a cached diagram should not recover member forces again")

        monkeypatch.setattr(
            results_panel_module,
            "recover_selected_member_forces",
            unexpected_force_recovery,
        )
        for mode in ("Axial", "Shear", "Moment"):
            dialog = results_panel_module.ResultDiagramDialog(
                model,
                window.results_panel.results,
                case_id="D",
                mode=mode,
                member_force_diagram_cache=window._member_force_recovery_cache,
            )
            assert dialog.plot_canvas is not None
            dialog._clear_plot()
            dialog.close()

        class AcceptedCombinationDialog:
            def __init__(self, _solved_cases, _parent):
                self.definition = CombinationDefinition(
                    "C3",
                    "Dead plus live",
                    "Serviceability",
                    {"D": CombinationTerm(1.0), "L": CombinationTerm(1.0)},
                )

            def exec(self):
                return QDialog.DialogCode.Accepted

        monkeypatch.setattr(
            editor_module, "CombinationDialog", AcceptedCombinationDialog
        )
        window.add_combination()

        assert "C3" in window.combination_results
        assert window.combination_results["C3"].member_responses
        assert window.combination_results["C3"].story_responses
        assert "L" in window._member_response_cache
        window.results_panel.case_selector.setCurrentText("C3")
        window.results_panel.tabs.setCurrentWidget(
            window.results_panel.member_envelope_table
        )
        assert window.results_panel.member_envelope_model.rowCount() > 0
        window.results_panel.tabs.setCurrentWidget(
            window.results_panel.story_envelope_table
        )
        assert window.results_panel.story_envelope_model.rowCount() > 0
    finally:
        window.close()


def test_missing_story_geometry_warns_but_keeps_member_envelope() -> None:
    model = _two_story_model()
    model.diaphragms.clear()
    solver_result = solve(
        model,
        model.get_load_vectors(),
        use_diaphragms=False,
    )
    definition = CombinationDefinition(
        "C1",
        "Dead load",
        "Serviceability",
        {"D": CombinationTerm(1.0)},
    )

    preparation = prepare_combination_results(
        model,
        solver_result,
        {"C1": definition},
        {"D": "D"},
        disabled_diaphragm_floors=(),
    )

    assert preparation.results["C1"].member_responses
    assert not preparation.results["C1"].story_responses
    assert any(
        warning.startswith("Story envelope unavailable:")
        for warning in preparation.envelope_warnings
    )
