"""PySide6 selection, progress, and comparison panels for Skybridge Lab."""

import csv
import math
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSlider,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QPlainTextEdit,
)

from petronas_solver.core.model import StructuralModel
from petronas_solver.core.skybridge_lab import (
    BridgeDetection,
    ScenarioOutcome,
    StudyMetrics,
    StudyScenario,
    detect_bridge_members,
    run_study_scenario,
)
from petronas_solver.loads.combinations import CombinationDefinition


_SCENARIO_COLORS = {"A": "#d97706", "B": "#087e8b", "C": "#7656a8"}
_SCENARIO_LABELS = {"A": "No bridge", "B": "Pinned bridge", "C": "Rigid bridge"}
_SCENARIO_DESCRIPTIONS = {
    "A": "Selected bridge and strut members are removed.",
    "B": "At selected-member ends shared with tower members, local RY/RZ bending rotations are released; RX torsion remains connected.",
    "C": "At tower-connection ends, member end releases are cleared to form the rigid-reference scenario.",
}
_TOWER_COLORS = ("#8ea3b5", "#a9b5c0")
_STORY_TOLERANCE_M = 0.25
_TOWER_SHELL_SAMPLES = 28


def _scenario_display_name(scenario_id: str) -> str:
    return f"{scenario_id} - {_SCENARIO_LABELS[scenario_id]}"


def _member_segment(model: StructuralModel, member_id: int) -> np.ndarray:
    member = model.members[member_id]
    start = model.nodes[member.start]
    end = model.nodes[member.end]
    return np.asarray(
        ((start.x, start.y, start.z), (end.x, end.y, end.z)),
        dtype=float,
    )


class MemberSelectionDialog(QDialog):
    """Preview and confirm detected bridge/strut member IDs and elevations."""

    def __init__(
        self,
        model: StructuralModel,
        detection: BridgeDetection,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Skybridge Lab - Confirm members")
        self.resize(1060, 680)
        self.model = model
        self.detection = detection
        self.selected_member_ids = set(detection.member_ids)
        self.bridge_member_ids = set(detection.bridge_member_ids)
        self._refreshing = False

        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "Detected members are highlighted in orange. Confirm or adjust "
                "the member list and elevation window before running. The pinned "
                "case releases local RY/RZ bending moments while retaining RX torsion."
            )
        )
        content = QHBoxLayout()
        controls = QVBoxLayout()
        form = QFormLayout()
        min_z = min(node.z for node in model.nodes.values())
        max_z = max(node.z for node in model.nodes.values())
        self.elevation_min = QDoubleSpinBox()
        self.elevation_max = QDoubleSpinBox()
        for box in (self.elevation_min, self.elevation_max):
            box.setRange(min_z, max_z)
            box.setDecimals(3)
            box.setSuffix(" m")
        if detection.elevation_min_m is not None:
            self.elevation_min.setValue(
                max(min_z, detection.elevation_min_m)
            )
            self.elevation_max.setValue(
                min(max_z, detection.elevation_max_m or max_z)
            )
        form.addRow("Bridge elevation min:", self.elevation_min)
        form.addRow("Bridge elevation max:", self.elevation_max)
        controls.addLayout(form)
        self.update_button = QPushButton("Update from elevation range")
        self.update_button.clicked.connect(self._update_elevation_candidates)
        controls.addWidget(self.update_button)
        self.type_filter = QComboBox()
        self.type_filter.addItem("All detected member types")
        self.type_filter.addItems(
            sorted({model.members[item].member_type for item in self.selected_member_ids})
        )
        self.type_filter.currentTextChanged.connect(self._populate_member_table)
        controls.addWidget(QLabel("Member type filter:"))
        controls.addWidget(self.type_filter)
        self.member_table = QTableWidget(0, 3)
        self.member_table.setHorizontalHeaderLabels(("Use", "Member", "Type"))
        self.member_table.horizontalHeader().setStretchLastSection(True)
        self.member_table.itemChanged.connect(self._member_item_changed)
        controls.addWidget(self.member_table, 1)
        self.selection_summary = QLabel()
        controls.addWidget(self.selection_summary)
        content.addLayout(controls, 1)

        self.preview_figure = Figure(figsize=(6, 5))
        self.preview_canvas = FigureCanvasQTAgg(self.preview_figure)
        content.addWidget(self.preview_canvas, 2)
        layout.addLayout(content, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept_selection)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._populate_member_table()
        self._draw_preview()

    def _visible_ids(self) -> Tuple[int, ...]:
        member_type = self.type_filter.currentText()
        return tuple(
            sorted(
                member_id
                for member_id in self.detection.member_ids
                if member_type == "All detected member types"
                or self.model.members[member_id].member_type == member_type
            )
        )

    def _populate_member_table(self, _value: str = "") -> None:
        self._refreshing = True
        member_ids = self._visible_ids()
        self.member_table.setRowCount(len(member_ids))
        for row, member_id in enumerate(member_ids):
            check = QTableWidgetItem()
            check.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsSelectable
            )
            check.setCheckState(
                Qt.CheckState.Checked
                if member_id in self.selected_member_ids
                else Qt.CheckState.Unchecked
            )
            self.member_table.setItem(row, 0, check)
            self.member_table.setItem(row, 1, QTableWidgetItem(str(member_id)))
            self.member_table.setItem(
                row, 2, QTableWidgetItem(self.model.members[member_id].member_type)
            )
        self._refreshing = False
        self._update_summary()

    def _member_item_changed(self, item: QTableWidgetItem) -> None:
        if self._refreshing or item.column() != 0:
            return
        member_id = int(self.member_table.item(item.row(), 1).text())
        if item.checkState() == Qt.CheckState.Checked:
            self.selected_member_ids.add(member_id)
        else:
            self.selected_member_ids.discard(member_id)
        self._update_summary()
        self._draw_preview()

    def _update_elevation_candidates(self) -> None:
        low = self.elevation_min.value()
        high = self.elevation_max.value()
        if low > high:
            QMessageBox.warning(
                self, "Invalid elevation range", "Minimum elevation must not exceed maximum."
            )
            return
        keep = set(self.detection.bridge_member_ids)
        updated = detect_bridge_members(
            self.model,
            elevation_range_m=(low, high),
        )
        # Preserve manual edits for members that remain inside the new window.
        candidates = set(updated.member_ids)
        self.selected_member_ids = (
            (self.selected_member_ids & candidates)
            | (keep & candidates)
        )
        self.detection = updated
        self.bridge_member_ids = set(updated.bridge_member_ids)
        self._refreshing = True
        current_types = sorted(
            {self.model.members[item].member_type for item in updated.member_ids}
        )
        self.type_filter.blockSignals(True)
        selected_type = self.type_filter.currentText()
        self.type_filter.clear()
        self.type_filter.addItem("All detected member types")
        self.type_filter.addItems(current_types)
        if selected_type in current_types:
            self.type_filter.setCurrentText(selected_type)
        self.type_filter.blockSignals(False)
        self._refreshing = False
        self._populate_member_table()
        self._draw_preview()

    def _update_summary(self) -> None:
        self.selection_summary.setText(
            f"{len(self.selected_member_ids)} members selected "
            f"({len(self.selected_member_ids & self.bridge_member_ids)} BRIDGE_*; "
            f"{len(self.selected_member_ids - self.bridge_member_ids)} geometric struts)"
        )

    def _draw_preview(self) -> None:
        self.preview_figure.clear()
        axes = self.preview_figure.add_subplot(111, projection="3d")
        all_segments = [
            _member_segment(self.model, member_id)
            for member_id in sorted(self.model.members)
        ]
        candidate_ids = set(self.detection.member_ids)
        selected_ids = candidate_ids & self.selected_member_ids
        other_ids = candidate_ids - selected_ids
        if all_segments:
            axes.add_collection3d(
                Line3DCollection(all_segments, colors="#b8bec7", linewidths=0.35)
            )
        if other_ids:
            axes.add_collection3d(
                Line3DCollection(
                    [_member_segment(self.model, item) for item in sorted(other_ids)],
                    colors="#f0ad4e",
                    linewidths=1.0,
                )
            )
        if selected_ids:
            axes.add_collection3d(
                Line3DCollection(
                    [_member_segment(self.model, item) for item in sorted(selected_ids)],
                    colors="#d62828",
                    linewidths=1.8,
                )
            )
        _set_3d_bounds(axes, self.model)
        axes.set_title("Detected (orange) and selected (red)")
        self.preview_figure.tight_layout()
        self.preview_canvas.draw_idle()

    def _accept_selection(self) -> None:
        if not self.selected_member_ids:
            QMessageBox.warning(
                self, "No members selected", "Select at least one bridge or strut member."
            )
            return
        self.accept()


class SkybridgeStudyWorker(QThread):
    """Run the three independent scenario analyses without blocking Qt."""

    progress = Signal(int, str)
    completed = Signal(object, bool)

    def __init__(
        self,
        model: StructuralModel,
        scenarios: Sequence[StudyScenario],
        load_vector: np.ndarray,
        selected_member_ids: Iterable[int],
        bridge_member_ids: Iterable[int],
        *,
        use_diaphragms: bool,
        use_skybridge_diaphragms: bool,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.model = model
        self.scenarios = tuple(scenarios)
        self.load_vector = np.asarray(load_vector, dtype=float).copy()
        self.selected_member_ids = tuple(selected_member_ids)
        self.bridge_member_ids = tuple(bridge_member_ids)
        self.use_diaphragms = use_diaphragms
        self.use_skybridge_diaphragms = use_skybridge_diaphragms
        self._cancel_requested = False

    def cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:
        outcomes = []
        cancelled = False
        for index, scenario in enumerate(self.scenarios):
            if self._cancel_requested:
                cancelled = True
                break
            self.progress.emit(index * 33, f"Solving Scenario {scenario.scenario_id}: {scenario.label}...")
            outcome = run_study_scenario(
                scenario,
                self.load_vector,
                selected_member_ids=self.selected_member_ids,
                bridge_member_ids=self.bridge_member_ids,
                use_diaphragms=self.use_diaphragms,
                use_skybridge_diaphragms=self.use_skybridge_diaphragms,
            )
            outcomes.append(outcome)
        if self._cancel_requested:
            cancelled = True
        self.completed.emit(tuple(outcomes), cancelled)


class SkybridgeResultsDialog(QDialog):
    """Comparison table, plots, findings, details, and report export."""

    def __init__(
        self,
        model: StructuralModel,
        outcomes: Sequence[ScenarioOutcome],
        combination_name: str,
        selected_member_ids: Iterable[int],
        parent: Optional[QWidget] = None,
        *,
        cancelled: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Skybridge Lab - Scenario comparison")
        self.resize(1260, 860)
        self.model = model
        self.outcomes = tuple(outcomes)
        self.combination_name = combination_name
        self.selected_member_ids = tuple(sorted(set(selected_member_ids)))
        self.cancelled = cancelled
        self._shape_artists = {}
        self._shape_checkboxes = {}

        layout = QVBoxLayout(self)
        status = "Cancelled after completed scenarios." if cancelled else "Analysis completed."
        layout.addWidget(QLabel(f"{status} Load combination: {combination_name}"))
        scenario_guide = QLabel(
            "Scenarios: "
            + " ".join(
                f"{_scenario_display_name(scenario_id)} "
                f"({_SCENARIO_DESCRIPTIONS[scenario_id]})"
                for scenario_id in ("A", "B", "C")
            )
            + " Percent change is (A or B - C) / |C| x 100; C is the rigid-reference "
            "baseline. Positive means a larger value than C; N/A means the reference "
            "is zero, unavailable, or the metric is not meaningfully comparable."
        )
        scenario_guide.setWordWrap(True)
        layout.addWidget(scenario_guide)
        self.tabs = QTabWidget()
        self.table = self._build_metrics_table()
        self.tabs.addTab(self.table, "Metrics")
        self.chart_figure = self._build_chart_figure()
        self.chart_canvas = FigureCanvasQTAgg(self.chart_figure)
        self.tabs.addTab(self.chart_canvas, "Bar charts")
        self.drift_figure = self._build_drift_figure()
        self.drift_canvas = FigureCanvasQTAgg(self.drift_figure)
        self.tabs.addTab(self.drift_canvas, "Drift vs height")
        self.shape_widget = self._build_shape_widget()
        self.tabs.addTab(self.shape_widget, "Deflected shapes")
        layout.addWidget(self.tabs, 1)

        self.findings = QPlainTextEdit()
        self.findings.setReadOnly(True)
        self.findings.setMaximumHeight(110)
        self.findings.setPlainText(self._findings_text())
        layout.addWidget(QLabel("Findings"))
        layout.addWidget(self.findings)

        actions = QHBoxLayout()
        details = QPushButton("Show details")
        details.clicked.connect(self._show_details)
        export = QPushButton("Export to report")
        export.clicked.connect(self._export_report)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        actions.addWidget(details)
        actions.addWidget(export)
        actions.addStretch(1)
        actions.addWidget(close)
        layout.addLayout(actions)

    def _outcome_map(self) -> Mapping[str, ScenarioOutcome]:
        return {outcome.scenario.scenario_id: outcome for outcome in self.outcomes}

    def _metric_rows(self):
        labels = []
        for tower in ("Tower A", "Tower B"):
            labels.extend(
                (
                    (
                        f"{tower} roof displacement - global X",
                        "mm",
                        lambda m, t=tower: 1000.0 * m.roof_displacement_m[t][0],
                        f"Maximum absolute global X displacement among nodes at the {tower} roof.",
                    ),
                    (
                        f"{tower} roof displacement - global Y",
                        "mm",
                        lambda m, t=tower: 1000.0 * m.roof_displacement_m[t][1],
                        f"Maximum absolute global Y displacement among nodes at the {tower} roof.",
                    ),
                )
            )
        labels.extend(
            (
                (
                    "Maximum overall translation magnitude",
                    "mm",
                    lambda m: 1000.0 * m.max_overall_displacement_m,
                    "Largest 3D translation magnitude among connected structural nodes.",
                ),
                (
                    "Maximum resultant inter-story drift",
                    "%",
                    lambda m: 100.0 * m.max_drift_ratio,
                    "Largest resultant difference in mean tower displacement between adjacent levels, divided by story height.",
                ),
                (
                    "Drift governing elevation",
                    "m",
                    lambda m: m.max_drift_level_m,
                    "Elevation where the largest resultant inter-story drift occurs.",
                ),
            )
        )
        for tower in ("Tower A", "Tower B", "Total"):
            labels.extend(
                (
                    (
                        f"{tower} base shear - global X",
                        "kN",
                        lambda m, t=tower: m.base_reactions[t].shear_x_n / 1000.0,
                        f"Sum of the global X support-reaction components at the {tower} base.",
                    ),
                    (
                        f"{tower} base shear - global Y",
                        "kN",
                        lambda m, t=tower: m.base_reactions[t].shear_y_n / 1000.0,
                        f"Sum of the global Y support-reaction components at the {tower} base.",
                    ),
                    (
                        f"{tower} base overturning moment - global X",
                        "kN*m",
                        lambda m, t=tower: m.base_reactions[t].moment_x_n_m / 1000.0,
                        f"Base reaction moment about the global X axis at the {tower} base, including support-force moment arms.",
                    ),
                    (
                        f"{tower} base overturning moment - global Y",
                        "kN*m",
                        lambda m, t=tower: m.base_reactions[t].moment_y_n_m / 1000.0,
                        f"Base reaction moment about the global Y axis at the {tower} base, including support-force moment arms.",
                    ),
                )
            )
        for category in ("bridge", "strut"):
            for quantity, unit in (("axial", "kN"), ("shear", "kN"), ("moment", "kN*m")):
                def peak_force(m, c=category, q=quantity):
                    forces = m.peak_bridge_forces if c == "bridge" else m.peak_strut_forces
                    value = forces.get(q)
                    return None if value is None else value / 1000.0

                labels.append(
                    (
                        f"Peak selected {category} {quantity}",
                        unit,
                        peak_force,
                        "Largest absolute sampled end-force/extrema value over the selected members. Shear includes local Y/Z; moment includes torsion and local Y/Z bending.",
                    )
                )
        labels.extend(
            (
                (
                    "Maximum tower member moment",
                    "kN*m",
                    lambda m: m.max_tower_moment_n_m / 1000.0,
                    "Largest absolute moment among non-selected tower members, including torsion and local bending components.",
                ),
                (
                    "Maximum support reaction magnitude",
                    "kN",
                    lambda m: m.max_support_reaction_n / 1000.0,
                    "Largest resultant force vector at a single base-support node.",
                ),
                (
                    "Scenario solve and recovery time",
                    "s",
                    lambda m: m.solve_time_s,
                    "Elapsed time for solving the scenario and recovering its reported results.",
                ),
                (
                    "Global equilibrium force residual",
                    "kN",
                    lambda m: m.equilibrium_force_residual_n / 1000.0,
                    "Norm of the global force-balance residual; interpret relative to the applied forces.",
                ),
                (
                    "Global equilibrium moment residual",
                    "kN*m",
                    lambda m: m.equilibrium_moment_residual_n_m / 1000.0,
                    "Norm of the global moment-balance residual; interpret relative to the applied moments.",
                ),
            )
        )
        return labels

    def _metric_comparison_rows(self):
        outcome_map = self._outcome_map()
        rows = []
        for label, unit, getter, description in self._metric_rows():
            values = {}
            for scenario_id in ("A", "B", "C"):
                outcome = outcome_map.get(scenario_id)
                if outcome is None:
                    continue
                if outcome.metrics is None:
                    if label == "Scenario solve and recovery time":
                        values[scenario_id] = outcome.solve_time_s
                else:
                    values[scenario_id] = getter(outcome.metrics)
            changes = {}
            reference = values.get("C")
            for scenario_id in ("A", "B"):
                current = values.get(scenario_id)
                if (
                    label == "Drift governing elevation"
                    or not isinstance(current, (int, float))
                    or not isinstance(reference, (int, float))
                    or abs(reference) <= 1e-15
                ):
                    changes[scenario_id] = None
                else:
                    changes[scenario_id] = 100.0 * (current - reference) / abs(reference)
            rows.append(
                {
                    "metric": label,
                    "unit": unit,
                    "description": description,
                    "values": values,
                    "changes": changes,
                }
            )
        return rows

    def _build_metrics_table(self) -> QTableWidget:
        rows = self._metric_comparison_rows()
        table = QTableWidget(len(rows), 8)
        table.setHorizontalHeaderLabels(
            (
                "Metric",
                "Unit",
                _scenario_display_name("A"),
                "No bridge vs rigid (%)",
                _scenario_display_name("B"),
                "Pinned vs rigid (%)",
                _scenario_display_name("C"),
                "Status",
            )
        )
        table.horizontalHeaderItem(3).setToolTip(
            "(Scenario A value - Scenario C value) / |Scenario C value| x 100."
        )
        table.horizontalHeaderItem(5).setToolTip(
            "(Scenario B value - Scenario C value) / |Scenario C value| x 100."
        )
        outcome_map = self._outcome_map()
        for row_index, row in enumerate(rows):
            label = row["metric"]
            unit = row["unit"]
            table.setItem(row_index, 0, QTableWidgetItem(label))
            table.item(row_index, 0).setToolTip(row["description"])
            table.setItem(row_index, 1, QTableWidgetItem(unit))
            for scenario_id in ("A", "B", "C"):
                value = row["values"].get(scenario_id)
                value_text = "N/A" if value is None else f"{value:.6g}"
                column = {"A": 2, "B": 4, "C": 6}[scenario_id]
                table.setItem(row_index, column, QTableWidgetItem(value_text))
            for scenario_id, column in (("A", 3), ("B", 5)):
                change_value = row["changes"][scenario_id]
                change = "N/A" if change_value is None else f"{change_value:+.2f}%"
                table.setItem(row_index, column, QTableWidgetItem(change))
            status = []
            for scenario_id in ("A", "B", "C"):
                outcome = outcome_map.get(scenario_id)
                if outcome is None:
                    status.append(f"{_scenario_display_name(scenario_id)}: not run")
                elif outcome.error:
                    status.append(f"{_scenario_display_name(scenario_id)}: unstable/error")
            table.setItem(row_index, 7, QTableWidgetItem("; ".join(status)))
        table.setSortingEnabled(False)
        table.horizontalHeader().setStretchLastSection(True)
        table.resizeColumnsToContents()
        return table

    def _build_chart_figure(self) -> Figure:
        figure = Figure(figsize=(12, 11))
        axes = figure.subplots(3, 2)
        outcomes = self._outcome_map()
        valid = {
            key: value.metrics
            for key, value in outcomes.items()
            if value.metrics is not None
        }
        ids = ("A", "B", "C")
        colors = [_SCENARIO_COLORS[item] for item in ids]

        roof_labels = (
            "Tower A - global X",
            "Tower A - global Y",
            "Tower B - global X",
            "Tower B - global Y",
        )
        roof_data = []
        for scenario_id in ids:
            metric = valid.get(scenario_id)
            roof_data.append(
                [
                    1000.0 * metric.roof_displacement_m[tower][axis]
                    if metric else 0.0
                    for tower, axis in (
                        ("Tower A", 0), ("Tower A", 1),
                        ("Tower B", 0), ("Tower B", 1),
                    )
                ]
            )
        _grouped_bars(axes[0, 0], roof_labels, ids, roof_data, colors, "Roof displacement (mm)")

        drift_data = [
            [100.0 * valid[item].max_drift_ratio if item in valid else 0.0]
            for item in ids
        ]
        _grouped_bars(
            axes[0, 1],
            ("Maximum resultant drift (%)",),
            ids,
            drift_data,
            colors,
            "Maximum resultant inter-story drift (%)",
        )

        force_labels = ("Bridge axial", "Bridge shear", "Strut axial", "Strut shear")
        force_data = []
        moment_data = []
        for scenario_id in ids:
            metric = valid.get(scenario_id)
            force_data.append(
                [
                    (metric.peak_bridge_forces.get("axial") or 0.0) / 1000.0 if metric else 0.0,
                    (metric.peak_bridge_forces.get("shear") or 0.0) / 1000.0 if metric else 0.0,
                    (metric.peak_strut_forces.get("axial") or 0.0) / 1000.0 if metric else 0.0,
                    (metric.peak_strut_forces.get("shear") or 0.0) / 1000.0 if metric else 0.0,
                ]
            )
            moment_data.append(
                [
                    (metric.peak_bridge_forces.get("moment") or 0.0) / 1000.0 if metric else 0.0,
                    (metric.peak_strut_forces.get("moment") or 0.0) / 1000.0 if metric else 0.0,
                ]
            )
        _grouped_bars(axes[1, 0], force_labels, ids, force_data, colors, "Peak bridge/strut axial and shear (kN)")
        _grouped_bars(
            axes[1, 1],
            ("Bridge moment", "Strut moment"),
            ids,
            moment_data,
            colors,
            "Peak bridge/strut moment (kN*m)",
        )

        reaction_data = []
        for scenario_id in ids:
            metric = valid.get(scenario_id)
            total = metric.base_reactions["Total"] if metric else None
            reaction_data.append(
                [
                    math.hypot(total.shear_x_n, total.shear_y_n) / 1000.0 if total else 0.0,
                    math.hypot(total.moment_x_n_m, total.moment_y_n_m) / 1e6 if total else 0.0,
                ]
            )
        _grouped_bars(
            axes[2, 0],
            ("Base shear (kN)",),
            ids,
            [[row[0]] for row in reaction_data],
            colors,
            "Total base shear",
        )
        _grouped_bars(
            axes[2, 1],
            ("Overturning (MN*m)",),
            ids,
            [[row[1]] for row in reaction_data],
            colors,
            "Total base overturning moment",
        )
        figure.tight_layout()
        return figure

    def _build_drift_figure(self) -> Figure:
        figure = Figure(figsize=(8, 6))
        axes = figure.add_subplot(111)
        for scenario_id, outcome in self._outcome_map().items():
            if outcome.metrics is None:
                continue
            levels: Dict[float, float] = {}
            for profile in outcome.metrics.drift_profile.values():
                for point in profile:
                    levels[point.elevation_m] = max(
                        levels.get(point.elevation_m, 0.0),
                        point.resultant_drift,
                    )
            elevations = sorted(levels)
            axes.plot(
                [100.0 * levels[value] for value in elevations],
                elevations,
                marker=".",
                color=_SCENARIO_COLORS[scenario_id],
                label=_scenario_display_name(scenario_id),
            )
        axes.set_xlabel("Resultant inter-story drift (%)")
        axes.set_ylabel("Elevation (m)")
        axes.set_title("Drift vs height")
        axes.grid(True, alpha=0.25)
        axes.legend()
        figure.tight_layout()
        return figure

    def _build_shape_widget(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        controls = QHBoxLayout()
        self.shape_checks = {}
        for scenario_id in ("A", "B", "C"):
            checkbox = QCheckBox(_scenario_display_name(scenario_id))
            checkbox.setChecked(True)
            checkbox.setStyleSheet(f"color: {_SCENARIO_COLORS[scenario_id]};")
            checkbox.toggled.connect(self._draw_shape_overlay)
            self.shape_checks[scenario_id] = checkbox
            controls.addWidget(checkbox)
        controls.addWidget(QLabel("Camera:"))
        self.shape_view_combo = QComboBox()
        self.shape_view_combo.addItems(("Bridge focus", "Full towers"))
        self.shape_view_combo.currentTextChanged.connect(self._draw_shape_overlay)
        controls.addWidget(self.shape_view_combo)
        controls.addStretch(1)
        controls.addWidget(QLabel("Exaggeration:"))
        self.shape_scale = QSlider(Qt.Orientation.Horizontal)
        self.shape_scale.setRange(1, 100)
        self.shape_scale.setValue(10)
        self.shape_scale.valueChanged.connect(self._draw_shape_overlay)
        controls.addWidget(self.shape_scale, 1)
        layout.addLayout(controls)
        layout.addWidget(
            QLabel(
                "Tower shells are simplified, undeformed context; colored members "
                "show the selected bridge/struts at the chosen displacement scale."
            )
        )
        self.shape_figure = Figure(figsize=(8, 6))
        self.shape_canvas = FigureCanvasQTAgg(self.shape_figure)
        layout.addWidget(self.shape_canvas, 1)
        self._draw_shape_overlay()
        return widget

    def _draw_shape_overlay(self, _value=None) -> None:
        self.shape_figure.clear()
        axes = self.shape_figure.add_subplot(111, projection="3d")
        node_positions = {node_id: index for index, node_id in enumerate(sorted(self.model.nodes))}
        scale = self.shape_scale.value() / 10.0
        shells = _tower_shell_sections(self.model, self.selected_member_ids)
        for tower_index, (tower_name, sections) in enumerate(shells.items()):
            faces = _tower_shell_faces(sections)
            if faces:
                shell = Poly3DCollection(
                    faces,
                    facecolors=_TOWER_COLORS[tower_index],
                    edgecolors="#dce4eb",
                    linewidths=0.12,
                    alpha=0.22,
                    zorder=1,
                )
                axes.add_collection3d(shell)
                self._label_tower(axes, tower_name, sections, tower_index)

        ghost_segments = [
            _member_segment(self.model, member_id)
            for member_id in self.selected_member_ids
            if member_id in self.model.members
        ]
        if ghost_segments:
            axes.add_collection3d(
                Line3DCollection(
                    ghost_segments,
                    colors="#56616b",
                    linewidths=0.8,
                    linestyles="dotted",
                    alpha=0.65,
                    zorder=2,
                )
            )

        for scenario_id, outcome in self._outcome_map().items():
            if (
                outcome.result is None
                or not self.shape_checks[scenario_id].isChecked()
            ):
                continue
            case = outcome.result.load_cases[outcome.scenario.label]
            bridge_segments = []
            strut_segments = []
            for member_id in self.selected_member_ids:
                member = outcome.scenario.model.members.get(member_id)
                if member is None:
                    continue
                values = []
                for node_id in (member.start, member.end):
                    node = self.model.nodes[node_id]
                    position = node_positions[node_id]
                    offset = case.displacements[6 * position : 6 * position + 3]
                    deformed = (
                        np.asarray((node.x, node.y, node.z), dtype=float) + scale * offset
                    )
                    values.append(deformed)
                target = (
                    bridge_segments
                    if member.member_type.startswith("BRIDGE_")
                    else strut_segments
                )
                target.append(values)
            if bridge_segments:
                axes.add_collection3d(
                    Line3DCollection(
                        bridge_segments,
                        colors=_SCENARIO_COLORS[scenario_id],
                        linewidths=2.5,
                        alpha=0.95,
                        zorder=5,
                    )
                )
            if strut_segments:
                axes.add_collection3d(
                    Line3DCollection(
                        strut_segments,
                        colors=_SCENARIO_COLORS[scenario_id],
                        linewidths=2.2,
                        linestyles="dashed",
                        alpha=0.95,
                        zorder=6,
                    )
                )

        if self.shape_view_combo.currentText() == "Bridge focus":
            limits = _bridge_focus_limits(
                self.model,
                self.selected_member_ids,
                shells,
            )
            if limits is not None:
                for setter, values in zip(
                    (axes.set_xlim, axes.set_ylim, axes.set_zlim), limits
                ):
                    setter(*values)
                axes.text2D(
                    0.02,
                    0.02,
                    "Bridge-focused view: members outside this camera window may be clipped.",
                    transform=axes.transAxes,
                    fontsize=8,
                    color="#52606d",
                )
        else:
            _set_3d_bounds(axes, self.model)
        _set_3d_aspect(axes)
        axes.set_xlabel("X (m)")
        axes.set_ylabel("Y (m)")
        axes.set_zlabel("Elevation (m)")
        axes.set_title(f"Bridge and strut response, scale x{scale:.1f}")
        axes.legend(
            handles=_shape_legend_handles(
                self._outcome_map(),
                self.shape_checks,
                self.selected_member_ids,
            ),
            loc="upper left",
            fontsize=8,
            framealpha=0.9,
        )
        self.shape_figure.tight_layout()
        self.shape_canvas.draw_idle()

    def _label_tower(self, axes, tower_name, sections, tower_index) -> None:
        focus_z = _selected_member_mid_elevation(self.model, self.selected_member_ids)
        level, outline = min(
            sections,
            key=lambda item: abs(item[0] - focus_z),
        )
        center = np.mean(outline, axis=0)
        axes.text(
            float(center[0]),
            float(center[1]),
            float(level),
            tower_name.upper(),
            color=_TOWER_COLORS[tower_index],
            fontsize=8,
            ha="center",
            va="center",
            zorder=4,
        )

    def _findings_text(self) -> str:
        outcomes = self._outcome_map()
        metrics = {
            key: value.metrics for key, value in outcomes.items()
            if value.metrics is not None
        }
        messages = [
            f"Load combination: {self.combination_name}. Scenario C - Rigid bridge is the reference.",
            "Comparison percentages use (A or B - C) / |C| x 100. Positive values are numerically larger than the reference; lower displacement or drift is generally preferable. Base-reaction component signs indicate global-axis direction, and force/moment values are demands rather than capacity checks.",
        ]
        for key, outcome in outcomes.items():
            if outcome.error:
                messages.append(
                    f"{_scenario_display_name(key)} was unstable: {outcome.error}"
                )
        if "A" in metrics and "B" in metrics and "C" in metrics:
            no_bridge = _roof_resultant(metrics["A"])
            pinned = _roof_resultant(metrics["B"])
            rigid = _roof_resultant(metrics["C"])
            if no_bridge > 1e-15:
                reduction = 100.0 * (no_bridge - rigid) / no_bridge
                if abs(reduction) < 2.0:
                    messages.append(
                        f"Scenario C - Rigid bridge changes the maximum tower-roof "
                        f"horizontal displacement by only {reduction:+.1f}% relative "
                        "to Scenario A - No bridge; the global stiffness effect is "
                        "small for this load combination."
                    )
                else:
                    messages.append(
                        f"Scenario C - Rigid bridge changes maximum tower-roof "
                        f"horizontal displacement by {reduction:+.1f}% relative to "
                        "Scenario A - No bridge "
                        f"({ 'reduces' if reduction > 0 else 'increases' } displacement)."
                    )
                benefit = no_bridge - rigid
                if abs(benefit) > 1e-15:
                    retained = 100.0 * (no_bridge - pinned) / benefit
                    messages.append(
                        f"Scenario B - Pinned bridge retains {retained:.1f}% of "
                        "Scenario C - Rigid bridge's roof-displacement benefit."
                    )
            rigid_moment = max(
                metrics["C"].peak_bridge_forces.get("moment") or 0.0,
                metrics["C"].peak_strut_forces.get("moment") or 0.0,
            )
            pinned_moment = max(
                metrics["B"].peak_bridge_forces.get("moment") or 0.0,
                metrics["B"].peak_strut_forces.get("moment") or 0.0,
            )
            if pinned_moment > 1e-12:
                ratio = rigid_moment / pinned_moment
                messages.append(
                    f"Peak selected bridge/strut moment is {rigid_moment / 1000.0:.3g} "
                    f"kN*m for Scenario C - Rigid bridge, or {ratio:.3g} times "
                    "Scenario B - Pinned bridge."
                )
            elif rigid_moment <= 1e-12:
                messages.append(
                    "Selected bridge and strut moments are negligible in both "
                    "Scenario B - Pinned bridge and Scenario C - Rigid bridge."
                )
            if metrics["B"].equilibrium_force_residual_n > 1e-4:
                messages.append(
                    "Scenario B - Pinned bridge has a non-negligible equilibrium "
                    "force residual; inspect the residual before interpreting its response."
                )
        if not metrics:
            messages.append(
                "No stable scenario results are available. Review member selection, "
                "loads, supports, and the reported stability errors."
            )
        return "\n".join(messages)

    def _show_details(self) -> None:
        lines = [
            f"Load combination: {self.combination_name}",
            "A - No bridge: selected bridge/strut members are removed.",
            "B - Pinned bridge: at selected-member ends shared with tower members, local RY/RZ bending rotations are released; local RX torsion remains connected.",
            "C - Rigid bridge: at tower-connection ends, member end releases are cleared to form the reference scenario.",
            "Percent change is (A or B - C) / |C| x 100. Positive means larger than the reference; N/A indicates an unavailable/zero reference or a metric that is not meaningfully comparable.",
            f"Selected bridge/strut members: {', '.join(map(str, self.selected_member_ids))}",
            "",
        ]
        for outcome in self.outcomes:
            scenario = outcome.scenario
            lines.extend(
                (
                    f"Scenario {_scenario_display_name(scenario.scenario_id)}",
                    f"  Removed members: {', '.join(map(str, scenario.removed_member_ids)) or 'none'}",
                    f"  Released member ends (member ID, start=0/end=1): "
                    f"{', '.join(f'{member}:{end}' for member, end in scenario.released_ends) or 'none'}",
                    f"  Isolated bridge-only nodes: {', '.join(map(str, scenario.isolated_node_ids)) or 'none'}",
                    "  Loads at isolated nodes are omitted; loads at shared tower nodes remain.",
                    f"  Result: {outcome.error or 'stable'}",
                    "",
                )
            )
        dialog = QDialog(self)
        dialog.setWindowTitle("Skybridge Lab - Analysis details")
        dialog.resize(780, 560)
        layout = QVBoxLayout(dialog)
        details = QPlainTextEdit()
        details.setReadOnly(True)
        details.setPlainText("\n".join(lines))
        layout.addWidget(details, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        buttons.accepted.connect(dialog.accept)
        layout.addWidget(buttons)
        dialog.exec()

    def _export_report(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self, "Export Skybridge Lab report files"
        )
        if not directory:
            return
        destination = Path(directory)
        chart_paths = (
            destination / "skybridge_charts.png",
            destination / "skybridge_drift.png",
            destination / "skybridge_deflected_shapes.png",
        )
        try:
            self._write_metrics_csv(destination / "skybridge_metrics.csv")
            self._write_findings_csv(destination / "skybridge_findings.csv")
            (destination / "skybridge_findings.txt").write_text(
                self.findings.toPlainText(), encoding="utf-8"
            )
            self.chart_figure.savefig(destination / "skybridge_charts.png", dpi=180)
            self.drift_figure.savefig(destination / "skybridge_drift.png", dpi=180)
            self.shape_figure.savefig(destination / "skybridge_deflected_shapes.png", dpi=180)
            self._write_details_csv(destination / "skybridge_details.csv")
            from petronas_solver.outputs.calc_report_pdf import (
                CalculationReportRun,
                generate_calculation_report,
            )

            generate_calculation_report(
                self.model,
                destination / "skybridge_calculation_report.pdf",
                CalculationReportRun(
                    warnings=(
                        "Skybridge Lab is a linear-elastic comparison study, not a design certification.",
                    ),
                    skybridge_study={
                        "combination_name": self.combination_name,
                        "findings": self.findings.toPlainText(),
                        "outcomes": self.outcomes,
                        "metric_rows": self._metric_comparison_rows(),
                        "chart_paths": chart_paths,
                    },
                ),
            )
        except (OSError, TypeError, ValueError) as error:
            QMessageBox.critical(self, "Export failed", str(error))
            return
        QMessageBox.information(
            self,
            "Skybridge report exported",
            f"Report table, charts, findings, and scenario details were saved to:\n{destination}",
        )

    def _write_metrics_csv(self, path: Path) -> None:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                (
                    "metric",
                    "meaning",
                    "unit",
                    "A - No bridge",
                    "No bridge vs rigid (%)",
                    "B - Pinned bridge",
                    "Pinned vs rigid (%)",
                    "C - Rigid bridge",
                )
            )
            for row in self._metric_comparison_rows():
                writer.writerow(
                    (
                        row["metric"],
                        row["description"],
                        row["unit"],
                        row["values"].get("A", ""),
                        row["changes"]["A"] if row["changes"]["A"] is not None else "",
                        row["values"].get("B", ""),
                        row["changes"]["B"] if row["changes"]["B"] is not None else "",
                        row["values"].get("C", ""),
                    )
                )

    def _write_findings_csv(self, path: Path) -> None:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("finding",))
            writer.writerows((line,) for line in self.findings.toPlainText().splitlines())

    def _write_details_csv(self, path: Path) -> None:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("scenario_id", "scenario_label", "detail", "value"))
            for outcome in self.outcomes:
                scenario = outcome.scenario
                for detail, value in (
                    ("removed_member_ids", " ".join(map(str, scenario.removed_member_ids))),
                    ("released_member_ends", " ".join(f"{member}:{end}" for member, end in scenario.released_ends)),
                    ("isolated_node_ids", " ".join(map(str, scenario.isolated_node_ids))),
                    ("status", outcome.error or "Stable"),
                ):
                    writer.writerow(
                        (
                            scenario.scenario_id,
                            scenario.label,
                            detail,
                            value,
                        )
                    )


def _roof_resultant(metrics: StudyMetrics) -> float:
    return max(
        math.hypot(*metrics.roof_displacement_m[tower])
        for tower in ("Tower A", "Tower B")
    )


def _selected_member_mid_elevation(
    model: StructuralModel, member_ids: Iterable[int]
) -> float:
    elevations = [
        0.5 * (model.nodes[model.members[member_id].start].z
               + model.nodes[model.members[member_id].end].z)
        for member_id in member_ids
        if member_id in model.members
    ]
    return float(np.mean(elevations)) if elevations else 0.5 * max(
        node.z for node in model.nodes.values()
    )


def _resample_outline(points: np.ndarray, sample_count: int) -> np.ndarray:
    """Resample a convex floor outline evenly so neighboring floors loft cleanly."""
    center = np.mean(points, axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    outline = points[np.argsort(angles)]
    closed = np.vstack((outline, outline[0]))
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    perimeter = float(np.sum(lengths))
    if perimeter <= 1e-9:
        return np.repeat(outline[:1], sample_count, axis=0)
    distances = np.concatenate(([0.0], np.cumsum(lengths)))
    samples = np.linspace(0.0, perimeter, sample_count, endpoint=False)
    x = np.interp(samples, distances, closed[:, 0])
    y = np.interp(samples, distances, closed[:, 1])
    return np.column_stack((x, y))


def _tower_shell_sections(
    model: StructuralModel,
    selected_member_ids: Iterable[int],
) -> Dict[str, Tuple[Tuple[float, np.ndarray], ...]]:
    """Build simplified floor-by-floor tower outlines from the frame geometry."""
    selected = set(selected_member_ids)
    tower_nodes = {
        node_id
        for member in model.members.values()
        if member.id not in selected
        and not member.member_type.startswith("BRIDGE_")
        for node_id in (member.start, member.end)
    }
    if not tower_nodes:
        return {}
    x_values = [model.nodes[node_id].x for node_id in tower_nodes]
    split_x = 0.5 * (min(x_values) + max(x_values))
    result: Dict[str, Tuple[Tuple[float, np.ndarray], ...]] = {}
    for tower_name, belongs in (
        ("Tower A", lambda node: node.x < split_x),
        ("Tower B", lambda node: node.x >= split_x),
    ):
        ids = sorted(
            (node_id for node_id in tower_nodes if belongs(model.nodes[node_id])),
            key=lambda node_id: model.nodes[node_id].z,
        )
        level_groups = []
        for node_id in ids:
            node = model.nodes[node_id]
            if (
                not level_groups
                or abs(node.z - level_groups[-1][0]) > _STORY_TOLERANCE_M
            ):
                level_groups.append([node.z, [node_id]])
            else:
                level_groups[-1][1].append(node_id)
        sections = []
        for elevation, level_node_ids in level_groups:
            points = np.unique(
                np.asarray(
                    [
                        (model.nodes[node_id].x, model.nodes[node_id].y)
                        for node_id in level_node_ids
                    ],
                    dtype=float,
                ),
                axis=0,
            )
            if len(points) < 3:
                continue
            try:
                hull = ConvexHull(points)
            except QhullError:
                continue
            sections.append(
                (
                    float(elevation),
                    _resample_outline(points[hull.vertices], _TOWER_SHELL_SAMPLES),
                )
            )
        if len(sections) >= 2:
            result[tower_name] = tuple(sections)
    return result


def _tower_shell_faces(
    sections: Sequence[Tuple[float, np.ndarray]],
) -> Tuple[Tuple[Tuple[float, float, float], ...], ...]:
    """Loft adjacent floor outlines into translucent tower-shell faces."""
    faces = []
    for (lower_z, lower), (upper_z, upper) in zip(sections, sections[1:]):
        count = min(len(lower), len(upper))
        for index in range(count):
            next_index = (index + 1) % count
            faces.append(
                (
                    (float(lower[index, 0]), float(lower[index, 1]), lower_z),
                    (float(lower[next_index, 0]), float(lower[next_index, 1]), lower_z),
                    (float(upper[next_index, 0]), float(upper[next_index, 1]), upper_z),
                    (float(upper[index, 0]), float(upper[index, 1]), upper_z),
                )
            )
    return tuple(faces)


def _bridge_focus_limits(
    model: StructuralModel,
    selected_member_ids: Iterable[int],
    shells: Mapping[str, Sequence[Tuple[float, np.ndarray]]],
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]]:
    """Return a camera window around the bridge and its tower connection levels."""
    selected_points = [
        point
        for member_id in selected_member_ids
        if member_id in model.members
        for point in _member_segment(model, member_id)
    ]
    if not selected_points:
        return None
    selected = np.asarray(selected_points, dtype=float)
    model_nodes = tuple(model.nodes.values())
    model_min_z = min(node.z for node in model_nodes)
    model_max_z = max(node.z for node in model_nodes)
    bridge_low = float(np.min(selected[:, 2]))
    bridge_high = float(np.max(selected[:, 2]))
    vertical_margin = max(6.0, 0.025 * (model_max_z - model_min_z))
    z_low = max(model_min_z, bridge_low - vertical_margin)
    z_high = min(model_max_z, bridge_high + vertical_margin)

    context_points = [point[:2] for point in selected]
    for sections in shells.values():
        nearby = [
            outline
            for elevation, outline in sections
            if z_low - _STORY_TOLERANCE_M <= elevation <= z_high + _STORY_TOLERANCE_M
        ]
        if not nearby and sections:
            nearest = sorted(
                sections,
                key=lambda item: min(abs(item[0] - z_low), abs(item[0] - z_high)),
            )[:2]
            nearby = [outline for _, outline in nearest]
        context_points.extend(point for outline in nearby for point in outline)
    plan = np.asarray(context_points, dtype=float)
    xy_bounds = []
    for axis in (0, 1):
        lower = float(np.min(plan[:, axis]))
        upper = float(np.max(plan[:, axis]))
        margin = max(3.0, 0.08 * (upper - lower))
        xy_bounds.append((lower - margin, upper + margin))
    return xy_bounds[0], xy_bounds[1], (z_low, z_high)


def _set_3d_aspect(axes) -> None:
    spans = [
        max(axes.get_xlim3d()[1] - axes.get_xlim3d()[0], 1.0),
        max(axes.get_ylim3d()[1] - axes.get_ylim3d()[0], 1.0),
        max(axes.get_zlim3d()[1] - axes.get_zlim3d()[0], 1.0),
    ]
    axes.set_box_aspect(spans)


def _shape_legend_handles(
    outcomes: Mapping[str, ScenarioOutcome],
    checkboxes: Mapping[str, QCheckBox],
    selected_member_ids: Iterable[int],
):
    handles = [
        Patch(
            facecolor=_TOWER_COLORS[0],
            edgecolor="#dce4eb",
            alpha=0.35,
            label="Tower A envelope",
        ),
        Patch(
            facecolor=_TOWER_COLORS[1],
            edgecolor="#dce4eb",
            alpha=0.35,
            label="Tower B envelope",
        ),
    ]
    if tuple(selected_member_ids):
        handles.append(
            Line2D(
                [0],
                [0],
                color="#56616b",
                linestyle="dotted",
                linewidth=1.2,
                label="Undeformed bridge/strut location",
            )
        )
    for scenario_id, outcome in outcomes.items():
        if (
            outcome.result is None
            or scenario_id not in checkboxes
            or not checkboxes[scenario_id].isChecked()
        ):
            continue
        handles.append(
            Line2D(
                [0],
                [0],
                color=_SCENARIO_COLORS[scenario_id],
                linewidth=2.5,
                label=f"{_scenario_display_name(scenario_id)} (deflected)",
            )
        )
    return handles


def _grouped_bars(axes, labels, scenario_ids, values, colors, title) -> None:
    category_count = len(labels)
    width = 0.8 / max(len(scenario_ids), 1)
    positions = np.arange(category_count)
    for index, scenario_id in enumerate(scenario_ids):
        offset = (index - (len(scenario_ids) - 1) / 2.0) * width
        axes.bar(
            positions + offset,
            values[index],
            width,
            color=colors[index],
            label=_scenario_display_name(scenario_id),
        )
    axes.set_xticks(positions)
    axes.set_xticklabels(labels, rotation=20, ha="right")
    axes.set_title(title)
    axes.grid(axis="y", alpha=0.2)
    axes.legend(fontsize=8)


def _set_3d_bounds(axes, model: StructuralModel) -> None:
    nodes = tuple(model.nodes.values())
    if not nodes:
        return
    bounds = (
        (min(node.x for node in nodes), max(node.x for node in nodes)),
        (min(node.y for node in nodes), max(node.y for node in nodes)),
        (min(node.z for node in nodes), max(node.z for node in nodes)),
    )
    spans = [max(high - low, 1.0) for low, high in bounds]
    for setter, (low, high), span in zip(
        (axes.set_xlim, axes.set_ylim, axes.set_zlim), bounds, spans
    ):
        pad = 0.03 * span
        setter(low - pad, high + pad)
    axes.set_xlabel("X (m)")
    axes.set_ylabel("Y (m)")
    axes.set_zlabel("Z (m)")
