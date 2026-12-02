"""Unity-check data, 3D diagram, and explanation dialog."""

import csv
from io import BytesIO
from pathlib import Path
from typing import Mapping, Optional

from matplotlib import colormaps, colors
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from petronas_solver.core.model import StructuralModel
from petronas_solver.core.unity_check import (
    MemberDesignInput,
    UnityCheckReport,
)
from petronas_solver.outputs.unity_check_report import generate_unity_check_report


_TABLE_HEADERS = (
    "Member",
    "Status",
    "Unity ratio",
    "Combination",
    "Station (m)",
    "Axial ratio",
    "Major flexure",
    "Minor flexure",
    "Shear",
    "Reason / governing check",
)


class UnityCheckDialog(QDialog):
    """Present AISC member-screening results and exportable report data."""

    def __init__(
        self,
        model: StructuralModel,
        report: UnityCheckReport,
        design_inputs: Mapping[int, MemberDesignInput],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.model = model
        self.report = report
        self.design_inputs = design_inputs
        self.setWindowTitle("AISC 360-22 LRFD Unity Check — Screening")
        self.resize(1240, 800)

        layout = QVBoxLayout(self)
        warning = QLabel(
            "SCREENING ONLY — first-order linear analysis; incomplete rows are not passes."
        )
        warning.setWordWrap(True)
        warning.setStyleSheet(
            "color: #8a3b00; background: #fff3d6; padding: 8px;"
            "border: 1px solid #e8c66a; border-radius: 4px;"
        )
        layout.addWidget(warning)

        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel(f"{report.code} | {report.format}"))
        toolbar.addStretch(1)
        csv_button = QPushButton("Export CSV")
        csv_button.clicked.connect(self._export_csv)
        pdf_button = QPushButton("Export PDF report")
        pdf_button.clicked.connect(self._export_pdf)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.accept)
        toolbar.addWidget(csv_button)
        toolbar.addWidget(pdf_button)
        toolbar.addWidget(close_button)
        layout.addLayout(toolbar)

        self.tabs = QTabWidget(self)
        self.diagram = QWidget(self.tabs)
        diagram_layout = QVBoxLayout(self.diagram)
        self.figure = Figure(figsize=(9, 6), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        diagram_layout.addWidget(self.canvas)
        self.tabs.addTab(self.diagram, "MODEL DIAGRAM")

        data_page = QWidget(self.tabs)
        data_layout = QVBoxLayout(data_page)
        self.table = QTableWidget(0, len(_TABLE_HEADERS), data_page)
        self.table.setHorizontalHeaderLabels(_TABLE_HEADERS)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.table.horizontalHeader().setSectionResizeMode(
            len(_TABLE_HEADERS) - 1,
            QHeaderView.ResizeMode.Stretch,
        )
        data_layout.addWidget(self.table)
        self.tabs.addTab(data_page, "MEMBER DATA")

        explanation_page = QWidget(self.tabs)
        explanation_layout = QVBoxLayout(explanation_page)
        self.explanation = QPlainTextEdit(explanation_page)
        self.explanation.setReadOnly(True)
        explanation_layout.addWidget(self.explanation)
        self.tabs.addTab(explanation_page, "EXPLANATION")
        self.table.currentCellChanged.connect(self._show_selected_details)
        layout.addWidget(self.tabs, 1)

        self._populate_table()
        self._draw_model_diagram()
        self._set_explanation()

    def _sorted_results(self):
        return sorted(
            self.report.results.values(),
            key=lambda result: (
                result.unity_ratio is None,
                -(result.unity_ratio or 0.0),
                result.member_id,
            ),
        )

    def _populate_table(self) -> None:
        self.table.setRowCount(len(self.report.results))
        for row, result in enumerate(self._sorted_results()):
            design = self.design_inputs.get(result.member_id)
            notes = "; ".join(result.reasons or result.calculation[-1:])
            values = (
                str(result.member_id),
                result.status,
                "—" if result.unity_ratio is None else f"{result.unity_ratio:.5g}",
                result.governing_combination or "—",
                "—"
                if result.governing_station_m is None
                else f"{result.governing_station_m:.5g}",
                "—" if result.axial_ratio is None else f"{result.axial_ratio:.5g}",
                "—"
                if result.major_flexure_ratio is None
                else f"{result.major_flexure_ratio:.5g}",
                "—"
                if result.minor_flexure_ratio is None
                else f"{result.minor_flexure_ratio:.5g}",
                "—" if result.shear_ratio is None else f"{result.shear_ratio:.5g}",
                notes,
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                item.setData(Qt.ItemDataRole.UserRole, result.member_id)
                if column == 9:
                    item.setToolTip("\n".join(result.reasons or result.calculation))
                if result.status == "INCOMPLETE":
                    item.setForeground(QColor("#777777"))
                elif result.status == "SCREENING FAIL":
                    item.setForeground(QColor("#c62828"))
                self.table.setItem(row, column, item)
        self.table.resizeRowsToContents()

    def _draw_model_diagram(self) -> None:
        self.figure.clear()
        axes = self.figure.add_subplot(111, projection="3d")
        segments = []
        segment_values = []
        incomplete_segments = []
        numeric_results = {
            member_id: result.unity_ratio
            for member_id, result in self.report.results.items()
            if result.unity_ratio is not None
        }
        colormap = colormaps["RdYlGn_r"]
        normalization = colors.Normalize(vmin=0.0, vmax=1.0, clip=True)

        for member_id, member in self.model.members.items():
            start = self.model.nodes[member.start]
            end = self.model.nodes[member.end]
            points = np.asarray(
                ((start.x, start.y, start.z), (end.x, end.y, end.z)),
                dtype=float,
            )
            ratio = numeric_results.get(member_id)
            if ratio is None:
                incomplete_segments.append(points)
            else:
                segments.append(points)
                segment_values.append(min(1.0, max(0.0, ratio)))
        if incomplete_segments:
            axes.add_collection3d(
                Line3DCollection(
                    incomplete_segments,
                    colors="#9aa3ad",
                    linewidths=0.55,
                    alpha=0.55,
                )
            )
        if segments:
            collection = Line3DCollection(
                segments,
                cmap=colormap,
                norm=normalization,
                linewidths=1.25,
            )
            collection.set_array(np.asarray(segment_values, dtype=float))
            axes.add_collection3d(collection)
            colorbar = self.figure.colorbar(collection, ax=axes, shrink=0.68, pad=0.08)
            colorbar.set_label("Unity ratio (screening; red at/above 1.0)")
        elif not incomplete_segments:
            axes.text2D(0.5, 0.5, "No member results", transform=axes.transAxes, ha="center")

        coordinates = np.asarray(
            [(node.x, node.y, node.z) for node in self.model.nodes.values()],
            dtype=float,
        )
        if coordinates.size:
            minimum = coordinates.min(axis=0)
            maximum = coordinates.max(axis=0)
            span = np.maximum(maximum - minimum, 1.0)
            center = 0.5 * (minimum + maximum)
            axes.set_xlim(center[0] - span[0] / 2, center[0] + span[0] / 2)
            axes.set_ylim(center[1] - span[1] / 2, center[1] + span[1] / 2)
            axes.set_zlim(minimum[2], maximum[2] if maximum[2] > minimum[2] else minimum[2] + 1.0)
            axes.set_box_aspect(span)
        axes.set_xlabel("X (m)")
        axes.set_ylabel("Y (m)")
        axes.set_zlabel("Z (m)")
        axes.set_title("Member utilization by governing unity ratio")
        if incomplete_segments:
            axes.plot([], [], [], color="#9aa3ad", label="Incomplete / blocked")
            axes.legend(loc="upper left")
        self.canvas.draw_idle()

    def _set_explanation(self) -> None:
        lines = [
            "AISC 360-22 LRFD W-shape member strength screening",
            "",
            "The unity ratio is the maximum of the applicable axial-flexural interaction "
            "check and the included web-shear ratio across the verified LRFD "
            "combinations. Ratios above 1.0 exceed the calculated screening strength.",
            "",
            "Included provisions: E3/E4 compression buckling; F2/F3 major-axis flexure; "
            "F6 minor-axis flexure; G2 web shear; H1 compression plus flexure; "
            "D2/H2 tension and flexure when Ae is supplied.",
            "",
            "Required design CSV inputs: Kx and Ky (principal-axis effective-length "
            "factors), Kz (torsional effective-length factor), Lb_m (unbraced length), "
            "and Ae_m2 where tensile rupture is possible. The check never supplies "
            "defaults for these values.",
            "",
            "Blocked rows have no pass/fail conclusion. Incomplete rows identify "
            "unsupported actions or missing data. Screening pass/fail is not a "
            "construction-ready or code-certified result.",
            "",
            "Limitations:",
        ]
        lines.extend(f"- {warning}" for warning in self.report.warnings)
        self.explanation.setPlainText("\n".join(lines))

    def _show_selected_details(self, row: int, _column: int, _old_row: int, _old_column: int) -> None:
        if row < 0:
            return
        item = self.table.item(row, 0)
        if item is None:
            return
        member_id = int(item.text())
        result = self.report.results[member_id]
        detail = "\n".join(result.calculation or result.reasons)
        self.explanation.setPlainText(
            f"Member {member_id} — {result.status}\n"
            f"Governing combination: {result.governing_combination or '—'}\n"
            f"Unity ratio: {'—' if result.unity_ratio is None else f'{result.unity_ratio:.6g}'}\n\n"
            f"{detail}\n\n"
            + "\n".join(self.report.warnings)
        )

    def _export_csv(self) -> None:
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export unity-check data",
            "unity_check_results.csv",
            "CSV files (*.csv)",
        )
        if not filename:
            return
        path = Path(filename)
        try:
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output)
                writer.writerow(
                    (
                        "MemberID",
                        "Status",
                        "UnityRatio",
                        "GoverningCombination",
                        "Station_m",
                        "AxialRatio",
                        "MajorFlexureRatio",
                        "MinorFlexureRatio",
                        "ShearRatio",
                        "Kx",
                        "Ky",
                        "Kz",
                        "Lb_m",
                        "Ae_m2",
                        "DesignInputStatus",
                        "DesignInputSource",
                        "Reasons",
                        "Calculation",
                    )
                )
                for result in self._sorted_results():
                    design = self.design_inputs.get(result.member_id)
                    writer.writerow(
                        (
                            result.member_id,
                            result.status,
                            result.unity_ratio,
                            result.governing_combination,
                            result.governing_station_m,
                            result.axial_ratio,
                            result.major_flexure_ratio,
                            result.minor_flexure_ratio,
                            result.shear_ratio,
                            None if design is None else design.Kx,
                            None if design is None else design.Ky,
                            None if design is None else design.Kz,
                            None if design is None else design.Lb_m,
                            None if design is None else design.Ae_m2,
                            None if design is None else design.status,
                            None if design is None else design.source,
                            "; ".join(result.reasons),
                            "; ".join(result.calculation),
                        )
                    )
        except OSError as error:
            QMessageBox.critical(self, "CSV export failed", str(error))
            return
        QMessageBox.information(self, "Unity-check data exported", str(path))

    def _export_pdf(self) -> None:
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export unity-check report",
            "unity_check_report.pdf",
            "PDF files (*.pdf)",
        )
        if not filename:
            return
        try:
            image = BytesIO()
            self.figure.savefig(image, format="png", dpi=110)
            path = generate_unity_check_report(
                self.model,
                self.report,
                filename,
                self.design_inputs,
                image.getvalue(),
            )
        except OSError as error:
            QMessageBox.critical(self, "PDF export failed", str(error))
            return
        QMessageBox.information(self, "Unity-check report exported", str(path))
