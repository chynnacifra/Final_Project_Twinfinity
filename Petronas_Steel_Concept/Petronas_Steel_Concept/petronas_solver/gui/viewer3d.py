"""Qt-embedded interactive 3D analytical model viewer."""

from collections import Counter
from typing import Optional, Sequence, Union

import colorsys
import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.backend_bases import PickEvent
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.projections import register_projection
from matplotlib.text import Text
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.axes3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from petronas_solver.core.model import StructuralModel
from petronas_solver.core.parallel import MemberForceDiagramData
from petronas_solver.core.results import MemberForceRecovery
from petronas_solver.core.elements import local_axes
from petronas_solver.loads.wind import WindFloorRow
from petronas_solver.properties.libraries import load_section
from petronas_solver.theme import PALETTE
from petronas_solver.views.structural import (
    add_rendered_section_members,
    plot_structural_model,
)
from petronas_solver.views.result_coloring import (
    MOMENT_RESULT_COLORMAP,
    NONNEGATIVE_RESULT_COLORMAP,
    RESULT_COLOR_CONFIG,
    SIGNED_RESULT_COLORMAP,
    nonnegative_result_norm,
    signed_result_norm,
)


_MEMBER_COLOR_PALETTE = (
    "#0072B2", "#E69F00", "#009E73", "#CC79A7",
    "#D55E00", "#56B4E9", "#6A3D9A", "#117733",
    "#AA4499", "#332288", "#44AA99", "#882255",
    "#4D4D4D", "#B35806", "#1B9E77", "#7570B3",
)
_MIN_CAMERA_ZOOM = 0.25
_MAX_CAMERA_ZOOM = 1000.0
_ZOOM_BOX_CLICK_THRESHOLD_PX = 4.0


_VIEW_OPTIONS_COMPACT_STYLESHEET = """
QWidget#ViewportViewOptions QPushButton {
    font-size: 8pt;
    padding: 1px 2px;
    min-height: 20px;
}
QWidget#ViewportViewOptions QLabel {
    font-size: 8pt;
    padding: 0;
}
QWidget#ViewportViewOptions QDoubleSpinBox {
    font-size: 8pt;
    padding: 1px 2px;
}
QWidget#ViewportViewOptions QCheckBox {
    font-size: 7pt;
    spacing: 2px;
    padding: 0;
}
"""


class _FullCanvasAxes3D(Axes3D):
    name = "petronas_full_canvas_3d"

    def __init__(self, *args: object, **kwargs: object) -> None:
        self._camera_pan = (0.0, 0.0)
        super().__init__(*args, **kwargs)

    def apply_aspect(self, position: object = None) -> None:
        if position is None:
            position = self.get_position(original=True)
        self.set_position(position, which="active")

    def get_proj(self) -> np.ndarray:
        projection = super().get_proj()
        pixel_aspect = self.bbox.height / max(self.bbox.width, 1.0)
        projection[0, :] *= pixel_aspect
        projection[0, :] += self._camera_pan[0] * projection[3, :]
        projection[1, :] += self._camera_pan[1] * projection[3, :]
        return projection


register_projection(_FullCanvasAxes3D)


class _ZoomSelectionOverlay(QWidget):
    """Draw a high-contrast selection box over the 3D canvas."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAutoFillBackground(False)
        self.hide()

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(30, 110, 190, 48))
        painter.setPen(
            QPen(
                QColor(0, 55, 105),
                2,
                Qt.PenStyle.DashLine,
            )
        )
        painter.drawRect(self.rect().adjusted(1, 1, -2, -2))


class _CameraNavigationToolbar(NavigationToolbar2QT):
    def __init__(
        self,
        canvas: FigureCanvasQTAgg,
        parent: QWidget,
        viewer: "Viewer3D",
    ) -> None:
        self._viewer = viewer
        super().__init__(canvas, parent)
        self.update_camera_history()

    def zoom(self, *args: object) -> None:
        self._toggle_camera_mode("zoom")

    def pan(self, *args: object) -> None:
        self._toggle_camera_mode("pan")

    def home(self, *args: object) -> None:
        self._actions["zoom"].setChecked(False)
        self._actions["pan"].setChecked(False)
        self._viewer._set_camera_mode(None)
        self._viewer.reset_view(restore_orientation=True)

    def back(self, *args: object) -> None:
        self._viewer._step_camera_history(-1)

    def forward(self, *args: object) -> None:
        self._viewer._step_camera_history(1)

    def _toggle_camera_mode(self, mode: str) -> None:
        action = self._actions[mode]
        enabled = action.isChecked()
        other_mode = "pan" if mode == "zoom" else "zoom"
        self._actions[other_mode].setChecked(False)
        self._viewer._set_camera_mode(mode if enabled else None)

    def update_camera_history(self) -> None:
        index = self._viewer._camera_history_index
        self._actions["back"].setEnabled(index > 0)
        self._actions["forward"].setEnabled(
            0 <= index < len(self._viewer._camera_history) - 1
        )


class Viewer3D(QWidget):
    """Display the analytical member model with plot toolbar and visibility."""

    entity_selected = Signal(str, str)
    settings_requested = Signal()
    display_warning = Signal(str)
    fullscreen_requested = Signal(bool)

    def __init__(
        self,
        model: Optional[StructuralModel] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self.canvas: Optional[FigureCanvasQTAgg] = None
        self.toolbar: Optional[_CameraNavigationToolbar] = None
        self.model_view = None
        self.viewer_panel: Optional[QWidget] = None
        self.model: Optional[StructuralModel] = None
        self._member_opacity = 100
        self._members_visible = True
        self._wireframe_visible = True
        self._rendered_visible = False
        self._rendered_support_cache: Optional[tuple[tuple[tuple[int, str], ...], str]] = None
        self._member_label = "none"
        self._member_label_location = "center"
        self._hide_member_labels_when_zoomed_out = True
        self._member_color = "none"
        self._show_member_legend = False
        self._member_color_legend = None
        self._legend_entries: list[tuple[str, str]] = []
        self._label_legend_entries: list[tuple[str, str]] = []
        self._fullscreen_active = False
        self._view_options_bar: Optional[QWidget] = None
        self._view_preset_buttons: list[QPushButton] = []
        self._view_zoom_buttons: list[QPushButton] = []
        self._view_step_label: Optional[QLabel] = None
        self._view_preset_layout: Optional[QHBoxLayout] = None
        self._view_zoom_layout: Optional[QHBoxLayout] = None
        self._view_display_layout: Optional[QHBoxLayout] = None
        self._view_toolbar_compact: Optional[bool] = None
        self.legend_panel: Optional[QFrame] = None
        self.label_legend_panel: Optional[QFrame] = None
        self.legend_body: Optional[QWidget] = None
        self.legend_scroll: Optional[QScrollArea] = None
        self.legend_title: Optional[QLabel] = None
        self._legend_body_layout: Optional[QGridLayout] = None
        self.label_legend_body: Optional[QWidget] = None
        self.label_legend_scroll: Optional[QScrollArea] = None
        self.label_legend_title: Optional[QLabel] = None
        self._label_legend_body_layout: Optional[QGridLayout] = None
        self._fit_timer = QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.timeout.connect(self._fit_axes_to_canvas)
        self._member_label_artists: dict[int, object] = {}
        self._local_axes_artist: Optional[Line3DCollection] = None
        self._home_limits: Optional[
            tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
        ] = None
        self._home_box_aspect: Optional[tuple[float, float, float]] = None
        self._home_view: Optional[tuple[float, float, float]] = None
        self._camera_zoom = 1.0
        self._camera_mode: Optional[str] = None
        self._camera_drag: Optional[dict[str, object]] = None
        self._zoom_rubber_band: Optional[_ZoomSelectionOverlay] = None
        self._camera_history: list[tuple[float, float, float, float, float, float]] = []
        self._camera_history_index = -1
        self._preview_linewidths: list[tuple[object, np.ndarray]] = []
        self._preview_node_visibility: Optional[bool] = None
        self._force_overlay_artists: list[object] = []
        self._force_overlay_label: Optional[Text] = None
        self._force_overlay_colorbar: Optional[Colorbar] = None
        self._deformed_colorbar: Optional[Colorbar] = None
        self._result_overlay_limits: Optional[
            tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
        ] = None
        self._result_overlay_box_aspect: Optional[tuple[float, float, float]] = None
        self._projected_node_pixels = np.empty((0, 2), dtype=float)
        self._coordinate_node_values = np.empty((0, 3), dtype=float)
        self._deformed_overlay: Optional[Line3DCollection] = None
        self._deformed_overlay_label: Optional[Text] = None
        self._result_node_coordinates = np.empty((0, 3), dtype=float)
        self._result_endpoint_indices = np.empty((0, 2), dtype=int)
        self._result_member_ids = np.empty((0,), dtype=np.int64)
        self._result_member_segments = np.empty((0, 2, 3), dtype=float)
        self._result_member_lengths = np.empty((0,), dtype=float)
        self._result_local_y_axes = np.empty((0, 3), dtype=float)
        self._result_local_z_axes = np.empty((0, 3), dtype=float)
        self._result_model_span = 1.0
        self._deformed_base_coordinates: Optional[np.ndarray] = None
        self._deformed_endpoint_indices: Optional[np.ndarray] = None
        self._deformed_displacement_xyz: Optional[np.ndarray] = None
        self._deformed_member_displacements_mm: Optional[np.ndarray] = None
        self._wind_pressure_artists: list[object] = []
        self._layout.setContentsMargins(4, 4, 4, 4)
        self._build_view_options()
        self._build_navigation_options()
        if model is not None:
            self.set_model(model)

    def _build_view_options(self) -> None:
        self.nodes_toggle = QCheckBox("Nodes")
        self.nodes_toggle.setChecked(True)
        self.nodes_toggle.setToolTip("Show or hide model nodes")
        self.labels_toggle = QCheckBox("Labels")
        self.labels_toggle.setToolTip("Show or hide node labels")
        self.supports_toggle = QCheckBox("Supports")
        self.supports_toggle.setToolTip("Show or hide support symbols")
        self.supports_toggle.setChecked(True)
        self.axes_toggle = QCheckBox("Global axes")
        self.axes_toggle.setChecked(False)
        self.axes_toggle.setToolTip(
            "Show or hide coordinate axes, tick labels, grid, and panes"
        )
        self.loads_toggle = QCheckBox("Loads")
        self.load_labels_toggle = QCheckBox("Load labels")
        self.extruded_toggle = QCheckBox("Extruded sections")
        self.legend_toggle = QCheckBox("Legend")
        self.legend_toggle.setChecked(self._show_member_legend)
        self.legend_toggle.setToolTip(
            "Show or hide the member color and label legends"
        )
        self.load_case_selector = QComboBox(self)
        self.load_case_selector.setObjectName("LoadCaseField")
        self.load_case_selector.hide()
        self.rotate_step = QDoubleSpinBox()
        self.rotate_step.setRange(1.05, 2.0)
        self.rotate_step.setValue(1.2)
        self.rotate_step.setSuffix("×")
        self.load_scale = QSlider()
        self.load_scale.setOrientation(Qt.Orientation.Horizontal)
        self.load_scale.setRange(25, 300)
        self.load_scale.setValue(100)
        self.nodes_toggle.toggled.connect(self._set_nodes)
        self.labels_toggle.toggled.connect(self._set_labels)
        self.supports_toggle.toggled.connect(self._set_supports)
        self.loads_toggle.toggled.connect(self._set_loads)
        self.load_labels_toggle.toggled.connect(self._set_load_labels)
        self.extruded_toggle.toggled.connect(self._set_extruded)
        self.legend_toggle.toggled.connect(self._set_legend_visible)
        self.load_case_selector.currentTextChanged.connect(self._set_load_case)
        self.load_scale.valueChanged.connect(
            lambda value: self.model_view.set_load_scale(value / 100.0)
            if self.model_view is not None
            else None
        )

    def _build_navigation_options(self) -> None:
        self._view_options_bar = None
        self._view_preset_buttons = []
        self._view_zoom_buttons = []
        self._view_step_label = None
        self._view_preset_layout = None
        self._view_zoom_layout = None
        self._view_display_layout = None
        self._view_toolbar_compact = None
        self.z_min_slider = QSlider(Qt.Orientation.Horizontal)
        self.z_max_slider = QSlider(Qt.Orientation.Horizontal)
        self.z_min_label = QLabel("Z min: —")
        self.z_max_label = QLabel("Z max: —")
        self.z_min_slider.valueChanged.connect(self._set_elevation_filter)
        self.z_max_slider.valueChanged.connect(self._set_elevation_filter)

    def _build_legend_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("ViewportLegendPanel")
        panel.setMinimumWidth(205)
        panel.setMaximumWidth(245)
        panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        panel.setStyleSheet(
            "QFrame#ViewportLegendPanel {"
            "background-color: rgba(248, 250, 252, 238);"
            "border: 1px solid #B8C6D8; border-radius: 4px;}"
            "QLabel#ViewportLegendTitle {font-weight: 600;}"
        )
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 5, 6, 5)
        layout.setSpacing(4)
        header = QWidget(panel)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        self.legend_title = QLabel("Legend (0)", header)
        self.legend_title.setObjectName("ViewportLegendTitle")
        collapse = QToolButton(header)
        collapse.setText("Hide")
        collapse.setToolTip("Collapse or expand the legend entries")
        self.legend_scroll = QScrollArea(panel)
        self.legend_scroll.setWidgetResizable(True)
        self.legend_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.legend_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.legend_body = QWidget()
        self._legend_body_layout = QGridLayout(self.legend_body)
        self._legend_body_layout.setContentsMargins(2, 2, 2, 2)
        self._legend_body_layout.setHorizontalSpacing(6)
        self._legend_body_layout.setVerticalSpacing(3)
        self.legend_scroll.setWidget(self.legend_body)
        collapse.toggled.connect(
            lambda collapsed: (
                self.legend_scroll.setVisible(not collapsed),
                collapse.setText("Show" if collapsed else "Hide"),
            )
        )
        collapse.setCheckable(True)
        collapse.setChecked(False)
        header_layout.addWidget(self.legend_title, 1)
        header_layout.addWidget(collapse)
        layout.addWidget(header)
        layout.addWidget(self.legend_scroll, 1)
        panel.setVisible(self._show_member_legend)
        return panel

    def _refresh_legend_panel(self, title: str) -> None:
        if (
            self.legend_title is None
            or self.legend_body is None
            or self._legend_body_layout is None
        ):
            return
        self.legend_title.setText(f"{title} ({len(self._legend_entries)})")
        grid = self._legend_body_layout
        for row in range(grid.rowCount() + 1):
            grid.setRowStretch(row, 0)
        while grid.count():
            item = grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
        for row, (label, color) in enumerate(self._legend_entries):
            swatch = QFrame(self.legend_body)
            swatch.setFixedSize(12, 12)
            swatch.setStyleSheet(
                f"background-color: {color}; border: 1px solid {PALETTE['border']};"
            )
            text = QLabel(label, self.legend_body)
            text.setToolTip(label)
            text.setWordWrap(False)
            grid.addWidget(swatch, row, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(text, row, 1)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(len(self._legend_entries), 1)
        if self.legend_panel is not None:
            self.legend_panel.setVisible(
                self._show_member_legend and bool(self._legend_entries)
            )
            self._member_color_legend = (
                self.legend_panel if not self.legend_panel.isHidden() else None
            )

    def _build_label_legend_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("ViewportLabelLegendPanel")
        panel.setMinimumWidth(205)
        panel.setMaximumWidth(245)
        panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        panel.setStyleSheet(
            "QFrame#ViewportLabelLegendPanel {"
            "background-color: rgba(248, 250, 252, 238);"
            "border: 1px solid #B8C6D8; border-radius: 4px;}"
            "QLabel#ViewportLabelLegendTitle {font-weight: 600;}"
        )
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 5, 6, 5)
        layout.setSpacing(4)
        self.label_legend_title = QLabel("Label legend (0)", panel)
        self.label_legend_title.setObjectName("ViewportLabelLegendTitle")
        self.label_legend_scroll = QScrollArea(panel)
        self.label_legend_scroll.setWidgetResizable(True)
        self.label_legend_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.label_legend_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.label_legend_body = QWidget()
        self._label_legend_body_layout = QGridLayout(self.label_legend_body)
        self._label_legend_body_layout.setContentsMargins(2, 2, 2, 2)
        self._label_legend_body_layout.setHorizontalSpacing(6)
        self._label_legend_body_layout.setVerticalSpacing(3)
        self.label_legend_scroll.setWidget(self.label_legend_body)
        layout.addWidget(self.label_legend_title)
        layout.addWidget(self.label_legend_scroll, 1)
        panel.setVisible(False)
        return panel

    def _refresh_label_legend(self) -> None:
        if (
            self.label_legend_title is None
            or self.label_legend_body is None
            or self._label_legend_body_layout is None
        ):
            return
        title = next(
            (
                label
                for label, value in self._member_label_options()
                if value == self._member_label
            ),
            "Label",
        )
        entry_count = len(self._label_legend_entries)
        if entry_count and self._label_legend_entries[-1][0].startswith("... "):
            entry_count -= 1
        self.label_legend_title.setText(f"{title} labels ({entry_count})")
        grid = self._label_legend_body_layout
        for row in range(grid.rowCount() + 1):
            grid.setRowStretch(row, 0)
        while grid.count():
            item = grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
        for row, (label, color) in enumerate(self._label_legend_entries):
            swatch = QLabel(self.label_legend_body)
            swatch.setFixedSize(18, 12)
            if color:
                swatch.setStyleSheet(
                    f"background-color: {color}; border: 1px solid {PALETTE['border']};"
                )
            else:
                swatch.setStyleSheet(
                    f"color: {PALETTE['navy']}; border: none; font-weight: 600;"
                )
                swatch.setText("Aa")
            text = QLabel(label, self.label_legend_body)
            text.setToolTip(label)
            text.setWordWrap(False)
            grid.addWidget(swatch, row, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(text, row, 1)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(len(self._label_legend_entries), 1)
        self.label_legend_panel.setVisible(
            self._show_member_legend and bool(self._label_legend_entries)
        )

    def _member_label_category_colors(self) -> dict[str, str]:
        if self.model is None or self._member_label in {"none", "local_axes"}:
            return {}
        categories = sorted(
            {
                self._member_label_text(member.id)
                for member in self.model.members.values()
            }
            - {""},
            key=self._legend_sort_key,
        )
        return {
            category: self._category_color(index)
            for index, category in enumerate(categories)
        }

    def _member_label_legend_entries(self) -> list[tuple[str, str]]:
        if self.model is None or self._member_label == "none":
            return []
        if self._member_label == "local_axes":
            return [
                ("Local X axis", PALETTE["royal"]),
                ("Local Y axis", PALETTE["steel"]),
                ("Local Z axis", PALETTE["sky"]),
            ]

        labels = Counter(
            self._member_label_text(member.id)
            for member in self.model.members.values()
        )
        labels.pop("", None)
        categories = sorted(labels, key=self._legend_sort_key)
        colors = self._member_label_category_colors()
        maximum_entries = 60
        entries = [
            (
                f"{label} ({labels[label]} "
                f"{'member' if labels[label] == 1 else 'members'})",
                colors[label],
            )
            for label in categories[:maximum_entries]
        ]
        if len(categories) > maximum_entries:
            entries.append(
                (
                    f"... {len(categories) - maximum_entries} more values",
                    "",
                )
            )
        return entries

    def _set_legend_visible(self, visible: bool) -> None:
        self._show_member_legend = bool(visible)
        if self.legend_panel is not None:
            self.legend_panel.setVisible(
                self._show_member_legend and bool(self._legend_entries)
            )
            self._member_color_legend = (
                self.legend_panel if not self.legend_panel.isHidden() else None
            )
        self._refresh_label_legend()

    def set_model(self, model: StructuralModel) -> None:
        self.model = model
        sorted_node_ids = sorted(model.nodes)
        self._result_node_coordinates = np.asarray(
            [
                (model.nodes[node_id].x, model.nodes[node_id].y, model.nodes[node_id].z)
                for node_id in sorted_node_ids
            ],
            dtype=float,
        ).reshape((-1, 3))
        node_positions = {
            node_id: index for index, node_id in enumerate(sorted_node_ids)
        }
        members = list(model.members.values())
        self._result_member_ids = np.asarray(
            [member.id for member in members], dtype=np.int64
        )
        self._result_endpoint_indices = np.asarray(
            [
                (node_positions[member.start], node_positions[member.end])
                for member in members
            ],
            dtype=int,
        ).reshape((-1, 2))
        self._result_member_segments = self._result_node_coordinates[
            self._result_endpoint_indices
        ]
        self._result_member_lengths = np.linalg.norm(
            self._result_member_segments[:, 1]
            - self._result_member_segments[:, 0],
            axis=1,
        )
        self._result_local_y_axes = np.empty((len(members), 3), dtype=float)
        self._result_local_z_axes = np.empty((len(members), 3), dtype=float)
        for index, member in enumerate(members):
            _, local_y, local_z = local_axes(
                self._result_member_segments[index, 0],
                self._result_member_segments[index, 1],
                member.beta_deg,
            )
            self._result_local_y_axes[index] = local_y
            self._result_local_z_axes[index] = local_z
        self._result_model_span = (
            max(float(np.ptp(self._result_node_coordinates, axis=0).max()), 1.0)
            if self._result_node_coordinates.size
            else 1.0
        )
        self._rendered_support_cache = None
        self._member_color_legend = None
        self._member_label_artists = {}
        self._local_axes_artist = None
        self._camera_zoom = 1.0
        self._camera_mode = None
        self._camera_drag = None
        self._camera_history = []
        self._camera_history_index = -1
        self._home_box_aspect = None
        self._home_view = None
        self._deformed_overlay = None
        self._deformed_overlay_label = None
        self._deformed_colorbar = None
        self._deformed_base_coordinates = None
        self._deformed_endpoint_indices = None
        self._deformed_displacement_xyz = None
        self._deformed_member_displacements_mm = None
        self._wind_pressure_artists = []
        self._force_overlay_artists = []
        self._force_overlay_label = None
        self._result_overlay_limits = None
        self._result_overlay_box_aspect = None
        if self.viewer_panel is not None:
            self._layout.removeWidget(self.viewer_panel)
            self.viewer_panel.deleteLater()
            self.viewer_panel = None
        if self.toolbar is not None:
            self.toolbar.deleteLater()
            self.toolbar = None
        if self.canvas is not None:
            self.canvas.setParent(None)
            self.canvas.deleteLater()
            self.canvas = None
        if self.model_view is not None:
            self.model_view.figure.clear()

        figure = plt.figure()
        axes = figure.add_subplot(
            111, projection=_FullCanvasAxes3D.name
        )
        if model.members:
            self.model_view = plot_structural_model(model, ax=axes)
            figure = self.model_view.figure
        else:
            self.model_view = None
            axes.set_xlabel("Global X (m)")
            axes.set_ylabel("Global Y (m)")
            axes.set_zlabel("Global Z (m)")
            axes.set_title("")
        figure.patch.set_facecolor(PALETTE["background"])
        axes = self.model_view.axes if self.model_view is not None else figure.axes[0]
        self._fit_axes_to_geometry()
        self._set_model_artist_clipping()
        axes.set_proj_type("ortho")
        self._update_node_marker_size()
        self._home_limits = (
            axes.get_xlim3d(),
            axes.get_ylim3d(),
            axes.get_zlim3d(),
        )
        self._home_view = (axes.elev, axes.azim, axes.roll)
        if self.model_view is not None:
            legend = axes.get_legend()
            if legend is not None:
                legend.remove()
        axes.set_position((0.0, 0.0, 1.0, 1.0))
        axes.set_facecolor(PALETTE["background"])
        for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
            axis.pane.set_facecolor(PALETTE["surface"])
            axis.pane.set_edgecolor(PALETTE["border"])
            axis.set_major_locator(MaxNLocator(nbins=4))
        axes.tick_params(colors=PALETTE["muted"], labelsize=6, pad=-2)
        axes.xaxis.labelpad = -4
        axes.yaxis.labelpad = -4
        axes.zaxis.labelpad = -4
        axes.xaxis.label.set_size(7)
        axes.yaxis.label.set_size(7)
        axes.zaxis.label.set_size(7)
        axes.xaxis.label.set_color(PALETTE["navy"])
        axes.yaxis.label.set_color(PALETTE["navy"])
        axes.zaxis.label.set_color(PALETTE["navy"])
        axes.title.set_color(PALETTE["navy"])
        self.canvas = FigureCanvasQTAgg(figure)
        self._zoom_rubber_band = _ZoomSelectionOverlay(self.canvas)
        self.canvas.mpl_connect("pick_event", self._inspect_pick)
        self.canvas.mpl_connect("draw_event", self._refresh_member_labels)
        self.canvas.mpl_connect("draw_event", self._cache_coordinate_nodes)
        self.canvas.mpl_connect("draw_event", self._set_model_artist_clipping)
        self.canvas.mpl_connect("motion_notify_event", self._update_coordinate_readout)
        self.canvas.mpl_connect("scroll_event", self._zoom_at_pointer)
        self.canvas.mpl_connect("button_press_event", self._camera_button_press)
        self.canvas.mpl_connect("motion_notify_event", self._camera_motion)
        self.canvas.mpl_connect("button_release_event", self._camera_button_release)
        self.canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.toolbar = _CameraNavigationToolbar(self.canvas, self, self)
        self.toolbar._actions["zoom"].setToolTip(
            "Drag a rectangle to zoom to that area; click to zoom toward a point. "
            "The mouse wheel also zooms toward the pointer."
        )
        self.toolbar.setIconSize(QSize(16, 16))
        self.toolbar.setMaximumHeight(30)
        self.toolbar.setMovable(False)
        self.toolbar.setFloatable(False)
        canvas_panel = QWidget()
        canvas_layout = QVBoxLayout(canvas_panel)
        canvas_layout.setContentsMargins(0, 0, 2, 0)
        canvas_layout.setSpacing(2)
        canvas_layout.addWidget(self.toolbar)
        canvas_layout.addWidget(self.canvas, 1)
        self.coordinate_readout = QLabel("X: —    Y: —    Z: —")
        self.coordinate_readout.setObjectName("ViewportCoordinateReadout")
        self.coordinate_readout.setMinimumHeight(18)
        self.coordinate_readout.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.coordinate_readout.setToolTip(
            "World coordinates at the current pointer position"
        )
        canvas_layout.addWidget(self.coordinate_readout)
        self.legend_panel = self._build_legend_panel()
        viewport_row = QWidget()
        viewport_layout = QHBoxLayout(viewport_row)
        viewport_layout.setContentsMargins(0, 0, 0, 0)
        viewport_layout.setSpacing(4)
        viewport_layout.addWidget(canvas_panel, 1)
        viewport_layout.addWidget(self.legend_panel)
        self.label_legend_panel = self._build_label_legend_panel()
        viewport_layout.addWidget(self.label_legend_panel)
        viewer_layout = QVBoxLayout()
        viewer_layout.setContentsMargins(0, 0, 0, 0)
        viewer_layout.setSpacing(2)
        view_bar = QWidget()
        view_bar.setObjectName("ViewportViewOptions")
        view_bar_layout = QHBoxLayout(view_bar)
        view_bar_layout.setContentsMargins(2, 1, 2, 1)
        preset_layout = QHBoxLayout()
        preset_layout.setContentsMargins(0, 0, 0, 0)
        for label, elevation, azimuth in (
            ("ISO", 25, -60),
            ("XY", 90, -90),
            ("XZ", 0, 90),
            ("YZ", 0, 180),
        ):
            button = QPushButton(label)
            button.clicked.connect(
                lambda checked=False, e=elevation, a=azimuth: self._set_view(e, a)
            )
            button.setToolTip(f"Set {label} camera view")
            button.setFixedWidth(50)
            self._view_preset_buttons.append(button)
            preset_layout.addWidget(button)
        self._view_preset_layout = preset_layout
        view_bar_layout.addLayout(preset_layout)

        zoom_layout = QHBoxLayout()
        zoom_layout.setContentsMargins(0, 0, 0, 0)
        rotate_left = QPushButton("−")
        rotate_left.setFixedWidth(36)
        rotate_left.setToolTip("Zoom out by the selected camera step")
        rotate_left.clicked.connect(lambda: self._step_zoom(-1))
        self._view_zoom_buttons.append(rotate_left)
        zoom_layout.addWidget(rotate_left)
        step_label = QLabel("Step")
        step_label.setFixedWidth(32)
        self._view_step_label = step_label
        zoom_layout.addWidget(step_label)
        self.rotate_step.setFixedWidth(110)
        zoom_layout.addWidget(self.rotate_step)
        rotate_right = QPushButton("+")
        rotate_right.setFixedWidth(36)
        rotate_right.setToolTip("Zoom in by the selected camera step")
        rotate_right.clicked.connect(lambda: self._step_zoom(1))
        self._view_zoom_buttons.append(rotate_right)
        zoom_layout.addWidget(rotate_right)
        self._view_zoom_layout = zoom_layout
        view_bar_layout.addLayout(zoom_layout)

        fullscreen_toggle = QPushButton("Full screen")
        fullscreen_toggle.setCheckable(True)
        fullscreen_toggle.setChecked(self._fullscreen_active)
        fullscreen_toggle.setToolTip(
            "Show the 3D model, view controls, coordinate readout, and legend "
            "full screen (Esc to exit)"
        )
        fullscreen_toggle.toggled.connect(self.fullscreen_requested.emit)
        self.fullscreen_toggle = fullscreen_toggle
        view_bar_layout.addWidget(fullscreen_toggle)

        display_layout = QHBoxLayout()
        display_layout.setContentsMargins(0, 0, 0, 0)
        for checkbox in (
            self.nodes_toggle,
            self.labels_toggle,
            self.supports_toggle,
            self.legend_toggle,
        ):
            display_layout.addWidget(checkbox)
        self._view_display_layout = display_layout
        view_bar_layout.addLayout(display_layout)
        view_bar_layout.addStretch(1)
        self._view_options_bar = view_bar
        self.load_case_selector.setToolTip(
            "Choose the equivalent nodal load case to display in the viewport"
        )
        viewer_layout.addWidget(view_bar)
        viewer_layout.addWidget(viewport_row, 1)
        self.viewer_panel = QWidget()
        self.viewer_panel.setLayout(viewer_layout)
        self._layout.addWidget(self.viewer_panel, 1)
        self._update_view_options_density()
        if self.model_view is not None:
            z_values = [node.z for node in model.nodes.values()]
            z_min, z_max = min(z_values), max(z_values)
            for slider in (self.z_min_slider, self.z_max_slider):
                slider.setRange(int(z_min * 100), int(z_max * 100))
            self.z_min_slider.setValue(int(z_min * 100))
            self.z_max_slider.setValue(int(z_max * 100))
            self.z_min_label.setText(f"Z min: {z_min:g} m")
            self.z_max_label.setText(f"Z max: {z_max:g} m")
            self.model_view.set_theme()
            self.model_view.axes.set_facecolor(PALETTE["background"])
            self.model_view.set_members_visible(self._members_visible)
            self._set_nodes(self.nodes_toggle.isChecked())
            self._set_labels(self.labels_toggle.isChecked())
            self._set_supports(self.supports_toggle.isChecked())
            self._set_member_opacity(self._member_opacity)
        self.refresh_load_case_choices(preserve_selection=False)
        self._set_loads(self.loads_toggle.isChecked())
        self._set_load_labels(self.load_labels_toggle.isChecked())
        self.set_axes_visible(self.axes_toggle.isChecked())
        self._set_camera_mode(None)
        self._set_display_modes(
            self._wireframe_visible, self._rendered_visible
        )
        self._apply_member_colors()
        self._update_member_display()
        self.canvas.draw()
        self._push_camera_state()
        self._fit_timer.start(0)

    def refresh_load_case_choices(self, *, preserve_selection: bool = True) -> None:
        if self.model is not None and self.model_view is not None:
            self.model_view.refresh_loads(self.model)
            self.model_view.set_load_scale(self.load_scale.value() / 100.0)
        selected = (
            self.load_case_selector.currentText() if preserve_selection else ""
        )
        load_cases = sorted(self.model.load_cases) if self.model is not None else []
        self.load_case_selector.blockSignals(True)
        try:
            self.load_case_selector.clear()
            if load_cases:
                self.load_case_selector.addItems(load_cases)
                self.load_case_selector.setCurrentText(
                    selected if selected in load_cases else load_cases[0]
                )
                self.load_case_selector.setEnabled(True)
            else:
                self.load_case_selector.addItem("No load cases")
                self.load_case_selector.setEnabled(False)
        finally:
            self.load_case_selector.blockSignals(False)
        if load_cases:
            self._set_load_case(self.load_case_selector.currentText())

    def show_deformed_shape(
        self,
        displacements: np.ndarray,
        *,
        case_id: str,
        scale_factor: float,
    ) -> None:
        if self.model is None or self.model_view is None:
            return
        vector = np.asarray(displacements, dtype=float)
        expected = 6 * len(self.model.nodes)
        if vector.shape != (expected,) or not np.all(np.isfinite(vector)):
            raise ValueError(
                f"displacements must be a finite vector of shape ({expected},)"
            )
        if not np.isfinite(scale_factor) or scale_factor <= 0.0:
            raise ValueError("deformed shape scale must be positive and finite")

        coordinates = self._result_node_coordinates
        displacement_xyz = vector.reshape((-1, 6))[:, :3]
        endpoint_indices = self._result_endpoint_indices
        segments = self._result_member_segments + (
            scale_factor * displacement_xyz[endpoint_indices]
        )
        node_displacements_mm = np.linalg.norm(displacement_xyz, axis=1) * 1000.0
        member_displacements_mm = np.max(
            node_displacements_mm[endpoint_indices], axis=1, initial=0.0
        )
        self.clear_result_overlay()
        if not len(segments):
            return

        self._deformed_base_coordinates = coordinates
        self._deformed_endpoint_indices = endpoint_indices
        self._deformed_displacement_xyz = displacement_xyz
        self._deformed_member_displacements_mm = member_displacements_mm
        axes = self.model_view.axes
        maximum_displacement_mm = float(
            np.max(member_displacements_mm, initial=0.0)
        )
        norm = nonnegative_result_norm(member_displacements_mm)
        self._deformed_overlay = Line3DCollection(
            segments,
            cmap=NONNEGATIVE_RESULT_COLORMAP,
            norm=norm,
            linewidths=3.0,
            zorder=20,
        )
        self._deformed_overlay.set_array(member_displacements_mm)
        axes.add_collection3d(self._deformed_overlay, autolim=False)
        colorbar_axes = axes.figure.add_axes(
            (0.88, 0.2, 0.025, 0.58), zorder=30
        )
        colorbar = axes.figure.colorbar(
            self._deformed_overlay,
            cax=colorbar_axes,
        )
        colorbar.set_label("Max endpoint displacement (mm)", color=PALETTE["navy"])
        colorbar.ax.tick_params(colors=PALETTE["navy"], labelsize=8)
        colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.4g"))
        if maximum_displacement_mm <= 0.0:
            colorbar.set_ticks((0.0,))
        else:
            colorbar.set_ticks(np.linspace(norm.vmin, norm.vmax, 5))
        colorbar.update_ticks()
        colorbar.ax.set_facecolor(PALETTE["surface"])
        colorbar.ax.patch.set_alpha(0.94)
        colorbar.outline.set_edgecolor(PALETTE["border"])
        self._deformed_colorbar = colorbar
        self._deformed_overlay_label = axes.text2D(
            0.02,
            0.98,
            f"DEFORMED SHAPE — {case_id}\n"
            f"Max member endpoint displacement: "
            f"{maximum_displacement_mm:.4g} mm\n"
            f"Display scale: {scale_factor:g}x | color: displacement magnitude",
            transform=axes.transAxes,
            va="top",
            color=PALETTE["navy"],
            fontsize=9,
            fontweight="bold",
            bbox={"facecolor": PALETTE["surface"], "alpha": 0.85, "edgecolor": "none"},
            zorder=20,
        )
        if self.canvas is not None:
            self.canvas.draw_idle()

    def update_deformed_shape_frame(
        self,
        displacements: np.ndarray,
        case_id: str,
        load_factor: float,
        scale_factor: float,
        drift_ratio: float,
        *,
        draw: bool = True,
    ) -> None:
        if (
            self.model is None
            or self.model_view is None
            or self._deformed_overlay is None
            or self._deformed_base_coordinates is None
            or self._deformed_endpoint_indices is None
            or self._deformed_displacement_xyz is None
            or self._deformed_member_displacements_mm is None
            or self._deformed_overlay_label is None
        ):
            raise RuntimeError("deformed shape must be displayed before animation")
        vector = np.asarray(displacements, dtype=float)
        if vector.shape != (6 * len(self.model.nodes),) or not np.all(
            np.isfinite(vector)
        ):
            raise ValueError("animation displacement vector does not match the model")
        node_displacements = vector.reshape((-1, 6))[:, :3]
        if not np.array_equal(node_displacements, self._deformed_displacement_xyz):
            raise ValueError(
                "animation vector differs from the displayed solver result"
            )
        if not np.isfinite(load_factor) or not np.isfinite(scale_factor):
            raise ValueError("animation factors must be finite")
        if (
            scale_factor <= 0.0
            or not np.isfinite(drift_ratio)
            or drift_ratio < 0.0
        ):
            raise ValueError("animation scale and drift ratio must be valid")

        segments = self._deformed_base_coordinates[
            self._deformed_endpoint_indices
        ] + (
            scale_factor
            * load_factor
            * self._deformed_displacement_xyz[self._deformed_endpoint_indices]
        )
        member_displacements_mm = (
            self._deformed_member_displacements_mm * abs(load_factor)
        )
        self._deformed_overlay.set_segments(segments)
        self._deformed_overlay.set_array(member_displacements_mm)
        maximum_displacement_mm = float(
            np.max(member_displacements_mm, initial=0.0)
        )
        self._deformed_overlay_label.set_text(
            f"DEFORMED SHAPE — {case_id}\n"
            f"Max member endpoint displacement: {maximum_displacement_mm:.4g} mm\n"
            f"Display scale: {scale_factor:g}x | Load factor: {load_factor:+.3f}\n"
            f"Max story drift ratio: {drift_ratio:.4%}"
        )
        if draw and self.canvas is not None:
            self.canvas.draw_idle()

    def show_wind_pressure_arrows(
        self,
        rows: Sequence[WindFloorRow],
        direction: str,
    ) -> None:
        if self.model is None or self.model_view is None:
            return
        if direction not in {"WindX", "WindY"}:
            raise ValueError("wind direction must be WindX or WindY")
        self.clear_wind_pressure_arrows()
        axes = self.model_view.axes
        maximum_qz = max(
            (row.velocity_pressure_pa for row in rows),
            default=0.0,
        )
        if maximum_qz <= 0.0:
            raise ValueError("wind pressure rows must contain positive qz values")

        arrow_color = "#D97706" if direction == "WindX" else "#7C3AED"
        head_segments = []
        shaft_segments = []
        for row in rows:
            if not isinstance(row.floor, int):
                continue
            tower_nodes = [
                node
                for node in self.model.nodes.values()
                if np.isclose(node.z, row.z_m, atol=1e-6)
                and (
                    (node.x < 0.0) == (row.tower == "A")
                    if row.tower in {"A", "B"}
                    else True
                )
            ]
            if not tower_nodes:
                continue
            x_values = np.asarray([node.x for node in tower_nodes], dtype=float)
            y_values = np.asarray([node.y for node in tower_nodes], dtype=float)
            center_x = float((np.min(x_values) + np.max(x_values)) / 2.0)
            center_y = float((np.min(y_values) + np.max(y_values)) / 2.0)
            z_value = float(row.z_m)
            length = 2.0 + 5.0 * row.velocity_pressure_pa / maximum_qz
            head = min(1.0, length * 0.22)
            if direction == "WindX":
                edge_x = float(np.min(x_values))
                start = np.asarray((edge_x - length, center_y, z_value))
                tip = np.asarray((edge_x, center_y, z_value))
                head_segments.extend(
                    (
                        (tip, (edge_x - head, center_y - head * 0.6, z_value)),
                        (tip, (edge_x - head, center_y + head * 0.6, z_value)),
                    )
                )
            else:
                edge_y = float(np.min(y_values))
                start = np.asarray((center_x, edge_y - length, z_value))
                tip = np.asarray((center_x, edge_y, z_value))
                head_segments.extend(
                    (
                        (tip, (center_x - head * 0.6, edge_y - head, z_value)),
                        (tip, (center_x + head * 0.6, edge_y - head, z_value)),
                    )
                )
            shaft_segments.append((start, tip))

        for segments, linewidth in ((shaft_segments, 1.5), (head_segments, 1.7)):
            if segments:
                collection = Line3DCollection(
                    segments,
                    colors=arrow_color,
                    linewidths=linewidth,
                    zorder=24,
                )
                axes.add_collection3d(collection, autolim=False)
                self._wind_pressure_artists.append(collection)
        label = axes.text2D(
            0.02,
            0.78,
            f"WIND PRESSURE FIELD — {direction}\n"
            f"Arrow length scales with qz (peak {maximum_qz / 1000.0:.3g} kPa)",
            transform=axes.transAxes,
            va="top",
            color=arrow_color,
            fontsize=9,
            fontweight="bold",
            bbox={"facecolor": PALETTE["surface"], "alpha": 0.88, "edgecolor": "none"},
            zorder=24,
        )
        self._wind_pressure_artists.append(label)
        if self.canvas is not None:
            self.canvas.draw_idle()

    def clear_wind_pressure_arrows(self) -> None:
        for artist in self._wind_pressure_artists:
            artist.remove()
        self._wind_pressure_artists.clear()

    def show_member_force_diagram(
        self,
        mode: str,
        recovery: Union[MemberForceRecovery, MemberForceDiagramData],
        *,
        case_id: str,
    ) -> None:
        if self.model is None or self.model_view is None:
            return
        if mode not in {"Axial", "Shear", "Moment"}:
            raise ValueError(f"unsupported member force display mode {mode!r}")

        self.clear_result_overlay()
        model = self.model
        if not model.members:
            raise ValueError("the model has no members to display")
        axes = self.model_view.axes
        coordinates = self._result_node_coordinates
        member_segments = self._result_member_segments
        member_ids = self._result_member_ids
        member_peaks = []
        force_profiles = []
        packed_recovery = isinstance(recovery, MemberForceDiagramData)
        if packed_recovery:
            rows = np.searchsorted(recovery.member_ids, member_ids)
            if rows.size != member_ids.size or np.any(
                rows >= recovery.member_ids.size
            ):
                raise ValueError(
                    "precomputed force recovery does not match the model members"
                )
            if not np.array_equal(recovery.member_ids[rows], member_ids):
                raise ValueError(
                    "precomputed force recovery does not match the model members"
                )
            end_values = recovery.end_values[rows]
            if mode == "Axial":
                axial = end_values[:, :, 0]
                if not np.all(np.isfinite(axial)):
                    raise ValueError(
                        "force recovery contains non-finite axial values"
                    )
                signed_peaks = np.where(
                    np.abs(axial[:, 0]) >= np.abs(axial[:, 1]),
                    axial[:, 0],
                    axial[:, 1],
                ) / 1000.0
            else:
                ratios = np.asarray((0.0, 0.5, 1.0))
                component_indices = (1, 2) if mode == "Shear" else (4, 5)
                end_y = end_values[:, :, component_indices[0]]
                end_z = end_values[:, :, component_indices[1]]
                component_y = end_y[:, :1] + ratios[None, :] * (
                    end_y[:, 1:2] - end_y[:, :1]
                )
                component_z = end_z[:, :1] + ratios[None, :] * (
                    end_z[:, 1:2] - end_z[:, :1]
                )
                if mode == "Shear":
                    offset_vectors = (
                        component_y[:, :, None]
                        * self._result_local_y_axes[:, None, :]
                        + component_z[:, :, None]
                        * self._result_local_z_axes[:, None, :]
                    )
                else:
                    offset_vectors = (
                        component_y[:, :, None]
                        * self._result_local_z_axes[:, None, :]
                        + component_z[:, :, None]
                        * self._result_local_y_axes[:, None, :]
                    )
                if not np.all(np.isfinite(offset_vectors)):
                    raise ValueError(
                        "force recovery contains non-finite values"
                    )
                magnitudes = np.hypot(component_y, component_z)
                signed_values = (
                    np.where(
                        np.abs(component_y) >= np.abs(component_z),
                        component_y,
                        component_z,
                    )
                    if mode == "Shear"
                    else magnitudes
                )
                starts = member_segments[:, 0]
                directions = member_segments[:, 1] - starts
                base = starts[:, None, :] + (
                    ratios[None, :, None] * directions[:, None, :]
                )
        else:
            all_magnitudes = []
            for index, member in enumerate(model.members.values()):
                start, end = member_segments[index]
                length = self._result_member_lengths[index]
                stations = recovery.stations.get(member.id)
                if not stations or len(stations) < 2:
                    raise ValueError(
                        f"force recovery has no usable stations for member {member.id}"
                    )
                station_values = np.asarray(
                    [
                        (
                            station.value("axial"),
                            station.value("shear_y"),
                            station.value("shear_z"),
                            station.value("torsion"),
                            station.value("moment_y"),
                            station.value("moment_z"),
                        )
                        for station in stations
                    ],
                    dtype=float,
                )
                positions = np.asarray(
                    [station.position_m for station in stations],
                    dtype=float,
                )
                if mode == "Axial":
                    axial = station_values[:, 0]
                    if not np.all(np.isfinite(axial)):
                        raise ValueError(
                            f"force recovery for member {member.id} contains "
                            "non-finite values"
                        )
                    peak_index = int(np.argmax(np.abs(axial)))
                    member_peaks.append(float(axial[peak_index]) / 1000.0)
                    continue

                component_y = station_values[:, 1 if mode == "Shear" else 4]
                component_z = station_values[:, 2 if mode == "Shear" else 5]
                local_y = self._result_local_y_axes[index]
                local_z = self._result_local_z_axes[index]
                if mode == "Shear":
                    offset_vectors = (
                        component_y[:, None] * local_y[None, :]
                        + component_z[:, None] * local_z[None, :]
                    )
                else:
                    offset_vectors = (
                        component_y[:, None] * local_z[None, :]
                        + component_z[:, None] * local_y[None, :]
                    )
                if not np.all(np.isfinite(offset_vectors)):
                    raise ValueError(
                        f"force recovery for member {member.id} contains "
                        "non-finite values"
                    )
                magnitudes = np.hypot(component_y, component_z)
                all_magnitudes.extend(magnitudes.tolist())
                base = start[None, :] + (positions / length)[:, None] * (
                    end - start
                )[None, :]
                signed_values = (
                    np.where(
                        np.abs(component_y) >= np.abs(component_z),
                        component_y,
                        component_z,
                    )
                    if mode == "Shear"
                    else magnitudes
                )
                force_profiles.append(
                    (base, offset_vectors, magnitudes, signed_values)
                )

        if mode == "Axial":
            if not packed_recovery:
                signed_peaks = np.asarray(member_peaks, dtype=float)
            norm, scale = signed_result_norm(signed_peaks)
            cmap = SIGNED_RESULT_COLORMAP
            scalar_map = ScalarMappable(norm=norm, cmap=cmap)
            scalar_map.set_array(signed_peaks)
            colorbar_axes = axes.figure.add_axes(
                (0.91, 0.2, 0.025, 0.58), zorder=30
            )
            colorbar = axes.figure.colorbar(scalar_map, cax=colorbar_axes)
            colorbar.set_label(
                "Axial force (kN) — tension (+), compression (−)",
                color=PALETTE["navy"],
            )
            colorbar.ax.tick_params(
                colors=PALETTE["navy"],
                labelsize=8,
            )
            colorbar.set_ticks(
                np.linspace(-scale, scale, 5)
            )
            colorbar.ax.yaxis.set_major_formatter(
                FormatStrFormatter("%+.4g")
            )
            colorbar.update_ticks()
            colorbar.ax.set_facecolor(PALETTE["surface"])
            colorbar.ax.patch.set_alpha(0.94)
            colorbar.outline.set_edgecolor(PALETTE["border"])
            colorbar.ax.text(
                0.5,
                1.04,
                "TENSION (+)",
                transform=colorbar.ax.transAxes,
                ha="center",
                color=RESULT_COLOR_CONFIG["signed"]["colors"][-1],
                fontsize=8,
                fontweight="bold",
            )
            colorbar.ax.text(
                0.5,
                -0.07,
                "COMPRESSION (−)",
                transform=colorbar.ax.transAxes,
                ha="center",
                va="top",
                color=RESULT_COLOR_CONFIG["signed"]["colors"][0],
                fontsize=8,
                fontweight="bold",
            )
            self._force_overlay_colorbar = colorbar
            collection = Line3DCollection(
                member_segments,
                cmap=cmap,
                norm=norm,
                linewidths=3.6,
                zorder=24,
            )
            collection.set_array(signed_peaks)
            axes.add_collection3d(collection, autolim=False)
            self._force_overlay_artists.append(collection)
            maximum_tension = float(np.max(signed_peaks, initial=0.0))
            maximum_compression = float(np.min(signed_peaks, initial=0.0))
            summary = (
                f"AXIAL FORCE — {case_id} | max tension "
                f"{maximum_tension:+.4g} kN | max compression "
                f"{maximum_compression:+.4g} kN"
            )
        else:
            peak = (
                float(np.max(magnitudes, initial=0.0))
                if packed_recovery
                else max(all_magnitudes, default=0.0)
            ) / 1000.0
            scale = (
                0.18 * self._result_model_span / (peak * 1000.0)
                if peak > 0.0
                else 0.0
            )
            if packed_recovery:
                diagram = base + scale * offset_vectors
                diagram_points = diagram.reshape((-1, 3))
                connector_segments = np.stack(
                    (
                        base[:, (0, 2), :],
                        diagram[:, (0, 2), :],
                    ),
                    axis=2,
                ).reshape((-1, 2, 3))
                diagram_segments = np.stack(
                    (diagram[:, :-1, :], diagram[:, 1:, :]),
                    axis=2,
                ).reshape((-1, 2, 3))
                diagram_faces = np.stack(
                    (
                        base[:, :-1, :],
                        base[:, 1:, :],
                        diagram[:, 1:, :],
                        diagram[:, :-1, :],
                    ),
                    axis=2,
                ).reshape((-1, 4, 3))
                values_kilo = (
                    (signed_values[:, :-1] + signed_values[:, 1:])
                    * 0.5
                    / 1000.0
                ).reshape(-1)
            else:
                diagram_points = []
                connector_segments = []
                diagram_segments = []
                diagram_faces = []
                diagram_values = []
                for profile_base, offset_vectors, _, color_values in force_profiles:
                    diagram = profile_base + scale * offset_vectors
                    diagram_points.extend(diagram)
                    connector_segments.extend(zip(profile_base, diagram))
                    diagram_segments.extend(zip(diagram[:-1], diagram[1:]))
                    diagram_faces.extend(
                        (
                            profile_base[index],
                            profile_base[index + 1],
                            diagram[index + 1],
                            diagram[index],
                        )
                        for index in range(len(profile_base) - 1)
                    )
                    diagram_values.extend(
                        (
                            (color_values[:-1] + color_values[1:])
                            * 0.5
                            / 1000.0
                        ).tolist()
                    )
                diagram_points = np.asarray(diagram_points, dtype=float)
                connector_segments = np.asarray(
                    connector_segments, dtype=float
                )
                diagram_segments = np.asarray(diagram_segments, dtype=float)
                diagram_faces = np.asarray(diagram_faces, dtype=float)
                values_kilo = np.asarray(diagram_values, dtype=float)
            if mode == "Shear":
                norm, color_limit = signed_result_norm(values_kilo)
                cmap = SIGNED_RESULT_COLORMAP
            else:
                norm = nonnegative_result_norm(values_kilo)
                color_limit = norm.vmax
                cmap = MOMENT_RESULT_COLORMAP
            base_collection = Line3DCollection(
                member_segments,
                colors="#475569",
                linewidths=0.8,
                zorder=19,
            )
            diagram_surface = Poly3DCollection(
                diagram_faces,
                facecolors=cmap(norm(values_kilo)),
                edgecolors=RESULT_COLOR_CONFIG["diagram_edge_color"],
                linewidths=RESULT_COLOR_CONFIG["diagram_edge_width"],
                alpha=RESULT_COLOR_CONFIG["diagram_alpha"],
                zsort="average",
                zorder=19,
            )
            diagram_collection = Line3DCollection(
                diagram_segments,
                cmap=cmap,
                norm=norm,
                linewidths=2.4,
                zorder=22,
            )
            diagram_collection.set_array(values_kilo)
            connectors = Line3DCollection(
                connector_segments,
                colors="#9A3412" if mode == "Shear" else "#86198F",
                linewidths=0.55,
                alpha=0.62,
                zorder=21,
            )
            for artist in (
                base_collection,
                diagram_surface,
                connectors,
                diagram_collection,
            ):
                axes.add_collection3d(artist, autolim=False)
                self._force_overlay_artists.append(artist)
            units = "kN" if mode == "Shear" else "kN·m"
            quantity_label = (
                "Signed resultant shear; sign follows dominant local Y/Z component"
                if mode == "Shear"
                else "Resultant bending moment magnitude"
            )
            colorbar_axes = axes.figure.add_axes(
                (0.88, 0.2, 0.025, 0.58), zorder=30
            )
            colorbar = axes.figure.colorbar(
                diagram_collection,
                cax=colorbar_axes,
            )
            colorbar.set_label(
                (
                    "Shear (kN); sign follows dominant local Y/Z"
                    if mode == "Shear"
                    else f"Resultant bending moment ({units})"
                ),
                color=PALETTE["navy"],
            )
            colorbar.ax.tick_params(
                colors=PALETTE["navy"],
                labelsize=8,
            )
            colorbar.ax.yaxis.set_major_formatter(
                FormatStrFormatter("%+.4g" if mode == "Shear" else "%.4g")
            )
            if mode == "Shear":
                colorbar.set_ticks(np.linspace(-color_limit, color_limit, 5))
                colorbar.ax.text(
                    0.5,
                    1.04,
                    "POSITIVE (+)",
                    transform=colorbar.ax.transAxes,
                    ha="center",
                    color=RESULT_COLOR_CONFIG["signed"]["colors"][-1],
                    fontsize=8,
                    fontweight="bold",
                )
                colorbar.ax.text(
                    0.5,
                    -0.07,
                    "NEGATIVE (−)",
                    transform=colorbar.ax.transAxes,
                    ha="center",
                    va="top",
                    color=RESULT_COLOR_CONFIG["signed"]["colors"][0],
                    fontsize=8,
                    fontweight="bold",
                )
            elif peak <= 0.0:
                colorbar.set_ticks((0.0,))
            else:
                colorbar.set_ticks(np.linspace(norm.vmin, norm.vmax, 5))
            colorbar.update_ticks()
            colorbar.ax.set_facecolor(PALETTE["surface"])
            colorbar.ax.patch.set_alpha(0.94)
            colorbar.outline.set_edgecolor(PALETTE["border"])
            self._force_overlay_colorbar = colorbar
            summary = (
                f"{mode.upper()} — {case_id}\n"
                f"{quantity_label}: max {peak:.4g} {units}\n"
                f"Scale {scale * 1000.0:.4g} m/{units} | filled 3D diagram"
            )
            if diagram_points.size:
                self._result_overlay_limits = (
                    axes.get_xlim3d(),
                    axes.get_ylim3d(),
                    axes.get_zlim3d(),
                )
                self._result_overlay_box_aspect = tuple(
                    float(value) for value in axes.get_box_aspect()
                )
                points = np.vstack((coordinates, diagram_points))
                lower = points.min(axis=0)
                upper = points.max(axis=0)
                span = upper - lower
                span[span <= 1e-9] = 1.0
                padding = span * 0.04
                lower -= padding
                upper += padding
                axes.set_xlim3d(float(lower[0]), float(upper[0]))
                axes.set_ylim3d(float(lower[1]), float(upper[1]))
                axes.set_zlim3d(float(lower[2]), float(upper[2]))
                axes.set_box_aspect(tuple(float(value) for value in upper - lower))

        self._force_overlay_label = axes.text2D(
            0.02,
            0.98,
            summary,
            transform=axes.transAxes,
            va="top",
            color=PALETTE["navy"],
            fontsize=9,
            fontweight="bold",
            bbox={"facecolor": PALETTE["surface"], "alpha": 0.88, "edgecolor": "none"},
            zorder=21,
        )
        if self.canvas is not None:
            self.canvas.draw_idle()

    def clear_result_overlay(self) -> None:
        if (
            not self._wind_pressure_artists
            and self._deformed_colorbar is None
            and self._force_overlay_colorbar is None
            and self._deformed_overlay is None
            and self._deformed_overlay_label is None
            and not self._force_overlay_artists
            and self._force_overlay_label is None
            and self._result_overlay_limits is None
        ):
            return
        self.clear_wind_pressure_arrows()
        if self._deformed_colorbar is not None:
            self._deformed_colorbar.ax.remove()
            self._deformed_colorbar = None
        if self._force_overlay_colorbar is not None:
            self._force_overlay_colorbar.ax.remove()
            self._force_overlay_colorbar = None
        if self._deformed_overlay is not None:
            self._deformed_overlay.remove()
            self._deformed_overlay = None
        if self._deformed_overlay_label is not None:
            self._deformed_overlay_label.remove()
            self._deformed_overlay_label = None
        for artist in self._force_overlay_artists:
            artist.remove()
        self._force_overlay_artists.clear()
        if self._force_overlay_label is not None:
            self._force_overlay_label.remove()
            self._force_overlay_label = None
        if self._result_overlay_limits is not None and self.model_view is not None:
            axes = self.model_view.axes
            axes.set_xlim3d(self._result_overlay_limits[0])
            axes.set_ylim3d(self._result_overlay_limits[1])
            axes.set_zlim3d(self._result_overlay_limits[2])
            if self._result_overlay_box_aspect is not None:
                axes.set_box_aspect(self._result_overlay_box_aspect)
        self._result_overlay_limits = None
        self._result_overlay_box_aspect = None
        self._deformed_base_coordinates = None
        self._deformed_endpoint_indices = None
        self._deformed_displacement_xyz = None
        self._deformed_member_displacements_mm = None
        if self.canvas is not None:
            self.canvas.draw_idle()

    def clear_deformed_shape(self) -> None:
        self.clear_result_overlay()

    def set_fullscreen_active(self, active: bool) -> None:
        self._fullscreen_active = bool(active)
        button = getattr(self, "fullscreen_toggle", None)
        if button is None:
            return
        button.blockSignals(True)
        button.setChecked(self._fullscreen_active)
        button.setText("Exit full screen" if self._fullscreen_active else "Full screen")
        button.blockSignals(False)

    def _set_view(self, elevation: float, azimuth: float) -> None:
        if self.model_view is not None:
            self.model_view.axes.view_init(elev=elevation, azim=azimuth)
            self.reset_view()
            self._push_camera_state()
            self.model_view.figure.canvas.draw_idle()

    def _step_zoom(self, direction: int) -> None:
        factor = self.rotate_step.value()
        self._zoom_camera(factor if direction > 0 else 1.0 / factor)
        self._push_camera_state()

    def _camera_state(self) -> tuple[float, float, float, float, float, float]:
        axes = self.model_view.axes
        return (
            self._camera_zoom,
            axes._camera_pan[0],
            axes._camera_pan[1],
            axes.elev,
            axes.azim,
            axes.roll,
        )

    def _push_camera_state(self) -> None:
        if self.model_view is None:
            return
        state = self._camera_state()
        if (
            self._camera_history_index >= 0
            and np.allclose(self._camera_history[self._camera_history_index], state)
        ):
            return
        del self._camera_history[self._camera_history_index + 1 :]
        self._camera_history.append(state)
        self._camera_history_index = len(self._camera_history) - 1
        if self.toolbar is not None:
            self.toolbar.update_camera_history()

    def _apply_camera_state(
        self, state: tuple[float, float, float, float, float, float]
    ) -> None:
        if self.model_view is None:
            return
        self._camera_zoom = state[0]
        axes = self.model_view.axes
        axes._camera_pan = (state[1], state[2])
        axes.view_init(elev=state[3], azim=state[4], roll=state[5])
        if self._home_box_aspect is not None:
            axes.set_box_aspect(self._home_box_aspect, zoom=self._camera_zoom)
        self._update_node_marker_size()
        self.model_view.figure.canvas.draw_idle()

    def _step_camera_history(self, direction: int) -> None:
        target = self._camera_history_index + direction
        if 0 <= target < len(self._camera_history):
            self._camera_history_index = target
            self._apply_camera_state(self._camera_history[target])
            if self.toolbar is not None:
                self.toolbar.update_camera_history()

    def _set_camera_mode(self, mode: Optional[str]) -> None:
        self._camera_mode = mode
        self._sync_camera_toolbar_actions()
        if self._zoom_rubber_band is not None:
            self._zoom_rubber_band.hide()
        if self.canvas is not None:
            if mode == "zoom":
                self.canvas.setCursor(Qt.CursorShape.CrossCursor)
            elif mode == "pan":
                self.canvas.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.canvas.unsetCursor()
        if self.model_view is not None:
            self.model_view.axes.mouse_init(
                rotate_btn=1 if mode is None else [],
                pan_btn=[],
                zoom_btn=[],
            )

    def _sync_camera_toolbar_actions(self) -> None:
        if self.toolbar is None:
            return
        self.toolbar._actions["zoom"].setChecked(self._camera_mode == "zoom")
        self.toolbar._actions["pan"].setChecked(self._camera_mode == "pan")

    def _zoom_camera(
        self, factor: float, anchor: Optional[tuple[float, float]] = None
    ) -> None:
        if self.model_view is None:
            return
        axes = self.model_view.axes
        old_zoom = self._camera_zoom
        self._camera_zoom = float(
            np.clip(old_zoom * factor, _MIN_CAMERA_ZOOM, _MAX_CAMERA_ZOOM)
        )
        ratio = self._camera_zoom / old_zoom
        pan_x, pan_y = axes._camera_pan
        if anchor is not None:
            pan_x += (1.0 - ratio) * (anchor[0] - pan_x)
            pan_y += (1.0 - ratio) * (anchor[1] - pan_y)
            axes._camera_pan = (pan_x, pan_y)
        if self._home_box_aspect is not None:
            axes.set_box_aspect(self._home_box_aspect, zoom=self._camera_zoom)
        self._update_node_marker_size()
        self.model_view.figure.canvas.draw_idle()

    def _zoom_at_pointer(self, event: object) -> None:
        if (
            self.model_view is None
            or event.inaxes is not self.model_view.axes
        ):
            return
        delta = float(getattr(event, "step", 0.0))
        if delta == 0.0:
            delta = 1.0 if getattr(event, "button", None) == "up" else -1.0
        axes = self.model_view.axes
        anchor = (
            2.0 * (event.x - axes.bbox.x0) / max(axes.bbox.width, 1.0) - 1.0,
            2.0 * (event.y - axes.bbox.y0) / max(axes.bbox.height, 1.0) - 1.0,
        )
        self._zoom_camera(1.12 ** delta, anchor)
        self._push_camera_state()

    @staticmethod
    def _button_number(button: object) -> Optional[int]:
        try:
            return int(button)
        except (TypeError, ValueError):
            return None

    def _camera_button_press(self, event: object) -> None:
        if self.model_view is None or event.inaxes is not self.model_view.axes:
            return
        button = self._button_number(event.button)
        if self._camera_mode == "pan" or button in (2, 3):
            action = "pan"
        elif self._camera_mode == "zoom" and button == 1:
            action = "box_zoom"
        else:
            action = "rotate"
        self._camera_drag = {
            "action": action,
            "button": button,
            "x": float(event.x),
            "y": float(event.y),
            "start_x": float(event.x),
            "start_y": float(event.y),
        }
        self._begin_interaction_preview()

    def _camera_motion(self, event: object) -> None:
        drag = self._camera_drag
        if drag is None or self.model_view is None:
            return
        axes = self.model_view.axes
        x, y = float(event.x), float(event.y)
        delta_x = x - float(drag["x"])
        delta_y = y - float(drag["y"])
        drag["x"], drag["y"] = x, y
        if drag["action"] == "pan":
            pan_x, pan_y = axes._camera_pan
            axes._camera_pan = (
                pan_x + 2.0 * delta_x / max(axes.bbox.width, 1.0),
                pan_y + 2.0 * delta_y / max(axes.bbox.height, 1.0),
            )
            self.model_view.figure.canvas.draw_idle()
        elif drag["action"] == "box_zoom":
            self._update_zoom_rubber_band(
                float(drag["start_x"]),
                float(drag["start_y"]),
                x,
                y,
            )
        elif drag["action"] == "zoom":
            self._zoom_camera(
                float(np.exp(delta_y / max(axes.bbox.height, 1.0) * 2.0))
            )

    def _update_zoom_rubber_band(
        self, start_x: float, start_y: float, end_x: float, end_y: float
    ) -> None:
        if self.model_view is None or self.canvas is None:
            return
        axes = self.model_view.axes
        x0 = float(np.clip(start_x, axes.bbox.x0, axes.bbox.x1))
        x1 = float(np.clip(end_x, axes.bbox.x0, axes.bbox.x1))
        y0 = float(np.clip(start_y, axes.bbox.y0, axes.bbox.y1))
        y1 = float(np.clip(end_y, axes.bbox.y0, axes.bbox.y1))
        pixel_ratio = float(self.canvas.device_pixel_ratio or 1.0)
        widget_top = self.canvas.height() - max(y0, y1) / pixel_ratio
        widget_bottom = self.canvas.height() - min(y0, y1) / pixel_ratio
        left = int(round(min(x0, x1) / pixel_ratio))
        top = int(round(widget_top))
        width = max(1, int(round(abs(x1 - x0) / pixel_ratio)))
        height = max(1, int(round(widget_bottom - widget_top)))
        if self._zoom_rubber_band is not None:
            self._zoom_rubber_band.setGeometry(QRect(left, top, width, height))
            self._zoom_rubber_band.show()
            self._zoom_rubber_band.raise_()

    def _zoom_to_selection(
        self, start_x: float, start_y: float, end_x: float, end_y: float
    ) -> None:
        if self.model_view is None:
            return
        axes = self.model_view.axes
        x0 = float(np.clip(start_x, axes.bbox.x0, axes.bbox.x1))
        x1 = float(np.clip(end_x, axes.bbox.x0, axes.bbox.x1))
        y0 = float(np.clip(start_y, axes.bbox.y0, axes.bbox.y1))
        y1 = float(np.clip(end_y, axes.bbox.y0, axes.bbox.y1))
        width = abs(x1 - x0)
        height = abs(y1 - y0)
        center_x = 0.5 * (x0 + x1)
        center_y = 0.5 * (y0 + y1)
        anchor = (
            2.0 * (center_x - axes.bbox.x0) / max(axes.bbox.width, 1.0) - 1.0,
            2.0 * (center_y - axes.bbox.y0) / max(axes.bbox.height, 1.0) - 1.0,
        )
        if max(width, height) < _ZOOM_BOX_CLICK_THRESHOLD_PX:
            self._zoom_camera(self.rotate_step.value(), anchor)
            return
        factor = min(
            axes.bbox.width / max(width, 1.0),
            axes.bbox.height / max(height, 1.0),
        )
        self._zoom_camera(max(1.0, factor * 0.95), anchor)

    def _camera_button_release(self, event: object) -> None:
        drag = self._camera_drag
        if drag is None:
            return
        if drag["action"] == "box_zoom":
            event_x = getattr(event, "x", None)
            event_y = getattr(event, "y", None)
            end_x = float(drag["x"] if event_x is None else event_x)
            end_y = float(drag["y"] if event_y is None else event_y)
            self._zoom_to_selection(
                float(drag["start_x"]),
                float(drag["start_y"]),
                end_x,
                end_y,
            )
            if self._zoom_rubber_band is not None:
                self._zoom_rubber_band.hide()
        self._camera_drag = None
        self._end_interaction_preview()
        self._sync_camera_toolbar_actions()
        self._push_camera_state()

    def _begin_interaction_preview(self) -> None:
        if self.model_view is None or self._preview_node_visibility is not None:
            return
        node_artist = self.model_view.node_artist
        self._preview_node_visibility = node_artist.get_visible()
        node_artist.set_visible(False)
        self._preview_linewidths = []
        for artist in self.model_view.member_metadata:
            if artist.get_visible() and hasattr(artist, "get_linewidths"):
                widths = np.asarray(artist.get_linewidths(), dtype=float).copy()
                self._preview_linewidths.append((artist, widths))
                artist.set_linewidths(np.maximum(widths * 0.6, 0.25))

    def _end_interaction_preview(self) -> None:
        if self.model_view is None:
            return
        for artist, widths in self._preview_linewidths:
            artist.set_linewidths(widths)
        self._preview_linewidths.clear()
        if self._preview_node_visibility is not None:
            self.model_view.node_artist.set_visible(self._preview_node_visibility)
            self._preview_node_visibility = None
        self.model_view.figure.canvas.draw_idle()

    def set_axes_visible(self, visible: bool) -> None:
        self.axes_toggle.setChecked(bool(visible))
        if self.model_view is not None:
            if visible:
                self.model_view.axes.set_axis_on()
            else:
                self.model_view.axes.set_axis_off()
            self.model_view.figure.canvas.draw_idle()

    def _update_node_marker_size(self) -> None:
        if self.model_view is None:
            return
        size = float(np.clip(12.0 * self._camera_zoom**1.25, 4.0, 36.0))
        self.model_view.node_artist.set_sizes([size])
        self.model_view.node_artist.set_linewidths([0.5])

    def capture_display_settings(self) -> dict[str, object]:
        member_groups = {}
        if self.model_view is not None:
            member_groups = {
                label.removeprefix("Type: "): visible
                for label, visible in self.model_view.visibility.items()
                if label.startswith("Type: ")
            }
        return {
            "members_visible": self._members_visible,
            "wireframe_visible": self._wireframe_visible,
            "rendered_visible": self._rendered_visible,
            "rendered_supported": self._rendered_support_error() is None,
            "rendered_tooltip": self._rendered_support_error()
            or "Rendered I-section members using the model's section dimensions.",
            "member_label": self._member_label,
            "member_label_location": self._member_label_location,
            "member_label_options": self._member_label_options(),
            "hide_member_labels_when_zoomed_out": (
                self._hide_member_labels_when_zoomed_out
            ),
            "member_color": self._member_color,
            "member_color_options": self._member_color_options(),
            "show_member_legend": self._show_member_legend,
            "nodes": self.nodes_toggle.isChecked(),
            "node_labels": self.labels_toggle.isChecked(),
            "supports": self.supports_toggle.isChecked(),
            "global_axes": self.axes_toggle.isChecked(),
            "member_groups": member_groups,
            "section_preview": self.extruded_toggle.isChecked(),
            "member_opacity": self._member_opacity,
            "elevation_min": self.z_min_slider.value(),
            "elevation_max": self.z_max_slider.value(),
            "elevation_min_limit": self.z_min_slider.minimum(),
            "elevation_max_limit": self.z_max_slider.maximum(),
            "loads": self.loads_toggle.isChecked(),
            "load_labels": self.load_labels_toggle.isChecked(),
            "load_case": self.load_case_selector.currentText(),
            "load_cases": sorted(self.model.load_cases) if self.model is not None else [],
            "load_scale": self.load_scale.value(),
        }

    def apply_display_settings(self, settings: dict[str, object]) -> None:
        self._set_members_visible(bool(settings.get("members_visible", True)))
        self._set_display_modes(
            bool(settings.get("wireframe_visible", True)),
            bool(settings.get("rendered_visible", False)),
        )
        self._member_label = str(settings.get("member_label", "none"))
        self._member_label_location = str(
            settings.get("member_label_location", "center")
        )
        self._hide_member_labels_when_zoomed_out = bool(
            settings.get("hide_member_labels_when_zoomed_out", True)
        )
        self._member_color = str(settings.get("member_color", "none"))
        self._show_member_legend = bool(
            settings.get("show_member_legend", False)
        )
        self.legend_toggle.blockSignals(True)
        self.legend_toggle.setChecked(self._show_member_legend)
        self.legend_toggle.blockSignals(False)
        self.legend_toggle.blockSignals(True)
        self.legend_toggle.setChecked(self._show_member_legend)
        self.legend_toggle.blockSignals(False)
        self._apply_member_colors()
        self._update_member_display()
        for widget, key in (
            (self.nodes_toggle, "nodes"),
            (self.labels_toggle, "node_labels"),
            (self.supports_toggle, "supports"),
            (self.loads_toggle, "loads"),
            (self.load_labels_toggle, "load_labels"),
        ):
            widget.setChecked(bool(settings[key]))
        self.set_axes_visible(bool(settings["global_axes"]))
        load_case = str(settings["load_case"])
        if load_case and self.load_case_selector.findText(load_case) >= 0:
            self.load_case_selector.setCurrentText(load_case)
        self.load_scale.setValue(int(settings["load_scale"]))
        self.z_min_slider.setValue(int(settings["elevation_min"]))
        self.z_max_slider.setValue(int(settings["elevation_max"]))
        self._set_elevation_filter()

        groups = settings["member_groups"]
        if self.model_view is not None and isinstance(groups, dict):
            for name, visible in groups.items():
                group = f"Type: {name}"
                if group in self.model_view.visibility:
                    self.model_view.set_visible(group, bool(visible))
        self._set_member_opacity(int(settings["member_opacity"]))

    def _set_members_visible(self, visible: bool) -> None:
        self._members_visible = bool(visible)
        if self.model_view is not None:
            self.model_view.set_members_visible(self._members_visible)
        if self.canvas is not None:
            self.canvas.draw_idle()

    def _rendered_support_error(self) -> Optional[str]:
        if self.model is None or not self.model.members:
            return "Not defined in model: no members are available."
        signature = tuple(
            sorted((member.id, member.section_label or "") for member in self.model.members.values())
        )
        if (
            self._rendered_support_cache is not None
            and self._rendered_support_cache[0] == signature
        ):
            return self._rendered_support_cache[1] or None
        try:
            section_labels = sorted({label for _, label in signature})
            if any(not label for label in section_labels):
                raise ValueError("one or more members have no section assignment")
            for label in section_labels:
                load_section(label)
        except (OSError, ValueError) as error:
            message = f"Not defined in model: section geometry unavailable ({error})."
            self._rendered_support_cache = (signature, message)
            return message
        self._rendered_support_cache = (signature, "")
        return None

    def _ensure_rendered_members(self) -> bool:
        if self.model is None or self.model_view is None:
            return False
        if self.model_view.rendered_artists:
            return True
        axes = self.model_view.axes
        was_at_home = self._home_limits is not None and all(
            np.allclose(current, home)
            for current, home in zip(
                (
                    axes.get_xlim3d(),
                    axes.get_ylim3d(),
                    axes.get_zlim3d(),
                ),
                self._home_limits,
            )
        ) and np.isclose(self._camera_zoom, 1.0) and np.allclose(
            axes._camera_pan, (0.0, 0.0)
        )
        error = self._rendered_support_error()
        if error is not None:
            self.display_warning.emit(error)
            return False
        try:
            add_rendered_section_members(self.model, self.model_view)
        except (OSError, ValueError) as error:
            self.display_warning.emit(
                f"Rendered view could not be created; wireframe settings are unchanged: {error}"
            )
            return False
        if was_at_home:
            self._fit_axes_to_geometry()
            self._home_limits = (
                axes.get_xlim3d(),
                axes.get_ylim3d(),
                axes.get_zlim3d(),
            )
            self._home_box_aspect = tuple(
                limit[1] - limit[0] for limit in self._home_limits
            )
        self._set_model_artist_clipping()
        return True

    def _set_display_modes(self, wireframe: bool, rendered: bool) -> None:
        self._wireframe_visible = bool(wireframe)
        self._rendered_visible = bool(rendered)
        if self._rendered_visible and not self._ensure_rendered_members():
            self._rendered_visible = False
            self._wireframe_visible = True
        if self.model_view is not None:
            self.model_view.set_display_modes(
                self._wireframe_visible, self._rendered_visible
            )
            self._apply_member_colors()
        if self.canvas is not None:
            self.canvas.draw_idle()

    def _member_label_options(self) -> list[tuple[str, str]]:
        options = [("None", "none"), ("Member ID", "member_id")]
        if self.model is None or not self.model.members:
            return options
        members = tuple(self.model.members.values())
        if all(member.section_label for member in members):
            options.extend(
                (("Section Set", "section_set"), ("Section Shape", "section_shape"))
            )
        if all(member.material_label for member in members):
            options.append(("Material", "material"))
        options.extend(
            (
                ("Local Axes", "local_axes"),
                ("Member Type", "member_type"),
                ("Length", "length"),
                ("Orientation Angle", "orientation"),
                ("Node i-j Numbers", "node_numbers"),
            )
        )
        if self.model.nodes and all(
            node.story is not None for node in self.model.nodes.values()
        ):
            options.append(("Story / Level", "story"))
        return options

    def _member_color_options(self) -> list[tuple[str, str]]:
        options = [("None / Single color", "none")]
        if self.model is None or not self.model.members:
            return options
        members = tuple(self.model.members.values())
        if all(self._member_function(member.member_type) for member in members):
            options.append(("Function", "function"))
        options.append(("Member Type", "member_type"))
        if all(member.section_label for member in members):
            options.append(("Section Set", "section_set"))
        if all(member.material_label for member in members):
            options.append(("Material", "material"))
        options.extend(
            (("Orientation (X / Y / Z)", "orientation"), ("Length range", "length"))
        )
        if self.model.nodes and all(
            node.story is not None for node in self.model.nodes.values()
        ):
            options.append(("Story / Level", "story"))
        return options

    @staticmethod
    def _member_function(member_type: str) -> str:
        normalized = member_type.upper()
        if "OUTRIGGER" in normalized:
            return "Outrigger"
        if normalized.startswith("COLUMN"):
            return "Column"
        if normalized.startswith("BEAM"):
            return "Beam"
        if normalized.startswith("GIRDER"):
            return "Girder"
        if normalized.startswith("BRACE"):
            return "Brace"
        if normalized.startswith("BRIDGE"):
            return "Skybridge"
        if normalized.startswith("SPIRE"):
            return "Spire"
        return ""

    def _member_color_categories(self) -> dict[int, str]:
        if self.model is None:
            return {}
        members = tuple(self.model.members.values())
        if self._member_color == "member_type":
            return {member.id: member.member_type for member in members}
        if self._member_color == "function":
            return {
                member.id: self._member_function(member.member_type)
                for member in members
                if self._member_function(member.member_type)
            }
        if self._member_color == "section_set":
            return {
                member.id: member.section_label
                for member in members
                if member.section_label
            }
        if self._member_color == "material":
            return {
                member.id: member.material_label
                for member in members
                if member.material_label
            }
        if self._member_color == "story":
            return {
                member.id: str(self.model.nodes[member.start].story)
                for member in members
                if self.model.nodes[member.start].story is not None
            }
        if self._member_color == "orientation":
            categories = {}
            for member in members:
                start = self.model.nodes[member.start]
                end = self.model.nodes[member.end]
                vector = np.abs(
                    np.asarray((end.x - start.x, end.y - start.y, end.z - start.z))
                )
                categories[member.id] = "XYZ"[int(np.argmax(vector))]
            return categories
        if self._member_color == "length":
            lengths = {
                member.id: float(
                    np.linalg.norm(
                        np.asarray(
                            (
                                self.model.nodes[member.end].x
                                - self.model.nodes[member.start].x,
                                self.model.nodes[member.end].y
                                - self.model.nodes[member.start].y,
                                self.model.nodes[member.end].z
                                - self.model.nodes[member.start].z,
                            )
                        )
                    )
                )
                for member in members
            }
            values = np.asarray(list(lengths.values()), dtype=float)
            minimum, maximum = float(values.min()), float(values.max())
            if maximum - minimum <= 1e-12:
                label = f"{minimum:.3g} m"
                return {member_id: label for member_id in lengths}
            first, second = np.quantile(values, (1 / 3, 2 / 3))
            names = (
                f"Short (≤ {first:.3g} m)",
                f"Medium ({first:.3g}-{second:.3g} m)",
                f"Long (> {second:.3g} m)",
            )
            return {
                member_id: names[int(np.searchsorted((first, second), length, side="left"))]
                for member_id, length in lengths.items()
            }
        return {}

    def _apply_member_colors(self) -> None:
        if self.model is None or self.model_view is None:
            return
        available = {value for _, value in self._member_color_options()}
        if self._member_color not in available:
            self.display_warning.emit(
                f"Member color coding {self._member_color!r} is not defined in model; "
                "using None."
            )
            self._member_color = "none"
        category_by_member = self._member_color_categories()
        member_ids = {
            entry[0]
            for entries in self.model_view.member_metadata.values()
            for entry in entries
        }
        if self._member_color != "none" and set(category_by_member) != member_ids:
            self.display_warning.emit(
                f"Member color coding {self._member_color!r} has missing values; "
                "using None."
            )
            self._member_color = "none"
            category_by_member = {}

        if self._member_color == "none":
            category_by_member = {
                member.id: member.member_type
                for member in self.model.members.values()
            }
        categories = sorted(
            set(category_by_member.values()),
            key=self._legend_sort_key,
        )
        colors_by_category = {
            category: self._category_color(index)
            for index, category in enumerate(categories)
        }
        for artist, metadata in self.model_view.member_metadata.items():
            if artist in self.model_view.rendered_artists:
                face_member_ids = self.model_view.rendered_face_member_ids[artist]
                face_colors = [
                    colors_by_category[category_by_member[member_id]]
                    for member_id in face_member_ids
                ]
                artist.set_facecolor(face_colors)
                artist.set_edgecolor(face_colors)
            else:
                artist.set_color(
                    [colors_by_category[category_by_member[entry[0]]] for entry in metadata]
                )

        self._legend_entries = [
            (str(category), colors_by_category[category])
            for category in categories
        ]
        title = (
            "Member Type"
            if self._member_color == "none"
            else self._member_color.replace("_", " ").title()
        )
        self._refresh_legend_panel(title)
        self._refresh_label_legend()
        if self.canvas is not None:
            self.canvas.draw_idle()

    @staticmethod
    def _legend_sort_key(category: str) -> tuple[object, ...]:
        import re

        parts = re.split(r"(\d+)", str(category).upper())
        return tuple(
            (0, int(part)) if part.isdigit() else (1, part)
            for part in parts
        )

    @staticmethod
    def _category_color(index: int) -> str:
        if index < len(_MEMBER_COLOR_PALETTE):
            return _MEMBER_COLOR_PALETTE[index]
        hue = ((index - len(_MEMBER_COLOR_PALETTE)) * 0.61803398875 + 0.13) % 1.0
        red, green, blue = colorsys.hsv_to_rgb(hue, 0.62, 0.72)
        return f"#{round(red * 255):02X}{round(green * 255):02X}{round(blue * 255):02X}"

    def _update_member_display(self) -> None:
        if self.model is None or self.model_view is None:
            return
        available = {value for _, value in self._member_label_options()}
        if self._member_label not in available:
            self.display_warning.emit(
                f"Member label {self._member_label!r} is not defined in model; "
                "using None."
            )
            self._member_label = "none"
        if self._member_label_location not in {"center", "start", "end"}:
            self.display_warning.emit(
                "Member label location is invalid; using Centered."
            )
            self._member_label_location = "center"

        axes = self.model_view.axes
        for artist in self._member_label_artists.values():
            artist.remove()
        self._member_label_artists.clear()
        self._member_label_ids = ()
        if self._local_axes_artist is not None:
            self._local_axes_artist.remove()
            self._local_axes_artist = None
        if self._member_label == "local_axes":
            self._local_axes_artist = Line3DCollection(
                [[(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]],
                linewidths=1.2,
            )
            axes.add_collection3d(self._local_axes_artist)
        self._refresh_member_labels()
        self._label_legend_entries = self._member_label_legend_entries()
        self._refresh_label_legend()
        if self.canvas is not None:
            self.canvas.draw_idle()

    def _member_label_text(self, member_id: int) -> str:
        member = self.model.members[member_id]
        start = self.model.nodes[member.start]
        end = self.model.nodes[member.end]
        if self._member_label == "member_id":
            return str(member.id)
        if self._member_label in {"section_set", "section_shape"}:
            return member.section_label or ""
        if self._member_label == "material":
            return member.material_label or ""
        if self._member_label == "member_type":
            return member.member_type
        if self._member_label == "length":
            length = np.linalg.norm(
                np.asarray((end.x - start.x, end.y - start.y, end.z - start.z))
            )
            return f"{length:.3g} m"
        if self._member_label == "orientation":
            return f"β {member.beta_deg:g}°"
        if self._member_label == "node_numbers":
            return f"{member.start}-{member.end}"
        if self._member_label == "story":
            if start.story == end.story:
                return f"Story {start.story}"
            return f"Story {start.story}-{end.story}"
        return ""

    def _refresh_member_labels(self, _event: object = None) -> None:
        if (
            self.model is None
            or self.model_view is None
            or self._member_label == "none"
            or not self._members_visible
        ):
            for artist in self._member_label_artists.values():
                artist.set_visible(False)
            if self._local_axes_artist is not None:
                self._local_axes_artist.set_visible(False)
            return

        axes = self.model_view.axes
        members = sorted(self.model.members.values(), key=lambda item: item.id)
        member_ids = []
        positions = []
        member_by_id = {}
        for member in members:
            start = self.model.nodes[member.start]
            end = self.model.nodes[member.end]
            start_point = np.asarray((start.x, start.y, start.z), dtype=float)
            end_point = np.asarray((end.x, end.y, end.z), dtype=float)
            if self._member_label_location == "start":
                point = start_point
            elif self._member_label_location == "end":
                point = end_point
            else:
                point = (start_point + end_point) * 0.5
            member_ids.append(member.id)
            positions.append(point)
            member_by_id[member.id] = member

        coordinates = np.asarray(
            [(node.x, node.y, node.z) for node in self.model.nodes.values()],
            dtype=float,
        )
        x, y, _ = proj3d.proj_transform(
            coordinates[:, 0], coordinates[:, 1], coordinates[:, 2], axes.get_proj()
        )
        projected_nodes = axes.transData.transform(np.column_stack((x, y)))
        screen_span = np.ptp(projected_nodes, axis=0)
        if (
            self._hide_member_labels_when_zoomed_out
            and max(screen_span, default=0.0) < 160
        ):
            selected = []
        else:
            point_array = np.asarray(positions)
            px, py, _ = proj3d.proj_transform(
                point_array[:, 0],
                point_array[:, 1],
                point_array[:, 2],
                axes.get_proj(),
            )
            projected = axes.transData.transform(np.column_stack((px, py)))
            bounds = axes.bbox
            occupied: set[tuple[int, int]] = set()
            selected = []
            for index, (screen_x, screen_y) in enumerate(projected):
                if not (
                    bounds.x0 <= screen_x <= bounds.x1
                    and bounds.y0 <= screen_y <= bounds.y1
                ):
                    continue
                cell = (int(screen_x // 38), int(screen_y // 18))
                if cell in occupied:
                    continue
                occupied.add(cell)
                selected.append(index)
                if len(selected) == 400:
                    break

        selected_ids = tuple(member_ids[index] for index in selected)
        selected_positions = {
            member_ids[index]: positions[index] for index in selected
        }
        if self._member_label == "local_axes":
            if self._local_axes_artist is None:
                return
            if selected_ids != self._member_label_ids:
                segments = []
                colors = []
                axis_colors = (
                    PALETTE["royal"],
                    PALETTE["steel"],
                    PALETTE["sky"],
                )
                axis_length = max(float(np.ptp(coordinates, axis=0).max()), 1.0) * 0.012
                for member_id in selected_ids:
                    member = member_by_id[member_id]
                    start = self.model.nodes[member.start]
                    end = self.model.nodes[member.end]
                    basis = local_axes(
                        (start.x, start.y, start.z),
                        (end.x, end.y, end.z),
                        member.beta_deg,
                    )
                    origin = selected_positions[member_id]
                    for vector, color in zip(basis, axis_colors):
                        tip = origin + vector * axis_length
                        wing = axis_length * 0.22
                        side = np.cross(vector, (0.0, 0.0, 1.0))
                        if np.linalg.norm(side) <= 1e-12:
                            side = np.cross(vector, (0.0, 1.0, 0.0))
                        side = side / np.linalg.norm(side) * wing * 0.3
                        segments.extend(
                            (
                                [origin, tip],
                                [tip, tip - vector * wing + side],
                                [tip, tip - vector * wing - side],
                            )
                        )
                        colors.extend((color, color, color))
                self._local_axes_artist.set_segments(segments)
                self._local_axes_artist.set_color(colors)
                self._member_label_ids = selected_ids
            self._local_axes_artist.set_visible(bool(selected_ids))
            return

        label_colors = self._member_label_category_colors()
        for member_id in tuple(self._member_label_artists):
            if member_id not in selected_positions:
                self._member_label_artists.pop(member_id).remove()
        for member_id in selected_ids:
            point = selected_positions[member_id]
            artist = self._member_label_artists.get(member_id)
            color = label_colors.get(
                self._member_label_text(member_id), PALETTE["navy"]
            )
            if artist is None:
                artist = axes.text(
                    point[0],
                    point[1],
                    point[2],
                    self._member_label_text(member_id),
                    fontsize=6,
                    color=color,
                    bbox={
                        "facecolor": PALETTE["surface"],
                        "alpha": 0.75,
                        "pad": 1,
                        "edgecolor": color,
                    },
                )
                self._member_label_artists[member_id] = artist
            else:
                artist.set_color(color)
                if artist.get_bbox_patch() is not None:
                    artist.get_bbox_patch().set_edgecolor(color)
            artist.set_visible(True)
        self._member_label_ids = selected_ids
    def _set_member_opacity(self, percentage: int) -> None:
        self._member_opacity = max(20, min(100, int(percentage)))
        if self.model_view is None:
            return
        alpha = self._member_opacity / 100.0
        for artist in self.model_view.member_metadata:
            artist.set_alpha(alpha)
        self.model_view.figure.canvas.draw_idle()

    def _set_elevation_filter(self) -> None:
        if self.model_view is None:
            return
        low = min(self.z_min_slider.value(), self.z_max_slider.value()) / 100.0
        high = max(self.z_min_slider.value(), self.z_max_slider.value()) / 100.0
        self.z_min_label.setText(f"Z min: {low:g} m")
        self.z_max_label.setText(f"Z max: {high:g} m")
        self.model_view.set_elevation_filter(low, high)

    def _cache_coordinate_nodes(self, _event: object = None) -> None:
        if self.model is None or self.model_view is None:
            self._projected_node_pixels = np.empty((0, 2), dtype=float)
            self._coordinate_node_values = np.empty((0, 3), dtype=float)
            return
        nodes = list(self.model.nodes.values())
        coordinates = np.asarray(
            [(node.x, node.y, node.z) for node in nodes], dtype=float
        )
        x, y, _ = proj3d.proj_transform(
            coordinates[:, 0],
            coordinates[:, 1],
            coordinates[:, 2],
            self.model_view.axes.get_proj(),
        )
        self._projected_node_pixels = self.model_view.axes.transData.transform(
            np.column_stack((x, y))
        )
        self._coordinate_node_values = coordinates

    def _update_coordinate_readout(self, event: object) -> None:
        if self.model_view is None or self.coordinate_readout is None:
            return
        if event.inaxes is not self.model_view.axes or not len(self._projected_node_pixels):
            return
        pointer = np.asarray((event.x, event.y), dtype=float)
        distances = np.linalg.norm(self._projected_node_pixels - pointer, axis=1)
        nearest = int(np.argmin(distances))
        if distances[nearest] > 24:
            self.coordinate_readout.setText("X: —    Y: —    Z: —")
            return
        x, y, z = self._coordinate_node_values[nearest]
        self.coordinate_readout.setText(
            f"X: {x:.3f} m    Y: {y:.3f} m    Z: {z:.3f} m"
        )

    def _fit_axes_to_canvas(self) -> None:
        if self.model_view is None or self.canvas is None:
            return
        axes = self.model_view.axes
        axes.set_position((0.0, 0.0, 1.0, 1.0))
        for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
            axis.labelpad = -4
            axis.label.set_size(7)
        axes.tick_params(labelsize=6, pad=-2)
        self.canvas.draw_idle()

    def _set_model_artist_clipping(self, _event: object = None) -> None:
        if self.model_view is None:
            return
        axes = self.model_view.axes
        for artist in (*axes.collections, *axes.lines, *axes.texts):
            artist.set_clip_on(False)

    def _fit_axes_to_geometry(self) -> None:
        if self.model is None or self.model_view is None or not self.model.nodes:
            return
        axes = self.model_view.axes
        point_sets = [
            np.asarray(
                [(node.x, node.y, node.z) for node in self.model.nodes.values()],
                dtype=float,
            )
        ]
        load_artists = set(self.model_view.load_artists)

        def append_points(values: object) -> None:
            points = np.asarray(values, dtype=float)
            if points.size == 0 or points.shape[-1] != 3:
                return
            points = points.reshape((-1, 3))
            points = points[np.isfinite(points).all(axis=1)]
            if len(points):
                point_sets.append(points)

        for artist in axes.collections:
            if artist in load_artists:
                continue
            # 3D collections keep their source vertices separately from 2D paths.
            for attribute in ("_segments3d", "_faces"):
                geometry = getattr(artist, attribute, None)
                if geometry is not None:
                    for segment in geometry:
                        append_points(segment)
            offsets = getattr(artist, "_offsets3d", None)
            if offsets is not None:
                append_points(np.column_stack(offsets))
        for line in axes.lines:
            get_data_3d = getattr(line, "get_data_3d", None)
            if callable(get_data_3d):
                append_points(np.column_stack(get_data_3d()))

        coordinates = np.concatenate(point_sets, axis=0)
        minimum = coordinates.min(axis=0)
        maximum = coordinates.max(axis=0)
        spans = maximum - minimum
        padding = np.where(spans > 1e-9, spans * 0.04, 0.5)
        limits = tuple(
            (
                float(minimum[index] - padding[index]),
                float(maximum[index] + padding[index]),
            )
            for index in range(3)
        )
        axes.set_xlim3d(limits[0])
        axes.set_ylim3d(limits[1])
        axes.set_zlim3d(limits[2])
        self._home_box_aspect = tuple(
            limit[1] - limit[0] for limit in limits
        )
        axes.set_box_aspect(
            self._home_box_aspect, zoom=self._camera_zoom
        )

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)
        self._update_view_options_density()
        self._fit_timer.start(0)

    def _update_view_options_density(self) -> None:
        view_bar = self._view_options_bar
        if view_bar is None or self._view_step_label is None:
            return
        compact = self.width() - 8 < 980
        if compact == self._view_toolbar_compact:
            return

        self._view_toolbar_compact = compact
        view_bar.setProperty("compact", compact)
        layout = view_bar.layout()
        if layout is not None:
            layout.setContentsMargins(
                1 if compact else 2,
                1,
                1 if compact else 2,
                1,
            )
            layout.setSpacing(4 if compact else 26)
        if self._view_preset_layout is not None:
            self._view_preset_layout.setSpacing(2 if compact else 8)
        if self._view_zoom_layout is not None:
            self._view_zoom_layout.setSpacing(1 if compact else 8)
        if self._view_display_layout is not None:
            self._view_display_layout.setSpacing(2 if compact else 14)

        for button in self._view_preset_buttons:
            button.setFixedWidth(32 if compact else 50)
        for button in self._view_zoom_buttons:
            button.setFixedWidth(22 if compact else 36)
        self._view_step_label.setFixedWidth(22 if compact else 32)
        self.rotate_step.setFixedWidth(72 if compact else 110)
        self.fullscreen_toggle.setFixedWidth(74 if compact else 108)
        view_bar.setStyleSheet(
            _VIEW_OPTIONS_COMPACT_STYLESHEET if compact else ""
        )

        style = view_bar.style()
        style.unpolish(view_bar)
        style.polish(view_bar)
        view_bar.updateGeometry()

    def _inspect_pick(self, event: PickEvent) -> None:
        artist = event.artist
        if self.model_view is None:
            return
        if artist is self.model_view.node_artist:
            index = int(event.ind[0])
            node_id = sorted(self.model.nodes)[index]
            node = self.model.nodes[node_id]
            details = f"Coordinates: ({node.x:g}, {node.y:g}, {node.z:g}) m"
            self.entity_selected.emit(f"Node {node.id}", details)
            return
        details = self.model_view.member_details.get(artist)
        if details and event.ind:
            index = int(event.ind[0])
            if artist in self.model_view.rendered_face_member_ids:
                face_members = self.model_view.rendered_face_member_ids[artist]
                member_id = face_members[index]
                detail = next(
                    item for item in details if item["member_id"] == member_id
                )
            else:
                detail = details[index]
            detail_text = "\n".join(f"{key}: {value}" for key, value in detail.items())
            self.entity_selected.emit(
                f"Member {detail.get('member_id', detail.get('Member', ''))}",
                detail_text,
            )

    def reset_view(self, restore_orientation: bool = False) -> None:
        if self.model_view is not None:
            axes = self.model_view.axes
            if self._home_limits is not None:
                axes.set_xlim3d(self._home_limits[0])
                axes.set_ylim3d(self._home_limits[1])
                axes.set_zlim3d(self._home_limits[2])
            if restore_orientation and self._home_view is not None:
                axes.view_init(
                    elev=self._home_view[0],
                    azim=self._home_view[1],
                    roll=self._home_view[2],
                )
            self._camera_zoom = 1.0
            axes._camera_pan = (0.0, 0.0)
            spans = self._home_box_aspect or (
                float(np.ptp(axes.get_xlim3d())),
                float(np.ptp(axes.get_ylim3d())),
                float(np.ptp(axes.get_zlim3d())),
            )
            axes.set_box_aspect(spans, zoom=1.0)
            self._update_node_marker_size()
            self._push_camera_state()
            self._fit_axes_to_canvas()
            self.model_view.figure.canvas.draw_idle()

    def _clear_navigation_mode(self) -> None:
        if self.toolbar is None:
            return
        self.toolbar._actions["pan"].setChecked(False)
        self.toolbar._actions["zoom"].setChecked(False)
        self._set_camera_mode(None)

    def activate_rotate(self) -> None:
        self._clear_navigation_mode()
        if self.model_view is not None:
            self.model_view.figure.canvas.setFocus()

    def activate_pan(self) -> None:
        if self.toolbar is not None:
            self._clear_navigation_mode()
            self.toolbar._actions["pan"].trigger()
            self.canvas.setFocus()

    def activate_zoom(self) -> None:
        if self.toolbar is not None:
            self._clear_navigation_mode()
            self.toolbar._actions["zoom"].trigger()
            self.canvas.setFocus()

    def _set_nodes(self, visible: bool) -> None:
        if self.model_view is not None:
            self.model_view.set_nodes_visible(visible)

    def _set_labels(self, visible: bool) -> None:
        if self.model_view is not None:
            self.model_view.set_labels_visible(visible)

    def _set_supports(self, visible: bool) -> None:
        if self.model_view is not None:
            self.model_view.set_supports_visible(visible)

    def _set_loads(self, visible: bool) -> None:
        if self.model_view is not None:
            self.model_view.set_loads_visible(visible)
            self.model_view.set_load_case(self.load_case_selector.currentText())

    def _set_load_labels(self, visible: bool) -> None:
        if self.model_view is not None:
            self.model_view.set_load_labels_visible(visible)

    def _set_load_case(self, case_name: str) -> None:
        if self.model_view is not None:
            self.model_view.set_load_case(case_name)

    def _set_extruded(self, visible: bool) -> None:
        if self.model_view is not None:
            for group in self.model_view.extruded_artists:
                self.model_view.set_extruded_visible(group, visible)
