"""Compact modal settings for the analytical 3D model view."""

from typing import Callable, Dict, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QComboBox,
    QSpinBox,
    QScrollArea,
)


ViewSettings = Dict[str, object]


class ModelViewSettingsDialog(QDialog):
    """Preview, apply, or cancel display settings without using canvas space."""

    def __init__(
        self,
        settings: ViewSettings,
        apply_settings: Callable[[ViewSettings], None],
        parent: Optional[QWidget] = None,
        set_default: Optional[Callable[[ViewSettings], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Model View Settings")
        self.setMinimumSize(620, 480)
        self._initial_settings = dict(settings)
        self._apply_settings = apply_settings
        self._set_default_callback = set_default

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_members_tab(), "Members")
        self.tabs.addTab(self._build_nodes_tab(), "Nodes")
        self.tabs.addTab(self._build_supports_tab(), "Supports")
        self.tabs.addTab(self._build_loads_tab(), "Loads")

        preview = QDialogButtonBox()
        default_button = preview.addButton(
            "Set as default", QDialogButtonBox.ButtonRole.ActionRole
        )
        preview_button = preview.addButton(
            "Preview", QDialogButtonBox.ButtonRole.ActionRole
        )
        apply_button = preview.addButton(
            "Apply", QDialogButtonBox.ButtonRole.AcceptRole
        )
        cancel_button = preview.addButton(
            "Cancel", QDialogButtonBox.ButtonRole.RejectRole
        )
        preview_button.clicked.connect(self._preview)
        apply_button.clicked.connect(self._apply_and_accept)
        cancel_button.clicked.connect(self.reject)
        default_button.clicked.connect(self._set_as_default)

        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs, 1)
        layout.addWidget(preview)

    def _build_nodes_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.addWidget(QLabel("Node and global reference display"))
        for key, label in (("nodes", "Show nodes"), ("node_labels", "Show node labels")):
            checkbox = QCheckBox(label)
            checkbox.setChecked(bool(self._initial_settings[key]))
            setattr(self, f"{key}_check", checkbox)
            layout.addWidget(checkbox)
        self.global_axes_check = QCheckBox("Show global axes")
        self.global_axes_check.setChecked(bool(self._initial_settings["global_axes"]))
        layout.addWidget(self.global_axes_check)
        return page

    def _build_supports_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.addWidget(QLabel("Boundary condition symbols"))
        self.supports_check = QCheckBox("Show supports")
        self.supports_check.setChecked(bool(self._initial_settings["supports"]))
        layout.addWidget(self.supports_check)
        return page

    def _build_members_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.members_check = QCheckBox("Members")
        self.members_check.setChecked(bool(self._initial_settings["members_visible"]))
        layout.addWidget(self.members_check)

        display_form = QFormLayout()
        display_row = QWidget()
        display_layout = QHBoxLayout(display_row)
        display_layout.setContentsMargins(0, 0, 0, 0)
        self.wireframe_check = QCheckBox("Wireframe / Stick view")
        self.wireframe_check.setChecked(
            bool(self._initial_settings["wireframe_visible"])
        )
        self.wireframe_check.setToolTip(
            "Show or hide analytical member lines between their end nodes."
        )
        self.rendered_check = QCheckBox("Rendered view")
        self.rendered_check.setChecked(
            bool(self._initial_settings["rendered_visible"])
        )
        self.rendered_check.setEnabled(
            bool(self._initial_settings["rendered_supported"])
        )
        if not self._initial_settings["rendered_supported"]:
            self.rendered_check.setToolTip(
                self._initial_settings["rendered_tooltip"]
            )
        else:
            self.rendered_check.setToolTip(
                "Show or hide rendered I-section members using the model's "
                "section dimensions."
            )
        display_layout.addWidget(self.wireframe_check)
        display_layout.addWidget(self.rendered_check)
        display_layout.addStretch(1)
        display_form.addRow("Display mode:", display_row)
        layout.addLayout(display_form)

        labeling_form = QFormLayout()
        self.member_label_combo = QComboBox()
        for label, value in self._initial_settings["member_label_options"]:
            self.member_label_combo.addItem(label, value)
        self.member_label_combo.setCurrentIndex(
            max(
                0,
                self.member_label_combo.findData(
                    self._initial_settings["member_label"]
                ),
            )
        )
        self.member_label_location_combo = QComboBox()
        self.member_label_location_combo.addItem("Centered", "center")
        self.member_label_location_combo.addItem("Start (node i)", "start")
        self.member_label_location_combo.addItem("End (node j)", "end")
        self.member_label_location_combo.setCurrentIndex(
            max(
                0,
                self.member_label_location_combo.findData(
                    self._initial_settings["member_label_location"]
                ),
            )
        )
        self.hide_member_labels_check = QCheckBox(
            "Hide labels when zoomed out"
        )
        self.hide_member_labels_check.setChecked(
            bool(self._initial_settings["hide_member_labels_when_zoomed_out"])
        )
        labeling_form.addRow("Labeling:", self.member_label_combo)
        labeling_form.addRow("Label location:", self.member_label_location_combo)
        labeling_form.addRow("", self.hide_member_labels_check)
        layout.addLayout(labeling_form)
        self.member_label_combo.currentIndexChanged.connect(
            self._update_member_label_location_enabled
        )
        self._update_member_label_location_enabled()

        color_form = QFormLayout()
        self.member_color_combo = QComboBox()
        for label, value in self._initial_settings["member_color_options"]:
            self.member_color_combo.addItem(label, value)
        self.member_color_combo.setCurrentIndex(
            max(
                0,
                self.member_color_combo.findData(
                    self._initial_settings["member_color"]
                ),
            )
        )
        self.show_member_legend_check = QCheckBox("Show legend")
        self.show_member_legend_check.setChecked(
            bool(self._initial_settings["show_member_legend"])
        )
        color_row = QWidget()
        color_row_layout = QHBoxLayout(color_row)
        color_row_layout.setContentsMargins(0, 0, 0, 0)
        color_row_layout.addWidget(self.member_color_combo, 1)
        color_row_layout.addWidget(self.show_member_legend_check)
        color_form.addRow("Color coding:", color_row)
        layout.addLayout(color_form)

        header = QLabel("Member visibility by type and tower")
        layout.addWidget(header)
        self.member_checks: Dict[str, QCheckBox] = {}
        group_states = self._initial_settings["member_groups"]
        group_content = QWidget()
        group_layout = QGridLayout(group_content)
        group_layout.setContentsMargins(2, 2, 2, 2)
        if isinstance(group_states, dict):
            for index, (name, visible) in enumerate(sorted(group_states.items())):
                checkbox = QCheckBox(name)
                checkbox.setChecked(bool(visible))
                self.member_checks[name] = checkbox
                group_layout.addWidget(checkbox, index // 3, index % 3)
        group_scroll = QScrollArea()
        group_scroll.setWidgetResizable(True)
        group_scroll.setWidget(group_content)
        group_scroll.setMaximumHeight(120)
        layout.addWidget(group_scroll)
        group_actions = QHBoxLayout()
        show_all = QPushButton("Show all")
        hide_all = QPushButton("Hide all")
        show_all.clicked.connect(lambda: self._set_member_groups(True))
        hide_all.clicked.connect(lambda: self._set_member_groups(False))
        group_actions.addWidget(show_all)
        group_actions.addWidget(hide_all)
        group_actions.addStretch(1)
        layout.addLayout(group_actions)
        isolate_row = QHBoxLayout()
        self.isolate_group_combo = QComboBox()
        self.isolate_group_combo.addItems(sorted(self.member_checks))
        isolate_button = QPushButton("Isolate selected")
        isolate_button.clicked.connect(self._isolate_selected_member_group)
        isolate_row.addWidget(self.isolate_group_combo, 1)
        isolate_row.addWidget(isolate_button)
        layout.addLayout(isolate_row)
        layout.addSpacing(8)
        form = QFormLayout()
        self.member_opacity = QSlider(Qt.Orientation.Horizontal)
        self.member_opacity.setRange(20, 100)
        self.member_opacity.setValue(
            int(self._initial_settings["member_opacity"])
        )
        self.opacity_value = QLabel(f"{self.member_opacity.value()}%")
        self.member_opacity.valueChanged.connect(
            lambda value: self.opacity_value.setText(f"{value}%")
        )
        opacity_row = QWidget()
        opacity_layout = QHBoxLayout(opacity_row)
        opacity_layout.setContentsMargins(0, 0, 0, 0)
        opacity_layout.addWidget(self.member_opacity, 1)
        opacity_layout.addWidget(self.opacity_value)
        form.addRow("Transparency:", opacity_row)
        layout.addLayout(form)
        elevation_form = QFormLayout()
        self.elevation_min = QSpinBox()
        self.elevation_max = QSpinBox()
        low_bound = int(self._initial_settings["elevation_min_limit"])
        high_bound = int(self._initial_settings["elevation_max_limit"])
        self.elevation_min.setRange(low_bound, high_bound)
        self.elevation_max.setRange(low_bound, high_bound)
        self.elevation_min.setSuffix(" cm")
        self.elevation_max.setSuffix(" cm")
        low_value = max(
            low_bound,
            min(high_bound, int(self._initial_settings["elevation_min"])),
        )
        high_value = max(
            low_bound,
            min(high_bound, int(self._initial_settings["elevation_max"])),
        )
        self.elevation_min.setValue(min(low_value, high_value))
        self.elevation_max.setValue(max(low_value, high_value))
        elevation_form.addRow("Minimum elevation:", self.elevation_min)
        elevation_form.addRow("Maximum elevation:", self.elevation_max)
        layout.addLayout(elevation_form)

        labels_note = QLabel(
            "Member ID labels, pin symbols, and rigid-offset display are not "
            "implemented. Click an analytical member to inspect its ID, "
            "end nodes, section, and length."
        )
        labels_note.setWordWrap(True)
        layout.addWidget(labels_note)
        return page

    def _set_member_groups(self, visible: bool) -> None:
        for checkbox in self.member_checks.values():
            checkbox.setChecked(visible)

    def _update_member_label_location_enabled(self) -> None:
        value = self.member_label_combo.currentData()
        self.member_label_location_combo.setEnabled(
            value not in (None, "none", "local_axes")
        )

    def _isolate_selected_member_group(self) -> None:
        selected = self.isolate_group_combo.currentText()
        for name, checkbox in self.member_checks.items():
            checkbox.setChecked(name == selected)

    def _build_loads_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.loads_check = QCheckBox("Show equivalent nodal loads")
        self.loads_check.setChecked(bool(self._initial_settings["loads"]))
        self.load_labels_check = QCheckBox("Show load labels")
        self.load_labels_check.setChecked(
            bool(self._initial_settings["load_labels"])
        )
        layout.addWidget(self.loads_check)
        layout.addWidget(self.load_labels_check)

        form = QFormLayout()
        self.load_case_combo = QComboBox()
        self.load_case_combo.addItems(
            list(self._initial_settings["load_cases"])
        )
        selected_case = str(self._initial_settings["load_case"])
        if selected_case:
            self.load_case_combo.setCurrentText(selected_case)
        form.addRow("Basic load case:", self.load_case_combo)

        self.load_scale = QSlider(Qt.Orientation.Horizontal)
        self.load_scale.setRange(25, 300)
        self.load_scale.setValue(int(self._initial_settings["load_scale"]))
        self.load_scale_value = QLabel(f"{self.load_scale.value()}%")
        self.load_scale.valueChanged.connect(
            lambda value: self.load_scale_value.setText(f"{value}%")
        )
        scale_row = QWidget()
        scale_layout = QHBoxLayout(scale_row)
        scale_layout.setContentsMargins(0, 0, 0, 0)
        scale_layout.addWidget(self.load_scale, 1)
        scale_layout.addWidget(self.load_scale_value)
        form.addRow("Arrow scale:", scale_row)
        layout.addLayout(form)
        note = QLabel(
            "Only equivalent nodal loads stored in the selected basic case "
            "are drawn. Distributed loads are not modeled by the current solver."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        return page

    def settings(self) -> ViewSettings:
        return {
            "members_visible": self.members_check.isChecked(),
            "wireframe_visible": self.wireframe_check.isChecked(),
            "rendered_visible": self.rendered_check.isChecked(),
            "member_label": self.member_label_combo.currentData(),
            "member_label_location": self.member_label_location_combo.currentData(),
            "hide_member_labels_when_zoomed_out": (
                self.hide_member_labels_check.isChecked()
            ),
            "member_color": self.member_color_combo.currentData(),
            "show_member_legend": self.show_member_legend_check.isChecked(),
            "nodes": self.nodes_check.isChecked(),
            "node_labels": self.node_labels_check.isChecked(),
            "supports": self.supports_check.isChecked(),
            "global_axes": self.global_axes_check.isChecked(),
            "member_groups": {
                name: checkbox.isChecked()
                for name, checkbox in self.member_checks.items()
            },
            "section_preview": False,
            "member_opacity": self.member_opacity.value(),
            "elevation_min": self.elevation_min.value(),
            "elevation_max": self.elevation_max.value(),
            "elevation_min_limit": int(self._initial_settings["elevation_min_limit"]),
            "elevation_max_limit": int(self._initial_settings["elevation_max_limit"]),
            "loads": self.loads_check.isChecked(),
            "load_labels": self.load_labels_check.isChecked(),
            "load_case": self.load_case_combo.currentText(),
            "load_cases": list(self._initial_settings["load_cases"]),
            "load_scale": self.load_scale.value(),
        }

    def _preview(self) -> None:
        self._apply_settings(self.settings())

    def _apply_and_accept(self) -> None:
        self._apply_settings(self.settings())
        self.accept()

    def _set_as_default(self) -> None:
        settings = self.settings()
        self._apply_settings(settings)
        if self._set_default_callback is not None:
            self._set_default_callback(settings)

    def reject(self) -> None:
        self._apply_settings(self._initial_settings)
        super().reject()
