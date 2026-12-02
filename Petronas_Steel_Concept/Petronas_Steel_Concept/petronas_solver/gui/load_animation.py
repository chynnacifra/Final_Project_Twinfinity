"""Reusable timer-based animation controls for solved load cases."""

import math
import subprocess
from typing import Callable, Optional

import numpy as np
from matplotlib import animation
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


FrameCallback = Callable[
    [np.ndarray, str, float, float, float, bool],
    None,
]


# LOAD ANIMATION PANEL.
LOAD_ANIMATION_STYLESHEET = """
QWidget#LoadAnimationControls {
    background: transparent;
    color: #143a85;
    font-family: "Inter", "Segoe UI";
    font-size: 11px;
}
QWidget#LoadAnimationControls QLabel {
    color: #143a85;
    background: transparent;
}
QLabel#AnimationFrameStatus {
    color: #45679f;
    font-size: 10px;
}
QWidget#LoadAnimationControls QPushButton {
    color: #143a85;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 rgba(255, 255, 255, 235),
        stop:1 rgba(188, 213, 255, 150));
    border: 1px solid rgba(255, 255, 255, 230);
    border-radius: 7px;
    padding: 5px 6px;
    font-weight: 600;
}
QWidget#LoadAnimationControls QPushButton:hover {
    border-color: #7baaff;
    background: rgba(255, 255, 255, 245);
}
QWidget#LoadAnimationControls QPushButton:pressed {
    background: rgba(188, 213, 255, 220);
}
QWidget#LoadAnimationControls QPushButton:disabled {
    color: rgba(20, 58, 133, 115);
    background: rgba(255, 255, 255, 100);
}
QWidget#LoadAnimationControls QSpinBox,
QWidget#LoadAnimationControls QDoubleSpinBox {
    color: #143a85;
    background: rgba(255, 255, 255, 190);
    border: 1px solid rgba(255, 255, 255, 225);
    border-radius: 6px;
    padding: 3px 5px;
    min-height: 22px;
}
QWidget#LoadAnimationControls QCheckBox {
    color: #143a85;
    spacing: 5px;
}
QWidget#LoadAnimationControls QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid rgba(79, 140, 255, 170);
    border-radius: 4px;
    background: rgba(255, 255, 255, 205);
}
QWidget#LoadAnimationControls QCheckBox::indicator:checked {
    background: #4f8cff;
    border-color: #1d3fc4;
}
QWidget#LoadAnimationControls QSlider::groove:horizontal {
    height: 4px;
    border-radius: 2px;
    background: rgba(29, 78, 216, 45);
}
QWidget#LoadAnimationControls QSlider::sub-page:horizontal {
    border-radius: 2px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #4f8cff, stop:1 #1d3fc4);
}
QWidget#LoadAnimationControls QSlider::handle:horizontal {
    width: 13px;
    margin: -5px 0;
    border: 1px solid #4f8cff;
    border-radius: 7px;
    background: #ffffff;
}
"""


class LoadAnimationController(QWidget):
    """Interpolate one solver displacement vector without re-solving."""

    def __init__(
        self,
        frame_callback: FrameCallback,
        figure_provider: Callable[[], object],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        # LOAD ANIMATION PANEL.
        self.setObjectName("LoadAnimationControls")
        self.setStyleSheet(LOAD_ANIMATION_STYLESHEET)
        self.setMinimumWidth(0)
        self._frame_callback = frame_callback
        self._figure_provider = figure_provider
        self._displacements: Optional[np.ndarray] = None
        self._case_id = ""
        self._kind = "gravity"
        self._base_drift_ratio = 0.0
        self._frame = 0
        self._export_animation = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._advance)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        transport = QHBoxLayout()
        transport.setContentsMargins(0, 0, 0, 0)
        transport.setSpacing(4)
        self.play_button = QPushButton("Play")
        self.pause_button = QPushButton("Pause")
        self.stop_button = QPushButton("Stop")
        for button in (self.play_button, self.pause_button, self.stop_button):
            button.setMinimumWidth(0)
            transport.addWidget(button, 1)
        self.frame_slider = QSlider()
        self.frame_slider.setOrientation(Qt.Orientation.Horizontal)
        self.frame_label = QLabel("Frame 0 / 60")
        layout.addLayout(transport)
        layout.addWidget(self.frame_slider)
        self.frame_label.setObjectName("AnimationFrameStatus")
        self.frame_label.setWordWrap(True)
        self.frame_label.setMinimumWidth(0)
        layout.addWidget(self.frame_label)

        speed_options = QHBoxLayout()
        speed_options.setContentsMargins(0, 0, 0, 0)
        speed_options.setSpacing(5)
        speed_options.addWidget(QLabel("Speed"))
        self.speed_slider = QSlider()
        self.speed_slider.setOrientation(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(2, 30)
        self.speed_slider.setValue(12)
        self.speed_label = QLabel("12 fps")
        speed_options.addWidget(self.speed_slider, 1)
        speed_options.addWidget(self.speed_label)
        layout.addLayout(speed_options)

        frame_options = QHBoxLayout()
        frame_options.setContentsMargins(0, 0, 0, 0)
        frame_options.setSpacing(5)
        frame_options.addWidget(QLabel("Frames"))
        self.frame_count = QSpinBox()
        self.frame_count.setRange(10, 240)
        self.frame_count.setValue(60)
        self.frame_count.setFixedWidth(64)
        frame_options.addWidget(self.frame_count)
        self.loop_checkbox = QCheckBox("Loop")
        self.loop_checkbox.setChecked(True)
        frame_options.addWidget(self.loop_checkbox)
        frame_options.addStretch(1)
        layout.addLayout(frame_options)

        exaggeration_options = QHBoxLayout()
        exaggeration_options.setContentsMargins(0, 0, 0, 0)
        exaggeration_options.setSpacing(5)
        exaggeration_options.addWidget(QLabel("Exaggeration"))
        self.exaggeration = QDoubleSpinBox()
        self.exaggeration.setRange(0.1, 1000.0)
        self.exaggeration.setDecimals(1)
        self.exaggeration.setValue(50.0)
        self.exaggeration.setSuffix("x")
        self.exaggeration.setFixedWidth(82)
        exaggeration_options.addWidget(self.exaggeration)
        exaggeration_options.addStretch(1)
        layout.addLayout(exaggeration_options)

        self.export_button = QPushButton("Export GIF/MP4")
        layout.addWidget(self.export_button)

        self.play_button.clicked.connect(self.play)
        self.pause_button.clicked.connect(self.pause)
        self.stop_button.clicked.connect(self.stop)
        self.frame_slider.valueChanged.connect(self._set_frame)
        self.frame_count.valueChanged.connect(self._frame_count_changed)
        self.speed_slider.valueChanged.connect(self._speed_changed)
        self.exaggeration.valueChanged.connect(self._refresh_current_frame)
        self.export_button.clicked.connect(self.export_animation)
        self._set_controls_enabled(False)
        self._frame_count_changed(self.frame_count.value())
        self._speed_changed(self.speed_slider.value())

    def configure(
        self,
        displacements: np.ndarray,
        case_id: str,
        kind: str,
        *,
        base_drift_ratio: float = 0.0,
    ) -> None:
        vector = np.asarray(displacements, dtype=float)
        if vector.ndim != 1 or not vector.size or not np.all(np.isfinite(vector)):
            raise ValueError("animation requires a finite solver displacement vector")
        if kind not in {"gravity", "wind", "seismic", "combination"}:
            raise ValueError(f"unsupported load animation kind {kind!r}")
        if not math.isfinite(base_drift_ratio) or base_drift_ratio < 0.0:
            raise ValueError("base drift ratio must be finite and nonnegative")
        self.pause()
        self._displacements = vector.copy()
        self._case_id = case_id
        self._kind = kind
        self._base_drift_ratio = base_drift_ratio
        self._frame = 0
        self.frame_slider.setValue(0)
        self._set_controls_enabled(True)
        self._render_frame(0)

    def clear(self) -> None:
        self.pause()
        self._displacements = None
        self._case_id = ""
        self.frame_label.setText("Frame 0 / 0")
        self._set_controls_enabled(False)

    def play(self) -> None:
        if self._displacements is None:
            return
        if self._frame >= self.frame_count.value() - 1:
            self._set_frame(0)
        self._timer.start(max(1, round(1000 / self.speed_slider.value())))

    def pause(self) -> None:
        self._timer.stop()

    def stop(self) -> None:
        self.pause()
        if self._displacements is not None:
            self._set_frame(0)

    def _set_controls_enabled(self, enabled: bool) -> None:
        for control in (
            self.play_button,
            self.pause_button,
            self.stop_button,
            self.frame_slider,
            self.speed_slider,
            self.frame_count,
            self.loop_checkbox,
            self.exaggeration,
            self.export_button,
        ):
            control.setEnabled(enabled)

    def _frame_count_changed(self, count: int) -> None:
        self.frame_slider.setRange(0, count - 1)
        if self._frame >= count:
            self._set_frame(count - 1)

    def _speed_changed(self, fps: int) -> None:
        self.speed_label.setText(f"{fps} fps")
        if self._timer.isActive():
            self._timer.start(max(1, round(1000 / fps)))

    def _advance(self) -> None:
        next_frame = self._frame + 1
        if next_frame >= self.frame_count.value():
            if self.loop_checkbox.isChecked():
                next_frame = 0
            else:
                self.pause()
                return
        self._set_frame(next_frame)

    def _set_frame(self, frame: int) -> None:
        if self._displacements is None:
            return
        self._frame = frame
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(frame)
        self.frame_slider.blockSignals(False)
        self._render_frame(frame)

    def _factor(self, frame: int) -> float:
        progress = frame / max(1, self.frame_count.value() - 1)
        if self._kind in {"gravity", "combination"}:
            return progress
        if self._kind == "wind":
            return 0.5 + 0.5 * math.sin(2.0 * math.pi * progress)
        return math.sin(2.0 * math.pi * progress)

    def _render_frame(self, frame: int, *, draw: bool = True) -> None:
        if self._displacements is None:
            return
        factor = self._factor(frame)
        drift = abs(factor) * self._base_drift_ratio
        self._frame_callback(
            self._displacements,
            self._case_id,
            factor,
            self.exaggeration.value(),
            drift,
            draw,
        )
        self.frame_label.setText(
            f"Frame {frame + 1} / {self.frame_count.value()} | "
            f"Load factor {factor:+.3f} | Max drift {drift:.4%}"
        )

    def _refresh_current_frame(self) -> None:
        self._render_frame(self._frame)

    def export_animation(self) -> None:
        if self._displacements is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export load animation",
            "",
            "GIF animation (*.gif);;MP4 video (*.mp4)",
        )
        if not path:
            return
        suffix = path.lower().rsplit(".", 1)[-1] if "." in path else ""
        if suffix == "gif":
            if not animation.writers.is_available("pillow"):
                QMessageBox.critical(
                    self,
                    "GIF export unavailable",
                    "Pillow is required to export GIF animations.",
                )
                return
            writer = animation.PillowWriter(fps=self.speed_slider.value())
        elif suffix == "mp4":
            if not animation.writers.is_available("ffmpeg"):
                QMessageBox.critical(
                    self,
                    "MP4 export unavailable",
                    "FFmpeg is required to export MP4 animations.",
                )
                return
            writer = animation.FFMpegWriter(fps=self.speed_slider.value())
        else:
            QMessageBox.warning(
                self,
                "Choose GIF or MP4",
                "The export filename must end in .gif or .mp4.",
            )
            return

        was_playing = self._timer.isActive()
        self.pause()
        figure = self._figure_provider()
        if figure is None:
            QMessageBox.warning(
                self,
                "No 3D view",
                "Open a model before exporting its animation.",
            )
            if was_playing:
                self.play()
            return

        def draw_export_frame(frame: int):
            self._render_frame(frame, draw=False)
            return ()

        self._export_animation = animation.FuncAnimation(
            figure,
            draw_export_frame,
            frames=self.frame_count.value(),
            interval=1000 / self.speed_slider.value(),
            blit=False,
            repeat=False,
        )
        try:
            self._export_animation.save(path, writer=writer)
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
            QMessageBox.critical(
                self,
                "Animation export failed",
                str(error),
            )
        finally:
            self._render_frame(self._frame)
            if was_playing:
                self.play()
