import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from matplotlib.figure import Figure
from PySide6.QtWidgets import QApplication

from petronas_solver.gui.load_animation import LoadAnimationController


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


def test_controller_interpolates_solver_vector_for_gravity_wind_and_seismic(
    qt_app,
) -> None:
    frames = []
    figure = Figure()

    def update(vector, case_id, factor, scale, drift, draw):
        frames.append((vector.copy(), case_id, factor, scale, drift, draw))

    controller = LoadAnimationController(update, lambda: figure)
    displacements = np.arange(12, dtype=float)
    controller.configure(displacements, "D", "gravity", base_drift_ratio=0.01)
    assert frames[-1][2] == pytest.approx(0.0)
    controller._set_frame(controller.frame_count.value() - 1)
    assert frames[-1][2] == pytest.approx(1.0)
    assert frames[-1][4] == pytest.approx(0.01)
    np.testing.assert_array_equal(frames[-1][0], displacements)

    controller.configure(displacements, "Wind X", "wind")
    middle_frame = controller.frame_count.value() // 4
    controller._set_frame(middle_frame)
    assert frames[-1][2] == pytest.approx(
        0.5
        + 0.5
        * np.sin(
            2.0
            * np.pi
            * middle_frame
            / (controller.frame_count.value() - 1)
        )
    )

    controller.configure(displacements, "Seismic Load +X", "seismic")
    controller._set_frame(controller.frame_count.value() // 4)
    assert frames[-1][2] == pytest.approx(1.0, abs=0.03)

    controller.configure(displacements, "1.5D", "combination")
    middle_frame = controller.frame_count.value() // 2
    controller._set_frame(middle_frame)
    assert frames[-1][2] == pytest.approx(
        middle_frame / (controller.frame_count.value() - 1)
    )
    controller.clear()
    assert not controller.play_button.isEnabled()
