from pathlib import Path

import matplotlib
import numpy as np
import pytest

from petronas_solver.core.io_csv import load_petronas_csv
from petronas_solver.loads.tributary import (
    distribute_area_load,
    plot_tributary_areas,
)


_PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def petronas_model():
    return load_petronas_csv(
        _PROJECT_ROOT / "data" / "petronas" / "nodes.csv",
        _PROJECT_ROOT / "data" / "petronas" / "member_incidences.csv",
    )


def test_floor_area_load_conserves_q_times_area_on_all_88_floors(
    petronas_model,
) -> None:
    pressure_kpa = 2.5
    for floor_id in range(1, 89):
        distribution = distribute_area_load(petronas_model, floor_id, pressure_kpa)
        assert distribution.loaded_area_m2 == pytest.approx(
            sum(tower.loaded_area_m2 for tower in distribution.towers.values())
        )
        assert distribution.total_load_kN == pytest.approx(
            pressure_kpa * distribution.loaded_area_m2
        )
        assert distribution.total_load_kN == pytest.approx(
            sum(tower.total_load_kN for tower in distribution.towers.values())
        )
        for tower in distribution.towers.values():
            assert len(tower.perimeter_node_ids) == 16
            assert len(tower.core_node_ids) == 9
            assert len(tower.member_tributaries) == 44
            assert sum(
                item.tributary_area_m2
                for item in tower.member_tributaries.values()
            ) == pytest.approx(tower.loaded_area_m2, abs=1e-6)
            for item in tower.member_tributaries.values():
                assert item.line_load_kN_m == pytest.approx(
                    pressure_kpa * item.tributary_area_m2 / item.member_length_m
                )

        vector = distribution.as_vector(petronas_model).reshape((-1, 6))
        assert vector[:, 2].sum() == pytest.approx(
            -distribution.total_load_kN * 1000.0, abs=1e-5
        )
        np.testing.assert_allclose(vector[:, :2].sum(axis=0), (0.0, 0.0), atol=1e-5)


def test_tributary_polygons_can_be_plotted_for_a_floor(petronas_model, tmp_path) -> None:
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    distribution = distribute_area_load(petronas_model, 1, 2.5)
    axes = plot_tributary_areas(distribution, "Tower A")
    image_path = tmp_path / "floor_1_tower_a_tributary.png"
    axes.figure.savefig(image_path)

    assert image_path.exists()
    assert image_path.stat().st_size > 0
    assert len(axes.patches) > 2
    plt.close(axes.figure)


def test_invalid_floor_and_negative_pressure_are_rejected(petronas_model) -> None:
    with pytest.raises(ValueError, match="floor_id"):
        distribute_area_load(petronas_model, 0, 2.5)
    with pytest.raises(ValueError, match="nonnegative"):
        distribute_area_load(petronas_model, 1, -2.5)
    with pytest.raises(ValueError, match="no Tower"):
        distribute_area_load(petronas_model, 89, 2.5)
