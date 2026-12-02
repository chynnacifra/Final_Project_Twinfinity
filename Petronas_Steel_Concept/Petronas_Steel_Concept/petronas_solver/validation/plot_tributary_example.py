"""Generate a tributary-area drawing for a selected Petronas floor."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from petronas_solver.core.io_csv import load_petronas_csv
from petronas_solver.loads.tributary import (
    distribute_area_load,
    plot_tributary_areas,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--floor", type=int, default=1)
    parser.add_argument("--tower", choices=("Tower A", "Tower B"), default="Tower A")
    parser.add_argument(
        "--q-kpa",
        type=float,
        required=True,
        help="declared illustrative pressure; not supplied or assumed by the project",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="image path; defaults to a descriptive file under outputs/",
    )
    arguments = parser.parse_args()

    model = load_petronas_csv(
        PROJECT_ROOT / "data" / "petronas" / "nodes.csv",
        PROJECT_ROOT / "data" / "petronas" / "member_incidences.csv",
    )
    distribution = distribute_area_load(model, arguments.floor, arguments.q_kpa)
    output = arguments.output or (
        PROJECT_ROOT
        / "outputs"
        / f"tributary_floor_{arguments.floor}_{arguments.tower.lower().replace(' ', '_')}.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    axes = plot_tributary_areas(distribution, arguments.tower)
    axes.figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(axes.figure)
    print(distribution.tributary_table())
    print(f"Saved tributary drawing: {output}")


if __name__ == "__main__":
    main()
