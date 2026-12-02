"""Full-model equilibrium check; a solver failure is reported as blocked."""

import sys

from petronas_solver.core.model import load_model
from petronas_solver.core.solver import SolverError, global_equilibrium_check, solve
from petronas_solver.validation.benchmarks_common import (
    PROJECT_ROOT,
    format_comparison_table,
    comparison_row,
    write_results,
)


MODEL_PATH = PROJECT_ROOT / "data" / "models" / "petronas_demo.json"


def run() -> bool:
    model = load_model(MODEL_PATH)
    if not model.load_cases:
        message = f"BLOCKED: {MODEL_PATH} contains no saved test load case."
        write_results({"Petronas full-model equilibrium": message})
        print(message)
        return False

    load_vectors = model.get_load_vectors()
    try:
        result = solve(model, load_vectors)
    except SolverError as error:
        message = (
            "BLOCKED / FAIL: the saved Petronas test load could not be solved; "
            f"the solver reported: {error}\nNo reactions or equilibrium pass are "
            "claimed."
        )
        write_results({"Petronas full-model equilibrium": message})
        print(message)
        return False

    rows = []
    for name, load_vector in load_vectors.items():
        case_result = result.load_cases[name]
        equilibrium = global_equilibrium_check(
            model, load_vector, case_result.reactions
        )
        for component, reference, actual, units in (
            ("force X", 0.0, equilibrium.force_residual[0], "N"),
            ("force Y", 0.0, equilibrium.force_residual[1], "N"),
            ("force Z", 0.0, equilibrium.force_residual[2], "N"),
            ("moment X", 0.0, equilibrium.moment_residual[0], "N*m"),
            ("moment Y", 0.0, equilibrium.moment_residual[1], "N*m"),
            ("moment Z", 0.0, equilibrium.moment_residual[2], "N*m"),
        ):
            rows.append(comparison_row(component, reference, float(actual), units))
    report = format_comparison_table(rows)
    report += (
        "\n\nThis is a numerical global-equilibrium check only; it is not "
        "engineering design validation."
    )
    write_results({"Petronas full-model equilibrium": report})
    passed = all(row["passed"] for row in rows)
    print("Petronas equilibrium: " + ("PASS" if passed else "FAIL"))
    return passed


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
