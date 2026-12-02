"""Cantilever with transverse tip-load benchmark and mesh refinement."""

import tempfile

from petronas_solver.validation.benchmarks_common import (
    benchmark_by_id,
    comparison_row,
    format_comparison_table,
    format_refinement_table,
    full_load_vector,
    make_model,
    node_values,
    property_catalogs,
    refinement_rows,
    solve_case,
    write_results,
)


def run() -> bool:
    benchmark = benchmark_by_id("cantilever_tip_load")
    properties = benchmark["properties"]
    model_data = benchmark["model"]
    material = properties["E"]["value"]
    area = properties["A"]["value"]
    inertia = properties["I_about_global_Y"]["value"]
    length = properties["length_L"]["value"]
    tip_node = int(model_data["nodes"][-1]["id"])
    load = model_data["loads"][0]["components_order_FX_FY_FZ_MX_MY_MZ"]
    reference_reactions = benchmark["reference_results"][
        "support_reactions_order_FX_FY_FZ_MX_MY_MZ"
    ]
    reference_moment = benchmark["reference_results"][
        "maximum_internal_moment_magnitude"
    ]
    reference_deflection = benchmark["reference_results"][
        "tip_vertical_deflection"
    ]

    def execute(subdivisions: int):
        model = make_model(
            model_data,
            "BENCHMARK_TEST_MATERIAL",
            "BENCHMARK_TEST_SECTION",
            subdivisions=subdivisions,
        )
        vector = full_load_vector(model, {tip_node: load})
        return model, vector

    with tempfile.TemporaryDirectory(prefix="petronas_bench_cantilever_") as temporary:
        material_path, section_path, _, _ = property_catalogs(
            temporary, material, area, inertia
        )

        def refined_deflection(subdivisions: int) -> float:
            model, vector = execute(subdivisions)
            result = solve_case(model, vector, material_path, section_path)
            return float(node_values(
                model, result.load_cases["benchmark"].displacements, tip_node
            )[2])

        model, vector = execute(1)
        result = solve_case(model, vector, material_path, section_path)
        rows = []
        for reaction in reference_reactions:
            node_id = int(reaction["node_id"])
            actual = node_values(
                model, result.load_cases["benchmark"].reactions, node_id
            )
            for index, dof, units in ((2, "FZ", "N"), (4, "MY", "N*m")):
                rows.append(
                    comparison_row(
                        f"support reaction node {node_id} {dof}",
                        float(reaction["values"][index]),
                        float(actual[index]),
                        units,
                    )
                )
        rows.append(
            comparison_row(
                "maximum internal moment magnitude",
                float(reference_moment["value"]),
                abs(float(node_values(
                    model, result.load_cases["benchmark"].reactions,
                    int(reference_reactions[0]["node_id"]),
                )[4])),
                "N*m",
            )
        )
        reference_value = float(reference_deflection["value"])
        refinement = refinement_rows(refined_deflection, reference_value, "m")
        rows.append(
            comparison_row(
                "tip vertical displacement",
                reference_value,
                refinement[0]["value"],
                "m",
            )
        )
        report = (
            format_comparison_table(rows)
            + "\n\n"
            + format_refinement_table("Tip vertical displacement refinement", refinement)
        )
        write_results({benchmark["name"]: report})
        return all(row["passed"] for row in rows)


if __name__ == "__main__":
    passed = run()
    print("Cantilever benchmark: " + ("PASS" if passed else "FAIL"))
