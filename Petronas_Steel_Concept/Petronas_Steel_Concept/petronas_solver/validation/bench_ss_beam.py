"""Simply supported beam with uniform-load benchmark and mesh refinement."""

import tempfile

from petronas_solver.validation.benchmarks_common import (
    add_uniform_global_z_load,
    benchmark_by_id,
    comparison_row,
    displacement_at_global_x,
    format_comparison_table,
    format_refinement_table,
    full_load_vector,
    make_model,
    property_catalogs,
    refinement_rows,
    solve_case,
    write_results,
)


def run() -> bool:
    benchmark = benchmark_by_id("simply_supported_beam_udl")
    properties = benchmark["properties"]
    model_data = benchmark["model"]
    material = properties["E"]["value"]
    area = properties["A"]["value"]
    inertia = properties["I_about_global_Y"]["value"]
    span = properties["span_L"]["value"]
    load = model_data["loads"][0]["value"]
    reference_reactions = benchmark["reference_results"][
        "support_reactions_order_FX_FY_FZ_MX_MY_MZ"
    ]
    reference_moment = benchmark["reference_results"]["maximum_sagging_moment"]
    reference_deflection = benchmark["reference_results"][
        "maximum_vertical_deflection"
    ]

    def execute(subdivisions: int):
        model = make_model(
            model_data,
            "BENCHMARK_TEST_MATERIAL",
            "BENCHMARK_TEST_SECTION",
            subdivisions=subdivisions,
        )
        vector = full_load_vector(model, {})
        add_uniform_global_z_load(model, vector, tuple(model.members), load)
        return model, vector

    with tempfile.TemporaryDirectory(prefix="petronas_bench_ss_") as temporary:
        material_path, section_path, material_label, section_label = property_catalogs(
            temporary, material, area, inertia
        )
        # Use the finest requested mesh for the reference comparison; the
        # one-element result is retained in the convergence table.
        model, vector = execute(8)
        result = solve_case(model, vector, material_path, section_path)
        rows = []
        for reaction in reference_reactions:
            node_id = int(reaction["node_id"])
            reference = float(reaction["values"][2])
            actual = float(
                result.load_cases["benchmark"].reactions[
                    6 * sorted(model.nodes).index(node_id) + 2
                ]
            )
            rows.append(
                comparison_row(
                    f"vertical reaction at node {node_id}", reference, actual, "N"
                )
            )

        # Recover the midspan section moment from left reaction and load
        # equilibrium; this is independent of the FE mesh.
        left_reaction = float(rows[0]["solver"])
        maximum_moment = left_reaction * span / 2.0 + load * (span / 2.0) ** 2 / 2.0
        rows.append(
            comparison_row(
                "maximum sagging moment (midspan)",
                float(reference_moment["value"]),
                maximum_moment,
                "N*m",
            )
        )

        def refined_deflection(subdivisions: int) -> float:
            refined_model, refined_vector = execute(subdivisions)
            refined_result = solve_case(
                refined_model, refined_vector, material_path, section_path
            )
            return displacement_at_global_x(
                refined_model,
                refined_result.load_cases["benchmark"].displacements,
                span / 2.0,
                "UZ",
            )

        reference_value = float(reference_deflection["value"])
        refinement = refinement_rows(refined_deflection, reference_value, "m")
        rows.append(
            comparison_row(
                "maximum vertical deflection (midspan)",
                reference_value,
                refinement[-1]["value"],
                "m",
            )
        )
        report = (
            format_comparison_table(rows)
            + "\n\nReference comparison uses 8 elements per original member."
            + "\n\n"
            + format_refinement_table(
                "Midspan vertical deflection refinement", refinement
            )
        )
        write_results({benchmark["name"]: report})
        return all(row["passed"] for row in rows)


if __name__ == "__main__":
    passed = run()
    print("Simply supported beam benchmark: " + ("PASS" if passed else "FAIL"))
