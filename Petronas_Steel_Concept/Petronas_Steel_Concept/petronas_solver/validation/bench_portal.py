"""Pinned-top portal benchmark with UX-only spreader and mesh refinement."""

import tempfile

from petronas_solver.validation.benchmarks_common import (
    benchmark_by_id,
    comparison_row,
    format_comparison_table,
    format_refinement_table,
    full_load_vector,
    local_member_end_actions,
    make_model,
    node_values,
    property_catalogs,
    refinement_rows,
    solve_case,
    write_results,
)


def run() -> bool:
    benchmark = benchmark_by_id("symmetric_portal_lateral_load")
    properties = benchmark["properties"]
    model_data = benchmark["model"]
    material = properties["E"]["value"]
    area = properties["column_A"]["value"]
    inertia = properties["column_I_about_global_Y"]["value"]
    reference = benchmark["reference_results"]
    support_reactions = reference["support_reactions_order_FX_FY_FZ_MX_MY_MZ"]
    top_nodes = reference["sway_at_nodes"]
    lateral_loads = {
        int(record["node_id"]): record["components_order_FX_FY_FZ_MX_MY_MZ"]
        for record in model_data["loads"]
    }

    def execute(subdivisions: int):
        model = make_model(
            model_data,
            "BENCHMARK_TEST_MATERIAL",
            "BENCHMARK_TEST_SECTION",
            subdivisions=subdivisions,
        )
        return model, full_load_vector(model, lateral_loads)

    with tempfile.TemporaryDirectory(prefix="petronas_bench_portal_") as temporary:
        material_path, section_path, _, _ = property_catalogs(
            temporary, material, area, inertia
        )

        def refined_sway(subdivisions: int) -> float:
            model, vector = execute(subdivisions)
            result = solve_case(model, vector, material_path, section_path)
            return float(node_values(
                model, result.load_cases["benchmark"].displacements,
                int(top_nodes[0]["node_id"]),
            )[0])

        model, vector = execute(1)
        result = solve_case(model, vector, material_path, section_path)
        rows = []
        base_moments = []
        for support in support_reactions:
            node_id = int(support["node_id"])
            actual = node_values(model, result.load_cases["benchmark"].reactions, node_id)
            base_moments.append(float(actual[4]))
            rows.append(
                comparison_row(
                    f"base reaction node {node_id} FX",
                    float(support["values"][0]),
                    float(actual[0]),
                    "N",
                )
            )
            rows.append(
                comparison_row(
                    f"base reaction node {node_id} MY",
                    float(support["values"][4]),
                    float(actual[4]),
                    "N*m",
                )
            )
        rows.append(
            comparison_row(
                "maximum column internal moment magnitude",
                float(benchmark["hand_calculation"][-1]["reference"]),
                max(abs(value) for value in base_moments),
                "N*m",
            )
        )
        rows.append(
            comparison_row(
                "pinned column-top end moment",
                float(reference["column_top_end_moment"]["value"]),
                max(
                    abs(float(action))
                    for top in top_nodes
                    for member_id, member in model.members.items()
                    if member.end == int(top["node_id"])
                    for action in local_member_end_actions(
                        model,
                        member_id,
                        result.load_cases["benchmark"].displacements,
                        material_path,
                        section_path,
                    )[10:12]
                ),
                "N*m",
            )
        )
        for top in top_nodes:
            node_id = int(top["node_id"])
            rows.append(
                comparison_row(
                    f"top-node sway at node {node_id}",
                    float(top["UX"]),
                    float(node_values(
                        model, result.load_cases["benchmark"].displacements, node_id
                    )[0]),
                    "m",
                )
            )
        reference_sway = float(top_nodes[0]["UX"])
        refinement = refinement_rows(refined_sway, reference_sway, "m")
        report = (
            format_comparison_table(rows)
            + "\n\n"
            + format_refinement_table("Top-node UX sway refinement", refinement)
            + "\n\nTop-end local moments are recovered from the solved member "
            "stiffness and releases."
        )
        write_results({benchmark["name"]: report})
        return all(row["passed"] for row in rows)


if __name__ == "__main__":
    passed = run()
    print("Portal benchmark: " + ("PASS" if passed else "FAIL"))
