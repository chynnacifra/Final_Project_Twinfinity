"""Shared execution and reporting helpers for the educational benchmarks."""

import csv
import json
import math
from pathlib import Path
import tempfile
from typing import Dict, Iterable, List, Mapping, Tuple

import numpy as np

from petronas_solver.core.elements import (
    apply_releases,
    local_axes,
    local_stiffness,
    transformation_matrix,
)
from petronas_solver.core.model import Diaphragm, Member, Node, StructuralModel, Support
from petronas_solver.core.solver import SolverResult, solve
from petronas_solver.properties.libraries import load_material, load_section


VALIDATION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = VALIDATION_DIR.parent
BENCHMARK_DATA_PATH = VALIDATION_DIR / "benchmark_data.json"
RESULTS_PATH = VALIDATION_DIR / "benchmark_results.txt"
DOF_ORDER = ("UX", "UY", "UZ", "RX", "RY", "RZ")


def load_benchmark_data() -> dict:
    with BENCHMARK_DATA_PATH.open(encoding="utf-8") as source:
        return json.load(source)


def benchmark_by_id(benchmark_id: str) -> dict:
    for benchmark in load_benchmark_data()["benchmarks"]:
        if benchmark["id"] == benchmark_id:
            return benchmark
    raise KeyError(f"Unknown benchmark {benchmark_id!r}")


def property_catalogs(
    temporary_directory: str,
    elastic_modulus: float,
    area: float,
    inertia_y: float,
) -> Tuple[Path, Path, str, str]:
    """Create isolated synthetic property catalogs for benchmark-only data."""
    directory = Path(temporary_directory)
    material_label = "BENCHMARK_TEST_MATERIAL"
    section_label = "BENCHMARK_TEST_SECTION"
    material_path = directory / "materials.csv"
    section_path = directory / "sections.csv"
    with material_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "Label",
                "E_Pa",
                "G_Pa",
                "Density_kg_m3",
                "Fy_Pa",
                "Fu_Pa",
                "Status",
                "Source",
                "Notes",
            ]
        )
        writer.writerow(
            [
                material_label,
                elastic_modulus,
                elastic_modulus / 2.6,
                7850.0,
                250e6,
                400e6,
                "VERIFIED",
                "Synthetic benchmark-only properties from benchmark_data.json",
                "Fy/Fu/density are unused by elastic stiffness benchmarks.",
            ]
        )
    with section_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "Label",
                "A_m2",
                "Iy_m4",
                "Iz_m4",
                "J_m4",
                "d_m",
                "bf_m",
                "tw_m",
                "tf_m",
                "mass_kg_per_m",
                "Status",
                "Source",
                "Notes",
            ]
        )
        writer.writerow(
            [
                section_label,
                area,
                inertia_y,
                inertia_y,
                inertia_y,
                0.3,
                0.2,
                0.01,
                0.02,
                100.0,
                "VERIFIED",
                "Synthetic benchmark-only properties from benchmark_data.json",
                "Iz/J/dimensions are unused by these restrained-plane benchmarks.",
            ]
        )
    return material_path, section_path, material_label, section_label


def make_model(
    model_data: dict,
    material_label: str,
    section_label: str,
    *,
    subdivisions: int = 1,
) -> StructuralModel:
    """Build the JSON benchmark model, optionally subdividing each member."""
    if subdivisions < 1:
        raise ValueError("subdivisions must be at least one")
    model = StructuralModel(project_name="Educational frame benchmark")
    source_nodes = {
        int(record["id"]): record for record in model_data["nodes"]
    }
    for node_id, record in source_nodes.items():
        model.add_node(
            Node(node_id, float(record["x"]), float(record["y"]), float(record["z"]))
        )

    next_node_id = max(source_nodes, default=0) + 1
    next_member_id = 1
    for record in model_data["members"]:
        start_id = int(record["start"])
        end_id = int(record["end"])
        start = model.nodes[start_id]
        end = model.nodes[end_id]
        member_nodes = [start_id]
        for step in range(1, subdivisions):
            ratio = step / subdivisions
            node_id = next_node_id
            next_node_id += 1
            model.add_node(
                Node(
                    node_id,
                    start.x + ratio * (end.x - start.x),
                    start.y + ratio * (end.y - start.y),
                    start.z + ratio * (end.z - start.z),
                )
            )
            member_nodes.append(node_id)
        member_nodes.append(end_id)
        release_start = tuple(record.get("releases_start", [False] * 6))
        release_end = tuple(record.get("releases_end", [False] * 6))
        for segment in range(subdivisions):
            model.add_member(
                Member(
                    id=next_member_id,
                    start=member_nodes[segment],
                    end=member_nodes[segment + 1],
                    member_type=record["member_type"],
                    section_label=section_label,
                    material_label=material_label,
                    beta_deg=float(record.get("beta_deg", 0.0)),
                    releases_start=release_start if segment == 0 else (False,) * 6,
                    releases_end=(
                        release_end if segment == subdivisions - 1 else (False,) * 6
                    ),
                )
            )
            next_member_id += 1

    for record in model_data["supports"]:
        model.add_support(
            Support(
                int(record["node_id"]),
                tuple(record["restraints_order_UX_UY_UZ_RX_RY_RZ"]),
            )
        )
    for record in model_data.get("diaphragms", []):
        model.add_diaphragm(
            Diaphragm(
                id=int(record["id"]),
                name=record["name"],
                tower=record["tower"],
                floor=int(record["floor"]),
                master_node=int(record["master_node"]),
                node_ids=tuple(int(value) for value in record["node_ids"]),
                dofs=tuple(record["dofs"]),
            )
        )
    return model


def full_load_vector(model: StructuralModel, nodal_loads: Mapping[int, Iterable[float]]) -> np.ndarray:
    """Map node-ID keyed global nodal loads to the solver's sorted DOF vector."""
    indexes = {
        node_id: 6 * position
        for position, node_id in enumerate(sorted(model.nodes))
    }
    vector = np.zeros(6 * len(model.nodes), dtype=float)
    for node_id, values in nodal_loads.items():
        if node_id not in indexes:
            raise ValueError(f"Load references missing node {node_id}")
        components = np.asarray(tuple(values), dtype=float)
        if components.shape != (6,) or not np.all(np.isfinite(components)):
            raise ValueError(f"Load at node {node_id} must have six finite components")
        start = indexes[node_id]
        vector[start : start + 6] += components
    return vector


def add_uniform_global_z_load(
    model: StructuralModel,
    load_vector: np.ndarray,
    member_ids: Iterable[int],
    load_per_length: float,
) -> None:
    """Add consistent equivalent nodal loads for uniform global-Z member load."""
    for member_id in member_ids:
        member = model.members[member_id]
        node_i = model.nodes[member.start]
        node_j = model.nodes[member.end]
        vector_i = np.asarray((node_i.x, node_i.y, node_i.z), dtype=float)
        vector_j = np.asarray((node_j.x, node_j.y, node_j.z), dtype=float)
        length = float(np.linalg.norm(vector_j - vector_i))
        axes = local_axes(vector_i, vector_j, member.beta_deg)
        transform = transformation_matrix(*axes)
        load_local = np.zeros(12, dtype=float)
        q_local_z = load_per_length * float(np.dot(axes[2], (0.0, 0.0, 1.0)))
        load_local[[2, 4, 8, 10]] = (
            q_local_z * length / 2.0,
            -q_local_z * length**2 / 12.0,
            q_local_z * length / 2.0,
            q_local_z * length**2 / 12.0,
        )
        load_global = transform.T @ load_local
        first = 6 * sorted(model.nodes).index(member.start)
        second = 6 * sorted(model.nodes).index(member.end)
        load_vector[first : first + 6] += load_global[:6]
        load_vector[second : second + 6] += load_global[6:]


def solve_case(
    model: StructuralModel,
    load_vector: np.ndarray,
    material_path: Path,
    section_path: Path,
) -> SolverResult:
    return solve(
        model,
        {"benchmark": load_vector},
        material_path=material_path,
        section_path=section_path,
    )


def local_member_end_actions(
    model: StructuralModel,
    member_id: int,
    displacement: np.ndarray,
    material_path: Path,
    section_path: Path,
) -> np.ndarray:
    """Recover local elastic end actions for an unloaded member."""
    member = model.members[member_id]
    if not member.material_label or not member.section_label:
        raise ValueError(f"Member {member_id} has no material or section assignment")
    material = load_material(member.material_label, material_path)
    section = load_section(member.section_label, section_path)
    node_i = model.nodes[member.start]
    node_j = model.nodes[member.end]
    point_i = (node_i.x, node_i.y, node_i.z)
    point_j = (node_j.x, node_j.y, node_j.z)
    length = math.dist(point_i, point_j)
    stiffness = local_stiffness(
        material.E_pa,
        material.G_pa,
        section.A_m2,
        section.Iy_m4,
        section.Iz_m4,
        section.J_m4,
        length,
    )
    stiffness = apply_releases(
        stiffness, member.releases_start, member.releases_end
    )
    transform = transformation_matrix(
        *local_axes(point_i, point_j, member.beta_deg)
    )
    element_displacement = np.concatenate(
        (
            node_values(model, displacement, member.start),
            node_values(model, displacement, member.end),
        )
    )
    return stiffness @ (transform @ element_displacement)


def node_values(model: StructuralModel, vector: np.ndarray, node_id: int) -> np.ndarray:
    position = sorted(model.nodes).index(node_id)
    return vector[position * 6 : position * 6 + 6]


def displacement_at_global_x(
    model: StructuralModel,
    displacement: np.ndarray,
    x_coordinate: float,
    component: str,
) -> float:
    """Interpolate Euler-Bernoulli transverse displacement at a beam station."""
    dof_index = {"UX": 0, "UY": 1, "UZ": 2}[component]
    for member in model.members.values():
        node_i = model.nodes[member.start]
        node_j = model.nodes[member.end]
        lower = min(node_i.x, node_j.x)
        upper = max(node_i.x, node_j.x)
        if lower - 1e-10 <= x_coordinate <= upper + 1e-10:
            length = math.dist(
                (node_i.x, node_i.y, node_i.z),
                (node_j.x, node_j.y, node_j.z),
            )
            if length == 0.0:
                continue
            fraction = min(1.0, max(0.0, (x_coordinate - node_i.x) / (node_j.x - node_i.x)))
            axes = local_axes(
                (node_i.x, node_i.y, node_i.z),
                (node_j.x, node_j.y, node_j.z),
                member.beta_deg,
            )
            transform = transformation_matrix(*axes)
            element_global = np.concatenate(
                (
                    node_values(model, displacement, member.start),
                    node_values(model, displacement, member.end),
                )
            )
            local = transform @ element_global
            xi = fraction
            if component == "UZ":
                n = np.asarray(
                    (
                        1.0 - 3.0 * xi**2 + 2.0 * xi**3,
                        -length * (xi - 2.0 * xi**2 + xi**3),
                        3.0 * xi**2 - 2.0 * xi**3,
                        length * (xi**2 - xi**3),
                    )
                )
                return float(n @ local[[2, 4, 8, 10]])
            if component == "UY":
                n = np.asarray(
                    (
                        1.0 - 3.0 * xi**2 + 2.0 * xi**3,
                        length * (xi - 2.0 * xi**2 + xi**3),
                        3.0 * xi**2 - 2.0 * xi**3,
                        length * (-xi**2 + xi**3),
                    )
                )
                return float(n @ local[[1, 5, 7, 11]])
            return float((1.0 - xi) * local[dof_index] + xi * local[6 + dof_index])
    raise ValueError(f"No member spans global X={x_coordinate:g} m")


def tolerance_for(units: str) -> Tuple[float, float]:
    tolerance = load_benchmark_data()["comparison_tolerance"]
    category = "displacement" if units == "m" else "moment" if "N*m" in units else "force"
    record = tolerance[category]
    return float(record["absolute"]), float(record["relative"])


def comparison_row(quantity: str, reference: float, solver_value: float, units: str) -> dict:
    absolute_error = abs(solver_value - reference)
    relative_error = (
        absolute_error / abs(reference)
        if abs(reference) > 0.0
        else None
    )
    absolute_tolerance, relative_tolerance = tolerance_for(units)
    passed = absolute_error <= max(absolute_tolerance, relative_tolerance * abs(reference))
    return {
        "quantity": quantity,
        "reference": reference,
        "solver": solver_value,
        "absolute_error": absolute_error,
        "relative_error": relative_error,
        "units": units,
        "passed": passed,
        "criterion": max(absolute_tolerance, relative_tolerance * abs(reference)),
    }


def format_comparison_table(rows: Iterable[dict]) -> str:
    headers = ("Quantity", "Reference", "Solver", "Abs error", "Rel error", "Pass/fail")
    lines = [" | ".join(headers), "-+-".join("-" * len(value) for value in headers)]
    for row in rows:
        relative = (
            "n/a (zero ref)"
            if row["relative_error"] is None
            else f"{row['relative_error']:.3e}"
        )
        lines.append(
            f"{row['quantity']} [{row['units']}] | {row['reference']:.10g} | "
            f"{row['solver']:.10g} | {row['absolute_error']:.3e} | {relative} | "
            f"{'PASS' if row['passed'] else 'FAIL'}"
        )
    return "\n".join(lines)


def refinement_rows(
    build_and_solve,
    reference: float,
    units: str,
) -> List[dict]:
    rows = []
    previous = None
    for count in (1, 2, 4, 8):
        value = float(build_and_solve(count))
        rows.append(
            {
                "elements_per_original_member": count,
                "value": value,
                "absolute_error_to_reference": abs(value - reference),
                "change_from_previous": (
                    None if previous is None else abs(value - previous)
                ),
                "units": units,
            }
        )
        previous = value
    return rows


def format_refinement_table(title: str, rows: Iterable[dict]) -> str:
    lines = [
        title,
        "Elements/member | Solver value | Abs error to ref | Change from previous",
        "-----------------+--------------+-----------------+---------------------",
    ]
    for row in rows:
        change = (
            "n/a"
            if row["change_from_previous"] is None
            else f"{row['change_from_previous']:.3e}"
        )
        lines.append(
            f"{row['elements_per_original_member']:>15} | "
            f"{row['value']:.10g} {row['units']} | "
            f"{row['absolute_error_to_reference']:.3e} | {change}"
        )
    return "\n".join(lines)


def write_results(sections: Mapping[str, str], append: bool = True) -> None:
    mode = "a" if append else "w"
    with RESULTS_PATH.open(mode, encoding="utf-8") as output:
        for title, body in sections.items():
            output.write(f"\n{title}\n")
            output.write("=" * len(title) + "\n")
            output.write(body.rstrip() + "\n")
