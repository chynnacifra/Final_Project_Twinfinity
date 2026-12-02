"""Model checks and an explicit gate for analysis property readiness."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

from petronas_solver.core.model import Member, StructuralModel
from petronas_solver.properties.libraries import load_material, load_section
from petronas_solver.properties.type_table import (
    TypeTableError,
    assignment_for_member,
    load_type_assignments,
)


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_ASSIGNMENT_FILE = _PROJECT_ROOT / "data" / "member_type_assignments.csv"
_DEFAULT_MATERIAL_FILE = _PROJECT_ROOT / "data" / "materials" / "materials.csv"
_DEFAULT_SECTION_FILE = _PROJECT_ROOT / "data" / "sections" / "sections.csv"
_PathLike = Union[str, Path]
_DUPLICATE_NODE_TOLERANCE_M = 0.001
_ZERO_LENGTH_TOLERANCE_M = 1e-12
_DIAPHRAGM_PLANARITY_TOLERANCE_M = 0.001
_BRIDGE_MEMBER_TYPES = {
    "BRIDGE_CHORD",
    "BRIDGE_CROSS",
    "BRIDGE_DIAGONAL",
    "BRIDGE_LEG",
    "BRIDGE_LEG_TIE",
    "BRIDGE_PLAN_BRACE",
    "BRIDGE_POST",
}


@dataclass(frozen=True)
class ModelCheckIssue:
    """One warning or error found during structural model validation."""

    severity: str
    code: str
    message: str


def _issue(severity: str, code: str, message: str) -> ModelCheckIssue:
    return ModelCheckIssue(severity=severity, code=code, message=message)


def _warning(code: str, message: str, correction: str) -> ModelCheckIssue:
    return _issue(
        "WARNING",
        code,
        f"{message} Suggested correction: {correction}",
    )


def _duplicate_node_issues(model: StructuralModel) -> List[ModelCheckIssue]:
    issues: List[ModelCheckIssue] = []
    tolerance = _DUPLICATE_NODE_TOLERANCE_M
    buckets: dict[Tuple[int, int, int], List[Tuple[int, np.ndarray]]] = {}
    for node_id, node in sorted(model.nodes.items()):
        coordinates = np.asarray((node.x, node.y, node.z), dtype=float)
        if not np.all(np.isfinite(coordinates)):
            issues.append(
                _issue(
                    "ERROR",
                    "nonfinite-node",
                    f"Node {node_id} has non-finite coordinates.",
                )
            )
            continue
        cell = tuple(math.floor(float(value) / tolerance) for value in coordinates)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    neighbor_cell = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
                    for prior_id, prior_coordinates in buckets.get(neighbor_cell, ()):
                        distance = float(np.linalg.norm(coordinates - prior_coordinates))
                        if distance <= tolerance:
                            issues.append(
                                _issue(
                                    "ERROR",
                                    "duplicate-nodes",
                                    f"Nodes {prior_id} and {node_id} are within "
                                    f"{tolerance * 1000:g} mm "
                                    f"(distance {distance * 1000:.3f} mm).",
                                )
                            )
        buckets.setdefault(cell, []).append((node_id, coordinates))
    return issues


def _rigid_body_support_rank(model: StructuralModel) -> Tuple[int, int]:
    if not model.nodes:
        return 0, 0
    coordinates = np.asarray(
        [(node.x, node.y, node.z) for node in model.nodes.values()], dtype=float
    )
    if not np.all(np.isfinite(coordinates)):
        restrained_count = sum(
            sum(support.restraints)
            for support in model.supports.values()
        )
        return restrained_count, 0
    center = np.mean(coordinates, axis=0)
    rows = []
    restrained_count = 0
    for node_id, support in sorted(model.supports.items()):
        node = model.nodes.get(node_id)
        if node is None:
            continue
        x, y, z = np.asarray((node.x, node.y, node.z), dtype=float) - center
        for dof_index, restrained in enumerate(support.restraints):
            if not restrained:
                continue
            restrained_count += 1
            row = np.zeros(6, dtype=float)
            if dof_index == 0:
                row[[0, 4, 5]] = (1.0, z, -y)
            elif dof_index == 1:
                row[[1, 3, 5]] = (1.0, -z, x)
            elif dof_index == 2:
                row[[2, 3, 4]] = (1.0, y, -x)
            else:
                row[dof_index] = 1.0
            rows.append(row)
    rank = int(np.linalg.matrix_rank(np.asarray(rows))) if rows else 0
    return restrained_count, rank


def _connected_components(
    model: StructuralModel,
    valid_edges: List[Tuple[int, int]],
) -> List[set[int]]:
    adjacency = {node_id: set() for node_id in model.nodes}
    for start, end in valid_edges:
        adjacency[start].add(end)
        adjacency[end].add(start)
    components: List[set[int]] = []
    unseen = set(adjacency)
    while unseen:
        root = min(unseen)
        component = {root}
        stack = [root]
        unseen.remove(root)
        while stack:
            node_id = stack.pop()
            for neighbor in adjacency[node_id] & unseen:
                unseen.remove(neighbor)
                component.add(neighbor)
                stack.append(neighbor)
        components.append(component)
    return components


def _diaphragm_issues(model: StructuralModel) -> List[ModelCheckIssue]:
    issues: List[ModelCheckIssue] = []
    for diaphragm in model.diaphragms.values():
        if diaphragm.master_node not in diaphragm.node_ids:
            issues.append(
                _issue(
                    "ERROR",
                    "diaphragm-master-not-slave",
                    f"Diaphragm {diaphragm.id} master node is not in its node list.",
                )
            )
        missing = sorted(set(diaphragm.node_ids) - set(model.nodes))
        if missing:
            issues.append(
                _issue(
                    "ERROR",
                    "diaphragm-missing-nodes",
                    f"Diaphragm {diaphragm.id} references missing nodes {missing}.",
                )
            )
            continue
        if len(diaphragm.node_ids) < 3:
            continue
        coordinates = np.asarray(
            [
                (model.nodes[node_id].x, model.nodes[node_id].y, model.nodes[node_id].z)
                for node_id in diaphragm.node_ids
            ],
            dtype=float,
        )
        if not np.all(np.isfinite(coordinates)):
            issues.append(
                _issue(
                    "ERROR",
                    "diaphragm-nonfinite-nodes",
                    f"Diaphragm {diaphragm.id} contains nodes with non-finite "
                    "coordinates.",
                )
            )
            continue
        centered = coordinates - np.mean(coordinates, axis=0)
        _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
        normal = right_vectors[-1]
        distances = np.abs(centered @ normal)
        maximum_distance = float(np.max(distances))
        if maximum_distance > _DIAPHRAGM_PLANARITY_TOLERANCE_M:
            issues.append(
                _issue(
                    "ERROR",
                    "diaphragm-nonplanar",
                    f"Diaphragm {diaphragm.id} nodes are not coplanar within "
                    f"{_DIAPHRAGM_PLANARITY_TOLERANCE_M * 1000:g} mm; maximum "
                    f"distance from the best-fit plane is "
                    f"{maximum_distance * 1000:.3f} mm.",
                )
            )
    return issues


def run_model_checks(model: StructuralModel) -> List[ModelCheckIssue]:
    """Return structural-model errors and warnings without mutating the model.

    Coordinates are checked in meters. Duplicate-node tolerance is 1 mm and
    zero-length members use a 1e-12 m geometric tolerance. A complete support
    system must restrain at least six DOFs and have rank six against the six
    rigid-body modes.
    """
    issues = _duplicate_node_issues(model)
    incident_members: dict[int, List[Tuple[Member, bool]]] = {
        node_id: [] for node_id in model.nodes
    }
    valid_edges: List[Tuple[int, int]] = []
    nonbridge_edges: List[Tuple[int, int]] = []
    bridge_member_count = 0

    for member_id, member in sorted(model.members.items()):
        if member.start == member.end:
            issues.append(
                _issue(
                    "ERROR",
                    "member-self-loop",
                    f"Member {member_id} is a self-loop at node {member.start}.",
                )
            )
            continue
        missing = [
            node_id
            for node_id in (member.start, member.end)
            if node_id not in model.nodes
        ]
        if missing:
            issues.append(
                _issue(
                    "ERROR",
                    "member-missing-nodes",
                    f"Member {member_id} references missing node(s) {missing}.",
                )
            )
            continue

        node_i = model.nodes[member.start]
        node_j = model.nodes[member.end]
        length = math.dist(
            (node_i.x, node_i.y, node_i.z),
            (node_j.x, node_j.y, node_j.z),
        )
        if length <= _ZERO_LENGTH_TOLERANCE_M:
            issues.append(
                _issue(
                    "ERROR",
                    "zero-length-member",
                    f"Member {member_id} has zero length "
                    f"(length {length:.3g} m).",
                )
            )
        valid_edges.append((member.start, member.end))
        incident_members[member.start].append((member, True))
        incident_members[member.end].append((member, False))
        if member.member_type in _BRIDGE_MEMBER_TYPES:
            bridge_member_count += 1
        else:
            nonbridge_edges.append((member.start, member.end))

        if not member.section_label:
            issues.append(
                _issue(
                    "ERROR",
                    "missing-section",
                    f"Member {member_id} has no section assignment.",
                )
            )
        if not member.material_label:
            issues.append(
                _issue(
                    "ERROR",
                    "missing-material",
                    f"Member {member_id} has no material assignment.",
                )
            )

    for node_id, incidents in incident_members.items():
        if not incidents:
            issues.append(
                _warning(
                    "orphan-node",
                    f"Node {node_id} is not connected.",
                    "Add the missing member(s) or remove the isolated node before solving.",
                )
            )
            continue
        all_pinned = all(
            member.releases_start[4] and member.releases_start[5]
            if is_start
            else member.releases_end[4] and member.releases_end[5]
            for member, is_start in incidents
        )
        if all_pinned:
            issues.append(
                _warning(
                    "pinned-only-node",
                    f"Node {node_id} is connected only through pinned bending ends; "
                    "rotational stability may be inadequate.",
                    "Review member end releases or add a moment-resisting connection to stabilize this node.",
                )
            )

    components = _connected_components(model, valid_edges)
    if len(components) > 1:
        issues.append(
            _warning(
                "disconnected-components",
                f"Model has {len(components)} connected components.",
                "Connect the disconnected members or nodes before solving the model.",
            )
        )
    has_tower_a = any(node.x < 0.0 for node in model.nodes.values())
    has_tower_b = any(node.x > 0.0 for node in model.nodes.values())
    if has_tower_a and has_tower_b and not bridge_member_count:
        issues.append(
            _warning(
                "skybridge-missing",
                "No skybridge members are present to connect the two tower sides.",
                "Add or restore the missing skybridge members between the tower sides.",
            )
        )
    elif has_tower_a and has_tower_b and bridge_member_count and len(components) > 1:
        issues.append(
            _warning(
                "skybridge-disconnected",
                "The two tower sides remain disconnected; check skybridge member connectivity.",
                "Connect the skybridge nodes and verify the intended bridge geometry before analysis.",
            )
        )
    if has_tower_a and has_tower_b and bridge_member_count:
        for component in _connected_components(model, nonbridge_edges):
            if (
                any(model.nodes[node_id].x < 0.0 for node_id in component)
                and any(model.nodes[node_id].x > 0.0 for node_id in component)
            ):
                issues.append(
                    _warning(
                        "nonbridge-tower-connection",
                        "A non-skybridge member path connects the two tower sides.",
                        "Remove or revise the unintended non-bridge connection so the skybridge remains the only link.",
                    )
                )
                break

    restrained_count, support_rank = _rigid_body_support_rank(model)
    if restrained_count < 6:
        issues.append(
            _issue(
                "ERROR",
                "insufficient-support-dofs",
                f"Supports restrain {restrained_count} DOFs; at least 6 are required.",
            )
        )
    if support_rank < 6:
        issues.append(
            _issue(
                "ERROR",
                "rigid-body-motion",
                f"Support restraints prevent only {support_rank} of 6 rigid-body "
                "modes.",
            )
        )
    for node_id in sorted(set(model.supports) - set(model.nodes)):
        issues.append(
            _issue(
                "ERROR",
                "support-missing-node",
                f"Support references missing node {node_id}.",
            )
        )
    issues.extend(_diaphragm_issues(model))
    return issues


def stale_results_banner(model: StructuralModel) -> str:
    """Return a visible report/view banner, or empty text when results are current.

    Report and viewer implementations should prepend this value to any output
    based on the model when it is nonempty.
    """
    if model.results_stale:
        return "STALE: Results are out of date because the model has changed."
    return ""


class AnalysisReadinessError(ValueError):
    """Raised when a model contains unresolved inputs that block analysis."""

    def __init__(self, issues: Tuple[str, ...]) -> None:
        self.issues = issues
        details = "\n".join(f"- {issue}" for issue in issues)
        super().__init__(f"Model is not ready for analysis:\n{details}")


@dataclass(frozen=True)
class AnalysisReadinessReport:
    """Summary returned only after every used property passes the readiness gate."""

    members_checked: int
    material_labels_checked: int
    section_labels_checked: int


def require_analysis_ready(
    model: StructuralModel,
    assignment_path: Optional[_PathLike] = None,
    material_path: Optional[_PathLike] = None,
    section_path: Optional[_PathLike] = None,
) -> AnalysisReadinessReport:
    """Reject analysis unless used assignments and property records are verified.

    A VERIFIED assignment must cite its source and match the member's assigned
    labels. Referenced material and section catalog rows must also be VERIFIED,
    have a source citation, and contain complete positive finite SI values.
    """
    assignment_path = assignment_path or _DEFAULT_ASSIGNMENT_FILE
    material_path = material_path or _DEFAULT_MATERIAL_FILE
    section_path = section_path or _DEFAULT_SECTION_FILE

    issues = set()
    try:
        assignments = load_type_assignments(assignment_path)
    except (OSError, TypeTableError) as error:
        raise AnalysisReadinessError((str(error),)) from error

    material_labels = set()
    section_labels = set()
    if not model.members:
        issues.add("Model has no members")

    for member in model.members.values():
        try:
            assignment = assignment_for_member(model, member, assignments)
        except TypeTableError as error:
            issues.add(str(error))
            continue

        assignment_key = f"{assignment.member_type}/{assignment.floor_zone}"
        if assignment.status not in {"VERIFIED", "VERIFIED - source"}:
            issues.add(
                f"Assignment {assignment_key} is marked {assignment.status}"
            )
        if not assignment.source:
            issues.add(f"Assignment {assignment_key} has no source citation")
        if member.section_label != assignment.section_label:
            issues.add(
                f"Member {member.id} section label does not match assignment "
                f"{assignment_key}"
            )
        if member.material_label != assignment.material_label:
            issues.add(
                f"Member {member.id} material label does not match assignment "
                f"{assignment_key}"
            )
        if assignment.section_label.startswith("PLACEHOLDER_"):
            issues.add(
                f"Assignment {assignment_key} still uses a placeholder section"
            )
        material_labels.add(assignment.material_label)
        section_labels.add(assignment.section_label)

    for label in sorted(material_labels):
        try:
            material = load_material(label, material_path)
        except (OSError, ValueError) as error:
            issues.add(str(error))
            continue
        if material.status not in {"VERIFIED", "VERIFIED - source"}:
            issues.add(f"Material '{label}' is marked {material.status}")
        if not material.source:
            issues.add(f"Material '{label}' has no source citation")

    for label in sorted(section_labels):
        try:
            section = load_section(label, section_path)
        except (OSError, ValueError) as error:
            issues.add(str(error))
            continue
        if section.status not in {"VERIFIED", "VERIFIED - source"}:
            issues.add(f"Section '{label}' is marked {section.status}")
        if not section.source:
            issues.add(f"Section '{label}' has no source citation")

    if issues:
        raise AnalysisReadinessError(tuple(sorted(issues)))

    return AnalysisReadinessReport(
        members_checked=len(model.members),
        material_labels_checked=len(material_labels),
        section_labels_checked=len(section_labels),
    )
