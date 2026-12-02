"""Scenario construction and response metrics for Skybridge Lab.

The analysis code is deliberately independent of Qt so it can be tested with
small frame models and reused by the GUI without changing the open project.
"""

from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from petronas_solver.core.model import StructuralModel, Support
from petronas_solver.core.results import MemberForceRecovery, member_end_forces
from petronas_solver.core.solver import (
    LoadCaseResult,
    SolverResult,
    global_equilibrium_check,
    solve,
)
from petronas_solver.loads.combinations import CombinationDefinition


_BRIDGE_PREFIX = "BRIDGE_"
_BENDING_ROTATIONS = (4, 5)
_ALL_ROTATIONS = (3, 4, 5)
_PLAN_TOLERANCE_M = 1e-6
_LEVEL_TOLERANCE_M = 0.25
_ELEVATION_MARGIN_M = 1.5


class SkybridgeStudyError(ValueError):
    """Raised when a study cannot be built from the selected model."""


@dataclass(frozen=True)
class BridgeDetection:
    """Automatic bridge/strut candidates and a suggested elevation window."""

    bridge_member_ids: Tuple[int, ...]
    strut_member_ids: Tuple[int, ...]
    elevation_min_m: Optional[float]
    elevation_max_m: Optional[float]

    @property
    def member_ids(self) -> Tuple[int, ...]:
        """Return all unique bridge and strut candidates in ID order."""
        return tuple(sorted(set(self.bridge_member_ids) | set(self.strut_member_ids)))


@dataclass(frozen=True)
class StudyScenario:
    """One isolated model variant and an audit trail of its edits."""

    scenario_id: str
    label: str
    model: StructuralModel
    removed_member_ids: Tuple[int, ...] = ()
    released_ends: Tuple[Tuple[int, int], ...] = ()
    isolated_node_ids: Tuple[int, ...] = ()
    original_support_nodes: Tuple[int, ...] = ()


@dataclass(frozen=True)
class BaseReaction:
    """Tower base reaction resultants about the global origin."""

    shear_x_n: float
    shear_y_n: float
    moment_x_n_m: float
    moment_y_n_m: float
    moment_z_n_m: float


@dataclass(frozen=True)
class DriftPoint:
    """Mean tower displacement and inter-story drift at one level."""

    elevation_m: float
    displacement_x_m: float
    displacement_y_m: float
    drift_x: float
    drift_y: float
    resultant_drift: float


@dataclass(frozen=True)
class StudyMetrics:
    """Engineering responses collected from one stable scenario."""

    roof_displacement_m: Mapping[str, Tuple[float, float]]
    max_overall_displacement_m: float
    max_drift_ratio: float
    max_drift_level_m: Optional[float]
    drift_profile: Mapping[str, Tuple[DriftPoint, ...]]
    base_reactions: Mapping[str, BaseReaction]
    peak_bridge_forces: Mapping[str, Optional[float]]
    peak_strut_forces: Mapping[str, Optional[float]]
    max_tower_moment_n_m: float
    max_support_reaction_n: float
    max_support_reaction_node: Optional[int]
    equilibrium_force_residual_n: float
    equilibrium_moment_residual_n_m: float
    solve_time_s: float


@dataclass(frozen=True)
class ScenarioOutcome:
    """Scenario definition plus solve/metric result or a stability error."""

    scenario: StudyScenario
    result: Optional[SolverResult]
    metrics: Optional[StudyMetrics]
    error: Optional[str] = None
    solve_time_s: float = 0.0


def _member_points(model: StructuralModel, member_id: int) -> Tuple[np.ndarray, np.ndarray]:
    member = model.members[member_id]
    start = model.nodes[member.start]
    end = model.nodes[member.end]
    return (
        np.asarray((start.x, start.y, start.z), dtype=float),
        np.asarray((end.x, end.y, end.z), dtype=float),
    )


def _tower_footprints(
    model: StructuralModel,
) -> Optional[Tuple[float, Tuple[float, float, float, float], Tuple[float, float, float, float]]]:
    """Estimate tower plan footprints from non-bridge member end nodes."""
    tower_nodes = {
        node_id
        for member in model.members.values()
        if not member.member_type.startswith(_BRIDGE_PREFIX)
        for node_id in (member.start, member.end)
    }
    if len(tower_nodes) < 4:
        return None
    x_values = [model.nodes[node_id].x for node_id in tower_nodes]
    split_x = 0.5 * (min(x_values) + max(x_values))
    left = [model.nodes[node_id] for node_id in tower_nodes if model.nodes[node_id].x < split_x]
    right = [model.nodes[node_id] for node_id in tower_nodes if model.nodes[node_id].x >= split_x]
    if not left or not right:
        return None

    def bounds(nodes) -> Tuple[float, float, float, float]:
        return (
            min(node.x for node in nodes),
            max(node.x for node in nodes),
            min(node.y for node in nodes),
            max(node.y for node in nodes),
        )

    left_bounds = bounds(left)
    right_bounds = bounds(right)
    if left_bounds[1] >= right_bounds[0] - _PLAN_TOLERANCE_M:
        return None
    return split_x, left_bounds, right_bounds


def _outside_footprints(
    x: float,
    y: float,
    left: Tuple[float, float, float, float],
    right: Tuple[float, float, float, float],
) -> bool:
    def inside(box: Tuple[float, float, float, float]) -> bool:
        return (
            box[0] - _PLAN_TOLERANCE_M <= x <= box[1] + _PLAN_TOLERANCE_M
            and box[2] - _PLAN_TOLERANCE_M <= y <= box[3] + _PLAN_TOLERANCE_M
        )

    return not inside(left) and not inside(right)


def detect_bridge_members(
    model: StructuralModel,
    *,
    elevation_range_m: Optional[Tuple[float, float]] = None,
) -> BridgeDetection:
    """Prefer BRIDGE_* member types, then detect inclined members in the gap.

    For projects without bridge type labels, the upper 30 percent of the
    structure is used as a conservative starting window; the selection dialog
    lets the user adjust the elevation and confirm the candidate list.
    """
    tagged = {
        member.id
        for member in model.members.values()
        if member.member_type.startswith(_BRIDGE_PREFIX)
    }
    footprints = _tower_footprints(model)
    top_elevation = max(node.z for node in model.nodes.values()) if model.nodes else 0.0
    tagged_elevations = [
        0.5 * (model.nodes[model.members[member_id].start].z
               + model.nodes[model.members[member_id].end].z)
        for member_id in tagged
    ]

    if elevation_range_m is not None:
        low, high = map(float, elevation_range_m)
        if not math.isfinite(low) or not math.isfinite(high) or low > high:
            raise SkybridgeStudyError("bridge elevation range must be finite and ordered")
    elif tagged_elevations:
        low = min(tagged_elevations) - _ELEVATION_MARGIN_M
        high = max(tagged_elevations) + _ELEVATION_MARGIN_M
    else:
        low = 0.7 * top_elevation
        high = top_elevation + _ELEVATION_MARGIN_M

    struts = set()
    geometric_bridge = set()
    if footprints is not None:
        split_x, left_bounds, right_bounds = footprints
        for member in model.members.values():
            if member.id in tagged:
                continue
            start, end = _member_points(model, member.id)
            midpoint = 0.5 * (start + end)
            horizontal_length = float(np.linalg.norm(end[:2] - start[:2]))
            vertical_length = abs(float(end[2] - start[2]))
            is_inclined = (
                horizontal_length > _PLAN_TOLERANCE_M
                and vertical_length > _PLAN_TOLERANCE_M
            )
            lies_in_gap = (
                left_bounds[1] - _PLAN_TOLERANCE_M
                < midpoint[0]
                < right_bounds[0] + _PLAN_TOLERANCE_M
                and _outside_footprints(
                    float(midpoint[0]),
                    float(midpoint[1]),
                    left_bounds,
                    right_bounds,
                )
            )
            in_elevation = low <= midpoint[2] <= high
            if lies_in_gap and in_elevation:
                if is_inclined:
                    struts.add(member.id)
                elif not tagged:
                    geometric_bridge.add(member.id)

    if not tagged:
        tagged.update(geometric_bridge)
    detected_elevations = tagged_elevations + [
        0.5 * (model.nodes[model.members[member_id].start].z
               + model.nodes[model.members[member_id].end].z)
        for member_id in struts
    ]
    return BridgeDetection(
        bridge_member_ids=tuple(sorted(tagged)),
        strut_member_ids=tuple(sorted(struts)),
        elevation_min_m=low if tagged or struts else None,
        elevation_max_m=high if tagged or struts else None,
    )


def build_scenarios(
    model: StructuralModel,
    selected_member_ids: Iterable[int],
    *,
    release_rotations: Sequence[int] = _BENDING_ROTATIONS,
) -> Tuple[StudyScenario, StudyScenario, StudyScenario]:
    """Build A/B/C on independent deep copies, preserving the open model.

    B releases local bending rotations at selected-member ends shared with
    non-selected tower members. C clears all end-release flags at those same
    joints so it is an explicit rigid-reference scenario.
    """
    selected = set(selected_member_ids)
    missing = selected - set(model.members)
    if missing:
        raise SkybridgeStudyError(
            f"selected members are missing from the model: {sorted(missing)[:10]}"
        )
    if not selected:
        raise SkybridgeStudyError("No skybridge or inclined strut members were selected.")
    if any(type(index) is not int or index not in _ALL_ROTATIONS for index in release_rotations):
        raise SkybridgeStudyError("release rotations must be local RX, RY, or RZ indices")

    original_support_nodes = tuple(sorted(model.supports))
    bridge_nodes = {
        node_id
        for member_id in selected
        for node_id in (model.members[member_id].start, model.members[member_id].end)
    }
    nonselected_nodes = {
        node_id
        for member in model.members.values()
        if member.id not in selected
        for node_id in (member.start, member.end)
    }
    connection_nodes = bridge_nodes & nonselected_nodes
    connection_ends = tuple(
        sorted(
            (member_id, end_index)
            for member_id in selected
            for end_index, node_id in enumerate(
                (model.members[member_id].start, model.members[member_id].end)
            )
            if node_id in connection_nodes
        )
    )

    # Cloning each scenario ensures edits and solver stale-state updates cannot
    # escape into the user's open model or its displayed result vectors.
    no_bridge = deepcopy(model)
    pinned = deepcopy(model)
    rigid = deepcopy(model)

    removed_ids = tuple(sorted(selected))
    for member_id in removed_ids:
        no_bridge.members.pop(member_id, None)
    retained_nodes = {
        node_id
        for member in no_bridge.members.values()
        for node_id in (member.start, member.end)
    }
    isolated_nodes = tuple(sorted(set(no_bridge.nodes) - retained_nodes))
    for node_id in isolated_nodes:
        # A detached bridge node has no structural path; fixing it avoids an
        # irrelevant zero-stiffness DOF while the full node/DOF numbering stays.
        if node_id not in no_bridge.supports:
            no_bridge.supports[node_id] = Support(
                node_id, (True, True, True, True, True, True)
            )
        for nodal_loads in no_bridge.load_cases.values():
            nodal_loads.pop(node_id, None)
    no_bridge.mark_stale()

    released_ends = []
    for member_id, end_index in connection_ends:
        for target, is_rigid in ((pinned, False), (rigid, True)):
            member = target.members[member_id]
            attribute = "releases_start" if end_index == 0 else "releases_end"
            flags = list(getattr(member, attribute))
            # Axial and shear transfer must remain available at a pin.
            flags[:3] = [False, False, False]
            for rotation in _ALL_ROTATIONS:
                flags[rotation] = (
                    rotation in release_rotations if not is_rigid else False
                )
            setattr(member, attribute, tuple(flags))
        released_ends.append((member_id, end_index))
    pinned.mark_stale()
    rigid.mark_stale()

    return (
        StudyScenario(
            "A",
            "No bridge",
            no_bridge,
            removed_member_ids=removed_ids,
            isolated_node_ids=isolated_nodes,
            original_support_nodes=original_support_nodes,
        ),
        StudyScenario(
            "B",
            "Pinned bridge",
            pinned,
            released_ends=tuple(released_ends),
            original_support_nodes=original_support_nodes,
        ),
        StudyScenario(
            "C",
            "Rigid bridge",
            rigid,
            original_support_nodes=original_support_nodes,
        ),
    )


def combination_load_vector(
    model: StructuralModel,
    definition: CombinationDefinition,
    case_aliases: Mapping[str, str],
) -> NDArray[np.float64]:
    """Assemble a user-defined linear combination from stored nodal cases."""
    vector = np.zeros(6 * len(model.nodes), dtype=float)
    for alias, term in definition.factors.items():
        case_name = case_aliases.get(alias, alias)
        if case_name not in model.load_cases:
            raise SkybridgeStudyError(
                f"combination {definition.name!r} requires unavailable load case "
                f"{alias!r} (mapped to {case_name!r})"
            )
        vector += term.signed_factor(alias) * np.asarray(
            model.get_load_case_vector(case_name), dtype=float
        )
    return vector


def solve_study_scenario(
    scenario: StudyScenario,
    load_vector: ArrayLike,
    *,
    use_diaphragms: bool,
    use_skybridge_diaphragms: bool,
) -> SolverResult:
    """Solve one scenario with the same node order and sparse solver path."""
    vector = _scenario_load_vector(scenario, load_vector)
    if vector.shape != (6 * len(scenario.model.nodes),):
        raise SkybridgeStudyError(
            f"scenario {scenario.label} received a load vector with the wrong size"
        )
    disabled_floors = (
        (41, 42)
        if scenario.scenario_id == "A" or not use_skybridge_diaphragms
        else ()
    )
    return solve(
        scenario.model,
        {scenario.label: vector},
        use_diaphragms=use_diaphragms,
        disabled_diaphragm_floors=disabled_floors,
    )


def _scenario_load_vector(
    scenario: StudyScenario, load_vector: ArrayLike
) -> NDArray[np.float64]:
    vector = np.asarray(load_vector, dtype=float).copy()
    if vector.shape != (6 * len(scenario.model.nodes),):
        raise SkybridgeStudyError(
            f"scenario {scenario.label} received a load vector with the wrong size"
        )
    if scenario.isolated_node_ids:
        positions = {node_id: index for index, node_id in enumerate(sorted(scenario.model.nodes))}
        for node_id in scenario.isolated_node_ids:
            start = 6 * positions[node_id]
            vector[start : start + 6] = 0.0
    return vector


def _tower_side(model: StructuralModel, node_id: int) -> str:
    xs = [node.x for node in model.nodes.values()]
    split = 0.5 * (min(xs) + max(xs))
    return "Tower A" if model.nodes[node_id].x < split else "Tower B"


def _level_groups(node_ids: Iterable[int], model: StructuralModel) -> Tuple[Tuple[float, Tuple[int, ...]], ...]:
    sorted_nodes = sorted(node_ids, key=lambda node_id: model.nodes[node_id].z)
    groups = []
    for node_id in sorted_nodes:
        elevation = model.nodes[node_id].z
        if not groups or abs(elevation - groups[-1][0]) > _LEVEL_TOLERANCE_M:
            groups.append([elevation, [node_id]])
        else:
            groups[-1][1].append(node_id)
            groups[-1][0] = float(np.mean([model.nodes[item].z for item in groups[-1][1]]))
    return tuple((float(level), tuple(items)) for level, items in groups)


def _drift_profile(
    model: StructuralModel,
    displacements: NDArray[np.float64],
    node_positions: Mapping[int, int],
    member_ids: Iterable[int],
) -> Mapping[str, Tuple[DriftPoint, ...]]:
    connected = {
        node_id
        for member_id in member_ids
        for node_id in (model.members[member_id].start, model.members[member_id].end)
    }
    profiles = {}
    for tower in ("Tower A", "Tower B"):
        tower_nodes = [
            node_id for node_id in connected if _tower_side(model, node_id) == tower
        ]
        levels = _level_groups(tower_nodes, model)
        means = []
        for elevation, ids in levels:
            dx = [
                displacements[6 * node_positions[node_id]]
                for node_id in ids
            ]
            dy = [
                displacements[6 * node_positions[node_id] + 1]
                for node_id in ids
            ]
            means.append((elevation, float(np.mean(dx)), float(np.mean(dy))))
        points = []
        for index, (elevation, dx, dy) in enumerate(means):
            if index == 0:
                drift_x = drift_y = resultant = 0.0
            else:
                lower_z, lower_x, lower_y = means[index - 1]
                height = elevation - lower_z
                if height <= _PLAN_TOLERANCE_M:
                    drift_x = drift_y = resultant = 0.0
                else:
                    drift_x = abs(dx - lower_x) / height
                    drift_y = abs(dy - lower_y) / height
                    resultant = math.hypot(dx - lower_x, dy - lower_y) / height
            points.append(
                DriftPoint(elevation, dx, dy, drift_x, drift_y, resultant)
            )
        profiles[tower] = tuple(points)
    return profiles


def _peak_member_forces(
    recovery: MemberForceRecovery,
    member_ids: Iterable[int],
) -> Mapping[str, float]:
    quantities = {
        "axial": ("axial",),
        "shear": ("shear_y", "shear_z"),
        "moment": ("torsion", "moment_y", "moment_z"),
    }
    values = {}
    selected = tuple(member_ids)
    for label, components in quantities.items():
        peak = 0.0
        for member_id in selected:
            for quantity in components:
                minimum, maximum = recovery.extrema_for(member_id, quantity)
                peak = max(peak, abs(minimum.value), abs(maximum.value))
        values[label] = peak
    return values


def calculate_metrics(
    model: StructuralModel,
    result: SolverResult,
    load_vector: ArrayLike,
    scenario: StudyScenario,
    *,
    solve_time_s: float,
    selected_member_ids: Iterable[int],
    bridge_member_ids: Iterable[int],
) -> StudyMetrics:
    """Recover tower, bridge, support, and equilibrium responses."""
    case: LoadCaseResult = result.load_cases[scenario.label]
    node_ids = sorted(model.nodes)
    node_positions = {node_id: index for index, node_id in enumerate(node_ids)}
    displacement = case.displacements
    used_member_ids = tuple(model.members)
    bridge_ids = set(bridge_member_ids) & set(model.members)
    selected_ids = set(selected_member_ids) & set(model.members)
    strut_ids = selected_ids - bridge_ids
    recovery = member_end_forces(model, displacement)

    connected_nodes = {
        node_id
        for member in model.members.values()
        for node_id in (member.start, member.end)
    }
    roof_displacement = {}
    for tower in ("Tower A", "Tower B"):
        tower_nodes = [
            node_id
            for node_id in connected_nodes
            if _tower_side(model, node_id) == tower
        ]
        if not tower_nodes:
            roof_displacement[tower] = (0.0, 0.0)
            continue
        roof_z = max(model.nodes[node_id].z for node_id in tower_nodes)
        roof_nodes = [
            node_id
            for node_id in tower_nodes
            if abs(model.nodes[node_id].z - roof_z) <= _LEVEL_TOLERANCE_M
        ]
        roof_displacement[tower] = (
            max(abs(displacement[6 * node_positions[node_id]]) for node_id in roof_nodes),
            max(abs(displacement[6 * node_positions[node_id] + 1]) for node_id in roof_nodes),
        )

    translations = np.asarray(
        [
            np.linalg.norm(displacement[6 * index : 6 * index + 3])
            for index in range(len(node_ids))
            if node_ids[index] in connected_nodes
        ],
        dtype=float,
    )
    drift_profile = _drift_profile(
        model, displacement, node_positions, used_member_ids
    )
    drift_points = [
        point
        for points in drift_profile.values()
        for point in points[1:]
    ]
    governing_drift = max(drift_points, key=lambda item: item.resultant_drift) if drift_points else None

    base_supports = [
        node_id
        for node_id in scenario.original_support_nodes
        if node_id in model.supports and node_id in model.nodes
    ]
    if base_supports:
        lowest_z = min(model.nodes[node_id].z for node_id in base_supports)
        base_supports = [
            node_id
            for node_id in base_supports
            if abs(model.nodes[node_id].z - lowest_z) <= _LEVEL_TOLERANCE_M
        ]
    base_reactions_by_tower = {
        tower: np.zeros(6, dtype=float)
        for tower in ("Tower A", "Tower B")
    }
    max_support_force = 0.0
    max_support_node = None
    for node_id in base_supports:
        reaction = case.reactions[6 * node_positions[node_id] : 6 * node_positions[node_id] + 6]
        base_reactions_by_tower[_tower_side(model, node_id)] += reaction
        force_norm = float(np.linalg.norm(reaction[:3]))
        if force_norm > max_support_force:
            max_support_force = force_norm
            max_support_node = node_id

    base_reactions = {}
    total_reaction = np.zeros(6, dtype=float)
    for tower, vector in base_reactions_by_tower.items():
        nodes = [
            node_id for node_id in base_supports
            if _tower_side(model, node_id) == tower
        ]
        moment = vector[3:].copy()
        force = vector[:3].copy()
        for node_id in nodes:
            reaction = case.reactions[
                6 * node_positions[node_id] : 6 * node_positions[node_id] + 6
            ]
            point = np.asarray(
                (model.nodes[node_id].x, model.nodes[node_id].y, model.nodes[node_id].z)
            )
            moment += np.cross(point, reaction[:3])
        base_reactions[tower] = BaseReaction(
            float(force[0]),
            float(force[1]),
            float(moment[0]),
            float(moment[1]),
            float(moment[2]),
        )
        total_reaction += vector
    total_moment = total_reaction[3:].copy()
    for node_id in base_supports:
        reaction = case.reactions[
            6 * node_positions[node_id] : 6 * node_positions[node_id] + 6
        ]
        point = np.asarray(
            (model.nodes[node_id].x, model.nodes[node_id].y, model.nodes[node_id].z)
        )
        total_moment += np.cross(point, reaction[:3])
    base_reactions["Total"] = BaseReaction(
        float(total_reaction[0]),
        float(total_reaction[1]),
        float(total_moment[0]),
        float(total_moment[1]),
        float(total_moment[2]),
    )

    tower_member_ids = set(used_member_ids) - selected_ids
    tower_peak_moment = _peak_member_forces(recovery, tower_member_ids)["moment"]
    equilibrium = global_equilibrium_check(
        model,
        load_vector,
        case.reactions,
        ref_point=(0.0, 0.0, 0.0),
    )
    return StudyMetrics(
        roof_displacement_m=roof_displacement,
        max_overall_displacement_m=float(np.max(translations)) if translations.size else 0.0,
        max_drift_ratio=governing_drift.resultant_drift if governing_drift else 0.0,
        max_drift_level_m=governing_drift.elevation_m if governing_drift else None,
        drift_profile=drift_profile,
        base_reactions=base_reactions,
        peak_bridge_forces=(
            _peak_member_forces(recovery, bridge_ids) if bridge_ids else {}
        ),
        peak_strut_forces=(
            _peak_member_forces(recovery, strut_ids) if strut_ids else {}
        ),
        max_tower_moment_n_m=tower_peak_moment,
        max_support_reaction_n=max_support_force,
        max_support_reaction_node=max_support_node,
        equilibrium_force_residual_n=float(np.linalg.norm(equilibrium.force_residual)),
        equilibrium_moment_residual_n_m=float(np.linalg.norm(equilibrium.moment_residual)),
        solve_time_s=float(solve_time_s),
    )


def run_study_scenario(
    scenario: StudyScenario,
    load_vector: ArrayLike,
    *,
    selected_member_ids: Iterable[int],
    bridge_member_ids: Iterable[int],
    use_diaphragms: bool,
    use_skybridge_diaphragms: bool,
) -> ScenarioOutcome:
    """Solve and post-process one scenario, converting instability to a result."""
    import time

    started = time.perf_counter()
    try:
        result = solve_study_scenario(
            scenario,
            load_vector,
            use_diaphragms=use_diaphragms,
            use_skybridge_diaphragms=use_skybridge_diaphragms,
        )
        scenario_loads = _scenario_load_vector(scenario, load_vector)
        metrics = calculate_metrics(
            scenario.model,
            result,
            scenario_loads,
            scenario,
            solve_time_s=time.perf_counter() - started,
            selected_member_ids=selected_member_ids,
            bridge_member_ids=bridge_member_ids,
        )
        return ScenarioOutcome(
            scenario, result, metrics, solve_time_s=metrics.solve_time_s
        )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        # Singular stiffness and force-recovery errors are useful scenario
        # outcomes; report them beside the other scenarios instead of aborting.
        return ScenarioOutcome(
            scenario,
            None,
            None,
            error=f"{type(error).__name__}: {error}",
            solve_time_s=time.perf_counter() - started,
        )
