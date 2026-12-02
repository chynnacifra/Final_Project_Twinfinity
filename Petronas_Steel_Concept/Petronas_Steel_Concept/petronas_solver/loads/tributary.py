"""Floor polygon tributary regions and area-load transfer to floor framing.

The chosen distribution is a nearest-member-midpoint Voronoi partition clipped
to a triangulation of each tower's perimeter polygon. It is an explicit load
allocation idealization, not a slab analysis or a two-way plate solution.
"""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from petronas_solver.core.elements import local_axes, transformation_matrix
from petronas_solver.core.model import StructuralModel
from petronas_solver.loads.cases import NodalLoad


Point2D = Tuple[float, float]
Polygon = Tuple[Point2D, ...]
RegionPolygon = Tuple[Polygon, ...]
_FLOOR_HEIGHT_M = 3.0
_LEVEL_TOLERANCE_M = 1e-6
_TRIBUTARY_MEMBER_TYPES = {"BEAM_CORE", "BEAM_PERIMETER", "GIRDER_RADIAL"}
_DOFS_PER_NODE = 6


@dataclass(frozen=True)
class MemberTributaryArea:
    """Area, uniform line load, and polygon pieces assigned to one member."""

    member_id: int
    member_type: str
    tributary_area_m2: float
    member_length_m: float
    line_load_kN_m: float
    regions: RegionPolygon


@dataclass(frozen=True)
class TowerFloorDistribution:
    """Geometry and load transfer for one tower at one floor."""

    tower: str
    floor_id: int
    q_kPa: float
    perimeter_node_ids: Tuple[int, ...]
    core_node_ids: Tuple[int, ...]
    floor_polygon: Polygon
    core_polygon: Polygon
    loaded_area_m2: float
    core_area_m2: float
    member_tributaries: Mapping[int, MemberTributaryArea]
    nodal_loads: Mapping[int, NodalLoad]
    total_load_kN: float


@dataclass(frozen=True)
class FloorLoadDistribution:
    """Both tower distributions and combined nodal loads for a floor."""

    floor_id: int
    q_kPa: float
    towers: Mapping[str, TowerFloorDistribution]
    nodal_loads: Mapping[int, NodalLoad]
    loaded_area_m2: float
    total_load_kN: float

    def as_vector(self, model: StructuralModel) -> NDArray[np.float64]:
        """Return full solver vector in sorted-node and UX..RZ order."""
        positions = {node_id: index for index, node_id in enumerate(sorted(model.nodes))}
        vector = np.zeros(_DOFS_PER_NODE * len(model.nodes), dtype=float)
        for node_id, load in self.nodal_loads.items():
            if node_id not in positions:
                raise ValueError(f"floor load references missing node {node_id}")
            start = _DOFS_PER_NODE * positions[node_id]
            vector[start : start + 3] += load.force
            vector[start + 3 : start + 6] += load.moment
        return vector

    def tributary_table(self) -> str:
        """Format loaded area and member tributary areas/line loads."""
        lines = [
            f"Floor {self.floor_id}: q={self.q_kPa:.6g} kPa; "
            f"loaded area={self.loaded_area_m2:.6f} m^2; "
            f"total load={self.total_load_kN:.6f} kN",
            "Tower | Member | Type | Tributary area (m^2) | Line load (kN/m)",
            "------+--------+------+----------------------+-----------------",
        ]
        for tower_name, tower in sorted(self.towers.items()):
            for member_id, record in sorted(tower.member_tributaries.items()):
                lines.append(
                    f"{tower_name} | {member_id} | {record.member_type} | "
                    f"{record.tributary_area_m2:.6f} | {record.line_load_kN_m:.6f}"
                )
        return "\n".join(lines)


def _polygon_signed_area(points: Sequence[Point2D]) -> float:
    return 0.5 * sum(
        points[index][0] * points[(index + 1) % len(points)][1]
        - points[(index + 1) % len(points)][0] * points[index][1]
        for index in range(len(points))
    )


def _polygon_area(points: Sequence[Point2D]) -> float:
    return abs(_polygon_signed_area(points))


def _cross(a: Point2D, b: Point2D, c: Point2D) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _sort_polygon(node_ids: Iterable[int], model: StructuralModel) -> Tuple[Tuple[int, ...], Polygon]:
    unique_ids = tuple(sorted(set(node_ids)))
    if len(unique_ids) < 3:
        raise ValueError("a floor boundary needs at least three distinct nodes")
    points = [(model.nodes[node_id].x, model.nodes[node_id].y) for node_id in unique_ids]
    center_x = sum(point[0] for point in points) / len(points)
    center_y = sum(point[1] for point in points) / len(points)
    ordered = sorted(
        zip(unique_ids, points),
        key=lambda item: math.atan2(item[1][1] - center_y, item[1][0] - center_x),
    )
    ordered_ids = tuple(item[0] for item in ordered)
    polygon = tuple(item[1] for item in ordered)
    area = _polygon_signed_area(polygon)
    if abs(area) <= 1e-10:
        raise ValueError("floor boundary polygon has zero plan area")
    if area < 0.0:
        ordered_ids = tuple(reversed(ordered_ids))
        polygon = tuple(reversed(polygon))
    return ordered_ids, polygon


def _convex_hull(points: Iterable[Point2D]) -> Polygon:
    unique = sorted(set(points))
    if len(unique) < 3:
        raise ValueError("core boundary needs at least three distinct points")

    def half(sequence: Iterable[Point2D]) -> List[Point2D]:
        result: List[Point2D] = []
        for point in sequence:
            while len(result) >= 2 and _cross(result[-2], result[-1], point) <= 1e-12:
                result.pop()
            result.append(point)
        return result

    hull = half(unique)[:-1] + half(reversed(unique))[:-1]
    if len(hull) < 3:
        raise ValueError("core nodes do not define a positive-area polygon")
    return tuple(hull)


def nodal_tributary_areas(
    model: StructuralModel,
    node_ids: Iterable[int],
    *,
    polygon: Optional[Sequence[Point2D]] = None,
) -> Dict[int, float]:
    """Partition a floor polygon into nodal Voronoi tributary areas."""
    sites = {
        node_id: (model.nodes[node_id].x, model.nodes[node_id].y)
        for node_id in sorted(set(node_ids))
        if node_id in model.nodes
    }
    if len(sites) < 3:
        raise ValueError("at least three floor nodes are needed for tributary areas")
    boundary = tuple(polygon) if polygon is not None else _convex_hull(sites.values())
    if len(boundary) < 3 or _polygon_area(boundary) <= 1e-10:
        raise ValueError("floor nodes do not define a positive-area polygon")

    areas = {node_id: 0.0 for node_id in sites}
    for node_id, (site_x, site_y) in sorted(sites.items()):
        region: Polygon = boundary
        site_distance = site_x * site_x + site_y * site_y
        for other_id, (other_x, other_y) in sorted(sites.items()):
            if other_id == node_id:
                continue
            dx = other_x - site_x
            dy = other_y - site_y
            if dx == 0.0 and dy == 0.0:
                if other_id < node_id:
                    region = ()
                    break
                continue
            limit = (
                other_x * other_x + other_y * other_y - site_distance
            ) / 2.0
            region = _clip_half_plane(region, dx, dy, limit)
            if len(region) < 3:
                region = ()
                break
        if region:
            areas[node_id] = _polygon_area(region)

    total_area = _polygon_area(boundary)
    if not math.isclose(
        sum(areas.values()),
        total_area,
        rel_tol=1e-9,
        abs_tol=max(1e-7, total_area * 1e-9),
    ):
        raise RuntimeError("nodal tributary areas do not sum to the floor polygon")
    return areas


def skybridge_nodal_tributary_areas(
    model: StructuralModel,
    floor_id: int,
    *,
    total_area_m2: Optional[float] = None,
) -> Dict[int, float]:
    """Derive bridge-node areas from the deck outline and optional entered area."""
    if type(floor_id) is not int or floor_id < 1:
        raise ValueError("floor_id must be a positive integer")
    if total_area_m2 is not None and (
        not math.isfinite(total_area_m2) or total_area_m2 <= 0.0
    ):
        raise ValueError("skybridge floor area must be positive and finite")
    level_z = floor_id * _FLOOR_HEIGHT_M
    node_ids = {
        node_id
        for member in model.members.values()
        if member.member_type.startswith("BRIDGE_")
        for node_id in (member.start, member.end)
        if math.isclose(
            model.nodes[node_id].z,
            level_z,
            rel_tol=0.0,
            abs_tol=_LEVEL_TOLERANCE_M,
        )
    }
    if not node_ids:
        raise ValueError(f"skybridge floor {floor_id} has no bridge framing nodes")
    areas = nodal_tributary_areas(model, node_ids)
    if total_area_m2 is None:
        return areas
    geometric_area = sum(areas.values())
    scale = total_area_m2 / geometric_area
    return {node_id: area * scale for node_id, area in areas.items()}


def _point_in_polygon(point: Point2D, polygon: Sequence[Point2D]) -> bool:
    inside = False
    x, y = point
    for index, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(index + 1) % len(polygon)]
        if (y1 > y) != (y2 > y):
            crossing_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < crossing_x:
                inside = not inside
    return inside


def _point_in_triangle(point: Point2D, triangle: Sequence[Point2D]) -> bool:
    cross_values = (
        _cross(triangle[0], triangle[1], point),
        _cross(triangle[1], triangle[2], point),
        _cross(triangle[2], triangle[0], point),
    )
    return min(cross_values) >= -1e-10


def _triangulate(polygon: Sequence[Point2D]) -> Tuple[Polygon, ...]:
    """Ear-clip a simple counterclockwise polygon into nonoverlapping triangles."""
    if len(polygon) < 3:
        raise ValueError("floor polygon needs at least three vertices")
    vertices = list(polygon)
    if _polygon_signed_area(vertices) < 0.0:
        vertices.reverse()
    remaining = list(range(len(vertices)))
    triangles: List[Polygon] = []
    while len(remaining) > 3:
        ear_found = False
        for position, current in enumerate(remaining):
            previous = remaining[position - 1]
            following = remaining[(position + 1) % len(remaining)]
            triangle = (vertices[previous], vertices[current], vertices[following])
            if _cross(*triangle) <= 1e-10:
                continue
            if any(
                _point_in_triangle(vertices[candidate], triangle)
                for candidate in remaining
                if candidate not in (previous, current, following)
            ):
                continue
            triangles.append(triangle)
            del remaining[position]
            ear_found = True
            break
        if not ear_found:
            raise ValueError(
                "floor perimeter cannot be triangulated; check boundary ordering "
                "and duplicate/collinear nodes"
            )
    triangles.append(tuple(vertices[index] for index in remaining))
    return tuple(triangles)


def _clip_half_plane(
    polygon: Sequence[Point2D],
    normal_x: float,
    normal_y: float,
    limit: float,
) -> Polygon:
    """Clip a convex polygon by normal dot point <= limit."""
    if not polygon:
        return ()
    result: List[Point2D] = []
    previous = polygon[-1]
    previous_value = normal_x * previous[0] + normal_y * previous[1] - limit
    previous_inside = previous_value <= 1e-10
    for current in polygon:
        current_value = normal_x * current[0] + normal_y * current[1] - limit
        current_inside = current_value <= 1e-10
        if current_inside != previous_inside:
            denominator = previous_value - current_value
            if abs(denominator) > 1e-20:
                ratio = previous_value / denominator
                result.append(
                    (
                        previous[0] + ratio * (current[0] - previous[0]),
                        previous[1] + ratio * (current[1] - previous[1]),
                    )
                )
        if current_inside:
            result.append(current)
        previous = current
        previous_value = current_value
        previous_inside = current_inside
    return tuple(result)


def _member_load_vector(
    model: StructuralModel,
    member_id: int,
    line_load_kN_m: float,
    node_positions: Mapping[int, int],
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return consistent member-end loads and their global element DOF indices."""
    member = model.members[member_id]
    node_i = model.nodes[member.start]
    node_j = model.nodes[member.end]
    point_i = np.asarray((node_i.x, node_i.y, node_i.z), dtype=float)
    point_j = np.asarray((node_j.x, node_j.y, node_j.z), dtype=float)
    delta = point_j - point_i
    length = float(np.linalg.norm(delta))
    if length <= 0.0:
        raise ValueError(f"floor member {member_id} has zero length")
    axes = local_axes(point_i, point_j, member.beta_deg)
    transform = transformation_matrix(*axes)
    global_q = np.asarray((0.0, 0.0, -line_load_kN_m * 1000.0), dtype=float)
    qx, qy, qz = (float(np.dot(global_q, axis)) for axis in axes)
    local_load = np.zeros(12, dtype=float)
    local_load[[0, 6]] = (qx * length / 2.0, qx * length / 2.0)
    local_load[[1, 5, 7, 11]] = (
        qy * length / 2.0,
        qy * length**2 / 12.0,
        qy * length / 2.0,
        -qy * length**2 / 12.0,
    )
    local_load[[2, 4, 8, 10]] = (
        qz * length / 2.0,
        -qz * length**2 / 12.0,
        qz * length / 2.0,
        qz * length**2 / 12.0,
    )
    for local_dof in range(3, 6):
        if member.releases_start[local_dof]:
            local_load[local_dof] = 0.0
        if member.releases_end[local_dof]:
            local_load[local_dof + 6] = 0.0
    return (
        transform.T @ local_load,
        np.asarray(
            [
                _DOFS_PER_NODE * node_positions[member.start] + offset
                for offset in range(6)
            ]
            + [
                _DOFS_PER_NODE * node_positions[member.end] + offset
                for offset in range(6)
            ],
            dtype=np.int64,
        ),
    )


def _build_tower_distribution(
    model: StructuralModel,
    floor_id: int,
    q_kPa: float,
    side: str,
    level_z: float,
) -> TowerFloorDistribution:
    floor_node_ids = {
        node_id
        for node_id, node in model.nodes.items()
        if abs(node.z - level_z) <= _LEVEL_TOLERANCE_M
        and (node.x < 0.0 if side == "A" else node.x >= 0.0)
    }
    if not floor_node_ids:
        raise ValueError(f"floor {floor_id} has no Tower {side} nodes at Z={level_z:g} m")

    floor_members = [
        member
        for member in model.members.values()
        if member.member_type in _TRIBUTARY_MEMBER_TYPES
        and member.start in floor_node_ids
        and member.end in floor_node_ids
    ]
    perimeter_ids = {
        node_id
        for member in floor_members
        if member.member_type == "BEAM_PERIMETER"
        for node_id in (member.start, member.end)
    }
    core_ids = {
        node_id
        for member in floor_members
        if member.member_type == "BEAM_CORE"
        for node_id in (member.start, member.end)
    }
    if len(perimeter_ids) != 16:
        raise ValueError(
            f"floor {floor_id} Tower {side}: expected 16 perimeter nodes from "
            f"BEAM_PERIMETER topology, found {len(perimeter_ids)}"
        )
    if len(core_ids) != 9:
        raise ValueError(
            f"floor {floor_id} Tower {side}: expected 9 core nodes from "
            f"BEAM_CORE topology, found {len(core_ids)}"
        )
    candidate_members = [
        member
        for member in floor_members
        if member.member_type in _TRIBUTARY_MEMBER_TYPES
    ]
    if not candidate_members:
        raise ValueError(f"floor {floor_id} Tower {side} has no supporting framing")

    perimeter_node_ids, polygon = _sort_polygon(perimeter_ids, model)
    triangles = _triangulate(polygon)
    core_points = [
        (model.nodes[node_id].x, model.nodes[node_id].y) for node_id in core_ids
    ]
    core_polygon = _convex_hull(core_points)
    if not all(_point_in_polygon(point, polygon) for point in core_polygon):
        raise ValueError(f"floor {floor_id} Tower {side} core lies outside perimeter polygon")
    core_area = _polygon_area(core_polygon)
    loaded_area = _polygon_area(polygon)
    if core_area >= loaded_area:
        raise ValueError(f"floor {floor_id} Tower {side} core area is not inside floor area")

    members_by_id = {member.id: member for member in candidate_members}
    sites: Dict[int, Point2D] = {}
    lengths: Dict[int, float] = {}
    for member in candidate_members:
        start = model.nodes[member.start]
        end = model.nodes[member.end]
        if abs(start.z - level_z) > _LEVEL_TOLERANCE_M or abs(end.z - level_z) > _LEVEL_TOLERANCE_M:
            continue
        length = model.member_length(member.id)
        if length <= 0.0:
            raise ValueError(f"floor member {member.id} has zero length")
        sites[member.id] = ((start.x + end.x) / 2.0, (start.y + end.y) / 2.0)
        lengths[member.id] = length
    if not sites:
        raise ValueError(f"floor {floor_id} Tower {side} has no same-level beam sites")

    region_parts: Dict[int, List[Polygon]] = {member_id: [] for member_id in sites}
    area_by_member: Dict[int, float] = {member_id: 0.0 for member_id in sites}
    site_items = sorted(sites.items())
    for triangle in triangles:
        for member_id, (site_x, site_y) in site_items:
            region: Polygon = triangle
            site_distance = site_x * site_x + site_y * site_y
            for other_id, (other_x, other_y) in site_items:
                if other_id == member_id:
                    continue
                dx = other_x - site_x
                dy = other_y - site_y
                if dx == 0.0 and dy == 0.0:
                    if other_id < member_id:
                        region = ()
                        break
                    continue
                limit = (
                    other_x * other_x
                    + other_y * other_y
                    - site_distance
                ) / 2.0
                region = _clip_half_plane(region, dx, dy, limit)
                if len(region) < 3:
                    region = ()
                    break
            if region:
                area = _polygon_area(region)
                if area > 1e-12:
                    region_parts[member_id].append(region)
                    area_by_member[member_id] += area

    area_tolerance = max(1e-7, loaded_area * 1e-9)
    assigned_area = sum(area_by_member.values())
    if abs(assigned_area - loaded_area) > area_tolerance:
        raise RuntimeError(
            f"Voronoi tributary areas total {assigned_area:.12g} m^2, "
            f"but floor polygon area is {loaded_area:.12g} m^2"
        )

    member_records: Dict[int, MemberTributaryArea] = {}
    node_values: Dict[int, NDArray[np.float64]] = {}
    sorted_nodes = sorted(model.nodes)
    node_positions = {
        node_id: index for index, node_id in enumerate(sorted_nodes)
    }
    for member_id in sorted(sites):
        member = members_by_id[member_id]
        tributary_area = area_by_member[member_id]
        line_load = q_kPa * tributary_area / lengths[member_id]
        member_records[member_id] = MemberTributaryArea(
            member_id=member_id,
            member_type=member.member_type,
            tributary_area_m2=tributary_area,
            member_length_m=lengths[member_id],
            line_load_kN_m=line_load,
            regions=tuple(region_parts[member_id]),
        )
        if line_load == 0.0:
            continue
        element_load, indices = _member_load_vector(
            model, member_id, line_load, node_positions
        )
        for index, value in zip(indices, element_load):
            node_id = sorted_nodes[int(index) // _DOFS_PER_NODE]
            node_values.setdefault(node_id, np.zeros(6, dtype=float))[int(index) % 6] += value

    nodal_loads = {
        node_id: NodalLoad(
            node_id=node_id,
            force=tuple(float(value) for value in values[:3]),
            moment=tuple(float(value) for value in values[3:]),
        )
        for node_id, values in node_values.items()
        if np.any(values != 0.0)
    }
    total_load_kN = q_kPa * loaded_area
    force_z = sum(load.force[2] for load in nodal_loads.values())
    if not math.isclose(
        force_z, -total_load_kN * 1000.0, rel_tol=1e-9, abs_tol=1e-6
    ):
        raise RuntimeError(
            f"floor {floor_id} Tower {side} transferred vertical resultant "
            f"{force_z:g} N; expected {-total_load_kN * 1000.0:g} N"
        )
    return TowerFloorDistribution(
        tower=f"Tower {side}",
        floor_id=floor_id,
        q_kPa=q_kPa,
        perimeter_node_ids=perimeter_node_ids,
        core_node_ids=tuple(sorted(core_ids)),
        floor_polygon=polygon,
        core_polygon=core_polygon,
        loaded_area_m2=loaded_area,
        core_area_m2=core_area,
        member_tributaries=member_records,
        nodal_loads=nodal_loads,
        total_load_kN=total_load_kN,
    )


def distribute_area_load(
    model: StructuralModel,
    floor_id: int,
    q_kPa: float,
    *,
    floor_height_m: float = _FLOOR_HEIGHT_M,
) -> FloorLoadDistribution:
    """Distribute uniform floor pressure to both towers' floor beams/girders.

    Perimeter polygons are built from the 16 nodes incident to perimeter beams;
    core boundaries are the convex hull of the 9 nodes incident to core beams.
    The core area is identified and reported but remains part of the loaded
    gross floor polygon. That load is allocated to the nearest framing member,
    including core beams. Each nearest-member region is the exact clipped
    Voronoi cell of member midpoints within an ear-clipped floor polygon.

    ``q_kPa`` is positive downward pressure in kN/m². Output line loads are
    reported in kN/m; equivalent nodal loads use N and N*m. This is a geometric
    allocation approximation, not a slab or two-way action analysis.
    """
    if type(floor_id) is not int or floor_id < 1:
        raise ValueError("floor_id must be a positive integer")
    if not math.isfinite(q_kPa) or q_kPa < 0.0:
        raise ValueError("q_kPa must be finite and nonnegative")
    if not math.isfinite(floor_height_m) or floor_height_m <= 0.0:
        raise ValueError("floor_height_m must be positive and finite")
    level_z = floor_id * floor_height_m
    towers = {
        f"Tower {side}": _build_tower_distribution(
            model, floor_id, q_kPa, side, level_z
        )
        for side in ("A", "B")
    }
    combined: Dict[int, NDArray[np.float64]] = {}
    for tower in towers.values():
        for node_id, load in tower.nodal_loads.items():
            values = combined.setdefault(node_id, np.zeros(6, dtype=float))
            values[:3] += load.force
            values[3:] += load.moment
    nodal_loads = {
        node_id: NodalLoad(
            node_id=node_id,
            force=tuple(float(value) for value in values[:3]),
            moment=tuple(float(value) for value in values[3:]),
        )
        for node_id, values in combined.items()
    }
    loaded_area = sum(tower.loaded_area_m2 for tower in towers.values())
    total_load = sum(tower.total_load_kN for tower in towers.values())
    actual_vertical_force = sum(load.force[2] for load in nodal_loads.values())
    if not math.isclose(
        actual_vertical_force, -total_load * 1000.0, rel_tol=1e-9, abs_tol=1e-6
    ):
        raise RuntimeError("combined floor load does not balance q times loaded area")
    return FloorLoadDistribution(
        floor_id=floor_id,
        q_kPa=q_kPa,
        towers=towers,
        nodal_loads=nodal_loads,
        loaded_area_m2=loaded_area,
        total_load_kN=total_load,
    )


def plot_tributary_areas(
    distribution: FloorLoadDistribution,
    tower: str,
    ax=None,
):
    """Plot all member tributary cells and the floor/core boundaries.

    Returns the matplotlib ``Axes``. The plotting import is deferred so the
    numerical load generator remains usable without importing the GUI stack.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as PolygonPatch

    try:
        tower_result = distribution.towers[tower]
    except KeyError as error:
        raise ValueError(
            f"unknown tower {tower!r}; choose from {sorted(distribution.towers)}"
        ) from error
    if ax is None:
        _, ax = plt.subplots()
    color_map = plt.get_cmap("tab20")
    for index, (member_id, tributary) in enumerate(
        sorted(tower_result.member_tributaries.items())
    ):
        color = color_map(index % 20)
        for region in tributary.regions:
            ax.add_patch(
                PolygonPatch(
                    region,
                    closed=True,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.4,
                    alpha=0.65,
                )
            )
        member = distribution.towers[tower].member_tributaries[member_id]
        if tributary.tributary_area_m2 > 0.0:
            ax.plot([], [], color=color, label=f"M{member_id} {member.member_type}")
    outer = tower_result.floor_polygon
    core = tower_result.core_polygon
    ax.add_patch(
        PolygonPatch(outer, closed=True, fill=False, edgecolor="black", linewidth=1.5)
    )
    ax.add_patch(
        PolygonPatch(core, closed=True, fill=False, edgecolor="red", linewidth=1.5)
    )
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Global X (m)")
    ax.set_ylabel("Global Y (m)")
    ax.set_title(
        f"{tower_result.tower}, floor {distribution.floor_id}: "
        "nearest-member tributary areas"
    )
    return ax


__all__ = [
    "FloorLoadDistribution",
    "MemberTributaryArea",
    "TowerFloorDistribution",
    "distribute_area_load",
    "plot_tributary_areas",
]
