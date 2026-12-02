"""DXF LINE import and geometry comparison against the structural model."""

from collections import defaultdict
from dataclasses import dataclass
import math
from os import PathLike
from pathlib import Path
from typing import DefaultDict, Dict, List, Set, Tuple, Union

import ezdxf

from petronas_solver.core.model import StructuralModel


_DxfPath = Union[str, PathLike[str]]
_Point3D = Tuple[float, float, float]
_EndpointPair = Tuple[_Point3D, _Point3D]


@dataclass(frozen=True)
class DXFComparisonReport:
    """Counts and IDs resulting from a DXF-to-model geometry comparison."""

    dxf_line_count: int
    matched_count: int
    unmatched_lines: Tuple[int, ...]
    model_members_without_dxf: Tuple[int, ...]


def read_dxf_lines(dxf_path: _DxfPath) -> List[Tuple[float, float, float, float, float, float]]:
    """Read all DXF LINE entities into endpoint coordinates in drawing units.

    Each returned tuple has the form ``(x1, y1, z1, x2, y2, z2)``. DXF
    ``$INSUNITS`` is not used to convert coordinates; for this project the
    drawing and model are expected to both use meters.
    """
    path = Path(dxf_path)
    try:
        drawing = ezdxf.readfile(path)
    except (OSError, ezdxf.DXFError) as error:
        raise ValueError(f"Cannot read DXF '{path}': {error}") from error

    lines: List[Tuple[float, float, float, float, float, float]] = []
    for entity in drawing.modelspace().query("LINE"):
        start = entity.dxf.start
        end = entity.dxf.end
        coordinates = (
            float(start.x),
            float(start.y),
            float(start.z),
            float(end.x),
            float(end.y),
            float(end.z),
        )
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError(f"DXF '{path}' contains a LINE with non-finite endpoint")
        lines.append(coordinates)
    return lines


def _point_key(point: _Point3D, tolerance: float) -> Tuple[int, int, int]:
    """Map a 3D coordinate to a tolerance-sized spatial hash cell."""
    return tuple(round(coordinate / tolerance) for coordinate in point)


def _matching_member_ids(
    line: _EndpointPair,
    model: StructuralModel,
    spatial_index: Dict[Tuple[int, int, int], List[Tuple[_Point3D, int]]],
    available_member_ids: Set[int],
    tolerance: float,
) -> List[int]:
    """Find model members whose two endpoints match the line, either direction."""
    start, end = line
    nearby_members = set()
    start_key = _point_key(start, tolerance)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                key = (start_key[0] + dx, start_key[1] + dy, start_key[2] + dz)
                for model_point, member_id in spatial_index.get(key, ()):
                    if (
                        member_id in available_member_ids
                        and math.dist(start, model_point) <= tolerance
                    ):
                        nearby_members.add(member_id)

    matches = []
    for member_id in nearby_members:
        member = model.members[member_id]
        start_node = model.nodes[member.start]
        end_node = model.nodes[member.end]
        model_start = (start_node.x, start_node.y, start_node.z)
        model_end = (end_node.x, end_node.y, end_node.z)
        if (
            math.dist(start, model_start) <= tolerance
            and math.dist(end, model_end) <= tolerance
        ) or (
            math.dist(start, model_end) <= tolerance
            and math.dist(end, model_start) <= tolerance
        ):
            matches.append(member_id)
    return matches


def compare_dxf_to_model(
    model: StructuralModel,
    dxf_path: _DxfPath,
    tol: float = 1e-3,
) -> DXFComparisonReport:
    """Compare DXF LINE endpoints with model members within ``tol`` meters.

    Lines and members are matched one-to-one, independent of endpoint
    direction. Returns the line count, matched count, 1-based unmatched LINE
    positions in DXF modelspace order, and model member IDs without a DXF line.
    The comparison counts and lists are also printed for a concise console
    report.
    """
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError("tol must be a positive finite distance in meters")

    dxf_lines = read_dxf_lines(dxf_path)
    spatial_index: DefaultDict[
        Tuple[int, int, int],
        List[Tuple[_Point3D, int]],
    ] = defaultdict(list)
    for member_id, member in model.members.items():
        for node_id in (member.start, member.end):
            node = model.nodes[node_id]
            point = (node.x, node.y, node.z)
            spatial_index[_point_key(point, tol)].append((point, member_id))

    unmatched_lines = []
    available_member_ids = set(model.members)
    matched_count = 0
    for line_index, coordinates in enumerate(dxf_lines, start=1):
        start = (coordinates[0], coordinates[1], coordinates[2])
        end = (coordinates[3], coordinates[4], coordinates[5])
        matched_ids = _matching_member_ids(
            (start, end),
            model,
            spatial_index,
            available_member_ids,
            tol,
        )
        if not matched_ids:
            unmatched_lines.append(line_index)
        else:
            matched_count += 1
            available_member_ids.remove(matched_ids[0])

    members_without_dxf = tuple(sorted(available_member_ids))
    report = DXFComparisonReport(
        dxf_line_count=len(dxf_lines),
        matched_count=matched_count,
        unmatched_lines=tuple(unmatched_lines),
        model_members_without_dxf=members_without_dxf,
    )
    print(
        f"DXF lines: {report.dxf_line_count:,}; "
        f"matched: {report.matched_count:,}; "
        f"unmatched lines: {len(report.unmatched_lines):,}; "
        f"model members without DXF: {len(report.model_members_without_dxf):,}"
    )
    if report.unmatched_lines:
        print(f"Unmatched DXF LINE positions: {report.unmatched_lines}")
    if report.model_members_without_dxf:
        print(f"Model member IDs without DXF lines: {report.model_members_without_dxf}")
    return report
