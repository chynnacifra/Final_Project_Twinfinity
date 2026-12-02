"""Typed CSV input model and validation for the steel concept geometry.

Coordinates in the input CSV files are in meters. This module only loads and
validates geometry; it does not assign restraints, loads, materials, or sections.
"""

import csv
import math
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import Dict, List, Mapping, Tuple, Union


MEMBER_TYPES = frozenset(
    {
        "COLUMN_CORE",
        "COLUMN_PERIMETER",
        "BEAM_CORE",
        "BEAM_PERIMETER",
        "GIRDER_RADIAL",
        "BRACE_CORE",
        "BRACE_OUTRIGGER",
        "BRIDGE_CHORD",
        "BRIDGE_POST",
        "BRIDGE_DIAGONAL",
        "BRIDGE_CROSS",
        "BRIDGE_PLAN_BRACE",
        "BRIDGE_LEG",
        "BRIDGE_LEG_TIE",
        "SPIRE_LEG",
        "SPIRE_MAST",
    }
)

_NODE_COLUMNS = ("NodeID", "X", "Y", "Z")
_MEMBER_COLUMNS = ("MemberID", "StartNodeID", "EndNodeID", "MemberType")
_CsvPath = Union[str, PathLike[str]]


class ModelValidationError(ValueError):
    """Raised when a model CSV violates its schema or geometry constraints."""


@dataclass(frozen=True)
class Node:
    """One structural node; ``x_m``, ``y_m``, and ``z_m`` are in meters."""

    node_id: int
    x_m: float
    y_m: float
    z_m: float


@dataclass(frozen=True)
class Member:
    """One two-node member identified by its project member type."""

    member_id: int
    start_node_id: int
    end_node_id: int
    member_type: str


@dataclass(frozen=True)
class StructuralModel:
    """Validated geometry, with coordinates in meters and 6 DOF per node."""

    nodes: Tuple[Node, ...]
    members: Tuple[Member, ...]
    nodes_by_id: Mapping[int, Node]

    @property
    def dof_count(self) -> int:
        """Return the total number of nodal degrees of freedom."""
        return 6 * len(self.nodes)

    @property
    def base_node_ids(self) -> Tuple[int, ...]:
        """Return node IDs at Z = 0 m; this does not apply restraints."""
        return tuple(node.node_id for node in self.nodes if node.z_m == 0.0)

    @property
    def bounds_m(self) -> Tuple[Tuple[float, float], ...]:
        """Return the minimum and maximum X, Y, Z coordinates in meters."""
        return tuple(
            (min(values), max(values))
            for values in (
                [node.x_m for node in self.nodes],
                [node.y_m for node in self.nodes],
                [node.z_m for node in self.nodes],
            )
        )


def _read_csv_rows(
    path: Path,
    expected_columns: Tuple[str, ...],
) -> Tuple[List[Tuple[int, Dict[str, str]]], int]:
    try:
        source = path.open("r", newline="", encoding="utf-8-sig")
    except OSError as error:
        raise OSError(f"Cannot open model CSV '{path}': {error}") from error

    with source:
        reader = csv.DictReader(source)
        actual_columns = reader.fieldnames
        if actual_columns is None:
            raise ModelValidationError(f"{path}: missing CSV header")
        if len(actual_columns) != len(set(actual_columns)):
            raise ModelValidationError(f"{path}: duplicate column names in CSV header")

        missing = [column for column in expected_columns if column not in actual_columns]
        extra = [column for column in actual_columns if column not in expected_columns]
        if missing or extra:
            details = []
            if missing:
                details.append(f"missing columns: {', '.join(missing)}")
            if extra:
                details.append(f"unexpected columns: {', '.join(extra)}")
            raise ModelValidationError(f"{path}: {'; '.join(details)}")

        rows: List[Tuple[int, Dict[str, str]]] = []
        for line_number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ModelValidationError(
                    f"{path}:{line_number}: row has a different number of values "
                    "than the header"
                )
            rows.append((line_number, row))

    return rows, len(actual_columns)


def _parse_positive_int(value: str, path: Path, line: int, column: str) -> int:
    try:
        parsed = int(value.strip())
    except (AttributeError, ValueError) as error:
        raise ModelValidationError(
            f"{path}:{line}: {column} must be a positive integer; got {value!r}"
        ) from error
    if parsed <= 0:
        raise ModelValidationError(
            f"{path}:{line}: {column} must be a positive integer; got {value!r}"
        )
    return parsed


def _parse_coordinate(value: str, path: Path, line: int, column: str) -> float:
    try:
        parsed = float(value.strip())
    except (AttributeError, ValueError) as error:
        raise ModelValidationError(
            f"{path}:{line}: {column} must be a finite coordinate in meters; "
            f"got {value!r}"
        ) from error
    if not math.isfinite(parsed):
        raise ModelValidationError(
            f"{path}:{line}: {column} must be a finite coordinate in meters; "
            f"got {value!r}"
        )
    return parsed


def load_model(
    nodes_csv: _CsvPath,
    members_csv: _CsvPath,
) -> StructuralModel:
    """Load and validate node and member CSV files.

    The node CSV uses X, Y, and Z coordinates in meters. Node and member IDs
    must be positive integers. Members must have distinct, existing endpoints,
    nonzero length, unique IDs, and one of the project's 16 member types.
    """
    nodes_path = Path(nodes_csv)
    members_path = Path(members_csv)
    node_rows, _ = _read_csv_rows(nodes_path, _NODE_COLUMNS)
    member_rows, _ = _read_csv_rows(members_path, _MEMBER_COLUMNS)

    nodes = []
    nodes_by_id: Dict[int, Node] = {}
    for line, row in node_rows:
        node_id = _parse_positive_int(row["NodeID"], nodes_path, line, "NodeID")
        if node_id in nodes_by_id:
            raise ModelValidationError(
                f"{nodes_path}:{line}: duplicate NodeID {node_id}"
            )
        node = Node(
            node_id=node_id,
            x_m=_parse_coordinate(row["X"], nodes_path, line, "X"),
            y_m=_parse_coordinate(row["Y"], nodes_path, line, "Y"),
            z_m=_parse_coordinate(row["Z"], nodes_path, line, "Z"),
        )
        nodes.append(node)
        nodes_by_id[node_id] = node

    if not nodes:
        raise ModelValidationError(f"{nodes_path}: no nodes found")

    members = []
    member_ids = set()
    endpoint_pairs = set()
    referenced_nodes = set()
    for line, row in member_rows:
        member_id = _parse_positive_int(
            row["MemberID"], members_path, line, "MemberID"
        )
        if member_id in member_ids:
            raise ModelValidationError(
                f"{members_path}:{line}: duplicate MemberID {member_id}"
            )
        member_ids.add(member_id)

        start_id = _parse_positive_int(
            row["StartNodeID"], members_path, line, "StartNodeID"
        )
        end_id = _parse_positive_int(
            row["EndNodeID"], members_path, line, "EndNodeID"
        )
        if start_id == end_id:
            raise ModelValidationError(
                f"{members_path}:{line}: member {member_id} has identical endpoints "
                f"(node {start_id})"
            )
        for endpoint_id in (start_id, end_id):
            if endpoint_id not in nodes_by_id:
                raise ModelValidationError(
                    f"{members_path}:{line}: member {member_id} references missing "
                    f"node {endpoint_id}"
                )

        pair = (min(start_id, end_id), max(start_id, end_id))
        if pair in endpoint_pairs:
            raise ModelValidationError(
                f"{members_path}:{line}: duplicate member between nodes "
                f"{pair[0]} and {pair[1]}"
            )
        endpoint_pairs.add(pair)

        start_node = nodes_by_id[start_id]
        end_node = nodes_by_id[end_id]
        if (
            start_node.x_m == end_node.x_m
            and start_node.y_m == end_node.y_m
            and start_node.z_m == end_node.z_m
        ):
            raise ModelValidationError(
                f"{members_path}:{line}: member {member_id} has zero length "
                "(endpoint coordinates are identical)"
            )

        member_type = row["MemberType"].strip()
        if member_type not in MEMBER_TYPES:
            valid_types = ", ".join(sorted(MEMBER_TYPES))
            raise ModelValidationError(
                f"{members_path}:{line}: unsupported MemberType {member_type!r}; "
                f"expected one of: {valid_types}"
            )

        members.append(
            Member(
                member_id=member_id,
                start_node_id=start_id,
                end_node_id=end_id,
                member_type=member_type,
            )
        )
        referenced_nodes.update((start_id, end_id))

    if not members:
        raise ModelValidationError(f"{members_path}: no members found")

    orphan_ids = sorted(set(nodes_by_id) - referenced_nodes)
    if orphan_ids:
        sample = ", ".join(str(node_id) for node_id in orphan_ids[:10])
        more = " ..." if len(orphan_ids) > 10 else ""
        raise ModelValidationError(
            f"{nodes_path}: {len(orphan_ids)} unreferenced node(s): {sample}{more}"
        )

    return StructuralModel(
        nodes=tuple(nodes),
        members=tuple(members),
        nodes_by_id=MappingProxyType(nodes_by_id),
    )
