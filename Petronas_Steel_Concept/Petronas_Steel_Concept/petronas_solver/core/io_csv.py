"""Standard-library importer for the Petronas node and member CSV files."""

import csv
from collections import Counter
import math
from os import PathLike
from pathlib import Path
from typing import Dict, Tuple, Union

from petronas_solver.core.model import Member, Node, StructuralModel, Support
from petronas_solver.model import MEMBER_TYPES


_NODE_COLUMNS = ("NodeID", "X", "Y", "Z")
_MEMBER_COLUMNS = ("MemberID", "StartNodeID", "EndNodeID", "MemberType")
_FIXED_RESTRAINTS = (True, True, True, True, True, True)
_Z_SUPPORT_TOLERANCE_M = 1e-6
_CsvPath = Union[str, PathLike[str]]


class CSVImportError(ValueError):
    """Raised when a model CSV has an invalid schema or structural reference."""


def _read_table(path: Path, expected_columns: Tuple[str, ...]) -> Tuple[Tuple[str, ...], ...]:
    """Read a CSV as text and enforce its exact ordered header."""
    try:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.reader(stream)
            try:
                actual_columns = tuple(next(reader))
            except StopIteration as error:
                raise CSVImportError(
                    f"{path}: CSV file is empty or has no header"
                ) from error
            rows = tuple(tuple(row) for row in reader)
    except csv.Error as error:
        raise CSVImportError(f"{path}: could not parse CSV: {error}") from error
    except OSError as error:
        raise OSError(f"Cannot open model CSV '{path}': {error}") from error

    if actual_columns != expected_columns:
        raise CSVImportError(
            f"{path}: expected columns {list(expected_columns)}, "
            f"got {list(actual_columns)}"
        )
    if not rows:
        raise CSVImportError(f"{path}: CSV contains a header but no data rows")
    for row_number, row in enumerate(rows, 2):
        if len(row) != len(expected_columns):
            raise CSVImportError(
                f"{path}: row {row_number}: expected {len(expected_columns)} "
                f"columns, got {len(row)}"
            )
    return rows


def _parse_id(value: str, path: Path, row_number: int, column: str) -> int:
    """Parse a positive integral ID and include its CSV row in any error."""
    try:
        parsed = int(value.strip())
    except (AttributeError, ValueError) as error:
        raise CSVImportError(
            f"{path}: row {row_number}: {column} must be a positive integer; "
            f"got {value!r}"
        ) from error
    if parsed <= 0:
        raise CSVImportError(
            f"{path}: row {row_number}: {column} must be a positive integer; "
            f"got {value!r}"
        )
    return parsed


def _parse_coordinate(value: str, path: Path, row_number: int, column: str) -> float:
    """Parse a finite coordinate in meters."""
    try:
        parsed = float(value.strip())
    except (AttributeError, ValueError) as error:
        raise CSVImportError(
            f"{path}: row {row_number}: {column} must be a finite coordinate in "
            f"meters; got {value!r}"
        ) from error
    if not math.isfinite(parsed):
        raise CSVImportError(
            f"{path}: row {row_number}: {column} must be a finite coordinate in "
            f"meters; got {value!r}"
        )
    return parsed


def load_petronas_csv(nodes_path: _CsvPath, members_path: _CsvPath) -> StructuralModel:
    """Load CSV geometry into a structural model and fix all base nodes.

    Node coordinates are in meters. Every node whose absolute Z coordinate is
    at most 1e-6 m receives fixed restraints for all six DOFs. A concise count
    report, including members grouped by member type, is printed on success.
    """
    node_file = Path(nodes_path)
    member_file = Path(members_path)
    node_frame = _read_table(node_file, _NODE_COLUMNS)
    member_frame = _read_table(member_file, _MEMBER_COLUMNS)

    model = StructuralModel(project_name="Petronas-inspired steel concept")
    node_ids = set()
    parsed_nodes: Dict[int, Node] = {}
    for row_number, row in enumerate(node_frame, 2):
        node_id = _parse_id(row[0], node_file, row_number, "NodeID")
        if node_id in node_ids:
            raise CSVImportError(
                f"{node_file}: row {row_number}: duplicate NodeID {node_id}"
            )
        node_ids.add(node_id)
        node = Node(
            id=node_id,
            x=_parse_coordinate(row[1], node_file, row_number, "X"),
            y=_parse_coordinate(row[2], node_file, row_number, "Y"),
            z=_parse_coordinate(row[3], node_file, row_number, "Z"),
        )
        parsed_nodes[node_id] = node
        model.add_node(node)

    member_ids = set()
    member_type_counts: Counter[str] = Counter()
    for row_number, row in enumerate(
        member_frame,
        2,
    ):
        member_id = _parse_id(row[0], member_file, row_number, "MemberID")
        if member_id in member_ids:
            raise CSVImportError(
                f"{member_file}: row {row_number}: duplicate MemberID {member_id}"
            )
        member_ids.add(member_id)

        start_id = _parse_id(row[1], member_file, row_number, "StartNodeID")
        end_id = _parse_id(row[2], member_file, row_number, "EndNodeID")
        for endpoint_id in (start_id, end_id):
            if endpoint_id not in parsed_nodes:
                raise CSVImportError(
                    f"{member_file}: row {row_number}: member {member_id} "
                    f"references missing node {endpoint_id}"
                )

        start_node = parsed_nodes[start_id]
        end_node = parsed_nodes[end_id]
        if (
            start_node.x == end_node.x
            and start_node.y == end_node.y
            and start_node.z == end_node.z
        ):
            raise CSVImportError(
                f"{member_file}: row {row_number}: member {member_id} has "
                "zero length"
            )

        member_type = row[3].strip()
        if member_type not in MEMBER_TYPES:
            raise CSVImportError(
                f"{member_file}: row {row_number}: unsupported MemberType "
                f"{member_type!r}"
            )
        try:
            model.add_member(
                Member(
                    id=member_id,
                    start=start_id,
                    end=end_id,
                    member_type=member_type,
                )
            )
        except ValueError as error:
            raise CSVImportError(f"{member_file}: row {row_number}: {error}") from error
        member_type_counts[member_type] += 1

    for node in parsed_nodes.values():
        if abs(node.z) <= _Z_SUPPORT_TOLERANCE_M:
            model.add_support(
                Support(node_id=node.id, restraints=_FIXED_RESTRAINTS)
            )

    print(
        "Loaded model: "
        f"nodes={len(model.nodes):,}, "
        f"members={len(model.members):,}, "
        f"supports={len(model.supports):,}"
    )
    print("Members by type:")
    for member_type in sorted(member_type_counts):
        print(f"  {member_type}: {member_type_counts[member_type]:,}")

    return model
