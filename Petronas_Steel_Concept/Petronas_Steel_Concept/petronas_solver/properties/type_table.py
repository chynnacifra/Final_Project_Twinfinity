"""Apply the explicitly unverified project section/material assignment table."""

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, Tuple, Union

from petronas_solver.core.model import Member, StructuralModel


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_ASSIGNMENT_FILE = _PROJECT_ROOT / "data" / "member_type_assignments.csv"
_ASSIGNMENT_COLUMNS = (
    "MemberType",
    "FloorZone",
    "SectionLabel",
    "MaterialLabel",
    "BetaDeg",
    "ReleaseStart",
    "ReleaseEnd",
    "Status",
    "Source",
)
_ZONE_RANGES = (
    ("F1-24", 1.0, 24.0),
    ("F25-48", 24.0, 48.0),
    ("F49-68", 48.0, 68.0),
    ("F69-80", 68.0, 80.0),
    ("F81-88", 80.0, 88.0),
)
_ZONED_TYPES = frozenset(
    {
        "COLUMN_CORE",
        "COLUMN_PERIMETER",
        "BRACE_CORE",
        "BRACE_OUTRIGGER",
    }
)
_PathLike = Union[str, Path]


class TypeTableError(ValueError):
    """Raised when member assignment data is incomplete or invalid."""


@dataclass(frozen=True)
class TypeAssignment:
    """One member-type assignment, optionally specific to a floor zone."""

    member_type: str
    floor_zone: str
    section_label: str
    material_label: str
    beta_deg: float
    releases_start: Tuple[bool, bool, bool, bool, bool, bool]
    releases_end: Tuple[bool, bool, bool, bool, bool, bool]
    status: str
    source: str
    source_edition: str
    checked_on: str
    integrity_status: str
    notes: str


@dataclass(frozen=True)
class AssignmentReport:
    """Counts of applied member properties and any remaining missing values."""

    assigned_members: int
    missing_section_ids: Tuple[int, ...]
    missing_material_ids: Tuple[int, ...]


def _parse_release_mask(value: str, member_type: str, end: str) -> Tuple[bool, ...]:
    try:
        bits = tuple(int(bit) for bit in value.strip())
    except ValueError as error:
        raise TypeTableError(
            f"{member_type} Release{end} must be a six-character 0/1 mask"
        ) from error
    if len(bits) != 6 or any(bit not in (0, 1) for bit in bits):
        raise TypeTableError(
            f"{member_type} Release{end} must be a six-character 0/1 mask"
        )
    return tuple(bool(bit) for bit in bits)


def load_type_assignments(
    assignment_path: _PathLike = _DEFAULT_ASSIGNMENT_FILE,
) -> Dict[Tuple[str, str], TypeAssignment]:
    """Load member-type assignments from the project CSV."""
    path = Path(assignment_path)
    try:
        source = path.open("r", newline="", encoding="utf-8-sig")
    except OSError as error:
        raise OSError(f"Cannot open member assignment CSV '{path}': {error}") from error

    assignments: Dict[Tuple[str, str], TypeAssignment] = {}
    with source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not set(_ASSIGNMENT_COLUMNS).issubset(
            reader.fieldnames
        ):
            raise TypeTableError(
                f"{path}: missing required columns "
                f"{sorted(set(_ASSIGNMENT_COLUMNS) - set(reader.fieldnames))}; "
                f"found {reader.fieldnames}"
            )
        for line_number, row in enumerate(reader, start=2):
            member_type = row["MemberType"].strip()
            zone = row["FloorZone"].strip()
            key = (member_type, zone)
            if not member_type or not zone:
                raise TypeTableError(
                    f"{path}:{line_number}: MemberType and FloorZone are required"
                )
            section_label = row["SectionLabel"].strip()
            if not section_label:
                raise TypeTableError(
                    f"{path}:{line_number}: SectionLabel is required"
                )
            if key in assignments:
                raise TypeTableError(
                    f"{path}:{line_number}: duplicate assignment for "
                    f"{member_type}/{zone}"
                )
            try:
                beta_deg = float(row["BetaDeg"])
            except ValueError as error:
                raise TypeTableError(
                    f"{path}:{line_number}: BetaDeg must be numeric"
                ) from error
            if not math.isfinite(beta_deg):
                raise TypeTableError(
                    f"{path}:{line_number}: BetaDeg must be finite"
                )
            status_by_normalized_value = {
                value.upper(): value
                for value in {
                    "VERIFIED - source",
                    "VERIFIED - data integrity",
                    "TRIAL - not designed",
                    "UNVERIFIED",
                    "VERIFIED",
                }
            }
            raw_status = row["Status"].strip()
            status = status_by_normalized_value.get(raw_status.upper())
            if status is None:
                raise TypeTableError(
                    f"{path}:{line_number}: unsupported assignment status "
                    f"{raw_status!r}"
                )
            source = (row["Source"] or "").strip()
            source = (row.get("source") or source).strip()
            if section_label.startswith("PLACEHOLDER_") and status not in {
                "UNVERIFIED",
                "TRIAL - not designed",
            }:
                raise TypeTableError(
                    f"{path}:{line_number}: placeholder sections must remain "
                    "UNVERIFIED"
                )
            if status in {"VERIFIED - source", "VERIFIED"} and not source:
                raise TypeTableError(
                    f"{path}:{line_number}: VERIFIED assignments require a "
                    "Source citation"
                )
            integrity_status = (row.get("status") or "UNVERIFIED").strip()
            if integrity_status.upper() not in status_by_normalized_value:
                raise TypeTableError(
                    f"{path}:{line_number}: unsupported integrity status "
                    f"{integrity_status!r}"
                )
            integrity_status = status_by_normalized_value[integrity_status.upper()]
            assignments[key] = TypeAssignment(
                member_type=member_type,
                floor_zone=zone,
                section_label=section_label,
                material_label=row["MaterialLabel"].strip(),
                beta_deg=beta_deg,
                releases_start=_parse_release_mask(
                    row["ReleaseStart"], member_type, "Start"
                ),
                releases_end=_parse_release_mask(
                    row["ReleaseEnd"], member_type, "End"
                ),
                status=status,
                source=source,
                source_edition=(row.get("source_edition") or "").strip(),
                checked_on=(row.get("checked_on") or "").strip(),
                integrity_status=integrity_status,
                notes=(row.get("notes") or row.get("Notes") or "").strip(),
            )

    if not assignments:
        raise TypeTableError(f"{path}: no assignments found")
    return assignments


def _floor_zone(lower_z_m: float, member_type: str) -> str:
    """Map lower-node elevation to the configured project floor zone."""
    floor = max(1.0, lower_z_m / 3.0)
    for zone, lower_floor, upper_floor in _ZONE_RANGES:
        if lower_floor < floor <= upper_floor:
            return zone
    if floor <= 1.0:
        return "F1-24"
    raise TypeTableError(
        f"Cannot determine floor zone for {member_type} at lower-node floor "
        f"{floor:.6g}; zoned members must fall in floors 1-88"
    )


def assignment_for_member(
    model: StructuralModel,
    member: Member,
    assignments: Dict[Tuple[str, str], TypeAssignment],
) -> TypeAssignment:
    """Resolve the member-type/floor-zone assignment for one model member."""
    if member.member_type in _ZONED_TYPES:
        start_z = model.nodes[member.start].z
        end_z = model.nodes[member.end].z
        zone = _floor_zone(min(start_z, end_z), member.member_type)
    else:
        zone = "ALL"
    assignment = assignments.get((member.member_type, zone))
    if assignment is None:
        raise TypeTableError(
            f"No assignment for member {member.id}: "
            f"{member.member_type}/{zone}"
        )
    return assignment


def apply_type_table(
    model: StructuralModel,
    assignment_path: _PathLike = _DEFAULT_ASSIGNMENT_FILE,
) -> AssignmentReport:
    """Assign project placeholder labels, material labels, and releases.

    Assignments may be marked VERIFIED only when supported by a cited source
    and corresponding verified material/section library records. The supplied
    the assignment status is retained separately from lowercase data-integrity
    metadata so a consistency pass cannot imply a design or source check.
    """
    assignments = load_type_assignments(assignment_path)

    selected_assignments: Dict[int, TypeAssignment] = {}
    for member_id, member in model.members.items():
        assignment = assignment_for_member(model, member, assignments)
        if not assignment.material_label:
            raise TypeTableError(
                f"Empty material label for "
                f"{member.member_type}/{assignment.floor_zone}"
            )
        if not assignment.section_label:
            raise TypeTableError(
                f"Empty section label for "
                f"{member.member_type}/{assignment.floor_zone}"
            )
        selected_assignments[member_id] = assignment

    for member_id, assignment in selected_assignments.items():
        member = model.members[member_id]
        member.section_label = assignment.section_label
        member.material_label = assignment.material_label
        member.beta_deg = assignment.beta_deg
        member.releases_start = assignment.releases_start
        member.releases_end = assignment.releases_end

    missing_section_ids = tuple(
        sorted(
            member_id
            for member_id, member in model.members.items()
            if not member.section_label
        )
    )
    missing_material_ids = tuple(
        sorted(
            member_id
            for member_id, member in model.members.items()
            if not member.material_label
        )
    )
    report = AssignmentReport(
        assigned_members=len(selected_assignments),
        missing_section_ids=missing_section_ids,
        missing_material_ids=missing_material_ids,
    )
    print(
        f"Member properties assigned: {report.assigned_members:,}; "
        f"without section: {len(report.missing_section_ids):,}; "
        f"without material: {len(report.missing_material_ids):,}"
    )
    if report.missing_section_ids:
        print(f"Members without section: {report.missing_section_ids}")
    if report.missing_material_ids:
        print(f"Members without material: {report.missing_material_ids}")
    return report
