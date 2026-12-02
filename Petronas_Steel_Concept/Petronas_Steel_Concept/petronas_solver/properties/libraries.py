"""CSV-backed, SI-unit material and section property libraries.

Property records carry an explicit verification status and source citation.
This module intentionally contains no assumed steel or section values.
"""

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, FrozenSet, Optional, Tuple, Union


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_ASSIGNMENT_FILE = _PROJECT_ROOT / "data" / "member_type_assignments.csv"
_DEFAULT_MATERIAL_FILE = _PROJECT_ROOT / "data" / "materials" / "materials.csv"
_DEFAULT_SECTION_FILE = _PROJECT_ROOT / "data" / "sections" / "sections.csv"
_PathLike = Union[str, Path]
_VERIFICATION_STATUS_BY_NORMALIZED = {
    status.upper(): status
    for status in (
        "VERIFIED - source",
        "VERIFIED - data integrity",
        "TRIAL - not designed",
        "UNVERIFIED",
        "VERIFIED",
    )
}
_VERIFICATION_STATUSES = frozenset(_VERIFICATION_STATUS_BY_NORMALIZED)


class PropertyLibraryError(ValueError):
    """Raised when a property record is missing, malformed, or invalid."""


@dataclass(frozen=True)
class MaterialProperties:
    """Material properties in SI units, with traceable verification metadata."""

    label: str
    E_pa: float
    G_pa: float
    density_kg_m3: float
    Fy_pa: float
    Fu_pa: float
    status: str
    source: str
    notes: str
    poisson: Optional[float]
    unit_weight_kN_m3: Optional[float]
    source_edition: str
    checked_on: str
    integrity_status: str
    Fy_status: str
    Fu_status: str
    Fy_source: str
    Fu_source: str


@dataclass(frozen=True)
class SectionProperties:
    """Section properties in SI units, with traceable verification metadata."""

    label: str
    A_m2: float
    Iy_m4: float
    Iz_m4: float
    J_m4: float
    depth_m: float
    flange_width_m: float
    web_thickness_m: float
    flange_thickness_m: float
    mass_kg_per_m: float
    status: str
    source: str
    notes: str
    source_edition: str
    checked_on: str
    integrity_status: str
    Zx_m3: Optional[float] = None
    Sx_m3: Optional[float] = None
    rx_m: Optional[float] = None
    ry_m: Optional[float] = None
    Cw_m6: Optional[float] = None
    rts_m: Optional[float] = None
    ho_m: Optional[float] = None
    Zy_m3: Optional[float] = None
    Sy_m3: Optional[float] = None
    kdes_m: Optional[float] = None


def _read_catalog(
    label: str,
    catalog_path: _PathLike,
    required_columns: Tuple[str, ...],
    catalog_name: str,
) -> Tuple[Dict[str, str], int]:
    path = Path(catalog_path)
    try:
        source = path.open("r", newline="", encoding="utf-8-sig")
    except OSError as error:
        raise OSError(f"Cannot open {catalog_name} catalog '{path}': {error}") from error

    with source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not set(required_columns).issubset(
            reader.fieldnames
        ):
            raise PropertyLibraryError(
                f"{path}: missing required columns "
                f"{sorted(set(required_columns) - set(reader.fieldnames))}; "
                f"found {reader.fieldnames}"
            )
        matches = []
        labels = []
        for line_number, row in enumerate(reader, start=2):
            row_label = (row.get("Label") or "").strip()
            if not row_label:
                raise PropertyLibraryError(
                    f"{path}:{line_number}: Label is required"
                )
            labels.append(row_label)
            if row_label == label:
                matches.append((line_number, row))

    if len(matches) > 1:
        raise PropertyLibraryError(
            f"{path}: duplicate {catalog_name} label '{label}'"
        )
    if not matches:
        available = ", ".join(sorted(set(labels))) or "(none)"
        raise PropertyLibraryError(
            f"{catalog_name} '{label}' not found in '{path}'. "
            f"Available labels: {available}"
        )
    line_number, row = matches[0]
    return {key: (value or "").strip() for key, value in row.items() if key}, line_number


def _positive_number(
    row: Dict[str, str],
    key: str,
    path: _PathLike,
    line_number: int,
) -> float:
    try:
        value = float(row[key])
    except (KeyError, ValueError) as error:
        raise PropertyLibraryError(
            f"{path}:{line_number}: {key} must be a positive finite number"
        ) from error
    if not math.isfinite(value) or value <= 0.0:
        raise PropertyLibraryError(
            f"{path}:{line_number}: {key} must be a positive finite number"
        )
    return value


def _status_and_source(
    row: Dict[str, str],
    path: _PathLike,
    line_number: int,
) -> Tuple[str, str]:
    status = row["Status"].strip().upper()
    source = row["Source"]
    if status not in _VERIFICATION_STATUSES:
        raise PropertyLibraryError(
            f"{path}:{line_number}: Status must be VERIFIED or UNVERIFIED"
        )
    if status in {"VERIFIED", "VERIFIED - SOURCE"} and not source:
        raise PropertyLibraryError(
            f"{path}:{line_number}: VERIFIED records require a Source citation"
        )
    return _VERIFICATION_STATUS_BY_NORMALIZED[status], source


def _optional_status(row: Dict[str, str], key: str) -> str:
    value = (row.get(key) or "").strip()
    return value or "UNVERIFIED"


def _optional_positive_number(
    row: Dict[str, str],
    key: str,
    path: _PathLike,
    line_number: int,
) -> Optional[float]:
    if key not in row or not (row[key] or "").strip():
        return None
    return _positive_number(row, key, path, line_number)


def load_material(
    label: str,
    material_path: Optional[_PathLike] = None,
) -> MaterialProperties:
    """Load one material row; all values must use the documented SI units."""
    path = material_path or _DEFAULT_MATERIAL_FILE
    columns = (
        "Label",
        "E_Pa",
        "G_Pa",
        "Density_kg_m3",
        "Fy_Pa",
        "Fu_Pa",
        "Status",
        "Source",
        "Notes",
    )
    row, line_number = _read_catalog(label, path, columns, "material")
    status, source = _status_and_source(row, path, line_number)
    return MaterialProperties(
        label=label,
        E_pa=_positive_number(row, "E_Pa", path, line_number),
        G_pa=_positive_number(row, "G_Pa", path, line_number),
        density_kg_m3=_positive_number(row, "Density_kg_m3", path, line_number),
        Fy_pa=_positive_number(row, "Fy_Pa", path, line_number),
        Fu_pa=_positive_number(row, "Fu_Pa", path, line_number),
        status=status,
        source=source,
        notes=row.get("Notes", ""),
        poisson=_optional_positive_number(row, "Poisson", path, line_number),
        unit_weight_kN_m3=_optional_positive_number(
            row, "unit_weight_kN_m3", path, line_number
        ),
        source_edition=row.get("source_edition", ""),
        checked_on=row.get("checked_on", ""),
        integrity_status=_optional_status(row, "status"),
        Fy_status=_optional_status(row, "Fy_status"),
        Fu_status=_optional_status(row, "Fu_status"),
        Fy_source=(row.get("Fy_source") or "").strip(),
        Fu_source=(row.get("Fu_source") or "").strip(),
    )


def load_section(
    label: str,
    section_path: Optional[_PathLike] = None,
) -> SectionProperties:
    """Load one section row; all values must use the documented SI units."""
    path = section_path or _DEFAULT_SECTION_FILE
    columns = (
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
    )
    row, line_number = _read_catalog(label, path, columns, "section")
    status, source = _status_and_source(row, path, line_number)
    return SectionProperties(
        label=label,
        A_m2=_positive_number(row, "A_m2", path, line_number),
        Iy_m4=_positive_number(row, "Iy_m4", path, line_number),
        Iz_m4=_positive_number(row, "Iz_m4", path, line_number),
        J_m4=_positive_number(row, "J_m4", path, line_number),
        depth_m=_positive_number(row, "d_m", path, line_number),
        flange_width_m=_positive_number(row, "bf_m", path, line_number),
        web_thickness_m=_positive_number(row, "tw_m", path, line_number),
        flange_thickness_m=_positive_number(row, "tf_m", path, line_number),
        mass_kg_per_m=_positive_number(row, "mass_kg_per_m", path, line_number),
        status=status,
        source=source,
        notes=row.get("Notes", ""),
        source_edition=row.get("source_edition", ""),
        checked_on=row.get("checked_on", ""),
        integrity_status=_optional_status(row, "status"),
        Zx_m3=_optional_positive_number(row, "Zx_m3", path, line_number),
        Sx_m3=_optional_positive_number(row, "Sx_m3", path, line_number),
        rx_m=_optional_positive_number(row, "rx_m", path, line_number),
        ry_m=_optional_positive_number(row, "ry_m", path, line_number),
        Cw_m6=_optional_positive_number(row, "Cw_m6", path, line_number),
        rts_m=_optional_positive_number(row, "rts_m", path, line_number),
        ho_m=_optional_positive_number(row, "ho_m", path, line_number),
        Zy_m3=_optional_positive_number(row, "Zy_m3", path, line_number),
        Sy_m3=_optional_positive_number(row, "Sy_m3", path, line_number),
        kdes_m=_optional_positive_number(row, "kdes_m", path, line_number),
    )


def load_section_labels(
    assignment_path: _PathLike = _DEFAULT_ASSIGNMENT_FILE,
) -> FrozenSet[str]:
    """Return unique section labels currently listed in the assignment CSV."""
    path = Path(assignment_path)
    try:
        source = path.open("r", newline="", encoding="utf-8-sig")
    except OSError as error:
        raise OSError(f"Cannot open section assignment CSV '{path}': {error}") from error

    with source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or "SectionLabel" not in reader.fieldnames:
            raise PropertyLibraryError(
                f"{path}: missing required SectionLabel CSV column"
            )
        labels = frozenset(
            row["SectionLabel"].strip()
            for row in reader
            if row["SectionLabel"] and row["SectionLabel"].strip()
        )

    if not labels:
        raise PropertyLibraryError(f"{path}: no section labels found")
    return labels
