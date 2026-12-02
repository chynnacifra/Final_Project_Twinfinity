"""Verify material, section, and member-assignment input integrity."""

import csv
from datetime import date
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

from openpyxl import load_workbook
from pypdf import PdfReader

from petronas_solver.core.io_csv import load_petronas_csv
from petronas_solver.properties.type_table import (
    TypeTableError,
    apply_type_table,
    assignment_for_member,
    load_type_assignments,
)


ROOT = Path(__file__).resolve().parent
MATERIALS_PATH = ROOT / "data" / "materials" / "materials.csv"
SECTIONS_PATH = ROOT / "data" / "sections" / "sections.csv"
ASSIGNMENTS_PATH = ROOT / "data" / "member_type_assignments.csv"
NODES_PATH = ROOT / "data" / "petronas" / "nodes.csv"
INCIDENCES_PATH = ROOT / "data" / "petronas" / "member_incidences.csv"
REFERENCE_DIR = ROOT / "data" / "reference"
REFERENCE_README = REFERENCE_DIR / "README.md"
LOG_PATH = ROOT / "docs" / "verification_log.md"
SHAPES_WORKBOOK_IN_REFERENCE = REFERENCE_DIR / "aisc_shapes_database.xlsx"
SHAPES_WORKBOOK_IN_SECTIONS = (
    ROOT / "data" / "sections" / "aisc-shapes-database-v160-2.xlsx"
)
AISC_SPECIFICATION_PATH = REFERENCE_DIR / "aisc-360-22.pdf"
AISC_A992_PAPER_PATH = REFERENCE_DIR / "aisc-a992-material-properties.pdf"
RISA_MATERIALS_PATH = ROOT / "data" / "materials" / "RISA_Materials_Library.xlsx"
AISC_FY_CITATION = (
    "ANSI/AISC 360-22, Commentary, page 16.1-354 (PDF page 422); "
    "A992/A992M minimum yield stress 50 ksi (345 MPa)"
)
AISC_FU_CITATION = (
    "Bartlett et al., “Updating Standard Shape Material Properties Database "
    "for Design and Reliability,” AISC Engineering Journal, First Quarter "
    "2003, page 2 (PDF page 1); A992 minimum ultimate tensile strength "
    "Fu = 65 ksi (448 MPa)"
)
AISC_MATERIAL_CITATION = (
    "ANSI/AISC 360-22, Table A3.1, page 16.1-7 (PDF page 75); "
    "A992/A992M listed as a permitted hot-rolled shape material"
)

CHECKED_ON = date.today().isoformat()
STATUS_SOURCE = "VERIFIED - source"
STATUS_INTEGRITY = "VERIFIED - data integrity"
STATUS_TRIAL = "TRIAL - not designed"
STATUS_UNVERIFIED = "UNVERIFIED"
TRIAL_NOTE = (
    "TRIAL - not designed; not checked for member demands, buckling, "
    "drift or serviceability"
)

EXPECTED_TYPES = frozenset(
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
ZONE_ORDER = ("F1-24", "F25-48", "F49-68", "F69-80", "F81-88")
ZONED_TYPES = frozenset(
    {"COLUMN_CORE", "COLUMN_PERIMETER", "BRACE_CORE", "BRACE_OUTRIGGER"}
)
TAPER_TYPES = ("COLUMN_CORE", "COLUMN_PERIMETER", "BRACE_CORE")
PINNED_TYPES = frozenset(
    {
        "BRACE_CORE",
        "BRACE_OUTRIGGER",
        "BRIDGE_DIAGONAL",
        "BRIDGE_PLAN_BRACE",
        "BRIDGE_LEG_TIE",
        "SPIRE_LEG",
    }
)
PINNED_RELEASE = (False, False, False, False, True, True)
RIGID_RELEASE = (False, False, False, False, False, False)
AUDIT_COLUMNS = ("source", "source_edition", "status", "checked_on", "notes")


class InputVerificationError(ValueError):
    """Raised when an input file cannot be verified or parsed."""


def _read_rows(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames is None:
                raise InputVerificationError(f"{path}: missing CSV header")
            return list(reader.fieldnames), list(reader)
    except OSError as error:
        raise InputVerificationError(f"Cannot read '{path}': {error}") from error


def _write_rows(path: Path, fieldnames: Sequence[str], rows: List[Dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _ensure_columns(fieldnames: List[str], columns: Sequence[str]) -> List[str]:
    result = list(fieldnames)
    for column in columns:
        if column not in result:
            result.append(column)
    return result


def _find_shapes_workbook() -> Optional[Path]:
    candidates = [
        path
        for path in (SHAPES_WORKBOOK_IN_REFERENCE, SHAPES_WORKBOOK_IN_SECTIONS)
        if path.is_file()
    ]
    if candidates:
        return candidates[0]
    return None


def _shape_workbook_edition(workbook) -> str:
    readme = workbook["Readme"] if "Readme" in workbook.sheetnames else None
    title = readme["D2"].value if readme is not None else None
    date_text = readme["D5"].value if readme is not None else None
    if not isinstance(title, str) or not re.search(r"\bv\d+(?:\.\d+)+\b", title):
        raise InputVerificationError(
            "AISC workbook Readme!D2 does not identify a Shapes Database version"
        )
    if not isinstance(date_text, str) or not date_text.strip():
        raise InputVerificationError(
            "AISC workbook Readme!D5 does not identify its edition date"
        )
    return f"{title.strip()} ({date_text.strip()})"


def _compare_sections_to_workbook(
    rows: List[Dict[str, str]],
    workbook_path: Path,
) -> Tuple[List[Dict[str, str]], Dict[str, object]]:
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        edition = _shape_workbook_edition(workbook)
        sheet_name = next(
            (name for name in workbook.sheetnames if name.startswith("Database ")),
            None,
        )
        if sheet_name is None:
            raise InputVerificationError(
                f"{workbook_path}: missing AISC Database worksheet"
            )
        sheet = workbook[sheet_name]
        header_values = next(sheet.iter_rows(min_row=1, max_row=1, values_only=True))
        column_indices: Dict[str, int] = {}
        for required in ("AISC_Manual_Label", "W", "A", "d", "bf", "tw", "tf", "Ix", "Iy", "J"):
            try:
                column_indices[required] = header_values.index(required)
            except ValueError as error:
                raise InputVerificationError(
                    f"{workbook_path}:{sheet_name}: missing workbook column {required}"
                ) from error

        shape_rows: Dict[str, Tuple[object, ...]] = {}
        for source_row in sheet.iter_rows(min_row=2, values_only=True):
            label = source_row[column_indices["AISC_Manual_Label"]]
            if label:
                normalized = str(label).strip().upper()
                if normalized in shape_rows:
                    raise InputVerificationError(
                        f"{workbook_path}:{sheet_name}: duplicate AISC label {label!r}"
                    )
                shape_rows[normalized] = source_row
    finally:
        workbook.close()

    factor_in_to_m = 0.0254
    factor_in4_to_m4 = factor_in_to_m**4
    factor_in2_to_m2 = factor_in_to_m**2
    reference_fields = {
        "area": ("A_m2", "A", factor_in2_to_m2),
        "Ix": ("Iy_m4", "Ix", factor_in4_to_m4),
        "Iy": ("Iz_m4", "Iy", factor_in4_to_m4),
        "J": ("J_m4", "J", factor_in4_to_m4),
        "d": ("d_m", "d", factor_in_to_m),
        "bf": ("bf_m", "bf", factor_in_to_m),
        "tw": ("tw_m", "tw", factor_in_to_m),
        "tf": ("tf_m", "tf", factor_in_to_m),
        "weight": ("mass_kg_per_m", "W", 1.48816),
    }
    source_label = workbook_path.relative_to(ROOT).as_posix()
    comparisons: List[Dict[str, str]] = []
    summary: Dict[str, object] = {
        "workbook_path": workbook_path,
        "sheet_name": sheet_name,
        "source_edition": edition,
        "matched_count": 0,
        "unmatched_count": 0,
        "rows": [],
    }

    for row in rows:
        label = _value(row, "Label").upper()
        source_row = shape_rows.get(label)
        result: Dict[str, str] = {
            "section_label": _value(row, "Label"),
            "source_file": source_label,
            "source_sheet": sheet_name,
            "source_edition": edition,
        }
        differences: List[Tuple[str, float]] = []
        failures: List[str] = []
        if source_row is None:
            failures.append(f"section label {label} not found in AISC workbook")
        else:
            for property_name, (csv_column, workbook_column, conversion) in reference_fields.items():
                csv_value = float(row[csv_column])
                raw_reference = source_row[column_indices[workbook_column]]
                if not isinstance(raw_reference, (int, float)):
                    failures.append(
                        f"{property_name}: AISC value is not numeric ({raw_reference!r})"
                    )
                    continue
                reference_value = float(raw_reference) * conversion
                difference_pct = (
                    abs(csv_value - reference_value) / abs(reference_value) * 100.0
                    if reference_value
                    else float("inf")
                )
                differences.append((property_name, difference_pct))
                result[f"{property_name}_csv_value"] = f"{csv_value:.12g}"
                result[f"{property_name}_aisc_value_si"] = f"{reference_value:.12g}"
                result[f"{property_name}_difference_pct"] = f"{difference_pct:.8f}"
                if difference_pct > 0.5:
                    failures.append(
                        f"{property_name} differs by {difference_pct:.6f}% (>0.5%)"
                    )

        row_status = STATUS_SOURCE if not failures else STATUS_UNVERIFIED
        result["status"] = row_status
        result["maximum_difference_pct"] = (
            f"{max((value for _, value in differences), default=float('inf')):.8f}"
        )
        result["notes"] = "; ".join(failures) if failures else "All nine properties within 0.5%."
        row["Source"] = (
            f"{source_label}, sheet {sheet_name!r}, AISC_Manual_Label"
            if not failures
            else _value(row, "Source")
        )
        row["source"] = row["Source"]
        row["source_edition"] = edition if not failures else _value(row, "source_edition")
        row["Status"] = row_status
        prior_notes = _value(row, "Notes")
        row["Notes"] = (
            f"{prior_notes} AISC Shapes Database comparison: all nine values "
            f"within 0.5% ({edition}).".strip()
            if not failures
            else f"{prior_notes} AISC source comparison failed: {'; '.join(failures)}".strip()
        )
        row["notes"] = row["Notes"]
        comparisons.append(result)

    summary["rows"] = comparisons
    summary["matched_count"] = sum(row["status"] == STATUS_SOURCE for row in comparisons)
    summary["unmatched_count"] = len(comparisons) - summary["matched_count"]
    return comparisons, summary


def _value(row: Dict[str, str], key: str) -> str:
    return (row.get(key) or "").strip()


def _number(row: Dict[str, str], key: str, path: Path, row_number: int) -> float:
    try:
        result = float(row[key])
    except (KeyError, TypeError, ValueError) as error:
        raise InputVerificationError(
            f"{path}:{row_number}: {key} must be a finite number"
        ) from error
    if result <= 0.0 or result != result or result in (float("inf"), float("-inf")):
        raise InputVerificationError(
            f"{path}:{row_number}: {key} must be a positive finite number"
        )
    return result


def _verify_a992_yield_source() -> bool:
    if not AISC_SPECIFICATION_PATH.is_file():
        return False

    reader = PdfReader(str(AISC_SPECIFICATION_PATH))
    metadata = reader.metadata
    title = str(metadata.title or "") if metadata else ""
    author = str(metadata.author or "") if metadata else ""
    if title != "Specification for Structural Steel Buildings" or author != "AISC":
        raise InputVerificationError(
            f"{AISC_SPECIFICATION_PATH}: PDF metadata does not identify the "
            "AISC Specification for Structural Steel Buildings"
        )
    if len(reader.pages) < 422:
        raise InputVerificationError(
            f"{AISC_SPECIFICATION_PATH}: expected A992 commentary on PDF page 422"
        )

    table_text = " ".join((reader.pages[74].extract_text() or "").split())
    commentary_text = " ".join((reader.pages[421].extract_text() or "").split())
    if "TABLE A3.1" not in table_text or "ASTM A992/A992M" not in table_text:
        raise InputVerificationError(
            f"{AISC_SPECIFICATION_PATH}: PDF page 75 does not contain "
            "Table A3.1's A992/A992M listing"
        )
    normalized_commentary = re.sub(
        r"\bmini\s*-\s*mum\b", "minimum", commentary_text, flags=re.IGNORECASE
    )
    if not (
        "A992/A992M" in normalized_commentary
        and "specified minimum yield stress of 50 ksi (345 MPa)"
        in normalized_commentary
    ):
        raise InputVerificationError(
            f"{AISC_SPECIFICATION_PATH}: PDF page 422 does not confirm the "
            "A992 minimum yield stress of 50 ksi (345 MPa)"
        )
    return True


def _verify_a992_tensile_source() -> bool:
    if not AISC_A992_PAPER_PATH.is_file():
        return False

    reader = PdfReader(str(AISC_A992_PAPER_PATH))
    if not reader.pages:
        raise InputVerificationError(
            f"{AISC_A992_PAPER_PATH}: AISC Engineering Journal paper is empty"
        )
    first_page = " ".join((reader.pages[0].extract_text() or "").split())
    required_text = (
        "Updating Standard Shape Material Properties Database for "
        "Design and Reliability",
        "ASTM A992",
        "minimum ultimate tensile strength, Fu: 65 ksi (448 MPa)",
    )
    if any(text not in first_page for text in required_text):
        raise InputVerificationError(
            f"{AISC_A992_PAPER_PATH}: first page does not identify the AISC "
            "Engineering Journal article and state the A992 minimum "
            "tensile strength as 65 ksi (448 MPa)"
        )
    return True


def _verify_risa_a992_source(
    E_pa: float,
    G_pa: float,
    density_kg_m3: float,
    Fy_pa: float,
    poisson: float,
) -> Dict[str, object]:
    if not RISA_MATERIALS_PATH.is_file():
        return {
            "verified": False,
            "row_number": None,
            "differences_pct": {},
            "Fu_MPa": None,
            "errors": [f"RISA material workbook not found: {RISA_MATERIALS_PATH}"],
        }

    workbook = load_workbook(RISA_MATERIALS_PATH, data_only=True, read_only=True)
    if "All Materials" not in workbook.sheetnames:
        workbook.close()
        raise InputVerificationError(
            f"{RISA_MATERIALS_PATH}: missing 'All Materials' sheet"
        )

    sheet = workbook["All Materials"]
    header_row_number: Optional[int] = None
    header_indexes: Dict[str, int] = {}
    material_row: Optional[Tuple[int, Tuple[object, ...]]] = None
    for row_number, values in enumerate(
        sheet.iter_rows(values_only=True), start=1
    ):
        cells = tuple(values)
        if "Label" in cells and "E [MPa]" in cells and "Fu [MPa]" in cells:
            header_row_number = row_number
            header_indexes = {
                str(value): index
                for index, value in enumerate(cells)
                if value is not None
            }
            continue
        if header_row_number is not None:
            label_index = header_indexes["Label"]
            if label_index < len(cells) and cells[label_index] == "A992":
                material_row = (row_number, cells)
                break
    workbook.close()

    if material_row is None:
        raise InputVerificationError(
            f"{RISA_MATERIALS_PATH}: no A992 row in 'All Materials'"
        )

    row_number, values = material_row

    def cell(header: str) -> float:
        index = header_indexes.get(header)
        if index is None or index >= len(values):
            raise InputVerificationError(
                f"{RISA_MATERIALS_PATH}: missing column {header!r}"
            )
        try:
            result = float(values[index])
        except (TypeError, ValueError) as error:
            raise InputVerificationError(
                f"{RISA_MATERIALS_PATH}: row {row_number} has invalid "
                f"{header} value {values[index]!r}"
            ) from error
        if not result == result or result in (float("inf"), float("-inf")):
            raise InputVerificationError(
                f"{RISA_MATERIALS_PATH}: row {row_number} has non-finite "
                f"{header} value"
            )
        return result

    workbook_values = {
        "E_Pa": cell("E [MPa]") * 1_000_000.0,
        "G_Pa": cell("G [MPa]") * 1_000_000.0,
        "Density_kg_m3": cell("Mass Density [kg/m³]"),
        "Fy_Pa": cell("Yield / f'c / f'm [MPa]") * 1_000_000.0,
        "Poisson": cell("Nu"),
    }
    project_values = {
        "E_Pa": E_pa,
        "G_Pa": G_pa,
        "Density_kg_m3": density_kg_m3,
        "Fy_Pa": Fy_pa,
        "Poisson": poisson,
    }
    differences_pct = {
        key: abs(project_values[key] - source_value) / source_value * 100.0
        for key, source_value in workbook_values.items()
        if source_value != 0.0
    }
    errors = [
        f"A992 {key} differs from RISA workbook by {difference:.4f}% "
        "(limit 1%)"
        for key, difference in differences_pct.items()
        if difference > 1.0
    ]
    risa_fu_mpa = cell("Fu [MPa]")
    expected_risa_fu_mpa = 58.0 * 6.894757293168
    risa_fu_difference_pct = (
        abs(risa_fu_mpa - expected_risa_fu_mpa)
        / expected_risa_fu_mpa
        * 100.0
    )
    if risa_fu_difference_pct > 0.1:
        errors.append(
            "RISA A992 Fu no longer matches the documented 58 ksi conflict "
            f"({risa_fu_mpa:.3f} MPa; expected {expected_risa_fu_mpa:.3f} MPa)"
        )
    return {
        "verified": not errors,
        "row_number": row_number,
        "differences_pct": differences_pct,
        "Fu_MPa": risa_fu_mpa,
        "Fu_difference_pct": (
            abs(450.0 - risa_fu_mpa)
            / risa_fu_mpa
            * 100.0
        ),
        "errors": errors,
    }


def _check_materials(write_changes: bool) -> Dict[str, object]:
    fieldnames, rows = _read_rows(MATERIALS_PATH)
    if len(rows) != 1 or _value(rows[0], "Label") != "A992":
        raise InputVerificationError(
            f"{MATERIALS_PATH}: expected exactly one A992 material row"
        )

    row = rows[0]
    errors: List[str] = []
    try:
        E = _number(row, "E_Pa", MATERIALS_PATH, 2)
        G = _number(row, "G_Pa", MATERIALS_PATH, 2)
        density = _number(row, "Density_kg_m3", MATERIALS_PATH, 2)
        Fy = _number(row, "Fy_Pa", MATERIALS_PATH, 2)
        Fu = _number(row, "Fu_Pa", MATERIALS_PATH, 2)
        poisson = _number(row, "Poisson", MATERIALS_PATH, 2)
        unit_weight = _number(row, "unit_weight_kN_m3", MATERIALS_PATH, 2)
    except InputVerificationError as error:
        errors.append(str(error))
        E = G = density = Fy = Fu = poisson = unit_weight = 0.0

    g_formula = E / (2.0 * (1.0 + poisson)) if E and poisson else 0.0
    g_difference_pct = (
        abs(G - g_formula) / G * 100.0 if G else float("inf")
    )
    unit_weight_formula = density * 9.80665 / 1000.0 if density else 0.0
    unit_weight_difference_pct = (
        abs(unit_weight - unit_weight_formula) / unit_weight * 100.0
        if unit_weight
        else float("inf")
    )
    strength_ratio = Fy / Fu if Fu else float("inf")

    if not 0.0 < poisson < 0.5:
        errors.append(f"A992 Poisson ratio out of range: {poisson}")
    if g_difference_pct > 1.0:
        errors.append(f"A992 G/E/Poisson mismatch: {g_difference_pct:.4f}%")
    if unit_weight_difference_pct > 1.0:
        errors.append(
            f"A992 density/unit-weight mismatch: "
            f"{unit_weight_difference_pct:.4f}%"
        )
    if strength_ratio > 0.85:
        errors.append(f"A992 Fy/Fu ratio exceeds 0.85: {strength_ratio:.6f}")

    status_before = _value(row, "status") or _value(row, "Status") or STATUS_UNVERIFIED
    source_status_before = _value(row, "Status") or STATUS_UNVERIFIED
    integrity_status = STATUS_INTEGRITY if not errors else STATUS_UNVERIFIED
    fieldnames = _ensure_columns(
        fieldnames,
        AUDIT_COLUMNS + ("Fy_status", "Fu_status", "Fy_source", "Fu_source"),
    )
    aisc_fy_verified = _verify_a992_yield_source()
    aisc_fu_verified = _verify_a992_tensile_source()
    risa_source = _verify_risa_a992_source(
        E, G, density, Fy, poisson
    )
    source_verified = (
        integrity_status == STATUS_INTEGRITY
        and risa_source["verified"]
        and aisc_fy_verified
        and aisc_fu_verified
    )
    fy_status = STATUS_SOURCE if aisc_fy_verified else STATUS_UNVERIFIED
    fu_status = STATUS_SOURCE if aisc_fu_verified else STATUS_UNVERIFIED
    source_parts: List[str] = []
    edition_parts: List[str] = []
    if risa_source["verified"]:
        source_parts.append(
            f"data/materials/{RISA_MATERIALS_PATH.name}, All Materials "
            f"sheet, A992 row {risa_source['row_number']} (E, G, Poisson, "
            "density, Fy); Fu=58 ksi intentionally excluded"
        )
        edition_parts.append(
            "RISA workbook edition/version not stated; "
            "All Materials sheet, A992 row"
        )
    if aisc_fy_verified:
        source_parts.append(f"data/reference/{AISC_SPECIFICATION_PATH.name}")
        edition_parts.append("ANSI/AISC 360-22 (August 1, 2022), Fy")
    if aisc_fu_verified:
        source_parts.append(f"data/reference/{AISC_A992_PAPER_PATH.name}")
        edition_parts.append("AISC Engineering Journal (First Quarter 2003), Fu")
    if not source_parts:
        source_parts.append(_value(row, "Source") or _value(row, "source"))
    row["source"] = "; ".join(part for part in source_parts if part)
    row["Source"] = row["source"]
    row["source_edition"] = (
        "; ".join(edition_parts)
        or _value(row, "source_edition")
        or "Python Solver Rev.2; AISC edition not stated"
    )
    row["status"] = integrity_status
    row["Status"] = STATUS_SOURCE if source_verified else STATUS_UNVERIFIED
    row["checked_on"] = CHECKED_ON
    notes = _value(row, "notes") or _value(row, "Notes")
    source_notes = _value(row, "Notes")
    generated_note_markers = (
        " Fy source checked:",
        " Fu remains UNVERIFIED:",
        " Fu source checked:",
        " RISA values compared within 1% (E, G, density, Fy, Poisson):",
    )
    for marker in generated_note_markers:
        notes = notes.split(marker, maxsplit=1)[0].rstrip()
        source_notes = source_notes.split(marker, maxsplit=1)[0].rstrip()
    obsolete_discrepancy_note = (
        "RISA workbook lists Fu = 58 ksi for A992. This equals the A36 minimum "
        "Fu. AISC Manual Table 2-4 gives 65 ksi. Value used: 65 ksi (450 MPa)."
    )
    notes = notes.replace(obsolete_discrepancy_note, "").strip()
    source_notes = source_notes.replace(obsolete_discrepancy_note, "").strip()
    row["Fy_status"] = fy_status
    row["Fu_status"] = fu_status
    row["Fy_source"] = (
        f"data/reference/{AISC_SPECIFICATION_PATH.name}; {AISC_FY_CITATION}"
        if aisc_fy_verified
        else ""
    )
    row["Fu_source"] = (
        f"data/reference/{AISC_A992_PAPER_PATH.name}; {AISC_FU_CITATION}"
        if aisc_fu_verified
        else "AISC Engineering Journal paper not present or source text not "
        "verified; Fu remains UNVERIFIED."
    )
    stale_manual_notes = (
        "Need AISC Manual Table 2-4 page, edition before Fy/Fu can be marked "
        "VERIFIED - source.",
        "Need: AISC Manual Table 2-4 page, edition (PDF or screenshot in "
        "data/reference/); Fy and Fu source statuses remain UNVERIFIED.",
    )
    for stale_note in stale_manual_notes:
        notes = notes.split(stale_note, maxsplit=1)[0].rstrip()
        source_notes = source_notes.split(stale_note, maxsplit=1)[0].rstrip()
    fy_note = (
        f"Fy source checked: {AISC_FY_CITATION}."
        if aisc_fy_verified
        else "Need: an authoritative source stating A992 Fy (for example, "
        "the applicable ASTM A992/A992M edition)."
    )
    fu_note = (
        f"Fu source checked: {AISC_FU_CITATION}. The paper states the ASTM "
        "A992 minimum as 65 ksi (448 MPa); the stored 450 MPa is the "
        "A992M metric value."
        if aisc_fu_verified
        else f"Fu remains UNVERIFIED: {AISC_MATERIAL_CITATION} identifies A992/A992M "
        "but does not state its tensile strength. Need an authoritative source "
        "stating A992 Fu."
    )
    risa_differences = ", ".join(
        f"{key} {difference:.4f}%"
        for key, difference in risa_source["differences_pct"].items()
    )
    risa_fu_note = (
        f"RISA workbook row {risa_source['row_number']} Fu is "
        f"{risa_source['Fu_MPa']:.3f} MPa (58 ksi) and is rejected as "
        "conflicting with the cited AISC Engineering Journal minimum "
        f"Fu=65 ksi (448 MPa); difference is "
        f"{risa_source['Fu_difference_pct']:.2f}%; the project retains "
        "Fu=450 MPa as A992M."
        if risa_source["verified"] and aisc_fu_verified
        else "RISA Fu conflict has not been resolved by verified sources."
    )
    row_notes = (
        f"RISA values compared within 1% (E, G, density, Fy, Poisson): "
        f"{risa_differences}. {risa_fu_note} "
        f"{fy_note} {fu_note}"
    ).strip()
    row["notes"] = f"{notes} {row_notes}".strip()
    row["Notes"] = f"{source_notes} {row_notes}".strip()

    if write_changes:
        _write_rows(MATERIALS_PATH, fieldnames, rows)

    return {
        "rows": rows,
        "fieldnames": fieldnames,
        "status_before": status_before,
        "status_after": integrity_status,
        "source_status_before": source_status_before,
        "source_status_after": row["Status"],
        "errors": errors,
        "g_formula_pa": g_formula,
        "g_difference_pct": g_difference_pct,
        "unit_weight_formula_kN_m3": unit_weight_formula,
        "unit_weight_difference_pct": unit_weight_difference_pct,
        "Fy_Fu_ratio": strength_ratio,
        "aisc_specification_present": AISC_SPECIFICATION_PATH.is_file(),
        "Fy_source_verified": aisc_fy_verified,
        "Fu_source_verified": aisc_fu_verified,
        "risa_source": risa_source,
        "source_verified": source_verified,
    }


def _check_sections(write_changes: bool) -> Dict[str, object]:
    fieldnames, rows = _read_rows(SECTIONS_PATH)
    required = (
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
    missing = set(required) - set(fieldnames)
    if missing:
        raise InputVerificationError(
            f"{SECTIONS_PATH}: missing columns {sorted(missing)}"
        )

    fieldnames = _ensure_columns(fieldnames, AUDIT_COLUMNS)
    row_checks: Dict[str, Dict[str, object]] = {}
    errors: List[str] = []
    reference_workbook = _find_shapes_workbook()
    for row_number, row in enumerate(rows, start=2):
        label = _value(row, "Label")
        before = _value(row, "status") or _value(row, "Status") or STATUS_UNVERIFIED
        source_status_before = _value(row, "Status") or STATUS_UNVERIFIED
        row_errors: List[str] = []
        try:
            area = _number(row, "A_m2", SECTIONS_PATH, row_number)
            Iy = _number(row, "Iy_m4", SECTIONS_PATH, row_number)
            Iz = _number(row, "Iz_m4", SECTIONS_PATH, row_number)
            torsion = _number(row, "J_m4", SECTIONS_PATH, row_number)
            depth = _number(row, "d_m", SECTIONS_PATH, row_number)
            flange_width = _number(row, "bf_m", SECTIONS_PATH, row_number)
            web_thickness = _number(row, "tw_m", SECTIONS_PATH, row_number)
            flange_thickness = _number(row, "tf_m", SECTIONS_PATH, row_number)
            mass = _number(row, "mass_kg_per_m", SECTIONS_PATH, row_number)
        except InputVerificationError as error:
            row_errors.append(str(error))
            area = mass = 0.0
            Iy = Iz = torsion = depth = flange_width = web_thickness = flange_thickness = 0.0

        calculated_mass = area * 7850.0
        mass_difference_pct = (
            abs(mass - calculated_mass) / calculated_mass * 100.0
            if calculated_mass
            else float("inf")
        )
        approximated_area = (
            2.0 * flange_width * flange_thickness
            + (depth - 2.0 * flange_thickness) * web_thickness
        )
        area_difference_pct = (
            abs(area - approximated_area) / area * 100.0 if area else float("inf")
        )
        if mass_difference_pct > 2.0:
            row_errors.append(
                f"{label}: mass mismatch {mass_difference_pct:.4f}% (>2%)"
            )
        if area_difference_pct > 10.0:
            row_errors.append(
                f"{label}: approximate area mismatch {area_difference_pct:.4f}% (>10%)"
            )

        integrity_status = STATUS_INTEGRITY if not row_errors else STATUS_UNVERIFIED
        row["source"] = _value(row, "source") or _value(row, "Source")
        row["source_edition"] = (
            _value(row, "source_edition")
            or "steelpy 1.1.1; AISC Shapes Database edition not stated"
        )
        row["status"] = integrity_status
        row["checked_on"] = CHECKED_ON
        row_checks[label] = {
            "status_before": before,
            "source_status_before": source_status_before,
            "status_after": integrity_status,
            "mass_difference_pct": mass_difference_pct,
            "area_difference_pct": area_difference_pct,
            "errors": row_errors,
        }
        errors.extend(row_errors)

    comparison_summary: Optional[Dict[str, object]] = None
    comparison_rows: List[Dict[str, str]] = []
    if reference_workbook is not None:
        comparison_rows, comparison_summary = _compare_sections_to_workbook(
            rows, reference_workbook
        )
    for row in rows:
        label = _value(row, "Label")
        integrity = row_checks[label]
        if comparison_summary is None:
            row["Status"] = STATUS_UNVERIFIED
            row["source_edition"] = (
                _value(row, "source_edition")
                or "steelpy 1.1.1; AISC edition not stated"
            )
            row["notes"] = (
                "Integrity checks passed: positive values; mass within 2%; "
                "dimensional area approximation within 10%. "
                "AISC Shapes Database comparison not performed: workbook absent."
                if integrity["status_after"] == STATUS_INTEGRITY
                else f"Integrity failures: {'; '.join(integrity['errors'])}"
            )
        else:
            comparison = next(
                result
                for result in comparison_rows
                if result["section_label"] == label
            )
            source_note = (
                f"AISC Shapes Database comparison: "
                f"{comparison['notes']} ({comparison_summary['source_edition']})."
            )
            integrity_note = (
                "Integrity checks passed: positive values; mass within 2%; "
                "dimensional area approximation within 10%."
                if integrity["status_after"] == STATUS_INTEGRITY
                else f"Integrity failures: {'; '.join(integrity['errors'])}"
            )
            row["notes"] = f"{integrity_note} {source_note}"

    if write_changes:
        _write_rows(SECTIONS_PATH, fieldnames, rows)
        if comparison_summary is not None:
            _write_section_comparison(comparison_rows)
    return {
        "rows": rows,
        "fieldnames": fieldnames,
        "row_checks": row_checks,
        "errors": errors,
        "reference_workbook_exists": reference_workbook is not None,
        "reference_workbook": reference_workbook,
        "comparison_summary": comparison_summary,
    }


def _write_section_comparison(rows: List[Dict[str, str]]) -> None:
    comparison_path = ROOT / "docs" / "section_comparison.csv"
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    preferred_columns = [
        "section_label",
        "source_file",
        "source_sheet",
        "source_edition",
        "area_csv_value",
        "area_aisc_value_si",
        "area_difference_pct",
        "Ix_csv_value",
        "Ix_aisc_value_si",
        "Ix_difference_pct",
        "Iy_csv_value",
        "Iy_aisc_value_si",
        "Iy_difference_pct",
        "J_csv_value",
        "J_aisc_value_si",
        "J_difference_pct",
        "d_csv_value",
        "d_aisc_value_si",
        "d_difference_pct",
        "bf_csv_value",
        "bf_aisc_value_si",
        "bf_difference_pct",
        "tw_csv_value",
        "tw_aisc_value_si",
        "tw_difference_pct",
        "tf_csv_value",
        "tf_aisc_value_si",
        "tf_difference_pct",
        "weight_csv_value",
        "weight_aisc_value_si",
        "weight_difference_pct",
        "maximum_difference_pct",
        "status",
        "notes",
    ]
    with comparison_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=preferred_columns)
        writer.writeheader()
        writer.writerows(rows)


def _check_assignments(write_changes: bool) -> Dict[str, object]:
    fieldnames, rows = _read_rows(ASSIGNMENTS_PATH)
    assignments = load_type_assignments(ASSIGNMENTS_PATH)
    model = load_petronas_csv(NODES_PATH, INCIDENCES_PATH)
    section_rows = _read_rows(SECTIONS_PATH)[1]
    material_rows = _read_rows(MATERIALS_PATH)[1]
    section_areas = {
        _value(row, "Label"): float(row["A_m2"]) for row in section_rows
    }
    section_labels = set(section_areas)
    material_labels = {_value(row, "Label") for row in material_rows}
    errors: List[str] = []
    warnings: List[str] = []
    status_before_by_key = {
        (_value(row, "MemberType"), _value(row, "FloorZone")):
        (_value(row, "status") or _value(row, "Status") or STATUS_UNVERIFIED)
        for row in rows
    }

    actual_types = {member.member_type for member in model.members.values()}
    if actual_types != EXPECTED_TYPES:
        errors.append(
            f"Member type set mismatch; missing={sorted(EXPECTED_TYPES - actual_types)}, "
            f"unexpected={sorted(actual_types - EXPECTED_TYPES)}"
        )
    if len(assignments) != 32:
        errors.append(
            f"Expected 32 unique member-type/floor-zone rows, found {len(assignments)}"
        )

    expected_zones = set(ZONE_ORDER)
    for member_type in ZONED_TYPES:
        actual_zones = {
            zone for assigned_type, zone in assignments if assigned_type == member_type
        }
        if actual_zones != expected_zones:
            errors.append(
                f"{member_type} zone coverage mismatch: "
                f"expected {sorted(expected_zones)}, found {sorted(actual_zones)}"
            )
    for member_type in EXPECTED_TYPES - ZONED_TYPES:
        if (member_type, "ALL") not in assignments:
            errors.append(f"{member_type} is missing its ALL assignment")
        if any(assigned_type == member_type and zone != "ALL" for assigned_type, zone in assignments):
            errors.append(f"{member_type} has an unexpected floor-zone assignment")

    for key, assignment in assignments.items():
        if assignment.section_label not in section_labels:
            errors.append(
                f"{key[0]}/{key[1]} references missing section "
                f"{assignment.section_label}"
            )
        if assignment.material_label not in material_labels:
            errors.append(
                f"{key[0]}/{key[1]} references missing material "
                f"{assignment.material_label}"
            )

    counts_by_type: Dict[str, int] = {}
    counts_by_assignment: Dict[Tuple[str, str], int] = {}
    seen_members = set()
    for member in model.members.values():
        counts_by_type[member.member_type] = counts_by_type.get(member.member_type, 0) + 1
        try:
            assignment = assignment_for_member(model, member, assignments)
        except TypeTableError as error:
            errors.append(str(error))
            continue
        key = (assignment.member_type, assignment.floor_zone)
        counts_by_assignment[key] = counts_by_assignment.get(key, 0) + 1
        if member.id in seen_members:
            errors.append(f"Member {member.id} received more than one assignment")
        seen_members.add(member.id)

    if len(seen_members) != 13806 or len(model.members) != 13806:
        errors.append(
            f"Expected exactly 13,806 uniquely assigned members; "
            f"model={len(model.members)}, assigned={len(seen_members)}"
        )
    for member_type, count in counts_by_type.items():
        if count <= 0:
            errors.append(f"{member_type} has no model members")

    try:
        apply_type_table(model, ASSIGNMENTS_PATH)
    except (TypeTableError, ValueError) as error:
        errors.append(f"Could not apply assignment table: {error}")
    else:
        for member in model.members.values():
            if not member.section_label or not member.material_label:
                errors.append(f"Member {member.id} lacks section/material assignment")
            if len(member.releases_start) != 6 or len(member.releases_end) != 6:
                errors.append(f"Member {member.id} lacks six-DOF release masks")
            if member.member_type == "BRIDGE_LEG":
                expected_start = RIGID_RELEASE
                expected_end = PINNED_RELEASE
            else:
                expected_start = (
                    PINNED_RELEASE
                    if member.member_type in PINNED_TYPES
                    else RIGID_RELEASE
                )
                expected_end = expected_start
            if (
                member.releases_start != expected_start
                or member.releases_end != expected_end
            ):
                errors.append(
                    f"Member {member.id} ({member.member_type}) release masks "
                    "do not match the project requirement"
                )

    for member_type in TAPER_TYPES:
        sizes = [
            (
                zone,
                assignments[(member_type, zone)].section_label,
                section_areas.get(assignments[(member_type, zone)].section_label, 0.0),
            )
            for zone in ZONE_ORDER
            if (member_type, zone) in assignments
        ]
        for lower, upper in zip(sizes, sizes[1:]):
            if upper[2] > lower[2]:
                warnings.append(
                    f"{member_type} area increases upward from {lower[0]} "
                    f"({lower[1]}, {lower[2]:.6g} m^2) to {upper[0]} "
                    f"({upper[1]}, {upper[2]:.6g} m^2)"
                )

    assignment_status = STATUS_INTEGRITY if not errors else STATUS_UNVERIFIED
    fieldnames = _ensure_columns(fieldnames, AUDIT_COLUMNS)
    for row in rows:
        row["Status"] = STATUS_TRIAL
        row["source"] = _value(row, "source") or _value(row, "Source")
        row["source_edition"] = _value(row, "source_edition") or "Not applicable; trial assignment"
        row["status"] = assignment_status
        row["checked_on"] = CHECKED_ON
        row["notes"] = TRIAL_NOTE
    if write_changes:
        _write_rows(ASSIGNMENTS_PATH, fieldnames, rows)

    return {
        "rows": rows,
        "fieldnames": fieldnames,
        "status": assignment_status,
        "status_before_by_key": status_before_by_key,
        "errors": errors,
        "warnings": warnings,
        "member_counts": dict(sorted(counts_by_type.items())),
        "assignment_counts": counts_by_assignment,
        "member_count": len(model.members),
    }


def _reference_readme() -> str:
    return (
        "# Reference documents needed for source verification\n\n"
        "The AISC Shapes Database workbook is accepted at "
        "`data/reference/aisc_shapes_database.xlsx` or, if supplied there, "
        "under `data/sections/`. The current comparison records its exact "
        "path, sheet, version, edition date, and per-property differences in "
        "`docs/section_comparison.csv`.\n\n"
        "The supplied ANSI/AISC 360-22 PDF verifies the A992 minimum yield "
        "stress stated in its Commentary. The supplied AISC Engineering Journal "
        "paper `aisc-a992-material-properties.pdf` states that ASTM A992's "
        "minimum ultimate tensile strength is 65 ksi (448 MPa) on printed "
        "page 2 (PDF page 1). The CSV records this paper as the Fu source; it "
        "is an AISC journal article, not the ASTM specification itself. The "
        "stored 450 MPa value is retained as the A992M metric value.\n"
    )


def _status_counts(rows: Sequence[Dict[str, str]], key: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in rows:
        value = _value(row, key) or STATUS_UNVERIFIED
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _markdown(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _write_verification_log(report: Dict[str, object]) -> None:
    materials = report["materials"]
    sections = report["sections"]
    assignments = report["assignments"]
    lines = [
        "# Input verification log",
        "",
        f"Date: {CHECKED_ON}",
        "",
        "## Files checked or changed",
        "",
        "- `data/materials/materials.csv`",
        "- `data/sections/sections.csv`",
        "- `data/member_type_assignments.csv`",
        "- `data/petronas/nodes.csv`",
        "- `data/petronas/member_incidences.csv`",
        "- `properties/libraries.py`",
        "- `properties/type_table.py`",
        "- `core/checks.py`",
        "- `verify_inputs.py`",
        "- `tests/test_input_verification.py`",
        "- `tests/test_type_table.py`",
        "- `tests/test_property_libraries.py`",
        "- `tests/test_checks.py`",
        "- `requirements.txt`",
        "- `data/reference/README.md`",
        "- `data/reference/aisc-a992-material-properties.pdf`",
        "- `docs/section_comparison.csv`",
        "",
        "## A992 workbook discrepancy",
        "",
        "RISA workbook lists Fu = 58 ksi for A992. This equals the A36 minimum Fu. AISC Manual Table 2-4 gives 65 ksi. Value used: 65 ksi (450 MPa).",
        "",
        "For this material row, the RISA Fu value is excluded as conflicting; the supplied AISC Engineering Journal paper is the cited source for the 65 ksi minimum. The project keeps the existing 450 MPa A992M metric value.",
        "",
        "## Item-by-item status",
        "",
        "| Item | Status before | Status after | Evidence | Still needed from me |",
        "|---|---|---|---|---|",
    ]

    material_rows = materials["rows"]
    mat = material_rows[0]
    material_evidence = (
        f"G formula difference {materials['g_difference_pct']:.4f}% "
        f"(limit 1%); unit-weight difference "
        f"{materials['unit_weight_difference_pct']:.4f}% (limit 1%); "
        f"Fy/Fu={materials['Fy_Fu_ratio']:.4f} (limit 0.85)."
    )
    lines.append(
        "| A992 row data integrity | "
        f"{_markdown(materials['status_before'])} | "
        f"{_markdown(materials['status_after'])} | "
        f"{_markdown(material_evidence)} | None |"
    )
    risa = materials["risa_source"]
    risa_comparison = ", ".join(
        f"{key} {difference:.4f}%"
        for key, difference in risa["differences_pct"].items()
    )
    lines.append(
        "| A992 material source status | "
        f"{_markdown(materials['source_status_before'])} | "
        f"{_markdown(materials['source_status_after'])} | "
        f"RISA_Materials_Library.xlsx, All Materials sheet, A992 row "
        f"{risa['row_number']}; converted property differences from RISA "
        f"(1% tolerance): {_markdown(risa_comparison)}; RISA Fu "
        f"{risa['Fu_MPa']:.3f} MPa excluded due to conflict "
        f"({risa['Fu_difference_pct']:.2f}% from retained Fu); AISC journal "
        "source supports minimum Fu 65 ksi (448 MPa) | "
        "450 MPa retained as the A992M metric value; exact metric figure is "
        "not separately stated by the cited journal |"
    )
    lines.append(
        f"| A992 Fy | UNVERIFIED | {_markdown(mat['Fy_status'])} | "
        f"{_markdown(mat['Fy_source'])}; PDF page 422 text confirms "
        "50 ksi (345 MPa) | None; recorded in Fy_source |"
    )
    lines.append(
        f"| A992 Fu | UNVERIFIED | {_markdown(mat['Fu_status'])} | "
        f"{_markdown(mat['Fu_source'])} | "
        f"{'No additional source needed for the A992 65 ksi minimum Fu cited here.' if materials['Fu_source_verified'] else 'Need an authoritative source explicitly stating A992 minimum Fu.'} |"
    )

    for label, check in sorted(sections["row_checks"].items()):
        source_row = next(row for row in sections["rows"] if _value(row, "Label") == label)
        comparison_row = next(
            (
                item
                for item in sections["comparison_summary"]["rows"]
                if item["section_label"] == label
            ),
            None,
        ) if sections["comparison_summary"] else None
        comparison_evidence = (
            f"{comparison_row['notes']} max difference "
            f"{comparison_row['maximum_difference_pct']}%"
            if comparison_row
            else "AISC workbook absent; source comparison not performed"
        )
        lines.append(
            f"| Section {label} source | "
            f"{_markdown(check['source_status_before'])} | "
            f"{_markdown(_value(source_row, 'Status'))} | "
            f"{_markdown(comparison_evidence)} | "
            f"{'None; source checked against ' + _markdown(sections['comparison_summary']['source_edition']) if comparison_row and comparison_row['status'] == STATUS_SOURCE else 'Resolve mismatched source fields'} |"
        )

    for row in assignments["rows"]:
        key = (_value(row, "MemberType"), _value(row, "FloorZone"))
        before = assignments["status_before_by_key"].get(key, STATUS_UNVERIFIED)
        member_count = assignments["assignment_counts"].get(key, 0)
        lines.append(
            f"| Assignment {key[0]}/{key[1]} -> {_value(row, 'SectionLabel')} + "
            f"{_value(row, 'MaterialLabel')} | {_markdown(before)} | "
            f"{assignments['status']}; {STATUS_TRIAL} | "
            f"section/material labels exist; {member_count} model members mapped; "
            "release rules and zone coverage checked | "
            f"{TRIAL_NOTE} |"
        )

    lines.extend(
        [
            "",
            "## Results",
            "",
            f"- Section reference workbook: "
            f"{_markdown(sections['reference_workbook']) if sections['reference_workbook'] else 'not present'}.",
            (
                f"- AISC Shapes Database comparison: "
                f"{sections['comparison_summary']['matched_count']} matched, "
                f"{sections['comparison_summary']['unmatched_count']} unmatched "
                f"at the 0.5% threshold; see `docs/section_comparison.csv`."
                if sections["comparison_summary"]
                else "- AISC Shapes Database comparison was not performed; workbook absent."
            ),
            f"- Petronas model members checked: {assignments['member_count']:,}.",
            "- Member counts by type:",
        ]
    )
    for member_type, count in assignments["member_counts"].items():
        lines.append(f"  - {member_type}: {count:,}")
    lines.extend(
        [
            f"- Assignment sizing warnings: {len(assignments['warnings'])}.",
            f"- Material-integrity errors: {len(materials['errors'])}.",
            f"- Section-integrity errors: {len(sections['errors'])}.",
            f"- Assignment-integrity errors: {len(assignments['errors'])}.",
            "",
            "## Remaining documents / decisions needed",
            "",
            (
                "- Fu was source-checked against the supplied AISC Engineering Journal paper; the ASTM specification itself was not supplied."
                if materials["Fu_source_verified"]
                else "- Provide an authoritative source explicitly stating A992 minimum Fu; AISC 360-22 does not give the tensile strength."
            ),
            (
                "- No AISC Shapes Database workbook is currently available; provide it to run the section source comparison."
                if not sections["reference_workbook_exists"]
                else "- AISC Shapes Database source comparison was performed using the workbook listed above."
            ),
            "- Member assignments remain trial input values and are not checked for member demand, buckling, drift, or serviceability.",
            "",
        ]
    )
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("\n".join(lines), encoding="utf-8")


def verify_inputs(update_files: bool = False) -> Dict[str, object]:
    """Run checks from Steps 1-3; optionally write statuses and the audit log."""
    if not REFERENCE_DIR.exists() and update_files:
        REFERENCE_DIR.mkdir(parents=True)
    if update_files and not REFERENCE_README.exists():
        REFERENCE_README.write_text(_reference_readme(), encoding="utf-8")

    materials = _check_materials(update_files)
    sections = _check_sections(update_files)
    assignments = _check_assignments(update_files)
    report: Dict[str, object] = {
        "materials": materials,
        "sections": sections,
        "assignments": assignments,
        "errors": (
            materials["errors"] + sections["errors"] + assignments["errors"]
        ),
    }
    if update_files:
        _write_verification_log(report)
    return report


def print_summary(report: Dict[str, object]) -> None:
    """Print status counts and any mismatches without hiding failures."""
    print("Input verification status counts:")
    for name, result in (
        ("materials.csv", report["materials"]),
        ("sections.csv", report["sections"]),
        ("member_type_assignments.csv", report["assignments"]),
    ):
        rows = result["rows"]
        print(
            f"  {name}: integrity status={_status_counts(rows, 'status')}; "
            f"source/design status={_status_counts(rows, 'Status')}"
        )
        if name == "materials.csv":
            print(
                f"    Fy_status={_status_counts(rows, 'Fy_status')}; "
                f"Fu_status={_status_counts(rows, 'Fu_status')}"
            )
        if name == "member_type_assignments.csv":
            print(f"    design status={_status_counts(rows, 'Status')}")
    print("Member counts by type:")
    for member_type, count in report["assignments"]["member_counts"].items():
        print(f"  {member_type}: {count:,}")
    print("Warnings:")
    all_warnings = report["assignments"]["warnings"]
    if all_warnings:
        for warning in all_warnings:
            print(f"  WARNING: {warning}")
    else:
        print("  None")
    print("Errors:")
    if report["errors"]:
        for error in report["errors"]:
            print(f"  ERROR: {error}")
    else:
        print("  None")
    print("Documents still needed:")
    if not report["materials"]["aisc_specification_present"]:
        print("  - AISC 360-22 PDF, needed to verify the A992 minimum yield stress")
    if not report["materials"]["Fu_source_verified"]:
        print(
            "  - Applicable ASTM A992/A992M specification or another "
            "authoritative source stating A992 Fu"
        )
    if not report["sections"]["reference_workbook_exists"]:
        print("  - AISC Shapes Database: data/reference/aisc_shapes_database.xlsx")
    elif report["sections"]["comparison_summary"]:
        comparison = report["sections"]["comparison_summary"]
        print(
            f"AISC section comparison: {comparison['matched_count']} matched, "
            f"{comparison['unmatched_count']} unmatched; "
            f"source edition {comparison['source_edition']}"
        )
    print(
        "  - Structural validation of trial member sizes for demand, buckling, "
        "drift, and serviceability"
    )


if __name__ == "__main__":
    result = verify_inputs(update_files=True)
    print_summary(result)
    if result["errors"]:
        raise SystemExit(1)
