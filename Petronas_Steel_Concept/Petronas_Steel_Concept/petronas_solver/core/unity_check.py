"""AISC 360-22 LRFD W-shape member strength screening.

The checks use verified load combinations and explicit member buckling inputs.
They are not a substitute for the AISC Chapter C second-order analysis or a
connection design.
"""

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

from petronas_solver.core.model import StructuralModel
from petronas_solver.core.results import MemberForceRecovery, member_end_forces
from petronas_solver.loads.combinations import CombinedResult
from petronas_solver.properties.libraries import (
    MaterialProperties,
    SectionProperties,
    load_material,
    load_section,
)
from petronas_solver.properties.type_table import (
    TypeTableError,
    assignment_for_member,
    load_type_assignments,
)


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_ASSIGNMENT_FILE = _PROJECT_ROOT / "data" / "member_type_assignments.csv"
_DEFAULT_DESIGN_INPUT_HEADERS = (
    "MemberID",
    "Kx",
    "Ky",
    "Kz",
    "Lb_m",
    "Ae_m2",
)
_DESIGN_INPUT_TEMPLATE_HEADERS = (
    "MemberID",
    "MemberType",
    "SectionLabel",
    "Length_m",
    "Kx",
    "Ky",
    "Kz",
    "Lb_m",
    "Ae_m2",
    "Status",
    "Source",
)
_LRFD_PHI_COMPRESSION = 0.90
_LRFD_PHI_TENSION_YIELDING = 0.90
_LRFD_PHI_TENSION_RUPTURE = 0.75
_LRFD_PHI_FLEXURE = 0.90
_LRFD_PHI_SHEAR = 1.00


class UnityCheckError(ValueError):
    """Raised when design-input data is malformed or cannot be evaluated."""


@dataclass(frozen=True)
class MemberDesignInput:
    """Required AISC effective-length and tension net-area inputs for one member."""

    Kx: Optional[float]
    Ky: Optional[float]
    Kz: Optional[float]
    Lb_m: Optional[float]
    Ae_m2: Optional[float] = None
    status: str = "UNVERIFIED"
    source: str = ""

    def __post_init__(self) -> None:
        for name in ("Kx", "Ky", "Kz", "Lb_m", "Ae_m2"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not math.isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(f"{name} must be a positive finite value or None")
        if self.status not in {"VERIFIED", "UNVERIFIED"}:
            raise ValueError("design-input status must be VERIFIED or UNVERIFIED")
        if self.status == "VERIFIED" and not self.source.strip():
            raise ValueError("verified design inputs require a source citation")


@dataclass(frozen=True)
class MemberUnityResult:
    """Governing member result and the component checks used to obtain it."""

    member_id: int
    status: str
    governing_combination: str = ""
    unity_ratio: Optional[float] = None
    governing_station_m: Optional[float] = None
    axial_ratio: Optional[float] = None
    major_flexure_ratio: Optional[float] = None
    minor_flexure_ratio: Optional[float] = None
    shear_ratio: Optional[float] = None
    reasons: Tuple[str, ...] = ()
    calculation: Tuple[str, ...] = ()


@dataclass(frozen=True)
class UnityCheckReport:
    """A complete member result set plus scope and validity warnings."""

    code: str
    format: str
    results: Mapping[int, MemberUnityResult]
    warnings: Tuple[str, ...]


@dataclass(frozen=True)
class _AISCSectionProperties:
    Zx_m3: float
    Sx_m3: float
    rx_m: float
    ry_m: float
    Cw_m6: float
    rts_m: float
    ho_m: float
    Zy_m3: float
    Sy_m3: float
    kdes_m: float


def _read_optional_number(value: str, column: str, member_id: int) -> Optional[float]:
    text = value.strip()
    if not text:
        return None
    try:
        result = float(text)
    except ValueError as error:
        raise UnityCheckError(
            f"member {member_id}: {column} must be a positive finite number"
        ) from error
    if not math.isfinite(result) or result <= 0.0:
        raise UnityCheckError(
            f"member {member_id}: {column} must be a positive finite number"
        )
    return result


def load_member_design_inputs(path: str | Path) -> Dict[int, MemberDesignInput]:
    """Load per-member AISC input values from the exported design CSV."""
    source_path = Path(path)
    try:
        source = source_path.open("r", newline="", encoding="utf-8-sig")
    except OSError as error:
        raise OSError(f"Cannot open design-input CSV '{source_path}': {error}") from error
    with source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not set(_DEFAULT_DESIGN_INPUT_HEADERS).issubset(
            reader.fieldnames
        ):
            missing = set(_DEFAULT_DESIGN_INPUT_HEADERS) - set(reader.fieldnames or ())
            raise UnityCheckError(
                f"{source_path}: missing design-input column(s) {sorted(missing)}"
            )
        inputs: Dict[int, MemberDesignInput] = {}
        for line_number, row in enumerate(reader, start=2):
            raw_id = (row.get("MemberID") or "").strip()
            if not raw_id:
                continue
            try:
                member_id = int(raw_id)
            except ValueError as error:
                raise UnityCheckError(
                    f"{source_path}:{line_number}: MemberID must be a positive integer"
                ) from error
            if member_id <= 0:
                raise UnityCheckError(
                    f"{source_path}:{line_number}: MemberID must be a positive integer"
                )
            if member_id in inputs:
                raise UnityCheckError(
                    f"{source_path}:{line_number}: duplicate MemberID {member_id}"
                )
            status = (row.get("Status") or "UNVERIFIED").strip().upper()
            source_citation = (row.get("Source") or "").strip()
            if status not in {"VERIFIED", "UNVERIFIED"}:
                raise UnityCheckError(
                    f"{source_path}:{line_number}: Status must be VERIFIED "
                    "or UNVERIFIED"
                )
            if status == "VERIFIED" and not source_citation:
                raise UnityCheckError(
                    f"{source_path}:{line_number}: VERIFIED design inputs "
                    "require a source citation"
                )
            inputs[member_id] = MemberDesignInput(
                Kx=_read_optional_number(row.get("Kx", ""), "Kx", member_id),
                Ky=_read_optional_number(row.get("Ky", ""), "Ky", member_id),
                Kz=_read_optional_number(row.get("Kz", ""), "Kz", member_id),
                Lb_m=_read_optional_number(row.get("Lb_m", ""), "Lb_m", member_id),
                Ae_m2=_read_optional_number(row.get("Ae_m2", ""), "Ae_m2", member_id),
                status=status,
                source=source_citation,
            )
    return inputs


def write_member_design_input_template(
    model: StructuralModel,
    path: str | Path,
) -> Path:
    """Write a blank, member-keyed template without inventing K or bracing data."""
    destination = Path(path)
    try:
        with destination.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(_DESIGN_INPUT_TEMPLATE_HEADERS)
            for member_id in sorted(model.members):
                member = model.members[member_id]
                start = model.nodes[member.start]
                end = model.nodes[member.end]
                length_m = math.dist(
                    (start.x, start.y, start.z),
                    (end.x, end.y, end.z),
                )
                writer.writerow(
                    (
                        member_id,
                        member.member_type,
                        member.section_label or "",
                        f"{length_m:.9g}",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "UNVERIFIED",
                        "",
                    )
                )
    except OSError as error:
        raise OSError(
            f"Cannot write design-input template '{destination}': {error}"
        ) from error
    return destination


def _required_section_properties(
    section: SectionProperties,
) -> _AISCSectionProperties:
    def require(value: Optional[float], name: str) -> float:
        if value is None:
            raise UnityCheckError(
                f"section {section.label}: missing AISC design property {name}"
            )
        return value

    return _AISCSectionProperties(
        Zx_m3=require(section.Zx_m3, "Zx_m3"),
        Sx_m3=require(section.Sx_m3, "Sx_m3"),
        rx_m=require(section.rx_m, "rx_m"),
        ry_m=require(section.ry_m, "ry_m"),
        Cw_m6=require(section.Cw_m6, "Cw_m6"),
        rts_m=require(section.rts_m, "rts_m"),
        ho_m=require(section.ho_m, "ho_m"),
        Zy_m3=require(section.Zy_m3, "Zy_m3"),
        Sy_m3=require(section.Sy_m3, "Sy_m3"),
        kdes_m=require(section.kdes_m, "kdes_m"),
    )


def _compression_strength(
    material: MaterialProperties,
    section: SectionProperties,
    length_m: float,
    design: MemberDesignInput,
) -> Tuple[float, Tuple[str, ...]]:
    properties = _required_section_properties(section)
    if design.Kx is None or design.Ky is None or design.Kz is None:
        raise UnityCheckError("Kx, Ky, and Kz are required for compression buckling")
    E = material.E_pa
    Fy = material.Fy_pa
    lam_f = section.flange_width_m / (2.0 * section.flange_thickness_m)
    lam_w = (section.depth_m - 2.0 * properties.kdes_m) / section.web_thickness_m
    slender_flange_limit = 0.56 * math.sqrt(E / Fy)
    slender_web_limit = 1.49 * math.sqrt(E / Fy)
    if lam_f > slender_flange_limit or lam_w > slender_web_limit:
        raise UnityCheckError(
            "slender compression elements require AISC E7 effective-area checks"
        )

    effective_x = design.Kx * length_m
    effective_y = design.Ky * length_m
    effective_z = design.Kz * length_m
    Fe_x = math.pi**2 * E / (effective_x / properties.rx_m) ** 2
    Fe_y = math.pi**2 * E / (effective_y / properties.ry_m) ** 2
    denominator = section.Iy_m4 + section.Iz_m4
    Fe_z = (
        math.pi**2 * E * properties.Cw_m6 / effective_z**2
        + material.G_pa * section.J_m4
    ) / denominator
    Fe = min(Fe_x, Fe_y, Fe_z)
    ratio = Fy / Fe
    Fn = 0.658**ratio * Fy if ratio <= 2.25 else 0.877 * Fe
    nominal = Fn * section.A_m2
    return _LRFD_PHI_COMPRESSION * nominal, (
        f"AISC E3/E4: Fe,x={Fe_x:.6g} Pa; Fe,y={Fe_y:.6g} Pa; "
        f"Fe,torsion={Fe_z:.6g} Pa; governing Fn={Fn:.6g} Pa",
        f"phi_c Pn={_LRFD_PHI_COMPRESSION:.2f} x {nominal:.6g} N",
    )


def _major_flexural_strength(
    material: MaterialProperties,
    section: SectionProperties,
    Lb_m: float,
    cb: float,
) -> Tuple[float, Tuple[str, ...]]:
    properties = _required_section_properties(section)
    E = material.E_pa
    Fy = material.Fy_pa
    bf = section.flange_width_m
    tf = section.flange_thickness_m
    tw = section.web_thickness_m
    h = section.depth_m - 2.0 * properties.kdes_m
    lambda_f = bf / (2.0 * tf)
    lambda_w = h / tw
    root = math.sqrt(E / Fy)
    lambda_pf = 0.38 * root
    lambda_rf = 1.0 * root
    lambda_pw = 3.76 * root
    if lambda_w > lambda_pw:
        raise UnityCheckError(
            "noncompact/slender web requires AISC F3/F5 flexural checks"
        )

    Mp = Fy * properties.Zx_m3
    Lp = 1.76 * properties.ry_m * root
    term = section.J_m4 / (properties.Sx_m3 * properties.ho_m)
    Lr = (
        1.95
        * properties.rts_m
        * E
        / (0.7 * Fy)
        * math.sqrt(term + math.sqrt(term**2 + 6.76 * (0.7 * Fy / E) ** 2))
    )
    if Lb_m <= Lp:
        Mn_ltb = Mp
        ltb_text = "Lb <= Lp: lateral-torsional buckling does not reduce Mp"
    elif Lb_m <= Lr:
        Mn_ltb = cb * (
            Mp - (Mp - 0.7 * Fy * properties.Sx_m3) * (Lb_m - Lp) / (Lr - Lp)
        )
        Mn_ltb = min(Mp, Mn_ltb)
        ltb_text = f"AISC F2 inelastic LTB: Lp={Lp:.6g} m; Lr={Lr:.6g} m; Cb={cb:.6g}"
    else:
        Fcr = (
            cb
            * math.pi**2
            * E
            / (Lb_m / properties.rts_m) ** 2
            * math.sqrt(
                1.0
                + 0.078
                * section.J_m4
                / (properties.Sx_m3 * properties.ho_m)
                * (Lb_m / properties.rts_m) ** 2
            )
        )
        Mn_ltb = min(Mp, Fcr * properties.Sx_m3)
        ltb_text = f"AISC F2 elastic LTB: Lp={Lp:.6g} m; Lr={Lr:.6g} m; Cb={cb:.6g}"

    if lambda_f <= lambda_pf:
        Mn_flb = Mp
        flb_text = "compact flange: flange local buckling does not reduce Mp"
    elif lambda_f <= lambda_rf:
        Mn_flb = Mp - (Mp - 0.7 * Fy * properties.Sx_m3) * (
            (lambda_f - lambda_pf) / (lambda_rf - lambda_pf)
        )
        flb_text = "AISC F3 noncompact-flange local buckling"
    else:
        kc = min(0.76, max(0.35, 4.0 / math.sqrt(lambda_w)))
        Mn_flb = min(Mp, 0.9 * E * kc * properties.Sx_m3 / lambda_f**2)
        flb_text = "AISC F3 slender-flange local buckling"
    nominal = min(Mp, Mn_ltb, Mn_flb)
    return _LRFD_PHI_FLEXURE * nominal, (
        f"AISC F2/F3: Mp={Mp:.6g} N*m; {ltb_text}",
        f"{flb_text}; phi_b Mn={_LRFD_PHI_FLEXURE:.2f} x {nominal:.6g} N*m",
    )


def _minor_flexural_strength(
    material: MaterialProperties,
    section: SectionProperties,
) -> Tuple[float, Tuple[str, ...]]:
    properties = _required_section_properties(section)
    E = material.E_pa
    Fy = material.Fy_pa
    lambda_f = section.flange_width_m / (2.0 * section.flange_thickness_m)
    root = math.sqrt(E / Fy)
    lambda_pf = 0.38 * root
    lambda_rf = 1.0 * root
    Mp = Fy * properties.Zy_m3
    if lambda_f <= lambda_pf:
        Mn = min(Mp, 1.6 * Fy * properties.Sy_m3)
        explanation = "AISC F6-1 compact flange yielding"
    elif lambda_f <= lambda_rf:
        Mn = min(
            1.6 * Fy * properties.Sy_m3,
            Mp - (Mp - 0.7 * Fy * properties.Sy_m3)
            * (lambda_f - lambda_pf)
            / (lambda_rf - lambda_pf),
        )
        explanation = "AISC F6-2 noncompact-flange local buckling"
    else:
        Mn = min(Mp, 0.7 * E * properties.Sy_m3 / lambda_f**2)
        explanation = "AISC F6-3/F6-4 slender-flange local buckling"
    return _LRFD_PHI_FLEXURE * Mn, (
        f"{explanation}: phi_b Mn={_LRFD_PHI_FLEXURE:.2f} x {Mn:.6g} N*m",
    )


def _shear_strength(
    material: MaterialProperties,
    section: SectionProperties,
) -> Tuple[float, str]:
    E = material.E_pa
    Fy = material.Fy_pa
    if section.kdes_m is None:
        raise UnityCheckError(
            f"section {section.label}: missing AISC design property kdes_m"
        )
    h = section.depth_m - 2.0 * section.kdes_m
    h_tw = h / section.web_thickness_m
    Cv1_limit = 2.24 * math.sqrt(E / Fy)
    if h_tw <= Cv1_limit:
        Cv1 = 1.0
    else:
        kv = 5.34
        lambda_limit = 1.10 * math.sqrt(kv * E / Fy)
        Cv1 = (
            1.0
            if h_tw <= lambda_limit
            else 1.10 * math.sqrt(kv * E / Fy) / h_tw
        )
    Aw = section.depth_m * section.web_thickness_m
    nominal = 0.6 * Fy * Aw * Cv1
    return _LRFD_PHI_SHEAR * nominal, (
        f"AISC G2: Aw=d*tw={Aw:.6g} m2; Cv1={Cv1:.6g}; "
        f"phi_v Vn={_LRFD_PHI_SHEAR:.2f} x {nominal:.6g} N"
    )


def _moment_quarters(recovery: MemberForceRecovery, member_id: int) -> Tuple[float, ...]:
    stations = recovery.stations[member_id]
    result = []
    for ratio in (0.0, 0.25, 0.5, 0.75, 1.0):
        station = min(stations, key=lambda value: abs(value.position_ratio - ratio))
        result.append(abs(station.moment_y_n_m))
    return tuple(result)


def _cb(recovery: MemberForceRecovery, member_id: int) -> float:
    m0, ma, mb, mc, m1 = _moment_quarters(recovery, member_id)
    mmax = max(m0, ma, mb, mc, m1)
    if mmax <= 0.0:
        return 1.0
    value = 12.5 * mmax / (2.5 * mmax + 3.0 * ma + 4.0 * mb + 3.0 * mc)
    return max(1.0, value)


def _incomplete(member_id: int, *reasons: str) -> MemberUnityResult:
    return MemberUnityResult(
        member_id=member_id,
        status="INCOMPLETE",
        reasons=tuple(reason for reason in reasons if reason),
    )


def run_aisc_unity_checks(
    model: StructuralModel,
    results: Mapping[str, object],
    design_inputs: Mapping[int, MemberDesignInput],
    *,
    assignment_path: Optional[str | Path] = None,
    stations: int = 5,
) -> UnityCheckReport:
    """Evaluate supported AISC 360-22 LRFD W-shape checks.

    Only verified LRFD combinations are evaluated. Unsupported load effects,
    missing design inputs, provisional assignments, and stale analyses are
    reported as incomplete; they are never converted into passing ratios.
    """
    if type(stations) is not int or stations < 5 or (stations - 1) % 4:
        raise ValueError(
            "stations must include exact quarter points (5, 9, 13, ...)"
        )
    warnings = [
        "Screening only: the analysis engine is linear-elastic and first-order; "
        "AISC Chapter C second-order analysis and stability requirements are not certified.",
        "Member checks do not include connection design, fatigue, fire, seismic "
        "detailing, or torsional strength under AISC H3.",
        "Applied basic-load vectors are treated as supplied; their source and "
        "verification status are not retained with the analysis results.",
    ]
    if model.results_stale:
        return UnityCheckReport(
            code="AISC 360-22",
            format="LRFD",
            results={
                member_id: _incomplete(member_id, "Analysis results are stale.")
                for member_id in sorted(model.members)
            },
            warnings=tuple(warnings),
        )
    verified_combinations = {
        name: value
        for name, value in results.items()
        if isinstance(value, CombinedResult)
        and value.definition.category == "LRFD"
        and value.definition.status == "VERIFIED"
        and bool(value.definition.source.strip())
        and all(term.factor is not None for term in value.definition.factors.values())
    }
    if not verified_combinations:
        return UnityCheckReport(
            code="AISC 360-22",
            format="LRFD",
            results={
                member_id: _incomplete(
                    member_id,
                    "No verified, factored LRFD load combinations are available.",
                )
                for member_id in sorted(model.members)
            },
            warnings=tuple(warnings),
        )

    assignments = load_type_assignments(assignment_path or _DEFAULT_ASSIGNMENT_FILE)
    recoveries: Dict[str, MemberForceRecovery] = {
        name: member_end_forces(
            model,
            value.displacements,
            stations=stations,
        )
        for name, value in verified_combinations.items()
    }
    material_cache: Dict[str, MaterialProperties] = {}
    section_cache: Dict[str, SectionProperties] = {}
    member_results: Dict[int, MemberUnityResult] = {}

    for member_id, member in sorted(model.members.items()):
        reasons = []
        design = design_inputs.get(member_id)
        try:
            assignment = assignment_for_member(model, member, assignments)
        except TypeTableError as error:
            member_results[member_id] = _incomplete(member_id, str(error))
            continue
        if assignment.status not in {"VERIFIED", "VERIFIED - source"}:
            reasons.append(
                f"Member assignment is {assignment.status}; verify the section/type mapping."
            )
        if not assignment.source.strip():
            reasons.append("Member assignment has no source citation.")
        if not member.section_label or not member.material_label:
            reasons.append("Section and material assignments are required.")
        if member.section_label and member.section_label not in section_cache:
            section_cache[member.section_label] = load_section(member.section_label)
        if member.material_label and member.material_label not in material_cache:
            material_cache[member.material_label] = load_material(member.material_label)
        section = section_cache.get(member.section_label or "")
        material = material_cache.get(member.material_label or "")
        if section is not None and section.status not in {"VERIFIED", "VERIFIED - source"}:
            reasons.append(f"Section properties are marked {section.status}.")
        if (
            section is not None
            and section.integrity_status != "VERIFIED - data integrity"
        ):
            reasons.append(
                f"Section integrity is marked {section.integrity_status}."
            )
        if material is not None and material.status not in {
            "VERIFIED",
            "VERIFIED - source",
        }:
            reasons.append(f"Material properties are marked {material.status}.")
        if (
            material is not None
            and material.integrity_status != "VERIFIED - data integrity"
        ):
            reasons.append(
                f"Material integrity is marked {material.integrity_status}."
            )
        if material is not None and material.Fy_status not in {
            "VERIFIED",
            "VERIFIED - source",
        }:
            reasons.append(f"Material Fy is marked {material.Fy_status}.")
        if material is not None and material.Fu_status not in {
            "VERIFIED",
            "VERIFIED - source",
        }:
            reasons.append(f"Material Fu is marked {material.Fu_status}.")
        if reasons:
            member_results[member_id] = _incomplete(member_id, *reasons)
            continue
        if design is None or any(
            value is None for value in (design.Kx, design.Ky, design.Kz, design.Lb_m)
        ):
            member_results[member_id] = _incomplete(
                member_id,
                "Explicit Kx, Ky, Kz, and Lb_m inputs are required.",
            )
            continue
        if design.status != "VERIFIED":
            member_results[member_id] = _incomplete(
                member_id,
                "Member design inputs are UNVERIFIED; provide a reviewed source "
                "for Kx, Ky, Kz, Lb_m, and Ae_m2 when used.",
            )
            continue
        assert (
            design.Kx is not None
            and design.Ky is not None
            and design.Kz is not None
            and design.Lb_m is not None
        )
        assert section is not None and material is not None
        if not member.section_label.startswith("W"):
            member_results[member_id] = _incomplete(
                member_id,
                "Only doubly symmetric AISC W-shapes are currently supported.",
            )
            continue
        start = model.nodes[member.start]
        end = model.nodes[member.end]
        length_m = math.dist((start.x, start.y, start.z), (end.x, end.y, end.z))
        if design.Lb_m > length_m + 1e-9:
            member_results[member_id] = _incomplete(
                member_id,
                "Lb_m cannot exceed the physical member length.",
            )
            continue
        try:
            compression_capacity, compression_calc = _compression_strength(
                material, section, length_m, design
            )
            minor_capacity, minor_calc = _minor_flexural_strength(material, section)
            shear_capacity, shear_calc = _shear_strength(material, section)
        except UnityCheckError as error:
            member_results[member_id] = _incomplete(member_id, str(error))
            continue
        if design.Ae_m2 is None and any(
            station.axial_n > 0.0
            for recovery in recoveries.values()
            for station in recovery.stations[member_id]
        ):
            member_results[member_id] = _incomplete(
                member_id,
                "Tension demand requires effective net area Ae_m2 for AISC D2 rupture.",
            )
            continue
        if design.Ae_m2 is not None and design.Ae_m2 > section.A_m2:
            member_results[member_id] = _incomplete(
                member_id,
                "Ae_m2 cannot exceed the gross section area.",
            )
            continue

        best: Optional[MemberUnityResult] = None
        unsupported = []
        for combination_id, recovery in recoveries.items():
            major_capacity, major_calc = _major_flexural_strength(
                material,
                section,
                design.Lb_m,
                _cb(recovery, member_id),
            )
            for station in recovery.stations[member_id]:
                if abs(station.torsion_n_m) > 1e-6:
                    unsupported.append(
                        "Nonzero torsion requires AISC H3 torsional-strength checks."
                    )
                if abs(station.shear_y_n) > 1e-6:
                    unsupported.append(
                        "Local-y shear capacity is not included in the W-shape G2 check."
                    )
                compression = max(0.0, -station.axial_n)
                tension = max(0.0, station.axial_n)
                major_moment = abs(station.moment_y_n_m)
                minor_moment = abs(station.moment_z_n_m)
                major_ratio = major_moment / major_capacity
                minor_ratio = minor_moment / minor_capacity
                if compression:
                    axial_ratio = compression / compression_capacity
                    interaction = (
                        axial_ratio + (8.0 / 9.0) * (major_ratio + minor_ratio)
                        if axial_ratio >= 0.2
                        else axial_ratio / 2.0 + major_ratio + minor_ratio
                    )
                    axial_label = "AISC H1-1a/H1-1b compression interaction"
                elif tension:
                    Ae = design.Ae_m2
                    assert Ae is not None
                    tensile_capacity = min(
                        _LRFD_PHI_TENSION_YIELDING * material.Fy_pa * section.A_m2,
                        _LRFD_PHI_TENSION_RUPTURE * material.Fu_pa * Ae,
                    )
                    axial_ratio = tension / tensile_capacity
                    interaction = axial_ratio + major_ratio + minor_ratio
                    axial_label = "AISC D2/H2 tension and flexure interaction"
                else:
                    axial_ratio = 0.0
                    interaction = major_ratio + minor_ratio
                    axial_label = "AISC H1 flexure interaction"
                shear_ratio = abs(station.shear_z_n) / shear_capacity
                ratio = max(interaction, shear_ratio)
                if best is None or ratio > float(best.unity_ratio or 0.0):
                    best = MemberUnityResult(
                        member_id=member_id,
                        status="SCREENING FAIL" if ratio > 1.0 else "SCREENING PASS",
                        governing_combination=combination_id,
                        unity_ratio=ratio,
                        governing_station_m=station.position_m,
                        axial_ratio=axial_ratio,
                        major_flexure_ratio=major_ratio,
                        minor_flexure_ratio=minor_ratio,
                        shear_ratio=shear_ratio,
                        calculation=(
                            axial_label,
                            f"Design input source: {design.source}",
                            *compression_calc,
                            *major_calc,
                            *minor_calc,
                            shear_calc,
                            f"UC={ratio:.6g}; shear ratio={shear_ratio:.6g}",
                        ),
                    )
        if best is None:
            member_results[member_id] = _incomplete(
                member_id,
                "No recoverable member force stations were produced.",
            )
        elif unsupported:
            member_results[member_id] = MemberUnityResult(
                member_id=member_id,
                status="INCOMPLETE",
                governing_combination=best.governing_combination,
                unity_ratio=best.unity_ratio,
                governing_station_m=best.governing_station_m,
                axial_ratio=best.axial_ratio,
                major_flexure_ratio=best.major_flexure_ratio,
                minor_flexure_ratio=best.minor_flexure_ratio,
                shear_ratio=best.shear_ratio,
                reasons=tuple(sorted(set(unsupported))),
                calculation=best.calculation,
            )
        else:
            member_results[member_id] = best

    return UnityCheckReport(
        code="AISC 360-22",
        format="LRFD",
        results=member_results,
        warnings=tuple(warnings),
    )
