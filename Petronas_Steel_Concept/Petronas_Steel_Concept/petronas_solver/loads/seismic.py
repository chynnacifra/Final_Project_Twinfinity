"""NSCP 2015 equivalent-static seismic calculations and source checks."""

from dataclasses import dataclass, field
import math
from typing import Dict, Literal, Mapping, Optional, Tuple, Union

import numpy as np
from numpy.typing import NDArray

from petronas_solver.core.model import StructuralModel
from petronas_solver.core.solver import build_floor_diaphragms
from petronas_solver.loads.cases import (
    GravityLoadCases,
    LoadCase,
    NodalLoad,
    validate_self_weight_assignment,
)


SeismicDirection = Literal["SeismicX", "SeismicY"]
VerificationStatus = Literal["UNVERIFIED", "VERIFIED"]
_FLOOR_HEIGHT_M = 3.0
_DOFS_PER_NODE = 6
_SEISMIC_DIRECTIONS: Tuple[SeismicDirection, ...] = ("SeismicX", "SeismicY")
_FLOORS = tuple(range(1, 89))


class SeismicInputError(ValueError):
    """Raised when seismic inputs or gravity vectors are missing or invalid."""


@dataclass(frozen=True)
class SeismicParameter:
    """One user-provided seismic parameter, unset and UNVERIFIED by default."""

    value: Optional[Union[float, int, str]] = None
    units: Optional[str] = None
    status: VerificationStatus = "UNVERIFIED"
    source: str = ""

    def __post_init__(self) -> None:
        if self.status not in ("UNVERIFIED", "VERIFIED"):
            raise ValueError("seismic parameter status must be UNVERIFIED or VERIFIED")
        if self.status == "VERIFIED" and not self.source.strip():
            raise ValueError("verified seismic parameters require a source citation")
        if isinstance(self.value, (int, float)) and not isinstance(self.value, bool):
            if not math.isfinite(float(self.value)):
                raise ValueError("seismic parameter values must be finite")

    def number(self, name: str, units: str) -> float:
        if self.value is None:
            raise SeismicInputError(f"seismic input {name!r} is unset (UNVERIFIED)")
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
            raise SeismicInputError(f"seismic input {name!r} must be numeric")
        if self.units != units:
            raise SeismicInputError(
                f"seismic input {name!r} must use units {units!r}; "
                f"got {self.units!r}"
            )
        value = float(self.value)
        if not math.isfinite(value):
            raise SeismicInputError(f"seismic input {name!r} must be finite")
        return value

    def text(self, name: str) -> str:
        if self.value is None:
            raise SeismicInputError(f"seismic input {name!r} is unset (UNVERIFIED)")
        if not isinstance(self.value, str) or not self.value.strip():
            raise SeismicInputError(f"seismic input {name!r} must be nonempty text")
        return self.value.strip()


@dataclass(frozen=True)
class SeismicInputs:
    """Equivalent-static inputs; every parameter starts unset/UNVERIFIED.

    Spectral coefficients and base-shear multipliers must be transcribed from
    the project-approved NSCP 2015 procedure. Explicit vertical-distribution
    breakpoints and exponents avoid silently assuming a code interpolation.
    """

    zone_factor: SeismicParameter = field(default_factory=SeismicParameter)
    soil_profile: SeismicParameter = field(default_factory=SeismicParameter)
    near_source_factor_na: SeismicParameter = field(default_factory=SeismicParameter)
    near_source_factor_nv: SeismicParameter = field(default_factory=SeismicParameter)
    importance_factor: SeismicParameter = field(default_factory=SeismicParameter)
    response_modification_factor_r: SeismicParameter = field(default_factory=SeismicParameter)
    overstrength_factor: SeismicParameter = field(default_factory=SeismicParameter)
    period_coefficient_ct: SeismicParameter = field(default_factory=SeismicParameter)
    period_exponent: SeismicParameter = field(default_factory=SeismicParameter)
    period_override_s: SeismicParameter = field(default_factory=SeismicParameter)
    spectral_coefficient_ca: SeismicParameter = field(default_factory=SeismicParameter)
    spectral_coefficient_cv: SeismicParameter = field(default_factory=SeismicParameter)
    period_upper_limit_multiplier: SeismicParameter = field(default_factory=SeismicParameter)
    base_shear_cv_multiplier: SeismicParameter = field(default_factory=SeismicParameter)
    base_shear_max_ca_multiplier: SeismicParameter = field(default_factory=SeismicParameter)
    base_shear_min_ca_multiplier: SeismicParameter = field(default_factory=SeismicParameter)
    base_shear_min_zone_multiplier: SeismicParameter = field(default_factory=SeismicParameter)
    live_load_fraction: SeismicParameter = field(default_factory=SeismicParameter)
    vertical_k_low_period_s: SeismicParameter = field(default_factory=SeismicParameter)
    vertical_k_high_period_s: SeismicParameter = field(default_factory=SeismicParameter)
    vertical_k_low_period_exponent: SeismicParameter = field(default_factory=SeismicParameter)
    vertical_k_high_period_exponent: SeismicParameter = field(default_factory=SeismicParameter)
    equivalent_static_height_limit_m: SeismicParameter = field(default_factory=SeismicParameter)
    eccentricity_m_by_direction_and_floor: Mapping[
        Tuple[SeismicDirection, int], SeismicParameter
    ] = field(default_factory=dict)


@dataclass(frozen=True)
class SeismicFloorWeight:
    """Floor seismic weight derived from supplied gravity-case vectors."""

    floor: int
    height_m: float
    dead_weight_kn: float
    super_dead_weight_kn: float
    live_weight_included_kn: float
    total_weight_kn: float


@dataclass(frozen=True)
class SeismicFloorRow:
    """Per-floor vertical distribution, story shear, and overturning schedule."""

    direction: SeismicDirection
    floor: int
    height_m: float
    floor_weight_kn: float
    vertical_distribution_factor: float
    floor_force_kn: float
    top_force_kn: float
    story_shear_kn: float
    overturning_moment_kn_m: float
    torsional_moment_kn_m: float


@dataclass(frozen=True)
class SeismicLoadCase:
    """One seismic direction with a solver vector and report schedule."""

    load_case: LoadCase
    vector: NDArray[np.float64]
    rows: Tuple[SeismicFloorRow, ...]
    base_shear_kn: float
    top_force_kn: float
    raw_base_shear_coefficient: float
    minimum_base_shear_coefficient: float
    maximum_base_shear_coefficient: float
    selected_base_shear_coefficient: float

    def __post_init__(self) -> None:
        vector = np.asarray(self.vector, dtype=float)
        if vector.ndim != 1 or not np.all(np.isfinite(vector)):
            raise ValueError("seismic vector must be one-dimensional and finite")
        if not math.isfinite(self.base_shear_kn) or self.base_shear_kn < 0.0:
            raise ValueError("seismic base shear must be finite and nonnegative")
        if not math.isfinite(self.top_force_kn) or self.top_force_kn < 0.0:
            raise ValueError("seismic top force must be finite and nonnegative")
        object.__setattr__(self, "vector", vector.copy())

    def table(self) -> str:
        lines = [
            f"{self.load_case.name}: V = {self.base_shear_kn:.6f} kN",
            (
                "Cs raw={:.6g}, min={:.6g}, max={:.6g}, selected={:.6g}; "
                "Ft={:.6f} kN"
            ).format(
                self.raw_base_shear_coefficient,
                self.minimum_base_shear_coefficient,
                self.maximum_base_shear_coefficient,
                self.selected_base_shear_coefficient,
                self.top_force_kn,
            ),
            "Floor | Wfloor (kN) | h (m) | Cvx | Fx (kN) | Ft (kN) | Story shear (kN) | Overturning (kN*m) | Torsion (kN*m)",
            "------+-------------+-------+-----+----------+----------+------------------+--------------------+--------------",
        ]
        for row in self.rows:
            lines.append(
                f"{row.floor} | {row.floor_weight_kn:.6f} | {row.height_m:.3f} | "
                f"{row.vertical_distribution_factor:.7f} | "
                f"{row.floor_force_kn:.6f} | {row.top_force_kn:.6f} | "
                f"{row.story_shear_kn:.6f} | "
                f"{row.overturning_moment_kn_m:.6f} | "
                f"{row.torsional_moment_kn_m:.6f}"
            )
        return "\n".join(lines)

    def store_on_model(self, model: StructuralModel) -> None:
        """Store this case as named nodal loads and mark results stale."""
        expected = _DOFS_PER_NODE * len(model.nodes)
        if self.vector.shape != (expected,):
            raise ValueError(
                f"seismic vector has {self.vector.size} DOFs; model requires {expected}"
            )
        nodal_loads: Dict[int, Tuple[float, ...]] = {}
        for position, node_id in enumerate(sorted(model.nodes)):
            start = _DOFS_PER_NODE * position
            components = self.vector[start : start + _DOFS_PER_NODE]
            if np.any(components != 0.0):
                nodal_loads[node_id] = tuple(float(value) for value in components)
        model.set_load_case(self.load_case.name, nodal_loads)


@dataclass(frozen=True)
class SeismicAnalysis:
    """Equivalent-static cases, floor weights, applicability, and audit status."""

    seismic_x: SeismicLoadCase
    seismic_y: SeismicLoadCase
    floor_weights: Tuple[SeismicFloorWeight, ...]
    approximate_period_s: float
    period_upper_limit_s: float
    design_period_s: float
    vertical_distribution_exponent: float
    equivalent_static_applicable: bool
    applicability_notes: Tuple[str, ...]
    input_status: VerificationStatus
    inputs: SeismicInputs

    def summary_table(self) -> str:
        limitations = "\n".join(f"- {note}" for note in self.applicability_notes)
        weights = [
            "Seismic floor weights from supplied gravity case vectors",
            "Floor | Height (m) | Dead (kN) | Super dead (kN) | Included live (kN) | Total (kN)",
            "------+------------+-----------+-----------------+--------------------+-----------",
        ]
        weights.extend(
            f"{row.floor} | {row.height_m:.3f} | {row.dead_weight_kn:.6f} | "
            f"{row.super_dead_weight_kn:.6f} | {row.live_weight_included_kn:.6f} | "
            f"{row.total_weight_kn:.6f}"
            for row in self.floor_weights
        )
        return (
            f"Equivalent-static applicability: "
            f"{'PASS (input criterion)' if self.equivalent_static_applicable else 'FLAGGED'}\n"
            f"Approximate period Ta={self.approximate_period_s:.6g} s; "
            f"period limit={self.period_upper_limit_s:.6g} s; "
            f"design period T={self.design_period_s:.6g} s; "
            f"vertical exponent k={self.vertical_distribution_exponent:.6g}\n"
            f"Input status: {self.input_status}\n{limitations}\n\n"
            f"{chr(10).join(weights)}\n\n"
            f"{self.seismic_x.table()}\n\n{self.seismic_y.table()}"
        )


def _validate_required_inputs(inputs: SeismicInputs) -> Dict[str, float]:
    numeric = {
        "zone_factor": inputs.zone_factor.number("zone_factor", "dimensionless"),
        "near_source_factor_na": inputs.near_source_factor_na.number(
            "near_source_factor_na", "dimensionless"
        ),
        "near_source_factor_nv": inputs.near_source_factor_nv.number(
            "near_source_factor_nv", "dimensionless"
        ),
        "importance_factor": inputs.importance_factor.number(
            "importance_factor", "dimensionless"
        ),
        "response_modification_factor_r": inputs.response_modification_factor_r.number(
            "response_modification_factor_r", "dimensionless"
        ),
        "overstrength_factor": inputs.overstrength_factor.number(
            "overstrength_factor", "dimensionless"
        ),
        "period_coefficient_ct": inputs.period_coefficient_ct.number(
            "period_coefficient_ct", "s/m^x"
        ),
        "period_exponent": inputs.period_exponent.number(
            "period_exponent", "dimensionless"
        ),
        "spectral_coefficient_ca": inputs.spectral_coefficient_ca.number(
            "spectral_coefficient_ca", "dimensionless"
        ),
        "spectral_coefficient_cv": inputs.spectral_coefficient_cv.number(
            "spectral_coefficient_cv", "s"
        ),
        "period_upper_limit_multiplier": inputs.period_upper_limit_multiplier.number(
            "period_upper_limit_multiplier", "dimensionless"
        ),
        "base_shear_cv_multiplier": inputs.base_shear_cv_multiplier.number(
            "base_shear_cv_multiplier", "dimensionless"
        ),
        "base_shear_max_ca_multiplier": inputs.base_shear_max_ca_multiplier.number(
            "base_shear_max_ca_multiplier", "dimensionless"
        ),
        "base_shear_min_ca_multiplier": inputs.base_shear_min_ca_multiplier.number(
            "base_shear_min_ca_multiplier", "dimensionless"
        ),
        "base_shear_min_zone_multiplier": inputs.base_shear_min_zone_multiplier.number(
            "base_shear_min_zone_multiplier", "dimensionless"
        ),
        "live_load_fraction": inputs.live_load_fraction.number(
            "live_load_fraction", "dimensionless"
        ),
        "vertical_k_low_period_s": inputs.vertical_k_low_period_s.number(
            "vertical_k_low_period_s", "s"
        ),
        "vertical_k_high_period_s": inputs.vertical_k_high_period_s.number(
            "vertical_k_high_period_s", "s"
        ),
        "vertical_k_low_period_exponent": inputs.vertical_k_low_period_exponent.number(
            "vertical_k_low_period_exponent", "dimensionless"
        ),
        "vertical_k_high_period_exponent": inputs.vertical_k_high_period_exponent.number(
            "vertical_k_high_period_exponent", "dimensionless"
        ),
        "equivalent_static_height_limit_m": inputs.equivalent_static_height_limit_m.number(
            "equivalent_static_height_limit_m", "m"
        ),
    }
    inputs.soil_profile.text("soil_profile")
    positive = (
        "zone_factor",
        "near_source_factor_na",
        "near_source_factor_nv",
        "importance_factor",
        "response_modification_factor_r",
        "overstrength_factor",
        "period_coefficient_ct",
        "period_exponent",
        "spectral_coefficient_ca",
        "spectral_coefficient_cv",
        "period_upper_limit_multiplier",
        "base_shear_cv_multiplier",
        "base_shear_max_ca_multiplier",
        "base_shear_min_ca_multiplier",
        "base_shear_min_zone_multiplier",
        "equivalent_static_height_limit_m",
    )
    for key in positive:
        if numeric[key] <= 0.0:
            raise SeismicInputError(f"{key} must be positive")
    if not 0.0 <= numeric["live_load_fraction"] <= 1.0:
        raise SeismicInputError("live_load_fraction must be between zero and one")
    if numeric["vertical_k_high_period_s"] <= numeric["vertical_k_low_period_s"]:
        raise SeismicInputError(
            "vertical k high-period breakpoint must exceed the low-period breakpoint"
        )
    if (
        numeric["vertical_k_low_period_exponent"] < 0.0
        or numeric["vertical_k_high_period_exponent"] < 0.0
    ):
        raise SeismicInputError("vertical k exponents cannot be negative")
    if inputs.period_override_s.value is not None:
        numeric["period_override_s"] = inputs.period_override_s.number(
            "period_override_s", "s"
        )
        if numeric["period_override_s"] <= 0.0:
            raise SeismicInputError("period_override_s must be positive")
    return numeric


def nscp2015_spectral_coefficients(
    zone_factor: float,
    soil_profile: str,
    near_source_factor_na: float,
    near_source_factor_nv: float,
) -> Tuple[float, float]:
    """Return Ca and Cv from NSCP 2015 Tables 208-7 and 208-8."""
    profiles = {
        "SA": (0.16, 0.32, 0.16, 0.32),
        "SB": (0.20, 0.40, 0.20, 0.40),
        "SC": (0.24, 0.40, 0.32, 0.56),
        "SD": (0.28, 0.44, 0.40, 0.64),
        "SE": (0.34, 0.44, 0.64, 0.96),
    }
    if not math.isfinite(zone_factor) or zone_factor not in (0.2, 0.4):
        raise SeismicInputError("NSCP 2015 supports zone factors Z=0.20 or Z=0.40")
    if (
        not math.isfinite(near_source_factor_na)
        or near_source_factor_na <= 0.0
        or not math.isfinite(near_source_factor_nv)
        or near_source_factor_nv <= 0.0
    ):
        raise SeismicInputError("near-source factors Na and Nv must be positive")
    profile = soil_profile.strip().upper()
    if profile == "SF":
        raise SeismicInputError(
            "Soil Profile SF requires site-specific response analysis; "
            "Tables 208-7 and 208-8 do not provide Ca/Cv values."
        )
    if profile not in profiles:
        raise SeismicInputError("soil profile must be SA, SB, SC, SD, SE, or SF")
    ca_zone_2, ca_zone_4, cv_zone_2, cv_zone_4 = profiles[profile]
    if zone_factor == 0.2:
        return ca_zone_2, cv_zone_2
    return ca_zone_4 * near_source_factor_na, cv_zone_4 * near_source_factor_nv


def _gravity_vectors(
    model: StructuralModel,
    gravity_cases: GravityLoadCases,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    if not isinstance(gravity_cases, GravityLoadCases):
        raise TypeError("gravity_cases must be the GravityLoadCases result")
    if (
        gravity_cases.dead.load_case.category != "Dead"
        or gravity_cases.super_dead.load_case.category != "SuperDead"
        or gravity_cases.live.load_case.category != "Live"
    ):
        raise SeismicInputError(
            "gravity cases must be DEAD, SUPER DEAD, and LIVE in their "
            "corresponding categories"
        )
    try:
        self_weight_case_id = validate_self_weight_assignment(
            (
                gravity_cases.dead.load_case,
                gravity_cases.super_dead.load_case,
                gravity_cases.live.load_case,
            )
        )
    except ValueError as error:
        raise SeismicInputError(
            f"gravity cases must assign member self-weight exactly once: {error}"
        ) from error
    if self_weight_case_id != gravity_cases.dead.load_case.id:
        raise SeismicInputError("member self-weight must be included in DEAD")
    expected_size = _DOFS_PER_NODE * len(model.nodes)
    vectors = []
    for label, result in (
        ("DEAD", gravity_cases.dead),
        ("SUPER DEAD", gravity_cases.super_dead),
        ("LIVE", gravity_cases.live),
    ):
        vector = np.asarray(result.vector, dtype=float)
        if vector.shape != (expected_size,) or not np.all(np.isfinite(vector)):
            raise SeismicInputError(
                f"{label} gravity vector must contain {expected_size} finite DOFs"
            )
        vectors.append(vector)
    return vectors[0], vectors[1], vectors[2]


def _floor_weight_rows(
    model: StructuralModel,
    gravity_cases: GravityLoadCases,
    live_fraction: float,
) -> Tuple[SeismicFloorWeight, ...]:
    dead, super_dead, live = _gravity_vectors(model, gravity_cases)
    node_positions = {
        node_id: index for index, node_id in enumerate(sorted(model.nodes))
    }
    dead_by_floor = {floor: 0.0 for floor in _FLOORS}
    super_by_floor = {floor: 0.0 for floor in _FLOORS}
    live_by_floor = {floor: 0.0 for floor in _FLOORS}

    def add_nodal_weights(
        vector: NDArray[np.float64], destination: Dict[int, float]
    ) -> None:
        nodal = vector.reshape((-1, _DOFS_PER_NODE))
        for node_id, position in node_positions.items():
            vertical_load_n = -float(nodal[position, 2])
            if vertical_load_n < -1e-7:
                raise SeismicInputError(
                    f"gravity case has upward vertical force at node {node_id}; "
                    "seismic weight must be nonnegative"
                )
            weight_kn = max(vertical_load_n, 0.0) / 1000.0
            z_m = model.nodes[node_id].z
            if z_m <= _FLOOR_HEIGHT_M:
                destination[1] += weight_kn
            elif z_m >= _FLOORS[-1] * _FLOOR_HEIGHT_M:
                destination[_FLOORS[-1]] += weight_kn
            else:
                lower_floor = int(math.floor(z_m / _FLOOR_HEIGHT_M))
                ratio = (z_m - lower_floor * _FLOOR_HEIGHT_M) / _FLOOR_HEIGHT_M
                destination[lower_floor] += weight_kn * (1.0 - ratio)
                destination[lower_floor + 1] += weight_kn * ratio

    add_nodal_weights(dead, dead_by_floor)
    add_nodal_weights(super_dead, super_by_floor)
    add_nodal_weights(live, live_by_floor)
    rows = []
    for floor in _FLOORS:
        dead_weight = dead_by_floor[floor]
        super_weight = super_by_floor[floor]
        live_weight = live_by_floor[floor] * live_fraction
        total = dead_weight + super_weight + live_weight
        if total < 0.0 or not math.isfinite(total):
            raise SeismicInputError(f"invalid seismic weight at floor {floor}")
        rows.append(
            SeismicFloorWeight(
                floor=floor,
                height_m=floor * _FLOOR_HEIGHT_M,
                dead_weight_kn=dead_weight,
                super_dead_weight_kn=super_weight,
                live_weight_included_kn=live_weight,
                total_weight_kn=total,
            )
        )
    return tuple(rows)


def _required_eccentricities(
    inputs: SeismicInputs,
) -> Dict[Tuple[SeismicDirection, int], float]:
    expected = {
        (direction, floor)
        for direction in _SEISMIC_DIRECTIONS
        for floor in _FLOORS
    }
    missing = expected - set(inputs.eccentricity_m_by_direction_and_floor)
    if missing:
        direction, floor = sorted(missing)[0]
        raise SeismicInputError(
            f"missing eccentricity for {direction} floor {floor}; "
            "supply zero explicitly if no eccentricity is intended"
        )
    if set(inputs.eccentricity_m_by_direction_and_floor) != expected:
        raise SeismicInputError("unexpected seismic eccentricity input key")
    result = {}
    for key, parameter in inputs.eccentricity_m_by_direction_and_floor.items():
        if not isinstance(parameter, SeismicParameter):
            raise SeismicInputError(f"eccentricity {key!r} must be a SeismicParameter")
        result[key] = parameter.number(
            f"eccentricity[{key[0]}, floor {key[1]}]", "m"
        )
    return result


def _vertical_exponent(period_s: float, values: Mapping[str, float]) -> float:
    low_period = values["vertical_k_low_period_s"]
    high_period = values["vertical_k_high_period_s"]
    low_k = values["vertical_k_low_period_exponent"]
    high_k = values["vertical_k_high_period_exponent"]
    if period_s <= low_period:
        return low_k
    if period_s >= high_period:
        return high_k
    ratio = (period_s - low_period) / (high_period - low_period)
    return low_k + ratio * (high_k - low_k)


def calculate_seismic_loads(
    model: StructuralModel,
    gravity_cases: GravityLoadCases,
    inputs: SeismicInputs,
) -> SeismicAnalysis:
    """Build SeismicX/Y equivalent-static cases from actual gravity vectors.

    The user-supplied equations are:

    ``Ta = Ct * hn**x`` and ``T = min(Tuser, Tlimit)`` when a user period is entered
    ``Cs,raw = Ccv * Nv * I / (R * T)``
    ``Cs,max = Cmax * Ca * Na * I / R``
    ``Cs,min = max(Cmin * Ca * Na * I, Czone * Z * Nv * I / R)``
    ``V = max(min(Cs,raw, Cs,max), Cs,min) * W``
    ``Ft = min(0.07 * T * V, 0.25 * V)`` for ``T > 0.7 s``
    ``Cvx = wx * hx**k / sum(wi * hi**k)``.
    ``Fx = (V - Ft) * Cvx`` with ``Ft`` added at the roof.

    The named coefficients and multipliers are required inputs, not embedded
    NSCP values. Real design of a 264 m tower requires dynamic analysis.
    """
    if not isinstance(inputs, SeismicInputs):
        raise TypeError("inputs must be SeismicInputs")
    if not model.nodes:
        raise SeismicInputError("seismic calculation requires a nonempty model")
    values = _validate_required_inputs(inputs)
    floor_weights = _floor_weight_rows(
        model, gravity_cases, values["live_load_fraction"]
    )
    total_weight_kn = sum(row.total_weight_kn for row in floor_weights)
    if total_weight_kn <= 0.0:
        raise SeismicInputError("total seismic weight must be positive")

    roof_height_m = _FLOORS[-1] * _FLOOR_HEIGHT_M
    approximate_period_s = (
        values["period_coefficient_ct"]
        * roof_height_m ** values["period_exponent"]
    )
    period_upper_limit_s = (
        values["period_upper_limit_multiplier"] * approximate_period_s
    )
    design_period_s = min(
        values.get("period_override_s", approximate_period_s),
        period_upper_limit_s,
    )
    if design_period_s <= 0.0 or not math.isfinite(design_period_s):
        raise SeismicInputError("approximate seismic period must be positive and finite")

    raw_coefficient = (
        values["base_shear_cv_multiplier"]
        * values["spectral_coefficient_cv"]
        * values["near_source_factor_nv"]
        * values["importance_factor"]
        / (values["response_modification_factor_r"] * design_period_s)
    )
    maximum_coefficient = (
        values["base_shear_max_ca_multiplier"]
        * values["spectral_coefficient_ca"]
        * values["near_source_factor_na"]
        * values["importance_factor"]
        / values["response_modification_factor_r"]
    )
    minimum_coefficient_from_ca = (
        values["base_shear_min_ca_multiplier"]
        * values["spectral_coefficient_ca"]
        * values["near_source_factor_na"]
        * values["importance_factor"]
    )
    minimum_coefficient_from_zone = (
        values["base_shear_min_zone_multiplier"]
        * values["zone_factor"]
        * values["near_source_factor_nv"]
        * values["importance_factor"]
        / values["response_modification_factor_r"]
    )
    minimum_coefficient = max(
        minimum_coefficient_from_ca,
        minimum_coefficient_from_zone,
    )
    if maximum_coefficient < minimum_coefficient:
        raise SeismicInputError(
            "entered maximum base-shear coefficient is below the entered minimum"
        )
    selected_coefficient = max(
        min(raw_coefficient, maximum_coefficient),
        minimum_coefficient,
    )
    base_shear_kn = selected_coefficient * total_weight_kn
    top_force_kn = (
        min(0.07 * design_period_s * base_shear_kn, 0.25 * base_shear_kn)
        if design_period_s > 0.7
        else 0.0
    )
    vertical_k = _vertical_exponent(design_period_s, values)

    denominator = sum(
        row.total_weight_kn * row.height_m**vertical_k
        for row in floor_weights
    )
    if denominator <= 0.0 or not math.isfinite(denominator):
        raise SeismicInputError("vertical distribution denominator is invalid")
    distribution_factors = {
        row.floor: row.total_weight_kn * row.height_m**vertical_k / denominator
        for row in floor_weights
    }
    if not math.isclose(
        sum(distribution_factors.values()), 1.0, rel_tol=1e-10, abs_tol=1e-10
    ):
        raise RuntimeError("vertical distribution factors do not sum to one")
    eccentricities = _required_eccentricities(inputs)

    diaphragms = build_floor_diaphragms(model, disabled_floors=())
    masters: Dict[Tuple[int, str], int] = {}
    for diaphragm in diaphragms:
        key = (diaphragm.floor, diaphragm.tower)
        if key in masters:
            raise SeismicInputError(
                f"multiple diaphragm masters found for floor {key[0]} tower {key[1]}"
            )
        masters[key] = diaphragm.master_node
    for floor in _FLOORS:
        if (floor, "A") not in masters or (floor, "B") not in masters:
            raise SeismicInputError(
                f"floor {floor} is missing a Tower A or Tower B diaphragm master"
            )

    tower_weights: Dict[Tuple[int, str], float] = {
        (floor, tower): 0.0
        for floor in _FLOORS
        for tower in ("A", "B")
    }
    node_positions = {
        node_id: index for index, node_id in enumerate(sorted(model.nodes))
    }
    dead_vector, super_vector, live_vector = _gravity_vectors(model, gravity_cases)
    for vector_index, vector in enumerate((dead_vector, super_vector, live_vector)):
        multiplier = (
            values["live_load_fraction"]
            if vector_index == 2
            else 1.0
        )
        nodal = vector.reshape((-1, _DOFS_PER_NODE))
        for node_id, position in node_positions.items():
            weight_kn = max(-float(nodal[position, 2]), 0.0) / 1000.0
            z_m = model.nodes[node_id].z
            if z_m <= _FLOOR_HEIGHT_M:
                floor_shares = ((1, 1.0),)
            elif z_m >= roof_height_m:
                floor_shares = ((_FLOORS[-1], 1.0),)
            else:
                lower = int(math.floor(z_m / _FLOOR_HEIGHT_M))
                ratio = (z_m - lower * _FLOOR_HEIGHT_M) / _FLOOR_HEIGHT_M
                floor_shares = ((lower, 1.0 - ratio), (lower + 1, ratio))
            for floor, vertical_share in floor_shares:
                if vertical_share <= 0.0:
                    continue
                tower = min(
                    ("A", "B"),
                    key=lambda name: (
                        (
                            model.nodes[node_id].x
                            - model.nodes[masters[(floor, name)]].x
                        ) ** 2
                        + (
                            model.nodes[node_id].y
                            - model.nodes[masters[(floor, name)]].y
                        ) ** 2,
                        name,
                    ),
                )
                tower_weights[(floor, tower)] += (
                    weight_kn * vertical_share * multiplier
                )

    vector_size = _DOFS_PER_NODE * len(model.nodes)
    cases: Dict[SeismicDirection, SeismicLoadCase] = {}
    for direction in _SEISMIC_DIRECTIONS:
        force_component = 0 if direction == "SeismicX" else 1
        vector = np.zeros(vector_size, dtype=float)
        floor_forces: Dict[int, float] = {}
        floor_torsions: Dict[int, float] = {}
        for floor in _FLOORS:
            floor_top_force = top_force_kn if floor == _FLOORS[-1] else 0.0
            force_kn = (
                (base_shear_kn - top_force_kn) * distribution_factors[floor]
                + floor_top_force
            )
            floor_forces[floor] = force_kn
            floor_torsions[floor] = 0.0
            weight_a = tower_weights[(floor, "A")]
            weight_b = tower_weights[(floor, "B")]
            total_tower_weight = weight_a + weight_b
            shares = (
                (0.5, 0.5)
                if total_tower_weight <= 0.0
                else (weight_a / total_tower_weight, weight_b / total_tower_weight)
            )
            for tower, share in zip(("A", "B"), shares):
                tower_force_kn = force_kn * share
                torsion_kn_m = (
                    tower_force_kn * eccentricities[(direction, floor)]
                )
                floor_torsions[floor] += torsion_kn_m
                master_id = masters[(floor, tower)]
                dof_start = _DOFS_PER_NODE * node_positions[master_id]
                vector[dof_start + force_component] += tower_force_kn * 1000.0
                vector[dof_start + 5] += torsion_kn_m * 1000.0

        rows = []
        story_shear_kn = 0.0
        overturning_kn_m = 0.0
        for floor in reversed(_FLOORS):
            floor_weight = floor_weights[floor - 1]
            force_kn = floor_forces[floor]
            story_shear_kn += force_kn
            overturning_kn_m += force_kn * floor_weight.height_m
            rows.append(
                SeismicFloorRow(
                    direction=direction,
                    floor=floor,
                    height_m=floor_weight.height_m,
                    floor_weight_kn=floor_weight.total_weight_kn,
                    vertical_distribution_factor=distribution_factors[floor],
                    floor_force_kn=force_kn,
                    top_force_kn=(
                        top_force_kn if floor == _FLOORS[-1] else 0.0
                    ),
                    story_shear_kn=story_shear_kn,
                    overturning_moment_kn_m=overturning_kn_m,
                    torsional_moment_kn_m=floor_torsions[floor],
                )
            )
        rows.reverse()
        applied_force_kn = float(
            vector.reshape((-1, _DOFS_PER_NODE))[:, force_component].sum() / 1000.0
        )
        if not math.isclose(
            applied_force_kn, base_shear_kn, rel_tol=1e-10, abs_tol=1e-8
        ):
            raise RuntimeError(f"{direction} floor forces do not sum to base shear")
        load_case = LoadCase(
            id=direction.upper(),
            name=(
                "Seismic Load +X"
                if direction == "SeismicX"
                else "Seismic Load +Y"
            ),
            category=direction,
            loads=tuple(
                NodalLoad(
                    node_id=node_id,
                    force=tuple(
                        float(value)
                        for value in vector[
                            _DOFS_PER_NODE * node_positions[node_id] :
                            _DOFS_PER_NODE * node_positions[node_id] + 3
                        ]
                    ),
                    moment=tuple(
                        float(value)
                        for value in vector[
                            _DOFS_PER_NODE * node_positions[node_id] + 3 :
                            _DOFS_PER_NODE * node_positions[node_id] + 6
                        ]
                    ),
                )
                for node_id in sorted(model.nodes)
                if np.any(
                    vector[
                        _DOFS_PER_NODE * node_positions[node_id] :
                        _DOFS_PER_NODE * node_positions[node_id] + 6
                    ]
                    != 0.0
                )
            ),
        )
        cases[direction] = SeismicLoadCase(
            load_case=load_case,
            vector=vector,
            rows=tuple(rows),
            base_shear_kn=base_shear_kn,
            top_force_kn=top_force_kn,
            raw_base_shear_coefficient=raw_coefficient,
            minimum_base_shear_coefficient=minimum_coefficient,
            maximum_base_shear_coefficient=maximum_coefficient,
            selected_base_shear_coefficient=selected_coefficient,
        )

    static_height_limit_m = min(
        75.0,
        values["equivalent_static_height_limit_m"],
    )
    applicable = roof_height_m < static_height_limit_m
    notes = (
        (
            "The 75 m NSCP 2015 height limit for the equivalent-static "
            "procedure is met."
            if applicable
            else (
                f"LIMITATION: At {roof_height_m:.0f} m, NSCP 2015 Section "
                "208.4.8.3 requires dynamic analysis. This equivalent-static "
                "result is educational only."
            )
        ),
        "Soil profile and near-source factors are user inputs and have not been "
        "independently verified by this calculation.",
        f"Overstrength factor Ω0={values['overstrength_factor']:g} is recorded "
        "for later overstrength combinations; it is not applied to base shear.",
    )
    statuses = [
        gravity_cases.dead.input_status,
        gravity_cases.super_dead.input_status,
        gravity_cases.live.input_status,
    ]
    for value in inputs.__dict__.values():
        if isinstance(value, SeismicParameter):
            statuses.append(value.status)
        elif isinstance(value, Mapping):
            statuses.extend(
                parameter.status
                for parameter in value.values()
                if isinstance(parameter, SeismicParameter)
            )
    status: VerificationStatus = (
        "VERIFIED"
        if statuses and all(item == "VERIFIED" for item in statuses)
        else "UNVERIFIED"
    )
    return SeismicAnalysis(
        seismic_x=cases["SeismicX"],
        seismic_y=cases["SeismicY"],
        floor_weights=floor_weights,
        approximate_period_s=approximate_period_s,
        period_upper_limit_s=period_upper_limit_s,
        design_period_s=design_period_s,
        vertical_distribution_exponent=vertical_k,
        equivalent_static_applicable=applicable,
        applicability_notes=notes,
        input_status=status,
        inputs=inputs,
    )
