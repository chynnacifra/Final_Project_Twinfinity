"""NSCP 2015 wind-load calculations with explicit project assumptions."""

from dataclasses import dataclass, field
import math
from typing import Dict, Literal, Mapping, Optional, Tuple, Union

import numpy as np
from numpy.typing import NDArray

from petronas_solver.core.model import StructuralModel
from petronas_solver.core.solver import build_floor_diaphragms
from petronas_solver.loads.cases import LoadCase, NodalLoad


WindDirection = Literal["WindX", "WindY"]
VerificationStatus = Literal["UNVERIFIED", "VERIFIED"]
WindValueType = Union[float, int, str]
_FLOOR_HEIGHT_M = 3.0
_LEVEL_TOLERANCE_M = 1e-6
_DOFS_PER_NODE = 6
_WIND_DIRECTIONS: Tuple[WindDirection, ...] = ("WindX", "WindY")
_SETBACK_ZONES = (
    (1, 48, 26.0, 19.0),
    (49, 68, 22.0, 17.5),
    (69, 80, 18.5, 15.5),
    (81, 88, 16.0, 14.0),
)


class WindInputError(ValueError):
    """Raised when a wind input is missing, invalid, or incomplete."""


@dataclass(frozen=True)
class WindParameter:
    """A user-entered wind parameter; unset parameters are UNVERIFIED."""

    value: Optional[WindValueType] = None
    units: Optional[str] = None
    status: VerificationStatus = "UNVERIFIED"
    source: str = ""

    def __post_init__(self) -> None:
        if self.status not in ("UNVERIFIED", "VERIFIED"):
            raise ValueError("wind parameter status must be UNVERIFIED or VERIFIED")
        if self.status == "VERIFIED" and not self.source.strip():
            raise ValueError("verified wind parameters require a source citation")
        if isinstance(self.value, float) and not math.isfinite(self.value):
            raise ValueError("wind parameter values must be finite")

    def number(self, name: str, units: str) -> float:
        if self.value is None:
            raise WindInputError(f"wind input {name!r} is unset (UNVERIFIED)")
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
            raise WindInputError(f"wind input {name!r} must be numeric")
        if self.units != units:
            raise WindInputError(
                f"wind input {name!r} must use units {units!r}; got {self.units!r}"
            )
        value = float(self.value)
        if not math.isfinite(value):
            raise WindInputError(f"wind input {name!r} must be finite")
        return value

    def text(self, name: str) -> str:
        if self.value is None:
            raise WindInputError(f"wind input {name!r} is unset (UNVERIFIED)")
        if not isinstance(self.value, str) or not self.value.strip():
            raise WindInputError(f"wind input {name!r} must be a nonempty string")
        return self.value.strip()


@dataclass(frozen=True)
class WindInputs:
    """Wind procedure inputs, all unset and UNVERIFIED until supplied.

    ``exposure_coefficient_by_z`` and the gust-response maps are keyed by
    elevation in meters. Include every tower-floor and spire-node elevation.
    The response terms are the height-dependent terms from the applicable
    NSCP flexible-building procedure, not guessed defaults.
    """

    basic_wind_speed: WindParameter = field(default_factory=WindParameter)
    risk_category: WindParameter = field(default_factory=WindParameter)
    exposure_category: WindParameter = field(default_factory=WindParameter)
    importance_factor: WindParameter = field(default_factory=WindParameter)
    topographic_factor: WindParameter = field(default_factory=WindParameter)
    directionality_factor: WindParameter = field(default_factory=WindParameter)
    enclosure_classification: WindParameter = field(default_factory=WindParameter)
    natural_frequency_estimate: WindParameter = field(default_factory=WindParameter)
    damping_ratio: WindParameter = field(default_factory=WindParameter)

    # Formula constants and table values are required inputs, not code defaults.
    velocity_pressure_coefficient: WindParameter = field(default_factory=WindParameter)
    exposure_coefficient_by_z: Mapping[float, WindParameter] = field(default_factory=dict)
    gust_overall_multiplier: WindParameter = field(default_factory=WindParameter)
    overall_gust_factor: WindParameter = field(default_factory=WindParameter)
    gust_response_multiplier: WindParameter = field(default_factory=WindParameter)
    gust_speed_multiplier: WindParameter = field(default_factory=WindParameter)
    gust_peak_factor_background: WindParameter = field(default_factory=WindParameter)
    gust_peak_factor_resonant: WindParameter = field(default_factory=WindParameter)
    turbulence_intensity_by_z: Mapping[float, WindParameter] = field(default_factory=dict)
    background_response_by_z: Mapping[float, WindParameter] = field(default_factory=dict)
    resonant_response_by_z: Mapping[float, WindParameter] = field(default_factory=dict)

    # Use the project-specific criteria copied from the approved code source.
    simple_procedure_height_limit: WindParameter = field(default_factory=WindParameter)
    simple_procedure_frequency_limit: WindParameter = field(default_factory=WindParameter)

    # Pressure coefficients must be selected for the declared enclosure/class.
    windward_pressure_coefficient: WindParameter = field(default_factory=WindParameter)
    leeward_pressure_coefficient: WindParameter = field(default_factory=WindParameter)
    side_pressure_coefficient: WindParameter = field(default_factory=WindParameter)
    internal_pressure_coefficient: WindParameter = field(default_factory=WindParameter)

    # Signed eccentricity is measured perpendicular to each applied force.
    eccentricity_m_by_direction_and_floor: Mapping[
        Tuple[WindDirection, int], WindParameter
    ] = field(default_factory=dict)

    # Explicit spire projected area per node; areas are not inferred from truss bars.
    spire_projected_area_m2_by_direction_and_node: Mapping[
        WindDirection, Mapping[int, WindParameter]
    ] = field(default_factory=dict)


@dataclass(frozen=True)
class WindFloorRow:
    """One tower-floor or spire contribution in the wind schedule."""

    direction: WindDirection
    floor: Union[int, str]
    tower: str
    z_m: float
    exposure_coefficient_kz: float
    turbulence_intensity: float
    background_response_factor: float
    resonant_response_factor: float
    velocity_pressure_pa: float
    gust_effect_factor: float
    exposed_width_m: float
    tributary_height_m: float
    projected_area_m2: float
    force_n: float
    torsional_moment_nm: float
    windward_pressure_pa: float
    leeward_pressure_pa: float
    side_pressure_pa: float


@dataclass(frozen=True)
class WindLoadCase:
    """One lateral wind direction as a solver vector and audit schedule."""

    load_case: LoadCase
    vector: NDArray[np.float64]
    rows: Tuple[WindFloorRow, ...]
    base_shear_n: float

    def __post_init__(self) -> None:
        vector = np.asarray(self.vector, dtype=float)
        if vector.ndim != 1 or not np.all(np.isfinite(vector)):
            raise ValueError("wind case vector must be one-dimensional and finite")
        if not math.isfinite(self.base_shear_n):
            raise ValueError("wind base shear must be finite")
        object.__setattr__(self, "vector", vector.copy())

    def store_on_model(self, model: StructuralModel) -> None:
        """Store the case as named nodal loads, marking prior results stale."""
        expected = _DOFS_PER_NODE * len(model.nodes)
        if self.vector.shape != (expected,):
            raise ValueError(
                f"wind case vector has {self.vector.size} DOFs; model "
                f"requires {expected}"
            )
        nodal_loads: Dict[int, Tuple[float, ...]] = {}
        for position, node_id in enumerate(sorted(model.nodes)):
            start = _DOFS_PER_NODE * position
            components = self.vector[start : start + _DOFS_PER_NODE]
            if np.any(components != 0.0):
                nodal_loads[node_id] = tuple(float(value) for value in components)
        model.set_load_case(self.load_case.name, nodal_loads)

    @property
    def overturning_moment_nm(self) -> float:
        return sum(row.force_n * row.z_m for row in self.rows)

    def table(self) -> str:
        lines = [
            f"{self.load_case.name}: base shear = {self.base_shear_n / 1000.0:.6f} kN; "
            f"overturning moment = {self.overturning_moment_nm / 1e6:.6f} kN*m",
            "Floor | Tower | z (m) | Kz | Iz | Q | R | qz (Pa) | G | pwind (Pa) | plee (Pa) | pside (Pa) | width (m) | htrib (m) | Aproj (m^2) | force (kN) | torsion (kN*m)",
            "------+-------+-------+----+----+---+---+---------+---+------------+-----------+------------+-----------+-----------+-------------+------------+--------------",
        ]
        for row in self.rows:
            lines.append(
                f"{row.floor} | {row.tower} | {row.z_m:.3f} | "
                f"{row.exposure_coefficient_kz:.5f} | "
                f"{row.turbulence_intensity:.5f} | "
                f"{row.background_response_factor:.5f} | "
                f"{row.resonant_response_factor:.5f} | "
                f"{row.velocity_pressure_pa:.3f} | {row.gust_effect_factor:.5f} | "
                f"{row.windward_pressure_pa:.3f} | "
                f"{row.leeward_pressure_pa:.3f} | {row.side_pressure_pa:.3f} | "
                f"{row.exposed_width_m:.3f} | {row.tributary_height_m:.3f} | "
                f"{row.projected_area_m2:.3f} | {row.force_n / 1000.0:.6f} | "
                f"{row.torsional_moment_nm / 1000.0:.6f}"
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class WindAnalysis:
    """Wind cases, procedure-applicability record, and input verification state."""

    wind_x: WindLoadCase
    wind_y: WindLoadCase
    simple_procedure_allowed: bool
    applicability_notes: Tuple[str, ...]
    input_status: VerificationStatus
    inputs: WindInputs

    def summary_table(self) -> str:
        return f"{self.wind_x.table()}\n\n{self.wind_y.table()}"


def _required_map_value(
    values: Mapping[float, WindParameter],
    z_m: float,
    name: str,
    units: str,
) -> float:
    if z_m not in values:
        raise WindInputError(
            f"{name} has no NSCP-derived input at z={z_m:g} m"
        )
    parameter = values[z_m]
    if not isinstance(parameter, WindParameter):
        raise WindInputError(
            f"{name}[{z_m:g} m] must be supplied as a WindParameter"
        )
    return parameter.number(f"{name}[{z_m:g} m]", units)


def wind_exposure_coefficient(z_m: float, exposure_category: str) -> float:
    """Return NSCP Table 207B.3-1 Kz from the exposure profile equation."""
    profiles = {
        "B": (7.0, 366.0),
        "C": (9.5, 274.0),
        "D": (11.5, 213.0),
    }
    if not math.isfinite(z_m) or z_m < 0.0:
        raise WindInputError("wind height must be finite and nonnegative")
    try:
        exponent, gradient_height_m = profiles[exposure_category.upper()]
    except KeyError as error:
        raise WindInputError(
            "NSCP exposure category must be B, C, or D"
        ) from error
    reference_height_m = max(z_m, 4.5)
    return min(
        2.01,
        2.01 * (reference_height_m / gradient_height_m) ** (2.0 / exponent),
    )


def _perimeter_node_tributary_widths(
    model: StructuralModel,
    perimeter_node_ids: Tuple[int, ...],
    direction: WindDirection,
) -> Dict[int, float]:
    """Split the projected floor width into nodal tributary widths."""
    coordinate = (
        (lambda node_id: model.nodes[node_id].y)
        if direction == "WindX"
        else (lambda node_id: model.nodes[node_id].x)
    )
    grouped_nodes: Dict[float, list[int]] = {}
    for node_id in perimeter_node_ids:
        grouped_nodes.setdefault(float(coordinate(node_id)), []).append(node_id)
    positions = sorted(grouped_nodes)
    if len(positions) < 2:
        raise WindInputError(
            f"floor outline has insufficient projected width for {direction}"
        )
    widths: Dict[int, float] = {}
    for index, position in enumerate(positions):
        if index == 0:
            tributary_width = (positions[1] - position) / 2.0
        elif index == len(positions) - 1:
            tributary_width = (position - positions[index - 1]) / 2.0
        else:
            tributary_width = (
                positions[index + 1] - positions[index - 1]
            ) / 2.0
        node_share = tributary_width / len(grouped_nodes[position])
        for node_id in grouped_nodes[position]:
            widths[node_id] = node_share
    return widths


def _tower_floor_geometry(
    model: StructuralModel,
    floor: int,
) -> Dict[str, Tuple[Tuple[int, ...], float, float]]:
    z_m = floor * _FLOOR_HEIGHT_M
    perimeter_nodes: set[int] = set()
    for member in model.members.values():
        if member.member_type != "BEAM_PERIMETER":
            continue
        start = model.nodes[member.start]
        end = model.nodes[member.end]
        if math.isclose(start.z, z_m, abs_tol=_LEVEL_TOLERANCE_M) and math.isclose(
            end.z, z_m, abs_tol=_LEVEL_TOLERANCE_M
        ):
            perimeter_nodes.update((member.start, member.end))
    result: Dict[str, Tuple[Tuple[int, ...], float, float]] = {}
    for tower in ("A", "B"):
        node_ids = tuple(
            sorted(
                node_id
                for node_id in perimeter_nodes
                if (model.nodes[node_id].x < 0.0) == (tower == "A")
            )
        )
        if len(node_ids) != 16:
            raise WindInputError(
                f"floor {floor} tower {tower} has {len(node_ids)} perimeter "
                "nodes; expected the modeled 16-node outline"
            )
        center_x = sum(model.nodes[node_id].x for node_id in node_ids) / len(node_ids)
        center_y = sum(model.nodes[node_id].y for node_id in node_ids) / len(node_ids)
        radii = sorted(
            round(
                math.hypot(
                    model.nodes[node_id].x - center_x,
                    model.nodes[node_id].y - center_y,
                ),
                6,
            )
            for node_id in node_ids
        )
        zone = next(
            (tip_radius, notch_radius)
            for floor_start, floor_end, tip_radius, notch_radius in _SETBACK_ZONES
            if floor_start <= floor <= floor_end
        )
        if (
            not math.isclose(radii[0], zone[1], abs_tol=1e-3)
            or not math.isclose(radii[-1], zone[0], abs_tol=1e-3)
        ):
            raise WindInputError(
                f"floor {floor} tower {tower} outline radii do not match "
                f"setback-zone tip/notch values {zone}"
            )
        result[tower] = (node_ids, center_x, center_y)
    return result


def _projected_width(
    model: StructuralModel,
    node_ids: Tuple[int, ...],
    center_x: float,
    center_y: float,
    direction: WindDirection,
) -> float:
    axis = 1 if direction == "WindX" else 0
    coordinates = [
        (model.nodes[node_id].x, model.nodes[node_id].y)[axis]
        - (center_x, center_y)[axis]
        for node_id in node_ids
    ]
    return max(coordinates) - min(coordinates)


def _all_parameter_statuses(inputs: WindInputs) -> Tuple[VerificationStatus, ...]:
    statuses = []
    for value in inputs.__dict__.values():
        if isinstance(value, WindParameter):
            statuses.append(value.status)
        elif isinstance(value, Mapping):
            for nested in value.values():
                if isinstance(nested, WindParameter):
                    statuses.append(nested.status)
                elif isinstance(nested, Mapping):
                    statuses.extend(
                        item.status
                        for item in nested.values()
                        if isinstance(item, WindParameter)
                    )
    return tuple(statuses)


def _validate_wind_inputs(
    model: StructuralModel,
    inputs: WindInputs,
    *,
    floors: Tuple[int, ...],
    spire_node_ids: Tuple[int, ...],
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """Validate all inputs and return global scalar values and coefficients."""
    overall_gust = inputs.overall_gust_factor.value is not None
    scalar_values = {
        "basic_wind_speed": inputs.basic_wind_speed.number(
            "basic_wind_speed", "m/s"
        ),
        "topographic_factor": inputs.topographic_factor.number(
            "topographic_factor", "dimensionless"
        ),
        "directionality_factor": inputs.directionality_factor.number(
            "directionality_factor", "dimensionless"
        ),
        "velocity_pressure_coefficient": inputs.velocity_pressure_coefficient.number(
            "velocity_pressure_coefficient", "Pa/(m/s)^2"
        ),
        "windward_pressure_coefficient": inputs.windward_pressure_coefficient.number(
            "windward_pressure_coefficient", "dimensionless"
        ),
        "leeward_pressure_coefficient": inputs.leeward_pressure_coefficient.number(
            "leeward_pressure_coefficient", "dimensionless"
        ),
        "side_pressure_coefficient": inputs.side_pressure_coefficient.number(
            "side_pressure_coefficient", "dimensionless"
        ),
        "internal_pressure_coefficient": inputs.internal_pressure_coefficient.number(
            "internal_pressure_coefficient", "dimensionless"
        ),
    }
    if overall_gust:
        scalar_values["overall_gust_factor"] = inputs.overall_gust_factor.number(
            "overall_gust_factor", "dimensionless"
        )
        scalar_values["natural_frequency_estimate"] = 0.0
        scalar_values["damping_ratio"] = 0.0
        scalar_values["simple_procedure_height_limit"] = 0.0
        scalar_values["simple_procedure_frequency_limit"] = 0.0
    else:
        scalar_values.update(
            {
                "natural_frequency_estimate": inputs.natural_frequency_estimate.number(
                    "natural_frequency_estimate", "Hz"
                ),
                "damping_ratio": inputs.damping_ratio.number(
                    "damping_ratio", "dimensionless"
                ),
                "gust_overall_multiplier": inputs.gust_overall_multiplier.number(
                    "gust_overall_multiplier", "dimensionless"
                ),
                "gust_response_multiplier": inputs.gust_response_multiplier.number(
                    "gust_response_multiplier", "dimensionless"
                ),
                "gust_speed_multiplier": inputs.gust_speed_multiplier.number(
                    "gust_speed_multiplier", "dimensionless"
                ),
                "gust_peak_factor_background": inputs.gust_peak_factor_background.number(
                    "gust_peak_factor_background", "dimensionless"
                ),
                "gust_peak_factor_resonant": inputs.gust_peak_factor_resonant.number(
                    "gust_peak_factor_resonant", "dimensionless"
                ),
                "simple_procedure_height_limit": inputs.simple_procedure_height_limit.number(
                    "simple_procedure_height_limit", "m"
                ),
                "simple_procedure_frequency_limit": inputs.simple_procedure_frequency_limit.number(
                    "simple_procedure_frequency_limit", "Hz"
                ),
            }
        )
    inputs.exposure_category.text("exposure_category")
    inputs.enclosure_classification.text("enclosure_classification")
    inputs.risk_category.text("risk_category")
    elevations = {floor * _FLOOR_HEIGHT_M for floor in floors}
    elevations.update(model.nodes[node_id].z for node_id in spire_node_ids)
    exposure_category = inputs.exposure_category.text("exposure_category")
    exposure = {
        f"{z:g}": (
            _required_map_value(
                inputs.exposure_coefficient_by_z,
                z,
                "exposure coefficient Kz",
                "dimensionless",
            )
            if inputs.exposure_coefficient_by_z
            else wind_exposure_coefficient(z, exposure_category)
        )
        for z in elevations
    }
    if overall_gust:
        turbulence = {f"{z:g}": 0.0 for z in elevations}
        background = {f"{z:g}": 0.0 for z in elevations}
        resonant = {f"{z:g}": 0.0 for z in elevations}
    else:
        turbulence = {
            f"{z:g}": _required_map_value(
                inputs.turbulence_intensity_by_z, z, "turbulence intensity Iz",
                "dimensionless",
            )
            for z in elevations
        }
        background = {
            f"{z:g}": _required_map_value(
                inputs.background_response_by_z, z, "background response Q",
                "dimensionless",
            )
            for z in elevations
        }
        resonant = {
            f"{z:g}": _required_map_value(
                inputs.resonant_response_by_z, z, "resonant response R",
                "dimensionless",
            )
            for z in elevations
        }
    if scalar_values["basic_wind_speed"] <= 0.0:
        raise WindInputError("basic_wind_speed must be positive")
    for key in ("topographic_factor", "directionality_factor"):
        if scalar_values[key] <= 0.0:
            raise WindInputError(f"{key} must be positive")
    if not overall_gust:
        if scalar_values["natural_frequency_estimate"] <= 0.0:
            raise WindInputError("natural_frequency_estimate must be positive")
        if not 0.0 < scalar_values["damping_ratio"] < 1.0:
            raise WindInputError("damping_ratio must be between zero and one")
    if scalar_values["velocity_pressure_coefficient"] <= 0.0:
        raise WindInputError("velocity_pressure_coefficient must be positive")
    if overall_gust:
        if scalar_values["overall_gust_factor"] <= 0.0:
            raise WindInputError("overall gust factor G must be positive")
    else:
        for key in (
            "gust_overall_multiplier",
            "gust_response_multiplier",
            "gust_speed_multiplier",
            "gust_peak_factor_background",
            "gust_peak_factor_resonant",
        ):
            if scalar_values[key] <= 0.0:
                raise WindInputError(f"{key} must be positive")
        if scalar_values["simple_procedure_height_limit"] <= 0.0:
            raise WindInputError("simple procedure height limit must be positive")
        if scalar_values["simple_procedure_frequency_limit"] < 0.0:
            raise WindInputError("simple procedure frequency limit cannot be negative")
    if any(value < 0.0 for value in turbulence.values()):
        raise WindInputError("turbulence intensity values cannot be negative")
    if any(value < 0.0 for value in background.values()):
        raise WindInputError("background response values cannot be negative")
    if any(value < 0.0 for value in resonant.values()):
        raise WindInputError("resonant response values cannot be negative")
    if any(value <= 0.0 for value in exposure.values()):
        raise WindInputError("exposure coefficients must be positive")

    maps = {
        "exposure": exposure,
        "turbulence": turbulence,
        "background": background,
        "resonant": resonant,
    }
    return scalar_values, maps


def calculate_wind_loads(
    model: StructuralModel,
    inputs: WindInputs,
) -> WindAnalysis:
    """Calculate WindX and WindY floor loads plus explicit spire loading.

    The equations evaluated for the user-supplied overall gust-factor path are:

    ``qz = 0.613 * Kz * Kzt * Kd * V^2``
    ``p = q * G * Cp - qi * (G * Cpi)``
    ``Fstory = (pwindward - pleeward) * width * htrib``

    Basic wind speed is selected for the supplied NSCP risk category; this
    implementation intentionally does not multiply by a separate importance
    factor. The legacy flexible-building response path remains available when
    ``overall_gust_factor`` is unset.
    """
    if not model.nodes or not model.members:
        raise WindInputError("wind calculation requires a nonempty structural model")
    floors = tuple(range(1, 89))
    roof_z = floors[-1] * _FLOOR_HEIGHT_M
    spire_node_ids = tuple(
        sorted(
            node_id
            for node_id, node in model.nodes.items()
            if node.z > roof_z + _LEVEL_TOLERANCE_M
        )
    )
    if not spire_node_ids:
        raise WindInputError("model has no spire nodes above the 264 m roof")
    if not isinstance(inputs, WindInputs):
        raise TypeError("inputs must be WindInputs")

    scalar, height_maps = _validate_wind_inputs(
        model, inputs, floors=floors, spire_node_ids=spire_node_ids
    )
    exposure_category = inputs.exposure_category.text("exposure_category")
    enclosure_classification = inputs.enclosure_classification.text(
        "enclosure_classification"
    )
    if not exposure_category or not enclosure_classification:
        raise WindInputError("exposure and enclosure classifications are required")

    required_eccentricities = {
        (direction, floor) for direction in _WIND_DIRECTIONS for floor in floors
    }
    missing_eccentricities = required_eccentricities - set(
        inputs.eccentricity_m_by_direction_and_floor
    )
    if missing_eccentricities:
        direction, floor = sorted(missing_eccentricities)[0]
        raise WindInputError(
            f"missing eccentricity for {direction} floor {floor}; "
            "supply zero explicitly if no eccentricity is intended"
        )
    eccentricities: Dict[Tuple[WindDirection, int], float] = {}
    for key, parameter in inputs.eccentricity_m_by_direction_and_floor.items():
        if key not in required_eccentricities:
            raise WindInputError(f"unexpected wind eccentricity key {key!r}")
        if not isinstance(parameter, WindParameter):
            raise WindInputError(f"wind eccentricity {key!r} must be a WindParameter")
        eccentricities[key] = parameter.number(
            f"eccentricity[{key[0]}, floor {key[1]}]", "m"
        )

    if set(inputs.spire_projected_area_m2_by_direction_and_node) != set(
        _WIND_DIRECTIONS
    ):
        raise WindInputError(
            "explicit spire projected areas are required for both WindX and WindY"
        )
    spire_areas = inputs.spire_projected_area_m2_by_direction_and_node
    for direction in _WIND_DIRECTIONS:
        area_map = spire_areas[direction]
        if not isinstance(area_map, Mapping) or not area_map:
            raise WindInputError(f"spire projected areas for {direction} are empty")
        for node_id, area_input in area_map.items():
            if node_id not in spire_node_ids:
                raise WindInputError(
                    f"spire area node {node_id} is not above the tower roof"
                )
            if not isinstance(area_input, WindParameter):
                raise WindInputError(
                    f"spire projected area at node {node_id} must be a WindParameter"
                )
            area = area_input.number(
                f"spire_projected_area[{direction}, node {node_id}]", "m^2"
            )
            if area < 0.0:
                raise WindInputError(
                    f"spire projected area at node {node_id} must be "
                    "finite and nonnegative"
                )
        if not any(
            isinstance(area_input, WindParameter)
            and
            area_input.number(
                f"spire_projected_area[{direction}, node {node_id}]", "m^2"
            ) > 0.0
            for node_id, area_input in area_map.items()
        ):
            raise WindInputError(
                f"spire projected areas for {direction} must include a positive area"
            )

    diaphragms = build_floor_diaphragms(model, disabled_floors=())
    masters: Dict[Tuple[int, str], int] = {}
    for diaphragm in diaphragms:
        key = (diaphragm.floor, diaphragm.tower)
        if key in masters:
            raise WindInputError(
                f"multiple diaphragm masters found for floor {key[0]} tower {key[1]}"
            )
        masters[key] = diaphragm.master_node
    for floor in floors:
        for tower in ("A", "B"):
            if (floor, tower) not in masters:
                raise WindInputError(
                    f"no floor diaphragm master found for floor {floor} tower {tower}"
                )

    tower_geometry = {
        floor: _tower_floor_geometry(model, floor)
        for floor in floors
    }
    heights = {
        floor: floor * _FLOOR_HEIGHT_M
        for floor in floors
    }
    tributary_heights: Dict[int, float] = {}
    for position, floor in enumerate(floors):
        z_m = heights[floor]
        lower = 0.0 if position == 0 else (
            heights[floors[position - 1]] + z_m
        ) / 2.0
        upper = roof_z if position == len(floors) - 1 else (
            z_m + heights[floors[position + 1]]
        ) / 2.0
        tributary_heights[floor] = upper - lower
    if not math.isclose(sum(tributary_heights.values()), roof_z, abs_tol=1e-9):
        raise RuntimeError("tower floor tributary heights do not sum to roof height")

    node_positions = {
        node_id: index for index, node_id in enumerate(sorted(model.nodes))
    }
    vector_size = _DOFS_PER_NODE * len(model.nodes)
    direct_gust = inputs.overall_gust_factor.value is not None

    def qz_and_gust(z_m: float) -> Tuple[float, float]:
        z_key = f"{z_m:g}"
        qz = (
            scalar["velocity_pressure_coefficient"]
            * height_maps["exposure"][z_key]
            * scalar["topographic_factor"]
            * scalar["directionality_factor"]
            * scalar["basic_wind_speed"] ** 2
        )
        if direct_gust:
            gust = scalar["overall_gust_factor"]
            return qz, gust
        turbulence = height_maps["turbulence"][z_key]
        background = height_maps["background"][z_key]
        resonant = height_maps["resonant"][z_key]
        response = math.sqrt(
            (
                scalar["gust_peak_factor_background"] * background
            ) ** 2
            + (
                scalar["gust_peak_factor_resonant"] * resonant
            ) ** 2
        )
        denominator = (
            1.0
            + scalar["gust_response_multiplier"]
            * scalar["gust_speed_multiplier"]
            * turbulence
        )
        if denominator <= 0.0:
            raise WindInputError(f"gust-effect denominator is invalid at z={z_m:g} m")
        gust = (
            scalar["gust_overall_multiplier"]
            * (1.0 + scalar["gust_response_multiplier"] * turbulence * response)
            / denominator
        )
        if not math.isfinite(qz) or qz <= 0.0:
            raise WindInputError(f"velocity pressure is invalid at z={z_m:g} m")
        if not math.isfinite(gust) or gust <= 0.0:
            raise WindInputError(f"gust effect factor is invalid at z={z_m:g} m")
        return qz, gust

    qh, roof_gust = qz_and_gust(roof_z)

    results: Dict[WindDirection, WindLoadCase] = {}
    for direction in _WIND_DIRECTIONS:
        vector = np.zeros(vector_size, dtype=float)
        rows = []
        base_shear = 0.0
        force_component = 0 if direction == "WindX" else 1
        for floor in floors:
            z_m = heights[floor]
            qz, gust = qz_and_gust(z_m)
            for tower, (perimeter_ids, center_x, center_y) in sorted(
                tower_geometry[floor].items()
            ):
                width = _projected_width(
                    model, perimeter_ids, center_x, center_y, direction
                )
                if width <= 0.0:
                    raise WindInputError(
                        f"floor {floor} tower {tower} has zero projected width "
                        f"for {direction}"
                    )
                windward_pressure = (
                    qz
                    * gust
                    * scalar["windward_pressure_coefficient"]
                    - qh
                    * roof_gust
                    * scalar["internal_pressure_coefficient"]
                )
                leeward_pressure = (
                    qh
                    * roof_gust
                    * (
                        scalar["leeward_pressure_coefficient"]
                        - scalar["internal_pressure_coefficient"]
                    )
                )
                force_n = (
                    windward_pressure - leeward_pressure
                ) * width * tributary_heights[floor]
                eccentricity = eccentricities[(direction, floor)]
                torsion_nm = force_n * eccentricity
                tributary_widths = _perimeter_node_tributary_widths(
                    model,
                    perimeter_ids,
                    direction,
                )
                tributary_width_sum = sum(tributary_widths.values())
                if not math.isclose(
                    tributary_width_sum,
                    width,
                    rel_tol=1e-9,
                    abs_tol=1e-8,
                ):
                    raise RuntimeError(
                        f"floor {floor} tower {tower} tributary widths do not "
                        "sum to its projected width"
                    )
                for node_id, tributary_width in tributary_widths.items():
                    share = tributary_width / width
                    dof_start = _DOFS_PER_NODE * node_positions[node_id]
                    vector[dof_start + force_component] += force_n * share
                    vector[dof_start + 5] += torsion_nm * share
                base_shear += force_n
                rows.append(
                    WindFloorRow(
                        direction=direction,
                        floor=floor,
                        tower=tower,
                        z_m=z_m,
                        exposure_coefficient_kz=height_maps["exposure"][f"{z_m:g}"],
                        turbulence_intensity=height_maps["turbulence"][f"{z_m:g}"],
                        background_response_factor=height_maps["background"][f"{z_m:g}"],
                        resonant_response_factor=height_maps["resonant"][f"{z_m:g}"],
                        velocity_pressure_pa=qz,
                        gust_effect_factor=gust,
                        exposed_width_m=width,
                        tributary_height_m=tributary_heights[floor],
                        projected_area_m2=width * tributary_heights[floor],
                        force_n=force_n,
                        torsional_moment_nm=torsion_nm,
                        windward_pressure_pa=windward_pressure,
                        leeward_pressure_pa=leeward_pressure,
                        side_pressure_pa=(
                            qh
                            * roof_gust
                            * (
                                scalar["side_pressure_coefficient"]
                                - scalar["internal_pressure_coefficient"]
                            )
                        ),
                    )
                )

        for node_id, projected_area_input in sorted(
            spire_areas[direction].items()
        ):
            projected_area = projected_area_input.number(
                f"spire_projected_area[{direction}, node {node_id}]", "m^2"
            )
            z_m = model.nodes[node_id].z
            qz, gust = qz_and_gust(z_m)
            force_n = (
                qz
                * gust
                * scalar["windward_pressure_coefficient"]
                * projected_area
            )
            dof_start = _DOFS_PER_NODE * node_positions[node_id]
            vector[dof_start + force_component] += force_n
            base_shear += force_n
            rows.append(
                WindFloorRow(
                    direction=direction,
                    floor="Spire",
                    tower="Spire",
                    z_m=z_m,
                    exposure_coefficient_kz=height_maps["exposure"][f"{z_m:g}"],
                    turbulence_intensity=height_maps["turbulence"][f"{z_m:g}"],
                    background_response_factor=height_maps["background"][f"{z_m:g}"],
                    resonant_response_factor=height_maps["resonant"][f"{z_m:g}"],
                    velocity_pressure_pa=qz,
                    gust_effect_factor=gust,
                    exposed_width_m=0.0,
                    tributary_height_m=0.0,
                    projected_area_m2=projected_area,
                    force_n=force_n,
                    torsional_moment_nm=0.0,
                    windward_pressure_pa=(
                        qz * gust * scalar["windward_pressure_coefficient"]
                    ),
                    leeward_pressure_pa=(
                        qh
                        * roof_gust
                        * (
                            scalar["leeward_pressure_coefficient"]
                            - scalar["internal_pressure_coefficient"]
                        )
                    ),
                    side_pressure_pa=(
                        qh
                        * roof_gust
                        * (
                            scalar["side_pressure_coefficient"]
                            - scalar["internal_pressure_coefficient"]
                        )
                    ),
                )
            )

        case_name = "Wind X" if direction == "WindX" else "Wind Y"
        load_case = LoadCase(
            id=direction.upper(),
            name=case_name,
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
        component_sum = float(
            vector.reshape((-1, _DOFS_PER_NODE))[:, force_component].sum()
        )
        if not math.isclose(component_sum, base_shear, rel_tol=1e-10, abs_tol=1e-7):
            raise RuntimeError(f"{direction} floor forces do not sum to base shear")
        results[direction] = WindLoadCase(
            load_case=load_case,
            vector=vector,
            rows=tuple(rows),
            base_shear_n=base_shear,
        )

    roof_height = roof_z
    simple_allowed = (
        not direct_gust
        and roof_height <= scalar["simple_procedure_height_limit"]
        and scalar["natural_frequency_estimate"]
        >= scalar["simple_procedure_frequency_limit"]
    )
    notes = (
        f"Tower roof height: {roof_height:.3f} m; spire tip elevation: "
        f"{max(model.nodes[node_id].z for node_id in spire_node_ids):.3f} m.",
        (
            "Overall gust factor G was entered directly; verify that the "
            "rigid/flexible-building procedure is appropriate."
            if direct_gust
            else f"Natural-frequency estimate: "
            f"{scalar['natural_frequency_estimate']:.6g} Hz; damping ratio: "
            f"{scalar['damping_ratio']:.6g}."
        ),
        (
            "Simple procedure criteria are met."
            if simple_allowed
            else "FLAG: simple procedure criteria are not met; use the "
            "applicable analytical/dynamic procedure."
        ),
    )
    statuses = _all_parameter_statuses(inputs)
    verification_status: VerificationStatus = (
        "VERIFIED"
        if statuses and all(status == "VERIFIED" for status in statuses)
        else "UNVERIFIED"
    )
    return WindAnalysis(
        wind_x=results["WindX"],
        wind_y=results["WindY"],
        simple_procedure_allowed=simple_allowed,
        applicability_notes=notes,
        input_status=verification_status,
        inputs=inputs,
    )
