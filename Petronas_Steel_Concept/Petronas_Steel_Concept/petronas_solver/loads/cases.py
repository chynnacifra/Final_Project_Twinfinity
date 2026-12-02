"""Load case data classes and member self-weight transfer.

Nodal forces and member loads use SI units. Global axes are right-handed with
Z upward; a positive member-load magnitude acts in its declared direction.
"""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterable, Literal, Mapping, Optional, Tuple, Union

import numpy as np
from numpy.typing import NDArray

from petronas_solver.core.elements import (
    local_axes,
    transformation_matrix,
)
from petronas_solver.core.model import StructuralModel
from petronas_solver.properties.libraries import (
    MaterialProperties,
    SectionProperties,
    load_material,
    load_section,
)

if TYPE_CHECKING:
    from petronas_solver.loads.tributary import FloorLoadDistribution


LoadCategory = Literal[
    "Dead", "SuperDead", "Live", "WindX", "WindY", "SeismicX", "SeismicY"
]
CoordinateSystem = Literal["local", "global"]
CatalogPath = Union[str, Path]
_LOAD_CATEGORIES = {
    "Dead",
    "SuperDead",
    "Live",
    "WindX",
    "WindY",
    "SeismicX",
    "SeismicY",
}
_DOFS_PER_NODE = 6


def _finite_tuple(values: Tuple[float, ...], length: int, name: str) -> None:
    if len(values) != length or any(not math.isfinite(value) for value in values):
        raise ValueError(f"{name} must contain {length} finite values")


def _unit_direction(values: Tuple[float, float, float], name: str) -> None:
    _finite_tuple(values, 3, name)
    if not math.isclose(float(np.linalg.norm(values)), 1.0, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"{name} must be a unit vector")


@dataclass(frozen=True)
class NodalLoad:
    """Nodal force and moment in global axes (N and N*m)."""

    node_id: int
    force: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    moment: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    force_units: str = "N"
    moment_units: str = "N*m"

    def __post_init__(self) -> None:
        if type(self.node_id) is not int or self.node_id <= 0:
            raise ValueError("node_id must be a positive integer")
        _finite_tuple(self.force, 3, "force")
        _finite_tuple(self.moment, 3, "moment")
        if self.force_units != "N" or self.moment_units != "N*m":
            raise ValueError("nodal loads must use N and N*m")


@dataclass(frozen=True)
class MemberUniformLoad:
    """Uniform line load in local or global axes (force per unit length)."""

    member_id: int
    magnitude: float
    direction: Tuple[float, float, float]
    coordinate_system: CoordinateSystem
    units: str = "N/m"

    def __post_init__(self) -> None:
        if type(self.member_id) is not int or self.member_id <= 0:
            raise ValueError("member_id must be a positive integer")
        if not math.isfinite(self.magnitude):
            raise ValueError("magnitude must be finite")
        _unit_direction(self.direction, "direction")
        if self.coordinate_system not in ("local", "global"):
            raise ValueError("coordinate_system must be 'local' or 'global'")
        if self.units != "N/m":
            raise ValueError("member uniform loads must use N/m")


@dataclass(frozen=True)
class MemberPointLoad:
    """Concentrated force at a member station (N), in local or global axes."""

    member_id: int
    position_ratio: float
    magnitude: float
    direction: Tuple[float, float, float]
    coordinate_system: CoordinateSystem
    units: str = "N"

    def __post_init__(self) -> None:
        if type(self.member_id) is not int or self.member_id <= 0:
            raise ValueError("member_id must be a positive integer")
        if not math.isfinite(self.position_ratio) or not 0.0 <= self.position_ratio <= 1.0:
            raise ValueError("position_ratio must be between 0 and 1")
        if not math.isfinite(self.magnitude):
            raise ValueError("magnitude must be finite")
        _unit_direction(self.direction, "direction")
        if self.coordinate_system not in ("local", "global"):
            raise ValueError("coordinate_system must be 'local' or 'global'")
        if self.units != "N":
            raise ValueError("member point loads must use N")


@dataclass(frozen=True)
class MemberCoupleLoad:
    """Concentrated member moment at a local or global member station."""

    member_id: int
    position_ratio: float
    magnitude: float
    direction: Tuple[float, float, float]
    coordinate_system: CoordinateSystem
    units: str = "N*m"

    def __post_init__(self) -> None:
        if type(self.member_id) is not int or self.member_id <= 0:
            raise ValueError("member_id must be a positive integer")
        if not math.isfinite(self.position_ratio) or not 0.0 <= self.position_ratio <= 1.0:
            raise ValueError("position_ratio must be between 0 and 1")
        if not math.isfinite(self.magnitude):
            raise ValueError("magnitude must be finite")
        _unit_direction(self.direction, "direction")
        if self.coordinate_system not in ("local", "global"):
            raise ValueError("coordinate_system must be 'local' or 'global'")
        if self.units != "N*m":
            raise ValueError("member couple loads must use N*m")


@dataclass(frozen=True)
class FloorAreaLoad:
    """Uniform floor pressure allocated by explicit nodal tributary areas."""

    floor: int
    intensity: float
    nodal_tributary_areas_m2: Mapping[int, float]
    direction: str = "-Z"
    units: str = "N/m^2"

    def __post_init__(self) -> None:
        if type(self.floor) is not int or self.floor < 0:
            raise ValueError("floor must be a nonnegative integer")
        if not math.isfinite(self.intensity):
            raise ValueError("intensity must be finite")
        if self.direction not in ("-Z", "+Z"):
            raise ValueError("floor-area load direction must be '-Z' or '+Z'")
        if self.units != "N/m^2":
            raise ValueError("floor-area loads must use N/m^2")
        for node_id, area in self.nodal_tributary_areas_m2.items():
            if type(node_id) is not int or node_id <= 0:
                raise ValueError("tributary-area node IDs must be positive integers")
            if not math.isfinite(area) or area < 0.0:
                raise ValueError(
                    f"tributary area at node {node_id} must be finite and nonnegative"
                )


Load = Union[
    NodalLoad,
    MemberUniformLoad,
    MemberPointLoad,
    MemberCoupleLoad,
    FloorAreaLoad,
]


@dataclass(frozen=True)
class LoadCase:
    """Named basic load case; self-weight is assigned through one case only."""

    id: str
    name: str
    category: LoadCategory
    loads: Tuple[Load, ...] = ()
    self_weight_factor: float = 0.0

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.name.strip():
            raise ValueError("load case ID and name must not be empty")
        if self.category not in _LOAD_CATEGORIES:
            raise ValueError(
                f"category must be one of {sorted(_LOAD_CATEGORIES)}"
            )
        if not math.isfinite(self.self_weight_factor) or self.self_weight_factor < 0.0:
            raise ValueError("self_weight_factor must be finite and nonnegative")
        if len(self.loads) != len(set(id(load) for load in self.loads)):
            raise ValueError("a load case cannot contain the same load object twice")


@dataclass(frozen=True)
class SelfWeightResult:
    """Equivalent nodal self-weight and its member-type accounting."""

    nodal_loads: Mapping[int, NodalLoad]
    member_type_totals_n: Mapping[str, float]
    total_weight_n: float

    def as_vector(self, model: StructuralModel) -> NDArray[np.float64]:
        """Return full solver vector in sorted-node and UX..RZ order."""
        vector = np.zeros(_DOFS_PER_NODE * len(model.nodes), dtype=float)
        node_positions = {node_id: i for i, node_id in enumerate(sorted(model.nodes))}
        for node_id, load in self.nodal_loads.items():
            if node_id not in node_positions:
                raise ValueError(f"self-weight result references missing node {node_id}")
            start = _DOFS_PER_NODE * node_positions[node_id]
            vector[start : start + 3] += load.force
            vector[start + 3 : start + 6] += load.moment
        return vector

    def format_table(self) -> str:
        """Format member-type and grand totals in N and kN."""
        lines = [
            "Self-weight by member type",
            "Member type | Weight (N) | Weight (kN)",
            "------------+------------+------------",
        ]
        for member_type, weight in sorted(self.member_type_totals_n.items()):
            lines.append(
                f"{member_type} | {weight:.6f} | {weight / 1000.0:.6f}"
            )
        lines.append(
            f"GRAND TOTAL | {self.total_weight_n:.6f} | "
            f"{self.total_weight_n / 1000.0:.6f}"
        )
        return "\n".join(lines)


@dataclass(frozen=True)
class GravityPressureInput:
    """User-supplied gravity pressure, kept unverified until source review."""

    value_kpa: float
    units: str = "kPa"
    status: Literal["UNVERIFIED", "VERIFIED"] = "UNVERIFIED"
    source: str = ""

    def __post_init__(self) -> None:
        if (
            isinstance(self.value_kpa, bool)
            or not isinstance(self.value_kpa, (int, float))
            or not math.isfinite(self.value_kpa)
            or self.value_kpa < 0.0
        ):
            raise ValueError("gravity pressure must be finite and nonnegative")
        if self.units != "kPa":
            raise ValueError("gravity pressure inputs must use kPa")
        if self.status not in ("UNVERIFIED", "VERIFIED"):
            raise ValueError("gravity pressure status must be UNVERIFIED or VERIFIED")
        if self.status == "VERIFIED" and not self.source.strip():
            raise ValueError("verified gravity pressure input requires a source")


_SUPER_DEAD_COMPONENTS = (
    "floor_finish",
    "ceiling",
    "services",
    "partitions",
)
_PETRONAS_SKYBRIDGE_FLOORS = (41, 42)
_TOWER_FLOOR_MEMBER_TYPES = {"BEAM_CORE", "BEAM_PERIMETER", "GIRDER_RADIAL"}
_GRAVITY_FLOOR_HEIGHT_M = 3.0
_GRAVITY_LEVEL_TOLERANCE_M = 1e-6


@dataclass(frozen=True)
class GravityLoadInputs:
    """Unfactored user inputs for superimposed dead and live floor loads.

    Superimposed-dead values are separated into finish, ceiling, services, and
    partition components by floor type. All components and live-load pressures
    must be declared explicitly; an inapplicable component must be specified
    as zero rather than silently defaulted.
    """

    super_dead_kpa_by_component_and_floor_type: Mapping[
        str, Mapping[str, GravityPressureInput]
    ]
    live_kpa_by_floor_type: Mapping[str, GravityPressureInput]
    skybridge_nodal_tributary_areas_m2_by_floor: Mapping[
        int, Mapping[int, float]
    ]
    floor_type_by_floor: Optional[Mapping[int, str]] = None
    floor_dead_kpa_by_floor_type: Optional[
        Mapping[str, GravityPressureInput]
    ] = None


@dataclass(frozen=True)
class GravityCaseResult:
    """A basic gravity load case, solver vector, and auditable summary values."""

    load_case: LoadCase
    vector: NDArray[np.float64]
    total_vertical_load_kN: float
    loaded_member_count: int
    input_status: Literal["UNVERIFIED", "VERIFIED"]

    def __post_init__(self) -> None:
        vector = np.asarray(self.vector, dtype=float)
        if vector.ndim != 1 or not np.all(np.isfinite(vector)):
            raise ValueError("gravity case vector must be one-dimensional and finite")
        if not math.isfinite(self.total_vertical_load_kN) or self.total_vertical_load_kN < 0.0:
            raise ValueError("total vertical load must be finite and nonnegative")
        if type(self.loaded_member_count) is not int or self.loaded_member_count < 0:
            raise ValueError("loaded_member_count must be nonnegative")
        if self.input_status not in ("UNVERIFIED", "VERIFIED"):
            raise ValueError("input_status must be UNVERIFIED or VERIFIED")
        object.__setattr__(self, "vector", vector.copy())

    def store_on_model(self, model: StructuralModel) -> None:
        """Store this case as named nodal loads, marking model results stale."""
        expected = _DOFS_PER_NODE * len(model.nodes)
        if self.vector.shape != (expected,):
            raise ValueError(
                f"gravity case vector has {self.vector.size} DOFs; "
                f"model requires {expected}"
            )
        nodal_loads: Dict[int, Tuple[float, ...]] = {}
        for position, node_id in enumerate(sorted(model.nodes)):
            start = _DOFS_PER_NODE * position
            components = self.vector[start : start + _DOFS_PER_NODE]
            if np.any(components != 0.0):
                nodal_loads[node_id] = tuple(float(value) for value in components)
        model.set_load_case(self.load_case.name, nodal_loads)


@dataclass(frozen=True)
class GravityLoadCases:
    """Generated DEAD, SUPER DEAD, and LIVE cases with a printed summary."""

    dead: GravityCaseResult
    super_dead: GravityCaseResult
    live: GravityCaseResult

    def summary_table(self) -> str:
        lines = [
            "Gravity load summary (unfactored; downward load magnitudes)",
            "Case | Total vertical load (kN) | Loaded members | Input status",
            "-----+--------------------------+----------------+-------------",
        ]
        for result in (self.dead, self.super_dead, self.live):
            lines.append(
                f"{result.load_case.name} | {result.total_vertical_load_kN:.6f} | "
                f"{result.loaded_member_count} | {result.input_status}"
            )
        return "\n".join(lines)


def _tower_floor_ids(model: StructuralModel) -> Tuple[int, ...]:
    floors = set()
    for member in model.members.values():
        if member.member_type not in _TOWER_FLOOR_MEMBER_TYPES:
            continue
        start = model.nodes[member.start]
        end = model.nodes[member.end]
        if not math.isclose(
            start.z, end.z, rel_tol=0.0, abs_tol=_GRAVITY_LEVEL_TOLERANCE_M
        ):
            continue
        floor = round(start.z / _GRAVITY_FLOOR_HEIGHT_M)
        if floor > 0 and math.isclose(
            start.z,
            floor * _GRAVITY_FLOOR_HEIGHT_M,
            rel_tol=0.0,
            abs_tol=_GRAVITY_LEVEL_TOLERANCE_M,
        ):
            floors.add(floor)
    if not floors:
        raise ValueError("model has no identifiable tower floor framing")
    return tuple(sorted(floors))


def _pressure_for(
    values: Mapping[str, GravityPressureInput],
    floor_type: str,
    description: str,
) -> GravityPressureInput:
    if floor_type not in values:
        raise ValueError(
            f"{description} has no declared pressure for floor type {floor_type!r}"
        )
    pressure = values[floor_type]
    if not isinstance(pressure, GravityPressureInput):
        raise TypeError(
            f"{description} pressure for {floor_type!r} must be "
            "a GravityPressureInput"
        )
    return pressure


def _combine_status(
    pressures: Iterable[GravityPressureInput],
) -> Literal["UNVERIFIED", "VERIFIED"]:
    return (
        "VERIFIED"
        if all(pressure.status == "VERIFIED" for pressure in pressures)
        else "UNVERIFIED"
    )


def _member_loads_for_distribution(
    distribution: "FloorLoadDistribution",
) -> Tuple[MemberUniformLoad, ...]:
    member_loads = []
    for tower in distribution.towers.values():
        for record in tower.member_tributaries.values():
            if record.line_load_kN_m > 0.0:
                member_loads.append(
                    MemberUniformLoad(
                        member_id=record.member_id,
                        magnitude=record.line_load_kN_m * 1000.0,
                        direction=(0.0, 0.0, -1.0),
                        coordinate_system="global",
                    )
                )
    return tuple(member_loads)


def generate_gravity_load_cases(
    model: StructuralModel,
    inputs: GravityLoadInputs,
) -> GravityLoadCases:
    """Build unfactored DEAD, SUPER DEAD, and LIVE solver load vectors.

    Tower pressures use :func:`distribute_area_load`. Bridge-node tributary
    areas are supplied explicitly. D contains member self-weight and the
    optional floor dead-load pressure; SDL and live load remain separate.
    """
    from petronas_solver.loads.tributary import distribute_area_load

    if not isinstance(inputs, GravityLoadInputs):
        raise TypeError("inputs must be GravityLoadInputs")

    floor_ids = _tower_floor_ids(model)
    if inputs.floor_type_by_floor is None:
        roof_floor = floor_ids[-1]
        floor_type_by_floor = {
            floor: ("roof" if floor == roof_floor else "office")
            for floor in floor_ids
        }
    else:
        floor_type_by_floor = dict(inputs.floor_type_by_floor)
        if set(floor_type_by_floor) != set(floor_ids):
            raise ValueError(
                "floor_type_by_floor must classify every tower floor exactly once"
            )
    if any(not isinstance(value, str) or not value.strip() for value in floor_type_by_floor.values()):
        raise ValueError("every floor must have a nonempty floor type")
    if "roof" not in floor_type_by_floor.values():
        raise ValueError("at least one tower floor must be classified as 'roof'")

    components = inputs.super_dead_kpa_by_component_and_floor_type
    if set(components) != set(_SUPER_DEAD_COMPONENTS):
        raise ValueError(
            "super-dead inputs must explicitly include floor_finish, ceiling, "
            "services, and partitions"
        )

    required_types = set(floor_type_by_floor.values()) | {"skybridge"}
    for component in _SUPER_DEAD_COMPONENTS:
        declared_types = components[component]
        missing = required_types - set(declared_types)
        if missing:
            raise ValueError(
                f"super-dead component {component!r} is missing floor types "
                f"{sorted(missing)}"
            )
        for floor_type in required_types:
            _pressure_for(declared_types, floor_type, f"super-dead {component}")
    missing_live = required_types - set(inputs.live_kpa_by_floor_type)
    if missing_live:
        raise ValueError(
            f"live inputs are missing floor types {sorted(missing_live)}"
        )
    live_pressures = {
        floor_type: _pressure_for(
            inputs.live_kpa_by_floor_type, floor_type, "live"
        )
        for floor_type in required_types
    }
    if inputs.floor_dead_kpa_by_floor_type is None:
        dead_pressures = {
            floor_type: GravityPressureInput(0.0)
            for floor_type in required_types
        }
    else:
        missing_dead = required_types - set(inputs.floor_dead_kpa_by_floor_type)
        if missing_dead:
            raise ValueError(
                f"floor-dead inputs are missing floor types {sorted(missing_dead)}"
            )
        dead_pressures = {
            floor_type: _pressure_for(
                inputs.floor_dead_kpa_by_floor_type,
                floor_type,
                "floor dead",
            )
            for floor_type in required_types
        }

    bridge_areas = inputs.skybridge_nodal_tributary_areas_m2_by_floor
    if set(bridge_areas) != set(_PETRONAS_SKYBRIDGE_FLOORS):
        raise ValueError(
            "explicit skybridge nodal tributary areas are required at floors 41 and 42"
        )
    bridge_member_ids_by_node: Dict[int, set[int]] = {}
    for member in model.members.values():
        if member.member_type.startswith("BRIDGE_"):
            bridge_member_ids_by_node.setdefault(member.start, set()).add(member.id)
            bridge_member_ids_by_node.setdefault(member.end, set()).add(member.id)
    for floor, node_areas in bridge_areas.items():
        if not node_areas:
            raise ValueError(f"skybridge floor {floor} has no nodal tributary areas")
        for node_id, area in node_areas.items():
            if node_id not in model.nodes:
                raise ValueError(
                    f"skybridge floor {floor} references missing node {node_id}"
                )
            if not math.isfinite(area) or area < 0.0:
                raise ValueError(
                    f"skybridge tributary area at node {node_id} must be "
                    "finite and nonnegative"
                )
            if node_id not in bridge_member_ids_by_node:
                raise ValueError(
                    f"skybridge tributary node {node_id} is not connected to a "
                    "BRIDGE_ member"
                )
            expected_z = floor * _GRAVITY_FLOOR_HEIGHT_M
            if not math.isclose(
                model.nodes[node_id].z,
                expected_z,
                rel_tol=0.0,
                abs_tol=_GRAVITY_LEVEL_TOLERANCE_M,
            ):
                raise ValueError(
                    f"skybridge node {node_id} is not at floor {floor} "
                    f"(Z={expected_z:g} m)"
                )
        if not any(area > 0.0 for area in node_areas.values()):
            raise ValueError(
                f"skybridge floor {floor} must have positive total tributary area"
            )

    node_positions = {
        node_id: index for index, node_id in enumerate(sorted(model.nodes))
    }
    vector_size = _DOFS_PER_NODE * len(model.nodes)
    tower_distributions: Dict[
        Tuple[str, int], "FloorLoadDistribution"
    ] = {}
    for floor in floor_ids:
        floor_type = floor_type_by_floor[floor]
        super_dead_pressure = sum(
            components[component][floor_type].value_kpa
            for component in _SUPER_DEAD_COMPONENTS
        )
        tower_distributions[("super_dead", floor)] = distribute_area_load(
            model, floor, super_dead_pressure
        )
        live_pressure = live_pressures[floor_type].value_kpa
        tower_distributions[("live", floor)] = distribute_area_load(
            model, floor, live_pressure
        )

    def build_area_case(
        case_id: str,
        name: str,
        category: Literal["SuperDead", "Live"],
        pressure_by_floor_type: Mapping[str, GravityPressureInput],
        *,
        super_dead: bool,
    ) -> GravityCaseResult:
        vector = np.zeros(vector_size, dtype=float)
        loads: list[Union[MemberUniformLoad, FloorAreaLoad]] = []
        loaded_member_ids: set[int] = set()
        total_vertical_load_kN = 0.0
        used_pressures: list[GravityPressureInput] = []

        for floor in floor_ids:
            floor_type = floor_type_by_floor[floor]
            if super_dead:
                pressure_components = [
                    components[component][floor_type]
                    for component in _SUPER_DEAD_COMPONENTS
                ]
                pressure_kpa = sum(
                    pressure.value_kpa for pressure in pressure_components
                )
                used_pressures.extend(pressure_components)
            else:
                pressure = pressure_by_floor_type[floor_type]
                pressure_kpa = pressure.value_kpa
                used_pressures.append(pressure)
            distribution_key = "super_dead" if super_dead else "live"
            distribution = tower_distributions[(distribution_key, floor)]
            vector += distribution.as_vector(model)
            total_vertical_load_kN += distribution.total_load_kN
            loads.extend(_member_loads_for_distribution(distribution))
            if pressure_kpa > 0.0:
                for tower in distribution.towers.values():
                    loaded_member_ids.update(
                        record.member_id
                        for record in tower.member_tributaries.values()
                        if record.tributary_area_m2 > 0.0
                    )

        for floor in _PETRONAS_SKYBRIDGE_FLOORS:
            pressure_type = "skybridge"
            if super_dead:
                pressure_components = [
                    components[component][pressure_type]
                    for component in _SUPER_DEAD_COMPONENTS
                ]
                pressure_kpa = sum(
                    pressure.value_kpa for pressure in pressure_components
                )
                used_pressures.extend(pressure_components)
            else:
                pressure = pressure_by_floor_type[pressure_type]
                pressure_kpa = pressure.value_kpa
                used_pressures.append(pressure)
            intensity_n_m2 = pressure_kpa * 1000.0
            areas = bridge_areas[floor]
            loads.append(
                FloorAreaLoad(
                    floor=floor,
                    intensity=intensity_n_m2,
                    nodal_tributary_areas_m2=areas,
                )
            )
            for node_id, area in areas.items():
                start = _DOFS_PER_NODE * node_positions[node_id]
                vector[start + 2] -= intensity_n_m2 * area
            total_vertical_load_kN += pressure_kpa * sum(areas.values())
            if pressure_kpa > 0.0:
                for node_id in areas:
                    loaded_member_ids.update(bridge_member_ids_by_node[node_id])

        return GravityCaseResult(
            load_case=LoadCase(
                id=case_id,
                name=name,
                category=category,
                loads=tuple(loads),
            ),
            vector=vector,
            total_vertical_load_kN=total_vertical_load_kN,
            loaded_member_count=len(loaded_member_ids),
            input_status=_combine_status(used_pressures),
        )

    self_weight = self_weight_loads(model, direction="-Z")
    dead_vector = self_weight.as_vector(model)
    dead_loads: list[Load] = list(self_weight.nodal_loads.values())
    dead_total_kN = self_weight.total_weight_n / 1000.0
    dead_members = set(model.members)
    dead_pressures_used: list[GravityPressureInput] = []
    for floor in floor_ids:
        floor_type = floor_type_by_floor[floor]
        pressure = dead_pressures[floor_type]
        dead_pressures_used.append(pressure)
        distribution = distribute_area_load(model, floor, pressure.value_kpa)
        dead_vector += distribution.as_vector(model)
        dead_total_kN += distribution.total_load_kN
        dead_loads.extend(_member_loads_for_distribution(distribution))
    for floor in _PETRONAS_SKYBRIDGE_FLOORS:
        pressure = dead_pressures["skybridge"]
        dead_pressures_used.append(pressure)
        areas = bridge_areas[floor]
        intensity_n_m2 = pressure.value_kpa * 1000.0
        dead_loads.append(
            FloorAreaLoad(
                floor=floor,
                intensity=intensity_n_m2,
                nodal_tributary_areas_m2=areas,
            )
        )
        for node_id, area in areas.items():
            dead_vector[
                _DOFS_PER_NODE * node_positions[node_id] + 2
            ] -= intensity_n_m2 * area
            if area > 0.0 and pressure.value_kpa > 0.0:
                dead_members.update(bridge_member_ids_by_node[node_id])
        dead_total_kN += pressure.value_kpa * sum(areas.values())
    dead = GravityCaseResult(
        load_case=LoadCase(
            id="DEAD",
            name="DEAD - self-weight and floor DL",
            category="Dead",
            loads=tuple(dead_loads),
            self_weight_factor=1.0,
        ),
        vector=dead_vector,
        total_vertical_load_kN=dead_total_kN,
        loaded_member_count=len(dead_members),
        input_status=_combine_status(dead_pressures_used),
    )

    super_dead = build_area_case(
        "SUPER_DEAD",
        "SUPER DEAD - floor finish, ceiling, services, partitions",
        "SuperDead",
        {},
        super_dead=True,
    )
    live = build_area_case(
        "LIVE",
        "LIVE - floor, roof, and skybridge",
        "Live",
        live_pressures,
        super_dead=False,
    )
    cases = GravityLoadCases(dead=dead, super_dead=super_dead, live=live)
    print(cases.summary_table())
    return cases


def gravity_cases_from_model(model: StructuralModel) -> GravityLoadCases:
    """Rebuild the gravity result objects from named cases already in a model."""
    names = {
        "dead": (
            "DEAD - self-weight and floor DL",
            "DEAD - self-weight only",
            "Dead Load",
            "D",
        ),
        "super_dead": (
            "SUPER DEAD - floor finish, ceiling, services, partitions",
            "Super Dead Load",
            "Service Dead Load",
            "SD",
        ),
        "live": (
            "LIVE - floor, roof, and skybridge",
            "Live Load",
            "L",
        ),
    }
    positions = {
        node_id: position
        for position, node_id in enumerate(sorted(model.nodes))
    }
    results: Dict[str, GravityCaseResult] = {}
    categories = {
        "dead": ("DEAD", "Dead", 1.0),
        "super_dead": ("SUPER_DEAD", "SuperDead", 0.0),
        "live": ("LIVE", "Live", 0.0),
    }
    for key, candidates in names.items():
        case_name = next(
            (candidate for candidate in candidates if candidate in model.load_cases),
            None,
        )
        if case_name is None:
            raise ValueError(
                f"generate gravity loads first; no {key.replace('_', ' ')} "
                "basic case is stored in this model"
            )
        vector = np.asarray(model.get_load_case_vector(case_name), dtype=float)
        expected = _DOFS_PER_NODE * len(model.nodes)
        if vector.shape != (expected,) or not np.all(np.isfinite(vector)):
            raise ValueError(
                f"stored gravity case {case_name!r} must contain "
                f"{expected} finite DOFs"
            )
        nodal_loads = []
        nodal_vector = vector.reshape((-1, _DOFS_PER_NODE))
        for node_id, position in positions.items():
            components = nodal_vector[position]
            if np.any(components != 0.0):
                nodal_loads.append(
                    NodalLoad(
                        node_id=node_id,
                        force=tuple(float(value) for value in components[:3]),
                        moment=tuple(float(value) for value in components[3:]),
                    )
                )
        case_id, category, self_weight_factor = categories[key]
        results[key] = GravityCaseResult(
            load_case=LoadCase(
                id=case_id,
                name=case_name,
                category=category,
                loads=tuple(nodal_loads),
                self_weight_factor=self_weight_factor,
            ),
            vector=vector,
            total_vertical_load_kN=(
                -float(nodal_vector[:, 2].sum()) / 1000.0
            ),
            loaded_member_count=len(nodal_loads),
            input_status="UNVERIFIED",
        )
    return GravityLoadCases(
        dead=results["dead"],
        super_dead=results["super_dead"],
        live=results["live"],
    )


def validate_self_weight_assignment(load_cases: Iterable[LoadCase]) -> str:
    """Return the sole self-weight case ID, rejecting duplicate assignment.

    A zero factor means the case does not receive self-weight. Call this
    validation when assembling a complete set of basic load cases.
    """
    selected = [case for case in load_cases if case.self_weight_factor > 0.0]
    if len(selected) != 1:
        raise ValueError(
            "self-weight must be assigned to exactly one load case with a "
            "positive self_weight_factor"
        )
    return selected[0].id


def self_weight_loads(
    model: StructuralModel,
    direction: str = "-Z",
    *,
    material_path: Optional[Union[str, Path]] = None,
    section_path: Optional[Union[str, Path]] = None,
) -> SelfWeightResult:
    """Calculate equivalent nodal loads from ``A * L * unit weight``.

    Every member is counted once. Its global vertical distributed weight is
    integrated consistently to half the total vertical force at each end,
    with end couples for the transverse component on inclined members. Member
    releases are honored. The only supported gravity direction is global ``-Z``.
    """
    if direction != "-Z":
        raise ValueError("self-weight direction must be global '-Z'")
    if not model.members:
        raise ValueError("cannot calculate self-weight for a model with no members")

    accumulated = {
        node_id: np.zeros(6, dtype=float)
        for node_id in model.nodes
    }
    member_type_totals: Dict[str, float] = {}
    material_cache: Dict[str, MaterialProperties] = {}
    section_cache: Dict[str, SectionProperties] = {}
    total_weight = 0.0

    for member in model.members.values():
        if not member.material_label or not member.section_label:
            raise ValueError(
                f"member {member.id} requires material and section assignments "
                "to calculate self-weight"
            )
        if member.material_label not in material_cache:
            material_cache[member.material_label] = load_material(
                member.material_label, material_path
            )
        if member.section_label not in section_cache:
            section_cache[member.section_label] = load_section(
                member.section_label, section_path
            )
        material = material_cache[member.material_label]
        section = section_cache[member.section_label]
        if material.unit_weight_kN_m3 is None:
            raise ValueError(
                f"material {member.material_label!r} has no declared "
                "unit_weight_kN_m3 for self-weight"
            )
        unit_weight_n_m3 = material.unit_weight_kN_m3 * 1000.0
        if not math.isfinite(unit_weight_n_m3) or unit_weight_n_m3 <= 0.0:
            raise ValueError(
                f"material {member.material_label!r} unit weight must be positive"
            )
        node_i = model.nodes[member.start]
        node_j = model.nodes[member.end]
        point_i = np.asarray((node_i.x, node_i.y, node_i.z), dtype=float)
        point_j = np.asarray((node_j.x, node_j.y, node_j.z), dtype=float)
        length = float(np.linalg.norm(point_j - point_i))
        if length <= 0.0:
            raise ValueError(f"member {member.id} has zero length")
        line_weight = section.A_m2 * unit_weight_n_m3
        member_weight = line_weight * length
        total_weight += member_weight
        member_type_totals[member.member_type] = (
            member_type_totals.get(member.member_type, 0.0) + member_weight
        )

        axes = local_axes(point_i, point_j, member.beta_deg)
        transform = transformation_matrix(*axes)
        local_gravity = np.asarray(
            [np.dot((0.0, 0.0, -line_weight), axis) for axis in axes],
            dtype=float,
        )
        qx, qy, qz = local_gravity
        equivalent_local = np.zeros(12, dtype=float)
        equivalent_local[[0, 6]] = qx * length / 2.0
        equivalent_local[[1, 5, 7, 11]] = (
            qy * length / 2.0,
            qy * length**2 / 12.0,
            qy * length / 2.0,
            -qy * length**2 / 12.0,
        )
        equivalent_local[[2, 4, 8, 10]] = (
            qz * length / 2.0,
            -qz * length**2 / 12.0,
            qz * length / 2.0,
            qz * length**2 / 12.0,
        )
        for local_dof in range(3, 6):
            if member.releases_start[local_dof]:
                equivalent_local[local_dof] = 0.0
            if member.releases_end[local_dof]:
                equivalent_local[local_dof + 6] = 0.0
        equivalent_global = transform.T @ equivalent_local
        accumulated[member.start] += equivalent_global[:6]
        accumulated[member.end] += equivalent_global[6:]

    result = SelfWeightResult(
        nodal_loads={
            node_id: NodalLoad(
                node_id=node_id,
                force=tuple(float(value) for value in values[:3]),
                moment=tuple(float(value) for value in values[3:]),
            )
            for node_id, values in accumulated.items()
            if np.any(values != 0.0)
        },
        member_type_totals_n=member_type_totals,
        total_weight_n=total_weight,
    )
    print(result.format_table())
    return result
