"""Member force recovery and joint equilibrium reporting.

Local element axes follow :func:`petronas_solver.core.elements.local_axes`:
local x points from member start to end; local y and z form a right-handed
system. Displacements use ``(u, v, w, rx, ry, rz)`` at each end. End actions
are the element resisting nodal actions ``q = K_condensed d - f_condensed``;
the force exerted by the member on a joint is ``-q``. Section resultants are
the cut actions on the left segment needed to balance its end action and
member loads. The sign of each component follows its positive local axis and
the right-hand rule for moments.

Uniform and point member forces use N/m and N respectively. Resultant forces
are N and moments are N*m. Member couples are not currently represented by
the project member-load classes and are therefore not accepted here.
"""

from dataclasses import dataclass
import math
from os import PathLike
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from petronas_solver.core.elements import (
    ElementError,
    apply_releases,
    local_axes,
    local_stiffness,
    transformation_matrix,
)
from petronas_solver.core.model import Diaphragm, Member, StructuralModel
from petronas_solver.core.solver import (
    DiaphragmReaction,
    LoadCaseResult,
    SolverResult,
    build_floor_diaphragms,
    global_equilibrium_check,
)
from petronas_solver.loads.combinations import (
    CombinedResult,
    CombinationDefinition,
)
from petronas_solver.loads.cases import (
    MemberCoupleLoad,
    MemberPointLoad,
    MemberUniformLoad,
)
from petronas_solver.properties.libraries import (
    MaterialProperties,
    SectionProperties,
    load_material,
    load_section,
)


_DOFS_PER_NODE = 6
_DOF_NAMES = ("ux", "uy", "uz", "rx", "ry", "rz")
_FORCE_NAMES = ("axial", "shear_y", "shear_z", "torsion", "moment_y", "moment_z")
_CATALOG_PATH = Union[str, PathLike[str]]
MemberLoad = Union[MemberUniformLoad, MemberPointLoad, MemberCoupleLoad]


class ResultRecoveryError(ValueError):
    """Raised when member forces cannot be recovered from supplied results."""


@dataclass(frozen=True)
class SectionForceStation:
    """Internal force/moment resultants at one member station."""

    member_id: int
    position_m: float
    position_ratio: float
    axial_n: float
    shear_y_n: float
    shear_z_n: float
    torsion_n_m: float
    moment_y_n_m: float
    moment_z_n_m: float

    def value(self, quantity: str) -> float:
        """Return one force component by its documented name."""
        values = {
            "axial": self.axial_n,
            "shear_y": self.shear_y_n,
            "shear_z": self.shear_z_n,
            "torsion": self.torsion_n_m,
            "moment_y": self.moment_y_n_m,
            "moment_z": self.moment_z_n_m,
        }
        try:
            return values[quantity]
        except KeyError as error:
            raise ValueError(f"unknown section-force quantity {quantity!r}") from error


@dataclass(frozen=True)
class ForceExtreme:
    """Minimum or maximum station value and its location."""

    value: float
    position_m: float
    position_ratio: float


@dataclass(frozen=True)
class MemberEndForces:
    """End actions in local axes, ordered start then end, six DOFs each."""

    member_id: int
    local_end_forces: NDArray[np.float64]
    global_joint_actions: NDArray[np.float64]

    def __post_init__(self) -> None:
        local = np.asarray(self.local_end_forces, dtype=float)
        global_actions = np.asarray(self.global_joint_actions, dtype=float)
        if local.shape != (12,) or global_actions.shape != (12,):
            raise ValueError("member end-force arrays must each have 12 entries")
        object.__setattr__(self, "local_end_forces", local.copy())
        object.__setattr__(self, "global_joint_actions", global_actions.copy())

    def at_end(self, end: str) -> Mapping[str, float]:
        """Return the resisting nodal action components at ``start`` or ``end``."""
        if end not in ("start", "end"):
            raise ValueError("end must be 'start' or 'end'")
        offset = 0 if end == "start" else 6
        return {
            name: float(self.local_end_forces[offset + index])
            for index, name in enumerate(_DOF_NAMES)
        }


@dataclass(frozen=True)
class MemberForceRecovery:
    """Recovered member end actions, section stations, and station extrema."""

    end_forces: Mapping[int, MemberEndForces]
    stations: Mapping[int, Tuple[SectionForceStation, ...]]
    extrema: Mapping[Tuple[int, str], Tuple[ForceExtreme, ForceExtreme]]

    def extrema_for(
        self, member_id: int, quantity: str
    ) -> Tuple[ForceExtreme, ForceExtreme]:
        """Return ``(minimum, maximum)`` and their locations for a member."""
        try:
            return self.extrema[(member_id, quantity)]
        except KeyError as error:
            raise KeyError(
                f"no extrema for member {member_id}, quantity {quantity!r}"
            ) from error


@dataclass(frozen=True)
class JointEquilibrium:
    """Joint force balance with external loads, member actions, and reactions."""

    node_id: int
    applied_load: NDArray[np.float64]
    member_actions: Mapping[int, NDArray[np.float64]]
    reaction: NDArray[np.float64]
    diaphragm_reaction: NDArray[np.float64]
    residual: NDArray[np.float64]
    tolerance: float

    @property
    def is_balanced(self) -> bool:
        """Whether the six-DOF joint residual meets the stated tolerance."""
        return bool(np.linalg.norm(self.residual, ord=np.inf) <= self.tolerance)


@dataclass(frozen=True)
class JointDisplacementRow:
    """One joint's global translations (m) and rotations (rad)."""

    node_id: int
    ux_m: float
    uy_m: float
    uz_m: float
    rx_rad: float
    ry_rad: float
    rz_rad: float


@dataclass(frozen=True)
class DisplacementInput:
    """User-entered code/serviceability scalar with verification provenance."""

    value: Optional[float]
    units: str
    status: str = "UNVERIFIED"
    source: str = ""

    def __post_init__(self) -> None:
        if not self.units.strip():
            raise ValueError("input units must not be empty")
        if self.value is not None and (
            isinstance(self.value, bool) or not math.isfinite(self.value)
        ):
            raise ValueError("input value must be finite or None")
        if self.status not in ("UNVERIFIED", "VERIFIED"):
            raise ValueError("status must be UNVERIFIED or VERIFIED")
        if self.status == "VERIFIED" and not self.source.strip():
            raise ValueError("verified inputs require a source citation")


@dataclass(frozen=True)
class DisplacementDriftInputs:
    """Explicit adjustment, drift criterion, and serviceability basis.

    The adjustment is a user-entered multiplier; None means no adjusted drift
    is calculated. Both this multiplier and the project drift criterion default
    to UNVERIFIED/None. The serviceability basis must identify the applicable
    project or code serviceability check and should not be inferred by this
    analysis software.
    """

    displacement_adjustment: DisplacementInput = DisplacementInput(
        None, "dimensionless multiplier"
    )
    drift_criterion: DisplacementInput = DisplacementInput(
        None, "dimensionless drift ratio"
    )
    serviceability_basis: str = (
        "UNVERIFIED: declare the project serviceability basis before judging drift."
    )

    def __post_init__(self) -> None:
        if self.displacement_adjustment.units != "dimensionless multiplier":
            raise ValueError("displacement adjustment must be a dimensionless multiplier")
        if self.displacement_adjustment.value is not None and (
            self.displacement_adjustment.value <= 0.0
        ):
            raise ValueError("displacement adjustment must be positive")
        if self.drift_criterion.units != "dimensionless drift ratio":
            raise ValueError("drift criterion must be a dimensionless drift ratio")
        if self.drift_criterion.value is not None and (
            self.drift_criterion.value <= 0.0
        ):
            raise ValueError("drift criterion must be positive")
        if not self.serviceability_basis.strip():
            raise ValueError("serviceability_basis must not be empty")


@dataclass(frozen=True)
class FloorDisplacementRow:
    """Tower diaphragm-master position and displacement for one floor."""

    combination_id: str
    tower: str
    floor: int
    master_node: int
    elevation_m: float
    ux_m: float
    uy_m: float
    rz_rad: float
    adjusted_ux_m: Optional[float]
    adjusted_uy_m: Optional[float]
    adjusted_rz_rad: Optional[float]
    adjustment_status: str


@dataclass(frozen=True)
class InterStoryDriftRow:
    """Relative tower displacement between consecutive reported floors."""

    combination_id: str
    tower: str
    lower_floor: int
    upper_floor: int
    story_height_m: float
    delta_x_m: float
    delta_y_m: float
    drift_x: float
    drift_y: float
    resultant_drift: float
    adjusted_drift_x: Optional[float]
    adjusted_drift_y: Optional[float]
    adjusted_resultant_drift: Optional[float]
    governing_axis: str
    criterion_value: Optional[float]
    criterion_status: str


@dataclass(frozen=True)
class TowerDriftSummary:
    """Maximum directional drift and criterion status for one tower."""

    combination_id: str
    tower: str
    max_drift_ratio: float
    raw_max_drift_ratio: float
    governing_axis: str
    lower_floor: int
    upper_floor: int
    story_height_m: float
    criterion_value: Optional[float]
    criterion_status: str
    adjustment_status: str
    serviceability_basis: str


@dataclass(frozen=True)
class DisplacementDriftResult:
    """Joint, floor, story-drift, and per-tower summary for one combination."""

    combination_id: str
    joint_displacements: Tuple[JointDisplacementRow, ...]
    floor_displacements: Tuple[FloorDisplacementRow, ...]
    inter_story_drifts: Tuple[InterStoryDriftRow, ...]
    tower_summaries: Mapping[str, TowerDriftSummary]
    displacement_adjustment: DisplacementInput
    drift_criterion: DisplacementInput
    serviceability_basis: str


@dataclass(frozen=True)
class BuildingResponseCase:
    """Full nodal load and reaction vectors for one basic/combined case."""

    case_id: str
    loads: NDArray[np.float64]
    reactions: NDArray[np.float64]
    verification_status: str = "UNVERIFIED"

    def __post_init__(self) -> None:
        if not self.case_id.strip():
            raise ValueError("case_id must not be empty")
        if self.verification_status not in ("UNVERIFIED", "VERIFIED"):
            raise ValueError("verification_status must be VERIFIED or UNVERIFIED")
        for name in ("loads", "reactions"):
            values = np.asarray(getattr(self, name), dtype=float)
            if values.ndim != 1 or not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must be a finite one-dimensional vector")
            object.__setattr__(self, name, values.copy())

    @classmethod
    def from_solver_result(
        cls,
        case_id: str,
        loads: ArrayLike,
        result: SolverResult,
        *,
        solver_case_id: Optional[str] = None,
        verification_status: str = "UNVERIFIED",
    ) -> "BuildingResponseCase":
        """Pair the actual applied vector with a named solver reaction result."""
        selected_id = solver_case_id or case_id
        try:
            solver_case: LoadCaseResult = result.load_cases[selected_id]
        except KeyError as error:
            raise ResultRecoveryError(
                f"solver result has no case named {selected_id!r}"
            ) from error
        return cls(
            case_id=case_id,
            loads=np.asarray(loads, dtype=float),
            reactions=solver_case.reactions,
            verification_status=verification_status,
        )


@dataclass(frozen=True)
class StoryResponseRow:
    """Tower story shear and overturning moment about a story cut."""

    case_id: str
    tower: str
    lower_floor: int
    upper_floor: int
    cut_elevation_m: float
    story_shear_x_n: float
    story_shear_y_n: float
    overturning_moment_x_n_m: float
    overturning_moment_y_n_m: float


@dataclass(frozen=True)
class BaseShearRow:
    """Applied and support-reaction base-shear values, signed by global axis."""

    case_id: str
    tower: str
    applied_x_n: float
    applied_y_n: float
    support_reaction_x_n: float
    support_reaction_y_n: float
    resisted_x_n: float
    resisted_y_n: float
    residual_x_n: float
    residual_y_n: float


@dataclass(frozen=True)
class SupportReactionRow:
    """Six global reaction components at one support for one case."""

    case_id: str
    support_node_id: int
    tower: str
    fx_n: float
    fy_n: float
    fz_n: float
    mx_n_m: float
    my_n_m: float
    mz_n_m: float
    axes: str = "Global X, Y, Z; right-hand-rule moments"


@dataclass(frozen=True)
class GlobalBalance:
    """Global force/moment equilibrium residual and scale-aware tolerances."""

    case_id: str
    reference_point_m: Tuple[float, float, float]
    force_residual_n: NDArray[np.float64]
    moment_residual_n_m: NDArray[np.float64]
    force_tolerance_n: float
    moment_tolerance_n_m: float
    force_residual_norm_n: float
    moment_residual_norm_n_m: float

    @property
    def is_balanced(self) -> bool:
        """Whether force and moment infinity-norm residuals meet tolerances."""
        return bool(
            self.force_residual_norm_n <= self.force_tolerance_n
            and self.moment_residual_norm_n_m <= self.moment_tolerance_n_m
        )


@dataclass(frozen=True)
class BuildingResponseForCase:
    """Story response, base shear, reactions, and global balance for one case."""

    case_id: str
    verification_status: str
    story_responses: Tuple[StoryResponseRow, ...]
    base_shear: Tuple[BaseShearRow, ...]
    support_reactions: Tuple[SupportReactionRow, ...]
    global_balance: GlobalBalance


def local_to_global_forces(
    local_forces: ArrayLike,
    ex: ArrayLike,
    ey: ArrayLike,
    ez: ArrayLike,
) -> NDArray[np.float64]:
    """Transform local force/moment vectors to global coordinates.

    Accepts a three-component force, a six-component force/moment vector, or
    both element ends as a 12-component vector. The local axes are the rows of
    the local-from-global rotation matrix; therefore global components are
    obtained with its transpose.
    """
    values = np.asarray(local_forces, dtype=float)
    if values.shape not in ((3,), (6,), (12,)) or not np.all(np.isfinite(values)):
        raise ValueError("local_forces must be a finite vector of length 3, 6, or 12")
    transform = transformation_matrix(ex, ey, ez)
    if values.shape == (3,):
        rotation = transform[:3, :3]
        return rotation.T @ values
    return transform.T @ values


def _case_vector(model: StructuralModel, case: BuildingResponseCase, name: str) -> NDArray[np.float64]:
    expected = _DOFS_PER_NODE * len(model.nodes)
    vector = np.asarray(getattr(case, name), dtype=float)
    if vector.shape != (expected,) or not np.all(np.isfinite(vector)):
        raise ResultRecoveryError(
            f"case {case.case_id!r} {name} must be a finite vector of shape ({expected},)"
        )
    return vector


def _tower_for_point(
    point: NDArray[np.float64],
    tower_masters: Mapping[str, Sequence[NDArray[np.float64]]],
) -> str:
    candidates = [
        (
            float(np.min([np.linalg.norm(point[:2] - master[:2]) for master in masters])),
            tower,
        )
        for tower, masters in tower_masters.items()
    ]
    if not candidates:
        raise ResultRecoveryError("no diaphragm towers are available for attribution")
    return min(candidates)[1]


def _combine_building_response_cases(
    definition: CombinationDefinition,
    cases: Mapping[str, BuildingResponseCase],
) -> BuildingResponseCase:
    loads: Optional[NDArray[np.float64]] = None
    reactions: Optional[NDArray[np.float64]] = None
    for basic_id, term in definition.factors.items():
        if basic_id not in cases:
            raise ResultRecoveryError(
                f"combination {definition.id!r} requires missing response case {basic_id!r}"
            )
        factor = term.signed_factor(basic_id)
        basic = cases[basic_id]
        if loads is None:
            loads = np.zeros_like(basic.loads)
            reactions = np.zeros_like(basic.reactions)
        if basic.loads.shape != loads.shape or basic.reactions.shape != reactions.shape:
            raise ResultRecoveryError(
                f"response vector size mismatch in case {basic_id!r}"
            )
        loads += factor * basic.loads
        reactions += factor * basic.reactions
    if loads is None or reactions is None:
        raise ResultRecoveryError(
            f"combination {definition.id!r} contains no cases"
        )
    return BuildingResponseCase(
        definition.id,
        loads,
        reactions,
        verification_status=definition.status,
    )


def _read_displacement_values(values: Union[ArrayLike, CombinedResult]) -> NDArray[np.float64]:
    vector = values.displacements if isinstance(values, CombinedResult) else values
    return np.asarray(vector, dtype=float)


def joint_displacement_table(
    model: StructuralModel,
    displacements: ArrayLike,
) -> Tuple[JointDisplacementRow, ...]:
    """Return all joint global translations (m) and rotations (rad), by ID."""
    if model.results_stale:
        raise ResultRecoveryError(
            "model results are stale; solve the current model before reporting displacements"
        )
    values = _validate_displacements(model, displacements)
    rows = []
    for position, node_id in enumerate(sorted(model.nodes)):
        start = _DOFS_PER_NODE * position
        rows.append(
            JointDisplacementRow(
                node_id=node_id,
                ux_m=float(values[start]),
                uy_m=float(values[start + 1]),
                uz_m=float(values[start + 2]),
                rx_rad=float(values[start + 3]),
                ry_rad=float(values[start + 4]),
                rz_rad=float(values[start + 5]),
            )
        )
    return tuple(rows)


def _resolve_diaphragms(
    model: StructuralModel,
    diaphragms: Optional[Sequence[Diaphragm]],
    disabled_floors: Iterable[int],
) -> Tuple[Diaphragm, ...]:
    resolved = (
        tuple(diaphragms)
        if diaphragms is not None
        else build_floor_diaphragms(model, disabled_floors=disabled_floors)
    )
    for diaphragm in resolved:
        if diaphragm.master_node not in model.nodes:
            raise ResultRecoveryError(
                f"diaphragm {diaphragm.id} references missing master node "
                f"{diaphragm.master_node}"
            )
        if diaphragm.floor < 1:
            raise ResultRecoveryError(
                f"diaphragm {diaphragm.id} must represent a positive floor number"
            )
    pairs = [(diaphragm.tower, diaphragm.floor) for diaphragm in resolved]
    if len(set(pairs)) != len(pairs):
        raise ResultRecoveryError(
            "each tower/floor pair must have exactly one diaphragm master"
        )
    return tuple(sorted(resolved, key=lambda item: (item.tower, item.floor)))


def displacement_drift_report(
    model: StructuralModel,
    combinations: Mapping[str, Union[ArrayLike, CombinedResult]],
    *,
    inputs: DisplacementDriftInputs = DisplacementDriftInputs(),
    diaphragms: Optional[Sequence[Diaphragm]] = None,
    disabled_floors: Iterable[int] = (41, 42),
) -> Mapping[str, DisplacementDriftResult]:
    """Calculate joint displacements, diaphragm drift, and tower maxima.

    Each combination value is either a full solver displacement vector or a
    ``CombinedResult``. Inter-story height is calculated from master-node
    elevations, so skipped floors (including disabled skybridge diaphragms)
    use the actual vertical separation instead of an assumed 3.0 m. Raw drift
    is always reported. If an adjustment multiplier is supplied, adjusted
    values are also reported with that input's verification status. A criterion
    compares the largest absolute directional ratio (X or Y), not the vector
    resultant; it is NOT CHECKED when the criterion is unset. An UNVERIFIED
    criterion produces an explicitly provisional status, never a code-pass
    claim.
    """
    if model.results_stale:
        raise ResultRecoveryError(
            "model results are stale; solve the current model before reporting displacements"
        )
    if not combinations:
        raise ValueError("at least one named combination is required")
    for combination_id in combinations:
        if not isinstance(combination_id, str) or not combination_id.strip():
            raise ValueError("combination IDs must be nonempty strings")
    resolved = _resolve_diaphragms(model, diaphragms, disabled_floors)
    if not resolved:
        raise ResultRecoveryError("no tower diaphragm masters are available")

    node_positions = {node_id: index for index, node_id in enumerate(sorted(model.nodes))}
    result: Dict[str, DisplacementDriftResult] = {}
    for combination_id, combination_values in combinations.items():
        values = _validate_displacements(model, _read_displacement_values(combination_values))
        joint_rows = joint_displacement_table(model, values)
        floor_rows = []
        grouped: Dict[str, list[FloorDisplacementRow]] = {}
        for diaphragm in resolved:
            node = model.nodes[diaphragm.master_node]
            start = _DOFS_PER_NODE * node_positions[diaphragm.master_node]
            ux, uy, rz = (float(values[start]), float(values[start + 1]), float(values[start + 5]))
            factor = inputs.displacement_adjustment.value
            row = FloorDisplacementRow(
                combination_id=combination_id,
                tower=diaphragm.tower,
                floor=diaphragm.floor,
                master_node=diaphragm.master_node,
                elevation_m=float(node.z),
                ux_m=ux,
                uy_m=uy,
                rz_rad=rz,
                adjusted_ux_m=None if factor is None else ux * factor,
                adjusted_uy_m=None if factor is None else uy * factor,
                adjusted_rz_rad=None if factor is None else rz * factor,
                adjustment_status=inputs.displacement_adjustment.status,
            )
            floor_rows.append(row)
            grouped.setdefault(diaphragm.tower, []).append(row)

        drift_rows = []
        summaries: Dict[str, TowerDriftSummary] = {}
        criterion = inputs.drift_criterion
        criterion_status_prefix = (
            "VERIFIED"
            if criterion.status == "VERIFIED"
            else "UNVERIFIED"
        )
        for tower, tower_rows in grouped.items():
            tower_rows.sort(key=lambda row: (row.elevation_m, row.floor))
            for lower, upper in zip(tower_rows, tower_rows[1:]):
                height = upper.elevation_m - lower.elevation_m
                if not math.isfinite(height) or height <= 0.0:
                    raise ResultRecoveryError(
                        f"tower {tower} floors {lower.floor}-{upper.floor} "
                        "must have increasing elevations"
                    )
                dx = upper.ux_m - lower.ux_m
                dy = upper.uy_m - lower.uy_m
                drift_x = dx / height
                drift_y = dy / height
                axis, directional_drift = (
                    ("X", abs(drift_x))
                    if abs(drift_x) >= abs(drift_y)
                    else ("Y", abs(drift_y))
                )
                adjusted_x = (
                    None
                    if inputs.displacement_adjustment.value is None
                    else drift_x * inputs.displacement_adjustment.value
                )
                adjusted_y = (
                    None
                    if inputs.displacement_adjustment.value is None
                    else drift_y * inputs.displacement_adjustment.value
                )
                adjusted_ratio = (
                    None
                    if adjusted_x is None or adjusted_y is None
                    else max(abs(adjusted_x), abs(adjusted_y))
                )
                if criterion.value is None:
                    status = "NOT CHECKED"
                else:
                    criterion_ratio = (
                        directional_drift
                        if adjusted_ratio is None
                        else adjusted_ratio
                    )
                    adjustment_prefix = (
                        "ADJUSTED "
                        if inputs.displacement_adjustment.value is not None
                        else "RAW "
                    )
                    outcome = (
                        "EXCEEDS"
                        if criterion_ratio > criterion.value
                        else "WITHIN"
                    )
                    status = (
                        f"{outcome} {criterion_status_prefix} "
                        f"{adjustment_prefix}CRITERION"
                    )
                drift_rows.append(
                    InterStoryDriftRow(
                        combination_id=combination_id,
                        tower=tower,
                        lower_floor=lower.floor,
                        upper_floor=upper.floor,
                        story_height_m=height,
                        delta_x_m=dx,
                        delta_y_m=dy,
                        drift_x=drift_x,
                        drift_y=drift_y,
                        resultant_drift=math.hypot(drift_x, drift_y),
                        adjusted_drift_x=adjusted_x,
                        adjusted_drift_y=adjusted_y,
                        adjusted_resultant_drift=(
                            None
                            if adjusted_x is None or adjusted_y is None
                            else math.hypot(adjusted_x, adjusted_y)
                        ),
                        governing_axis=axis,
                        criterion_value=criterion.value,
                        criterion_status=status,
                    )
                )

            if tower_rows:
                if len(tower_rows) < 2:
                    raise ResultRecoveryError(
                        f"tower {tower} needs at least two diaphragm floors "
                        "to calculate inter-story drift"
                    )
                candidates = [
                    row
                    for row in drift_rows
                    if row.tower == tower and row.combination_id == combination_id
                ]

                def comparison_ratio(row: InterStoryDriftRow) -> float:
                    if (
                        row.adjusted_drift_x is not None
                        and row.adjusted_drift_y is not None
                    ):
                        return max(
                            abs(row.adjusted_drift_x),
                            abs(row.adjusted_drift_y),
                        )
                    return max(abs(row.drift_x), abs(row.drift_y))

                governing = max(
                    candidates,
                    key=comparison_ratio,
                )
                raw_max_ratio = max(
                    abs(governing.drift_x), abs(governing.drift_y)
                )
                max_ratio = (
                    raw_max_ratio
                    if governing.adjusted_drift_x is None
                    or governing.adjusted_drift_y is None
                    else max(
                        abs(governing.adjusted_drift_x),
                        abs(governing.adjusted_drift_y),
                    )
                )
                max_status = governing.criterion_status
                summaries[tower] = TowerDriftSummary(
                    combination_id=combination_id,
                    tower=tower,
                    max_drift_ratio=max_ratio,
                    raw_max_drift_ratio=raw_max_ratio,
                    governing_axis=governing.governing_axis,
                    lower_floor=governing.lower_floor,
                    upper_floor=governing.upper_floor,
                    story_height_m=governing.story_height_m,
                    criterion_value=criterion.value,
                    criterion_status=max_status,
                    adjustment_status=inputs.displacement_adjustment.status,
                    serviceability_basis=inputs.serviceability_basis,
                )

        result[combination_id] = DisplacementDriftResult(
            combination_id=combination_id,
            joint_displacements=joint_rows,
            floor_displacements=tuple(floor_rows),
            inter_story_drifts=tuple(drift_rows),
            tower_summaries=summaries,
            displacement_adjustment=inputs.displacement_adjustment,
            drift_criterion=inputs.drift_criterion,
            serviceability_basis=inputs.serviceability_basis,
        )
    return result


def format_drift_summary_table(
    reports: Mapping[str, DisplacementDriftResult],
) -> str:
    """Format the governing drift and floor range for each combination/tower."""
    if not reports:
        raise ValueError("at least one displacement-drift report is required")
    lines = [
        "Maximum inter-story drift by combination and tower",
        "Combination | Tower | Max ratio | Raw ratio | Axis | Story (lower-upper) | Criterion",
        "------------+-------+-----------+-----------+------+---------------------+----------",
    ]
    for combination_id, report in sorted(reports.items()):
        for tower, summary in sorted(report.tower_summaries.items()):
            lines.append(
                f"{combination_id} | {tower} | {summary.max_drift_ratio:.8g} | "
                f"{summary.raw_max_drift_ratio:.8g} | {summary.governing_axis} | "
                f"{summary.lower_floor}-{summary.upper_floor} | "
                f"{summary.criterion_status}"
            )
    basis = next(iter(reports.values())).serviceability_basis
    lines.append(f"Serviceability basis: {basis}")
    return "\n".join(lines)


def _global_resultant_about_point(
    model: StructuralModel,
    vector: NDArray[np.float64],
    ref_point: NDArray[np.float64],
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    force_total = np.zeros(3, dtype=float)
    moment_total = np.zeros(3, dtype=float)
    for position, node_id in enumerate(sorted(model.nodes)):
        start = _DOFS_PER_NODE * position
        force = vector[start : start + 3]
        moment = vector[start + 3 : start + 6]
        node = model.nodes[node_id]
        arm = np.asarray((node.x, node.y, node.z), dtype=float) - ref_point
        force_total += force
        moment_total += moment + np.cross(arm, force)
    return force_total, moment_total


def _tower_location_data(
    model: StructuralModel,
    diaphragms: Sequence[Diaphragm],
) -> Tuple[Dict[str, list[NDArray[np.float64]]], Dict[str, list[Tuple[int, float]]]]:
    tower_masters: Dict[str, list[NDArray[np.float64]]] = {}
    elevations: Dict[str, list[Tuple[int, float]]] = {}
    for diaphragm in diaphragms:
        node = model.nodes[diaphragm.master_node]
        point = np.asarray((node.x, node.y, node.z), dtype=float)
        tower_masters.setdefault(diaphragm.tower, []).append(point)
        elevations.setdefault(diaphragm.tower, []).append(
            (diaphragm.floor, float(node.z))
        )
    return (
        tower_masters,
        {tower: sorted(values) for tower, values in elevations.items()},
    )


def _support_towers(
    model: StructuralModel,
    tower_masters: Mapping[str, Sequence[NDArray[np.float64]]],
) -> Dict[str, list[int]]:
    result: Dict[str, list[int]] = {tower: [] for tower in tower_masters}
    for node_id in model.supports:
        node = model.nodes[node_id]
        point = np.asarray((node.x, node.y, node.z), dtype=float)
        tower = _tower_for_point(point, tower_masters)
        result[tower].append(node_id)
    return result


def _case_story_and_base_response(
    model: StructuralModel,
    case: BuildingResponseCase,
    tower_masters: Mapping[str, Sequence[NDArray[np.float64]]],
    elevations: Mapping[str, Sequence[Tuple[int, float]]],
    support_nodes_by_tower: Mapping[str, Sequence[int]],
    ref_point: NDArray[np.float64],
) -> Tuple[Tuple[StoryResponseRow, ...], Tuple[BaseShearRow, ...]]:
    loads = _case_vector(model, case, "loads")
    reactions = _case_vector(model, case, "reactions")
    node_positions = {node_id: index for index, node_id in enumerate(sorted(model.nodes))}
    support_positions = {
        node_id: _DOFS_PER_NODE * node_positions[node_id]
        for node_id in model.supports
    }

    nodal_events: Dict[str, list[Tuple[float, NDArray[np.float64], NDArray[np.float64]]]] = {
        tower: [] for tower in tower_masters
    }
    for node_id, position_index in node_positions.items():
        start = _DOFS_PER_NODE * position_index
        force = loads[start : start + 3]
        moment = loads[start + 3 : start + 6]
        if not np.any(force) and not np.any(moment):
            continue
        node = model.nodes[node_id]
        point = np.asarray((node.x, node.y, node.z), dtype=float)
        tower = _tower_for_point(point, tower_masters)
        nodal_events[tower].append((float(node.z), force.copy(), moment.copy()))

    story_rows = []
    base_rows = []
    for tower in sorted(tower_masters):
        tower_floors = elevations[tower]
        tower_support_nodes = support_nodes_by_tower.get(tower, ())
        if not tower_support_nodes:
            raise ResultRecoveryError(
                f"tower {tower!r} has no support nodes for base-response reporting"
            )
        grade_elevation = min(
            model.nodes[node_id].z for node_id in tower_support_nodes
        )
        grade_nodes = tuple(
            node_id
            for node_id in tower_support_nodes
            if math.isclose(
                model.nodes[node_id].z,
                grade_elevation,
                rel_tol=0.0,
                abs_tol=1e-6,
            )
        )
        levels = [(0, float(grade_elevation))]
        levels.extend(
            (floor, elevation)
            for floor, elevation in tower_floors
            if elevation > grade_elevation
        )
        levels.sort(key=lambda item: (item[1], item[0]))
        for (lower_floor, cut_elevation), (upper_floor, upper_elevation) in zip(
            levels, levels[1:]
        ):
            shear = np.zeros(3, dtype=float)
            overturning = np.zeros(3, dtype=float)
            for node_z, force, moment in nodal_events[tower]:
                if node_z < cut_elevation - 1e-9:
                    continue
                shear += force
                arm = np.asarray((0.0, 0.0, node_z - cut_elevation))
                overturning += moment + np.cross(arm, force)
            story_rows.append(
                StoryResponseRow(
                    case_id=case.case_id,
                    tower=tower,
                    lower_floor=lower_floor,
                    upper_floor=upper_floor,
                    cut_elevation_m=float(cut_elevation),
                    story_shear_x_n=float(shear[0]),
                    story_shear_y_n=float(shear[1]),
                    overturning_moment_x_n_m=float(overturning[0]),
                    overturning_moment_y_n_m=float(overturning[1]),
                )
            )

        applied = np.zeros(3, dtype=float)
        for node_z, force, _ in nodal_events[tower]:
            if node_z >= grade_elevation - 1e-9:
                applied += force
        support_reaction = np.zeros(3, dtype=float)
        for node_id in grade_nodes:
            start = support_positions[node_id]
            support_reaction += reactions[start : start + 3]
        resisted = -support_reaction
        base_rows.append(
            BaseShearRow(
                case_id=case.case_id,
                tower=tower,
                applied_x_n=float(applied[0]),
                applied_y_n=float(applied[1]),
                support_reaction_x_n=float(support_reaction[0]),
                support_reaction_y_n=float(support_reaction[1]),
                resisted_x_n=float(resisted[0]),
                resisted_y_n=float(resisted[1]),
                residual_x_n=float(applied[0] - resisted[0]),
                residual_y_n=float(applied[1] - resisted[1]),
            )
        )

    global_force, global_moment = _global_resultant_about_point(
        model, loads, ref_point
    )
    reaction_force, reaction_moment = _global_resultant_about_point(
        model, reactions, ref_point
    )
    base_rows.append(
        BaseShearRow(
            case_id=case.case_id,
            tower="GLOBAL",
            applied_x_n=float(global_force[0]),
            applied_y_n=float(global_force[1]),
            support_reaction_x_n=float(reaction_force[0]),
            support_reaction_y_n=float(reaction_force[1]),
            resisted_x_n=float(-reaction_force[0]),
            resisted_y_n=float(-reaction_force[1]),
            residual_x_n=float(global_force[0] + reaction_force[0]),
            residual_y_n=float(global_force[1] + reaction_force[1]),
        )
    )
    return tuple(story_rows), tuple(base_rows)


def _support_reaction_rows(
    model: StructuralModel,
    case: BuildingResponseCase,
    reactions: NDArray[np.float64],
    tower_masters: Mapping[str, Sequence[NDArray[np.float64]]],
) -> Tuple[SupportReactionRow, ...]:
    node_positions = {node_id: index for index, node_id in enumerate(sorted(model.nodes))}
    rows = []
    for node_id in sorted(model.supports):
        node = model.nodes[node_id]
        point = np.asarray((node.x, node.y, node.z), dtype=float)
        tower = _tower_for_point(point, tower_masters)
        start = _DOFS_PER_NODE * node_positions[node_id]
        values = reactions[start : start + 6]
        rows.append(
            SupportReactionRow(
                case_id=case.case_id,
                support_node_id=node_id,
                tower=tower,
                fx_n=float(values[0]),
                fy_n=float(values[1]),
                fz_n=float(values[2]),
                mx_n_m=float(values[3]),
                my_n_m=float(values[4]),
                mz_n_m=float(values[5]),
            )
        )
    return tuple(rows)


def building_response_report(
    model: StructuralModel,
    cases: Mapping[str, BuildingResponseCase],
    *,
    combinations: Optional[Mapping[str, CombinationDefinition]] = None,
    diaphragms: Optional[Sequence[Diaphragm]] = None,
    ref_point: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    absolute_force_tolerance_n: float = 1e-6,
    absolute_moment_tolerance_n_m: float = 1e-6,
    relative_tolerance: float = 1e-9,
) -> Mapping[str, BuildingResponseForCase]:
    """Report story shears, overturning, support reactions, and balance.

    Nodal force/moment vectors follow sorted node IDs and global
    ``(Fx, Fy, Fz, Mx, My, Mz)`` ordering. Tower/story allocation assigns each
    loaded node to its nearest diaphragm master in plan; this is a transparent
    tributary attribution convention, not a member-force story-cut analysis.
    Story shear at a cut is the sum of external nodal lateral forces at or
    above that elevation. Overturning is the sum of nodal couples and
    ``r x F`` about the horizontal cut through the tower's grade/story level.

    Absolute tolerances default to 1e-6 N and 1e-6 N*m; relative tolerance
    defaults to 1e-9 times the larger applied/reaction resultant. A report is
    balanced when the force and moment infinity-norm residuals each meet their
    respective scale-aware tolerances. Base shear is considered consistent
    when applied lateral load equals the negative support-reaction sum.
    """
    if model.results_stale:
        raise ResultRecoveryError(
            "model results are stale; solve the current model before reporting building response"
        )
    if not cases:
        raise ValueError("at least one solved load case is required")
    for tolerance, name in (
        (absolute_force_tolerance_n, "absolute_force_tolerance_n"),
        (absolute_moment_tolerance_n_m, "absolute_moment_tolerance_n_m"),
        (relative_tolerance, "relative_tolerance"),
    ):
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative")
    reference = np.asarray(ref_point, dtype=float)
    if reference.shape != (3,) or not np.all(np.isfinite(reference)):
        raise ValueError("ref_point must contain three finite global coordinates")
    if not model.supports:
        raise ResultRecoveryError("support reactions cannot be reported without supports")
    resolved = _resolve_diaphragms(model, diaphragms, disabled_floors=(41, 42))
    tower_masters, elevations = _tower_location_data(model, resolved)
    support_nodes_by_tower = _support_towers(model, tower_masters)
    all_cases: Dict[str, BuildingResponseCase] = {}
    for case_id, case in cases.items():
        if case_id != case.case_id:
            raise ValueError(
                f"case mapping key {case_id!r} does not match case ID {case.case_id!r}"
            )
        if not case_id.strip():
            raise ValueError("case IDs must not be empty")
        _case_vector(model, case, "loads")
        _case_vector(model, case, "reactions")
        all_cases[case_id] = case
    for combination_id, definition in (combinations or {}).items():
        if combination_id != definition.id:
            raise ValueError(
                f"combination mapping key {combination_id!r} does not match "
                f"definition ID {definition.id!r}"
            )
        if combination_id in all_cases:
            raise ValueError(f"duplicate response case ID {combination_id!r}")
        all_cases[combination_id] = _combine_building_response_cases(
            definition, cases
        )

    results: Dict[str, BuildingResponseForCase] = {}
    for case_id, case in all_cases.items():
        loads = _case_vector(model, case, "loads")
        reactions = _case_vector(model, case, "reactions")
        story_rows, base_rows = _case_story_and_base_response(
            model,
            case,
            tower_masters,
            elevations,
            support_nodes_by_tower,
            reference,
        )
        residual = global_equilibrium_check(
            model, loads, reactions, tuple(float(value) for value in reference)
        )
        applied_force, applied_moment = _global_resultant_about_point(
            model, loads, reference
        )
        reaction_force, reaction_moment = _global_resultant_about_point(
            model, reactions, reference
        )
        force_scale = max(
            float(np.linalg.norm(applied_force)),
            float(np.linalg.norm(reaction_force)),
            1.0,
        )
        moment_scale = max(
            float(np.linalg.norm(applied_moment)),
            float(np.linalg.norm(reaction_moment)),
            1.0,
        )
        force_tolerance = absolute_force_tolerance_n + relative_tolerance * force_scale
        moment_tolerance = (
            absolute_moment_tolerance_n_m + relative_tolerance * moment_scale
        )
        force_residual = residual.force_residual.copy()
        moment_residual = residual.moment_residual.copy()
        balance = GlobalBalance(
            case_id=case_id,
            reference_point_m=tuple(float(value) for value in reference),
            force_residual_n=force_residual,
            moment_residual_n_m=moment_residual,
            force_tolerance_n=force_tolerance,
            moment_tolerance_n_m=moment_tolerance,
            force_residual_norm_n=float(np.linalg.norm(force_residual, ord=np.inf)),
            moment_residual_norm_n_m=float(
                np.linalg.norm(moment_residual, ord=np.inf)
            ),
        )
        results[case_id] = BuildingResponseForCase(
            case_id=case_id,
            verification_status=case.verification_status,
            story_responses=story_rows,
            base_shear=base_rows,
            support_reactions=_support_reaction_rows(
                model, case, reactions, tower_masters
            ),
            global_balance=balance,
        )
    return results


def format_building_response_table(
    reports: Mapping[str, BuildingResponseForCase],
) -> str:
    """Format base shear and global balance status for the provided cases."""
    if not reports:
        raise ValueError("at least one building-response report is required")
    lines = [
        "Building response: base shear and global equilibrium",
        "Case | Tower | Applied Vx (N) | Applied Vy (N) | Resisted Vx (N) | Resisted Vy (N) | Residual (N)",
        "-----+-------+---------------+---------------+----------------+----------------+-------------",
    ]
    for case_id, report in sorted(reports.items()):
        for base in report.base_shear:
            lines.append(
                f"{case_id} | {base.tower} | {base.applied_x_n:.8g} | "
                f"{base.applied_y_n:.8g} | {base.resisted_x_n:.8g} | "
                f"{base.resisted_y_n:.8g} | "
                f"({base.residual_x_n:.4g}, {base.residual_y_n:.4g})"
            )
        balance = report.global_balance
        lines.append(
            f"  Balance: F_res={balance.force_residual_norm_n:.4g} N "
            f"(tol {balance.force_tolerance_n:.4g} N), "
            f"M_res={balance.moment_residual_norm_n_m:.4g} N*m "
            f"(tol {balance.moment_tolerance_n_m:.4g} N*m): "
            f"{'BALANCED' if balance.is_balanced else 'NOT BALANCED'}"
        )
    return "\n".join(lines)


def _member_local_stiffness(
    member: Member,
    model: StructuralModel,
    material: MaterialProperties,
    section: SectionProperties,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], float]:
    if member.start not in model.nodes or member.end not in model.nodes:
        raise ResultRecoveryError(
            f"member {member.id} references a node missing from the model"
        )
    point_i = np.asarray(
        (model.nodes[member.start].x, model.nodes[member.start].y, model.nodes[member.start].z),
        dtype=float,
    )
    point_j = np.asarray(
        (model.nodes[member.end].x, model.nodes[member.end].y, model.nodes[member.end].z),
        dtype=float,
    )
    length = float(np.linalg.norm(point_j - point_i))
    if not math.isfinite(length) or length <= 0.0:
        raise ResultRecoveryError(f"member {member.id} has zero or invalid length")
    axes = local_axes(point_i, point_j, member.beta_deg)
    stiffness = local_stiffness(
        material.E_pa,
        material.G_pa,
        section.A_m2,
        section.Iy_m4,
        section.Iz_m4,
        section.J_m4,
        length,
    )
    return stiffness, transformation_matrix(*axes), length


def _validate_displacements(model: StructuralModel, displacements: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(displacements, dtype=float)
    expected = _DOFS_PER_NODE * len(model.nodes)
    if values.shape != (expected,) or not np.all(np.isfinite(values)):
        raise ResultRecoveryError(
            f"displacements must be a finite vector of shape ({expected},)"
        )
    return values


def _validate_member_loads(
    model: StructuralModel,
    member_loads: Optional[Union[Mapping[int, Sequence[MemberLoad]], Iterable[MemberLoad]]],
) -> Dict[int, Tuple[MemberLoad, ...]]:
    if member_loads is None:
        return {}
    grouped: Dict[int, list[MemberLoad]] = {}
    if isinstance(member_loads, Mapping):
        for member_id, loads in member_loads.items():
            if member_id not in model.members:
                raise ResultRecoveryError(
                    f"member-load mapping references missing member {member_id}"
                )
            for load in loads:
                if not isinstance(
                    load, (MemberUniformLoad, MemberPointLoad, MemberCoupleLoad)
                ):
                    raise TypeError(
                        "member loads must be MemberUniformLoad or MemberPointLoad"
                    )
                if load.member_id != member_id:
                    raise ResultRecoveryError(
                        f"load for member {load.member_id} is stored under {member_id}"
                    )
                grouped.setdefault(member_id, []).append(load)
    else:
        for load in member_loads:
            if not isinstance(
                load, (MemberUniformLoad, MemberPointLoad, MemberCoupleLoad)
            ):
                raise TypeError(
                    "member loads must be MemberUniformLoad or MemberPointLoad"
                )
            if load.member_id not in model.members:
                raise ResultRecoveryError(
                    f"member load references missing member {load.member_id}"
                )
            grouped.setdefault(load.member_id, []).append(load)
    return {member_id: tuple(loads) for member_id, loads in grouped.items()}


def _load_vector_local(
    load: MemberLoad,
    axes: Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    length: float,
) -> NDArray[np.float64]:
    direction = np.asarray(load.direction, dtype=float)
    if load.coordinate_system == "global":
        direction = np.asarray([float(np.dot(direction, axis)) for axis in axes])
    force = load.magnitude * direction
    vector = np.zeros(12, dtype=float)
    if isinstance(load, MemberUniformLoad):
        vector[[0, 6]] += force[0] * length / 2.0
        vector[[1, 5, 7, 11]] += (
            force[1] * length / 2.0,
            force[1] * length**2 / 12.0,
            force[1] * length / 2.0,
            -force[1] * length**2 / 12.0,
        )
        vector[[2, 4, 8, 10]] += (
            force[2] * length / 2.0,
            -force[2] * length**2 / 12.0,
            force[2] * length / 2.0,
            force[2] * length**2 / 12.0,
        )
        return vector

    if isinstance(load, MemberCoupleLoad):
        ratio = load.position_ratio
        moment = load.magnitude * direction
        vector[3] += moment[0] * (1.0 - ratio)
        vector[9] += moment[0] * ratio
        d_shape_y = np.asarray(
            (
                (-6.0 * ratio + 6.0 * ratio**2) / length,
                1.0 - 4.0 * ratio + 3.0 * ratio**2,
                (6.0 * ratio - 6.0 * ratio**2) / length,
                -2.0 * ratio + 3.0 * ratio**2,
            )
        )
        d_shape_z = np.asarray(
            (
                (6.0 * ratio - 6.0 * ratio**2) / length,
                1.0 - 4.0 * ratio + 3.0 * ratio**2,
                (-6.0 * ratio + 6.0 * ratio**2) / length,
                -2.0 * ratio + 3.0 * ratio**2,
            )
        )
        vector[[1, 5, 7, 11]] += moment[2] * d_shape_y
        vector[[2, 4, 8, 10]] += moment[1] * d_shape_z
        return vector

    ratio = load.position_ratio
    vector[0] += force[0] * (1.0 - ratio)
    vector[6] += force[0] * ratio
    shape_y = np.asarray(
        (
            1.0 - 3.0 * ratio**2 + 2.0 * ratio**3,
            length * (ratio - 2.0 * ratio**2 + ratio**3),
            3.0 * ratio**2 - 2.0 * ratio**3,
            length * (-ratio**2 + ratio**3),
        )
    )
    vector[[1, 5, 7, 11]] += force[1] * shape_y
    shape_z = np.asarray(
        (
            1.0 - 3.0 * ratio**2 + 2.0 * ratio**3,
            -length * (ratio - 2.0 * ratio**2 + ratio**3),
            3.0 * ratio**2 - 2.0 * ratio**3,
            -length * (-ratio**2 + ratio**3),
        )
    )
    vector[[2, 4, 8, 10]] += force[2] * shape_z
    return vector


def _condense_member_load(
    stiffness: NDArray[np.float64],
    member: Member,
    equivalent_load: NDArray[np.float64],
) -> NDArray[np.float64]:
    released = np.asarray(member.releases_start + member.releases_end, dtype=bool)
    released_dofs = np.flatnonzero(released)
    if not released_dofs.size:
        return equivalent_load
    retained_dofs = np.flatnonzero(~released)
    k_rr = stiffness[np.ix_(retained_dofs, retained_dofs)]
    k_rq = stiffness[np.ix_(retained_dofs, released_dofs)]
    k_qq = stiffness[np.ix_(released_dofs, released_dofs)]
    try:
        condensed = equivalent_load[retained_dofs] - k_rq @ np.linalg.solve(
            k_qq, equivalent_load[released_dofs]
        )
    except np.linalg.LinAlgError as error:
        raise ResultRecoveryError(
            f"cannot condense member loads for member {member.id}"
        ) from error
    result = np.zeros(12, dtype=float)
    result[retained_dofs] = condensed
    return result


def _member_load_effects(
    member: Member,
    loads: Sequence[MemberLoad],
    axes: Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    length: float,
    stiffness: NDArray[np.float64],
) -> NDArray[np.float64]:
    equivalent = np.zeros(12, dtype=float)
    for load in loads:
        equivalent += _load_vector_local(load, axes, length)
    return _condense_member_load(stiffness, member, equivalent)


def member_load_equivalent_vector(
    model: StructuralModel,
    member_loads: Union[Mapping[int, Sequence[MemberLoad]], Iterable[MemberLoad]],
    *,
    material_path: Optional[_CATALOG_PATH] = None,
    section_path: Optional[_CATALOG_PATH] = None,
) -> NDArray[np.float64]:
    """Assemble consistent nodal loads from member loads in solver DOF order.

    Use this vector as part of the load passed to :func:`core.solver.solve`,
    then pass the same member-load objects to :func:`member_end_forces`.
    Member-end releases are statically condensed for both operations.
    """
    grouped = _validate_member_loads(model, member_loads)
    vector = np.zeros(_DOFS_PER_NODE * len(model.nodes), dtype=float)
    node_position = {node_id: index for index, node_id in enumerate(sorted(model.nodes))}
    material_cache: Dict[str, MaterialProperties] = {}
    section_cache: Dict[str, SectionProperties] = {}
    for member_id, loads in grouped.items():
        member = model.members[member_id]
        if not member.material_label or not member.section_label:
            raise ResultRecoveryError(
                f"member {member_id} requires material and section assignments"
            )
        if member.material_label not in material_cache:
            material_cache[member.material_label] = load_material(
                member.material_label, material_path
            )
        if member.section_label not in section_cache:
            section_cache[member.section_label] = load_section(
                member.section_label, section_path
            )
        raw_stiffness, transform, length = _member_local_stiffness(
            member,
            model,
            material_cache[member.material_label],
            section_cache[member.section_label],
        )
        axes = local_axes(
            (model.nodes[member.start].x, model.nodes[member.start].y, model.nodes[member.start].z),
            (model.nodes[member.end].x, model.nodes[member.end].y, model.nodes[member.end].z),
            member.beta_deg,
        )
        local_load = _member_load_effects(
            member, loads, axes, length, raw_stiffness
        )
        global_load = transform.T @ local_load
        start = _DOFS_PER_NODE * node_position[member.start]
        end = _DOFS_PER_NODE * node_position[member.end]
        vector[start : start + 6] += global_load[:6]
        vector[end : end + 6] += global_load[6:]
    return vector


def _section_resultants(
    start_action: NDArray[np.float64],
    loads: Sequence[MemberLoad],
    axes: Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    length: float,
    x: float,
    position_ratio: float,
) -> Tuple[float, float, float, float, float, float]:
    force = start_action[:3].copy()
    moment = start_action[3:].copy()
    moment += np.cross(np.asarray((-x, 0.0, 0.0)), start_action[:3])
    for load in loads:
        direction = np.asarray(load.direction, dtype=float)
        if load.coordinate_system == "global":
            direction = np.asarray(
                [float(np.dot(direction, axis)) for axis in axes], dtype=float
            )
        load_force = load.magnitude * direction
        if isinstance(load, MemberUniformLoad):
            loaded_length = min(max(x, 0.0), length)
            force += load_force * loaded_length
            moment += np.cross(
                np.asarray((loaded_length * (loaded_length / 2.0 - x), 0.0, 0.0)),
                load_force,
            )
        elif isinstance(load, MemberPointLoad):
            load_x = load.position_ratio * length
            is_at_station = load.position_ratio == position_ratio
            include_point = load.position_ratio < position_ratio or (
                is_at_station and position_ratio < 1.0
            )
            if include_point:
                force += load_force
                moment += np.cross(np.asarray((load_x - x, 0.0, 0.0)), load_force)
        else:
            load_x = load.position_ratio * length
            is_at_station = load.position_ratio == position_ratio
            include_couple = load.position_ratio < position_ratio or (
                is_at_station and position_ratio < 1.0
            )
            if include_couple:
                moment += load.magnitude * direction
    components = -np.concatenate((force, moment))
    return tuple(float(value) for value in components)


def _extrema_for_stations(
    member_id: int,
    stations: Sequence[SectionForceStation],
) -> Dict[Tuple[int, str], Tuple[ForceExtreme, ForceExtreme]]:
    result: Dict[Tuple[int, str], Tuple[ForceExtreme, ForceExtreme]] = {}
    for quantity in _FORCE_NAMES:
        values = [(station.value(quantity), station) for station in stations]
        minimum, minimum_station = min(values, key=lambda item: item[0])
        maximum, maximum_station = max(values, key=lambda item: item[0])
        result[(member_id, quantity)] = (
            ForceExtreme(minimum, minimum_station.position_m, minimum_station.position_ratio),
            ForceExtreme(maximum, maximum_station.position_m, maximum_station.position_ratio),
        )
    return result


def member_end_forces(
    model: StructuralModel,
    displacements: ArrayLike,
    *,
    member_loads: Optional[
        Union[Mapping[int, Sequence[MemberLoad]], Iterable[MemberLoad]]
    ] = None,
    stations: int = 11,
    material_path: Optional[_CATALOG_PATH] = None,
    section_path: Optional[_CATALOG_PATH] = None,
) -> MemberForceRecovery:
    """Recover local member end actions and section-force diagrams.

    ``displacements`` is the full sorted-node vector in ``(UX, UY, UZ, RX,
    RY, RZ)`` order. Member loads are optional; when present, use the same
    loads that were assembled by :func:`member_load_equivalent_vector`.
    Stations include both ends, regular subdivisions, and both sides of every
    interior point-load location. The exact point-load station uses the
    right-side shear value; at the member end, an endpoint point load is
    excluded from the section just inside the member.

    The returned end forces are resisting nodal actions in the order
    ``(Fx, Fy, Fz, Mx, My, Mz)`` at start then end. Released end DOFs have
    exactly zero reported action. Extrema are sampled at the returned stations;
    for a point-load discontinuity, the load location uses the right-side
    value and the adjacent station approaches it from the left.
    """
    if type(stations) is not int or stations < 2:
        raise ValueError("stations must be an integer of at least 2")
    if model.results_stale:
        raise ResultRecoveryError(
            "model results are stale; solve the current model before recovering forces"
        )
    displacement = _validate_displacements(model, displacements)
    grouped_loads = _validate_member_loads(model, member_loads)
    node_position = {node_id: index for index, node_id in enumerate(sorted(model.nodes))}
    material_cache: Dict[str, MaterialProperties] = {}
    section_cache: Dict[str, SectionProperties] = {}
    end_results: Dict[int, MemberEndForces] = {}
    station_results: Dict[int, Tuple[SectionForceStation, ...]] = {}
    extrema: Dict[Tuple[int, str], Tuple[ForceExtreme, ForceExtreme]] = {}

    for member_id, member in model.members.items():
        if not member.material_label or not member.section_label:
            raise ResultRecoveryError(
                f"member {member_id} requires material and section assignments"
            )
        if member.material_label not in material_cache:
            material_cache[member.material_label] = load_material(
                member.material_label, material_path
            )
        if member.section_label not in section_cache:
            section_cache[member.section_label] = load_section(
                member.section_label, section_path
            )
        raw_stiffness, transform, length = _member_local_stiffness(
            member,
            model,
            material_cache[member.material_label],
            section_cache[member.section_label],
        )
        axes = local_axes(
            (model.nodes[member.start].x, model.nodes[member.start].y, model.nodes[member.start].z),
            (model.nodes[member.end].x, model.nodes[member.end].y, model.nodes[member.end].z),
            member.beta_deg,
        )
        indices = (
            tuple(
                _DOFS_PER_NODE * node_position[member.start] + dof
                for dof in range(_DOFS_PER_NODE)
            )
            + tuple(
                _DOFS_PER_NODE * node_position[member.end] + dof
                for dof in range(_DOFS_PER_NODE)
            )
        )
        local_displacement = transform @ displacement[np.asarray(indices)]
        loads = grouped_loads.get(member_id, ())
        equivalent_load = np.zeros(12, dtype=float)
        for load in loads:
            equivalent_load += _load_vector_local(load, axes, length)
        equivalent_load = _condense_member_load(
            raw_stiffness, member, equivalent_load
        )
        try:
            stiffness = apply_releases(
                raw_stiffness, member.releases_start, member.releases_end
            )
        except ElementError as error:
            raise ResultRecoveryError(
                f"cannot apply releases for member {member_id}: {error}"
            ) from error
        local_actions = stiffness @ local_displacement - equivalent_load
        released = np.asarray(
            member.releases_start + member.releases_end, dtype=bool
        )
        local_actions[released] = 0.0
        global_actions = local_to_global_forces(local_actions, *axes)
        end_results[member_id] = MemberEndForces(
            member_id=member_id,
            local_end_forces=local_actions,
            global_joint_actions=global_actions,
        )

        ratios = set(float(value) for value in np.linspace(0.0, 1.0, stations))
        for load in loads:
            if (
                isinstance(load, (MemberPointLoad, MemberCoupleLoad))
                and load.position_ratio > 0.0
            ):
                ratios.add(float(np.nextafter(load.position_ratio, 0.0)))
                ratios.add(load.position_ratio)
        member_stations = []
        for ratio in sorted(ratios):
            position = ratio * length
            components = _section_resultants(
                local_actions[:6], loads, axes, length, position, ratio
            )
            member_stations.append(
                SectionForceStation(
                    member_id=member_id,
                    position_m=position,
                    position_ratio=ratio,
                    axial_n=components[0],
                    shear_y_n=components[1],
                    shear_z_n=components[2],
                    torsion_n_m=components[3],
                    moment_y_n_m=components[4],
                    moment_z_n_m=components[5],
                )
            )
        station_results[member_id] = tuple(member_stations)
        extrema.update(_extrema_for_stations(member_id, member_stations))

    return MemberForceRecovery(
        end_forces=end_results,
        stations=station_results,
        extrema=extrema,
    )


def joint_equilibrium(
    model: StructuralModel,
    recovery: MemberForceRecovery,
    node_id: int,
    applied_loads: ArrayLike,
    reactions: ArrayLike,
    *,
    diaphragm_reactions: Optional[Mapping[int, DiaphragmReaction]] = None,
    tolerance: float = 1e-6,
) -> JointEquilibrium:
    """Report and check six-DOF equilibrium at one node.

    The full applied-load and reaction vectors use sorted-node order and
    ``(UX, UY, UZ, RX, RY, RZ)``. Member actions are transformed to global axes
    and negated from the recovered resisting nodal action, i.e. they are the
    actions exerted by connected members on the joint.     Diaphragm constraint reactions may be supplied from
    ``LoadCaseResult.diaphragm_reactions``. They are reported separately from
    support reactions and included in the equilibrium residual.
    """
    if model.results_stale:
        raise ResultRecoveryError(
            "model results are stale; solve the current model before checking equilibrium"
        )
    if node_id not in model.nodes:
        raise ResultRecoveryError(f"joint equilibrium references missing node {node_id}")
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be positive and finite")
    expected = _DOFS_PER_NODE * len(model.nodes)
    loads = np.asarray(applied_loads, dtype=float)
    reaction_vector = np.asarray(reactions, dtype=float)
    if (
        loads.shape != (expected,)
        or reaction_vector.shape != (expected,)
        or not np.all(np.isfinite(loads))
        or not np.all(np.isfinite(reaction_vector))
    ):
        raise ResultRecoveryError(
            f"applied_loads and reactions must be finite vectors of shape ({expected},)"
        )
    node_position = {candidate: index for index, candidate in enumerate(sorted(model.nodes))}
    start = _DOFS_PER_NODE * node_position[node_id]
    applied_at_joint = loads[start : start + 6].copy()
    reaction_at_joint = reaction_vector[start : start + 6].copy()
    diaphragm_reaction_at_joint = np.zeros(6, dtype=float)
    if diaphragm_reactions:
        for diaphragm_reaction in diaphragm_reactions.values():
            node_reaction = diaphragm_reaction.node_reactions.get(node_id)
            if node_reaction is not None:
                diaphragm_reaction_at_joint += node_reaction
    member_actions: Dict[int, NDArray[np.float64]] = {}
    for member_id, member in model.members.items():
        if member.start == node_id:
            member_actions[member_id] = -recovery.end_forces[
                member_id
            ].global_joint_actions[:6].copy()
        elif member.end == node_id:
            member_actions[member_id] = -recovery.end_forces[
                member_id
            ].global_joint_actions[6:].copy()
    residual = (
        applied_at_joint
        + reaction_at_joint
        + diaphragm_reaction_at_joint
    )
    for action in member_actions.values():
        residual += action
    return JointEquilibrium(
        node_id=node_id,
        applied_load=applied_at_joint,
        member_actions=member_actions,
        reaction=reaction_at_joint,
        diaphragm_reaction=diaphragm_reaction_at_joint,
        residual=residual,
        tolerance=tolerance,
    )


def plot_member_local_axes(
    model: StructuralModel,
    member_id: int,
    *,
    ax: Optional[object] = None,
):
    """Plot a member with its local x/y/z axes and return ``(figure, axes)``."""
    import matplotlib.pyplot as plt

    if member_id not in model.members:
        raise ResultRecoveryError(f"cannot plot missing member {member_id}")
    member = model.members[member_id]
    node_i = model.nodes[member.start]
    node_j = model.nodes[member.end]
    start = np.asarray((node_i.x, node_i.y, node_i.z), dtype=float)
    end = np.asarray((node_j.x, node_j.y, node_j.z), dtype=float)
    axes = local_axes(start, end, member.beta_deg)
    if ax is None:
        figure = plt.figure()
        ax = figure.add_subplot(111, projection="3d")
    else:
        figure = ax.figure
    ax.plot(*np.column_stack((start, end)), color="black", linewidth=2)
    scale = max(float(np.linalg.norm(end - start)) * 0.35, 0.1)
    colors = ("tab:red", "tab:green", "tab:blue")
    for axis, color, label in zip(axes, colors, ("x", "y", "z")):
        ax.quiver(*start, *axis, length=scale, color=color, normalize=True)
        ax.text(*(start + scale * axis), f"local {label}", color=color)
    ax.text(*start, "i")
    ax.text(*end, "j")
    ax.set_xlabel("Global X (m)")
    ax.set_ylabel("Global Y (m)")
    ax.set_zlabel("Global Z (m)")
    ax.set_title(f"Member {member_id}: right-handed local axes")
    return figure, ax
