"""Sparse 3D frame stiffness assembly and support/diaphragm DOF maps."""

from dataclasses import dataclass, field
from os import PathLike, cpu_count
from typing import Dict, Iterable, Mapping, Optional, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csc_matrix, coo_matrix
from scipy.sparse.linalg import SuperLU, splu
from threadpoolctl import threadpool_limits

from petronas_solver.core.elements import (
    ElementError,
    _global_stiffness_for_properties,
)
from petronas_solver.core.model import Diaphragm, StructuralModel
from petronas_solver.properties.libraries import (
    MaterialProperties,
    SectionProperties,
    load_material,
    load_section,
)


_DOFS_PER_NODE = 6
_DIAPHRAGM_DOFS = ("UX", "UY", "RZ")
_DOF_INDEX = {"UX": 0, "UY": 1, "UZ": 2, "RX": 3, "RY": 4, "RZ": 5}
_DEFAULT_DISABLED_DIAPHRAGM_FLOORS = (41, 42)
_FLOOR_TOLERANCE_M = 1e-6
_MAX_SOLVER_THREADS = 8
_BRIDGE_MEMBER_TYPES = {
    "BRIDGE_CHORD",
    "BRIDGE_CROSS",
    "BRIDGE_DIAGONAL",
    "BRIDGE_LEG",
    "BRIDGE_LEG_TIE",
    "BRIDGE_PLAN_BRACE",
    "BRIDGE_POST",
}
NodeDofIndices = Tuple[int, int, int, int, int, int]
CatalogPath = Union[str, PathLike[str]]


def _solver_thread_count() -> int:
    return max(1, min(_MAX_SOLVER_THREADS, cpu_count() or 1))


class SolverAssemblyError(ValueError):
    """Raised when stiffness assembly or model constraints are invalid."""


class SolverError(RuntimeError):
    """Raised when the constrained stiffness system cannot be solved."""


@dataclass(frozen=True)
class DofMaps:
    """Independent-DOF transform plus free and restrained reduced indices.

    The sparse transformation ``T`` maps independent displacement vector ``q``
    to full nodal displacements ``u = T @ q``. Rigid diaphragm slaves have
    three dependent DOFs; all other nodal DOFs remain independent.
    """

    node_dof_indices: Mapping[int, NodeDofIndices]
    free_dofs: NDArray[np.int64]
    restrained_dofs: NDArray[np.int64]
    transformation: csc_matrix
    total_dofs: int
    reduced_to_full_dofs: Tuple[int, ...]
    diaphragms: Tuple[Diaphragm, ...] = ()

    @property
    def independent_dofs(self) -> int:
        return int(self.transformation.shape[1])


@dataclass(frozen=True)
class LoadCaseResult:
    """Displacements, support reactions, and residuals for one load case."""

    displacements: NDArray[np.float64]
    reactions: NDArray[np.float64]
    residual: NDArray[np.float64]
    residual_norm: float
    free_residual_norm: float
    diaphragm_reactions: Mapping[int, "DiaphragmReaction"] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class DiaphragmReaction:
    """Constraint reactions recovered at a diaphragm's nodes."""

    diaphragm_id: int
    node_reactions: Mapping[int, NDArray[np.float64]]


@dataclass(frozen=True)
class SolverResult:
    """Results for one or more load cases sharing one stiffness factorization."""

    load_cases: Mapping[str, LoadCaseResult]
    stiffness: csc_matrix
    dof_maps: DofMaps


@dataclass(frozen=True)
class EquilibriumResult:
    """Unbalanced force and moment vectors about a declared reference point."""

    force_residual: NDArray[np.float64]
    moment_residual: NDArray[np.float64]
    reference_point: Tuple[float, float, float]


def build_floor_diaphragms(
    model: StructuralModel,
    disabled_floors: Iterable[int] = _DEFAULT_DISABLED_DIAPHRAGM_FLOORS,
) -> Tuple[Diaphragm, ...]:
    """Build rigid floor diaphragms from Petronas tower floor-node geometry.

    The master is the existing floor node nearest the 25-node plan centroid.
    Towers are divided by the global X=0 plane. Skybridge floors 41 and 42
    are disabled by default; pass ``disabled_floors=()`` to include them.
    If explicit ``model.diaphragms`` exist, those are used instead.
    """
    disabled = set(disabled_floors)
    if any(type(floor) is not int or floor < 1 for floor in disabled):
        raise SolverAssemblyError("disabled floor numbers must be positive integers")
    if model.diaphragms:
        explicit = tuple(
            diaphragm
            for _, diaphragm in sorted(model.diaphragms.items())
            if diaphragm.floor not in disabled
        )
        return explicit

    incident_types: Dict[int, set[str]] = {node_id: set() for node_id in model.nodes}
    for member in model.members.values():
        incident_types[member.start].add(member.member_type)
        incident_types[member.end].add(member.member_type)

    floor_nodes: Dict[int, Dict[str, list[int]]] = {}
    for node_id, node in model.nodes.items():
        connected_types = incident_types[node_id]
        if connected_types and connected_types.issubset(_BRIDGE_MEMBER_TYPES):
            continue
        floor_float = node.z / 3.0
        floor = int(round(floor_float))
        if (
            1 <= floor <= 88
            and abs(node.z - 3.0 * floor) <= _FLOOR_TOLERANCE_M
            and floor not in disabled
        ):
            tower = "A" if node.x < 0.0 else "B" if node.x > 0.0 else ""
            if tower:
                floor_nodes.setdefault(floor, {}).setdefault(tower, []).append(node_id)

    diaphragms = []
    diaphragm_id = 1
    for floor, towers in sorted(floor_nodes.items()):
        for tower, node_ids in sorted(towers.items()):
            if len(node_ids) != 25:
                raise SolverAssemblyError(
                    f"floor {floor} tower {tower} has {len(node_ids)} nodes; "
                    "expected 25 to construct a rigid floor diaphragm"
                )
            centroid = np.mean(
                [
                    [model.nodes[node_id].x, model.nodes[node_id].y]
                    for node_id in node_ids
                ],
                axis=0,
            )
            master_node = min(
                node_ids,
                key=lambda node_id: (
                    (model.nodes[node_id].x - centroid[0]) ** 2
                    + (model.nodes[node_id].y - centroid[1]) ** 2,
                    node_id,
                ),
            )
            diaphragms.append(
                Diaphragm(
                    id=diaphragm_id,
                    name=f"Tower {tower} floor {floor}",
                    tower=tower,
                    floor=floor,
                    master_node=master_node,
                    node_ids=tuple(sorted(node_ids)),
                    dofs=_DIAPHRAGM_DOFS,
                )
            )
            diaphragm_id += 1
    return tuple(diaphragms)


def _full_dof_indices(model: StructuralModel) -> Dict[int, NodeDofIndices]:
    return {
        node_id: (
            position * _DOFS_PER_NODE,
            position * _DOFS_PER_NODE + 1,
            position * _DOFS_PER_NODE + 2,
            position * _DOFS_PER_NODE + 3,
            position * _DOFS_PER_NODE + 4,
            position * _DOFS_PER_NODE + 5,
        )
        for position, node_id in enumerate(sorted(model.nodes))
    }


def build_dof_maps(
    model: StructuralModel,
    use_diaphragms: bool = True,
    disabled_diaphragm_floors: Iterable[int] = _DEFAULT_DISABLED_DIAPHRAGM_FLOORS,
) -> DofMaps:
    """Map full nodal DOFs to free/restrained independent DOFs.

    Supports restrain the matching global DOFs. Rigid diaphragm equations tie
    ``UX``, ``UY``, and ``RZ`` at slaves to the master, including the rigid-body
    in-plane rotation offsets. The floor constraint transform can be disabled
    entirely or disabled selectively by floor number.
    """
    if not model.nodes:
        raise SolverAssemblyError("cannot build DOF maps for a model with no nodes")
    node_indices = _full_dof_indices(model)
    total_dofs = _DOFS_PER_NODE * len(model.nodes)

    relations: Dict[int, Dict[int, float]] = {
        full_index: {full_index: 1.0}
        for indexes in node_indices.values()
        for full_index in indexes
    }
    diaphragms: Tuple[Diaphragm, ...] = ()
    if use_diaphragms:
        dependent_dofs: set[int] = set()
        diaphragms = build_floor_diaphragms(
            model, disabled_floors=disabled_diaphragm_floors
        )
        for diaphragm in diaphragms:
            if diaphragm.master_node not in model.nodes:
                raise SolverAssemblyError(
                    f"diaphragm {diaphragm.name!r} master node "
                    f"{diaphragm.master_node} is missing"
                )
            if diaphragm.master_node not in diaphragm.node_ids:
                raise SolverAssemblyError(
                    f"diaphragm {diaphragm.name!r} master must be a member node"
                )
            if any(node_id not in model.nodes for node_id in diaphragm.node_ids):
                raise SolverAssemblyError(
                    f"diaphragm {diaphragm.name!r} references a missing node"
                )
            if not set(diaphragm.dofs).issubset(_DIAPHRAGM_DOFS):
                raise SolverAssemblyError(
                    f"diaphragm {diaphragm.name!r} dofs must be selected from "
                    "UX, UY, and RZ"
                )

            master = model.nodes[diaphragm.master_node]
            master_indices = node_indices[diaphragm.master_node]
            master_ux = master_indices[_DOF_INDEX["UX"]]
            master_uy = master_indices[_DOF_INDEX["UY"]]
            master_rz = master_indices[_DOF_INDEX["RZ"]]
            use_rigid_in_plane = set(diaphragm.dofs) == set(_DIAPHRAGM_DOFS)
            for node_id in diaphragm.node_ids:
                if node_id == diaphragm.master_node:
                    continue
                node = model.nodes[node_id]
                dx = node.x - master.x
                dy = node.y - master.y
                slave_indices = node_indices[node_id]
                if use_rigid_in_plane:
                    slave_relations = {
                        slave_indices[_DOF_INDEX["UX"]]: {
                            master_ux: 1.0,
                            master_rz: -dy,
                        },
                        slave_indices[_DOF_INDEX["UY"]]: {
                            master_uy: 1.0,
                            master_rz: dx,
                        },
                        slave_indices[_DOF_INDEX["RZ"]]: {master_rz: 1.0},
                    }
                else:
                    slave_relations = {
                        slave_indices[_DOF_INDEX[dof]]: {
                            master_indices[_DOF_INDEX[dof]]: 1.0
                        }
                        for dof in diaphragm.dofs
                    }
                for slave_index, relation in slave_relations.items():
                    if slave_index in dependent_dofs:
                        raise SolverAssemblyError(
                            f"multiple diaphragms constrain full DOF {slave_index}"
                        )
                    dependent_dofs.add(slave_index)
                    relations[slave_index] = relation

    independent_global_dofs = [
        full_index for full_index in range(total_dofs) if full_index not in dependent_dofs
    ] if use_diaphragms else list(range(total_dofs))
    reduced_index = {
        full_index: index
        for index, full_index in enumerate(independent_global_dofs)
    }
    transform_rows = []
    transform_columns = []
    transform_values = []
    for full_index in range(total_dofs):
        for independent_global, coefficient in relations[full_index].items():
            transform_rows.append(full_index)
            transform_columns.append(reduced_index[independent_global])
            transform_values.append(coefficient)
    transformation = coo_matrix(
        (transform_values, (transform_rows, transform_columns)),
        shape=(total_dofs, len(independent_global_dofs)),
        dtype=float,
    ).tocsc()

    restrained_columns: set[int] = set()
    for node_id, support in model.supports.items():
        if node_id not in node_indices:
            raise SolverAssemblyError(
                f"support references missing node {node_id}"
            )
        for dof_index, restrained in enumerate(support.restraints):
            if restrained:
                full_index = node_indices[node_id][dof_index]
                relation = relations[full_index]
                if len(relation) != 1:
                    raise SolverAssemblyError(
                        f"support at node {node_id} restrains a diaphragm-dependent "
                        "DOF with multiple master terms; this support constraint "
                        "cannot be represented by a simple free/restrained index map"
                    )
                independent_global = next(iter(relation))
                restrained_columns.add(reduced_index[independent_global])

    all_reduced = set(range(len(independent_global_dofs)))
    free_dofs = np.asarray(
        sorted(all_reduced - restrained_columns), dtype=np.int64
    )
    restrained_dofs = np.asarray(sorted(restrained_columns), dtype=np.int64)
    return DofMaps(
        node_dof_indices=node_indices,  # type: ignore[arg-type]
        free_dofs=free_dofs,
        restrained_dofs=restrained_dofs,
        transformation=transformation,
        total_dofs=total_dofs,
        reduced_to_full_dofs=tuple(independent_global_dofs),
        diaphragms=diaphragms,
    )


def reduce_global_stiffness(
    stiffness: csc_matrix,
    dof_maps: DofMaps,
) -> csc_matrix:
    """Apply diaphragm master-slave transformations to a full sparse matrix."""
    if stiffness.shape != (dof_maps.total_dofs, dof_maps.total_dofs):
        raise SolverAssemblyError(
            "stiffness matrix shape does not match the DOF map"
        )
    transform = dof_maps.transformation
    reduced = (transform.T @ stiffness @ transform).tocsc()
    return ((reduced + reduced.T) * 0.5).tocsc()


def assemble_global_stiffness(
    model: StructuralModel,
    *,
    report: bool = True,
    use_diaphragms: bool = True,
    disabled_diaphragm_floors: Iterable[int] = _DEFAULT_DISABLED_DIAPHRAGM_FLOORS,
    material_path: Optional[CatalogPath] = None,
    section_path: Optional[CatalogPath] = None,
) -> csc_matrix:
    """Assemble member stiffnesses into a symmetric CSC global matrix.

    Global rows and columns follow sorted node IDs, with six DOFs per node in
    ``(UX, UY, UZ, RX, RY, RZ)`` order. Diaphragms are represented by the
    transformation returned from :func:`build_dof_maps`; they do not alter
    this full-size matrix. Use :func:`reduce_global_stiffness` to apply them.
    Material and section records are loaded once per unique label for speed.
    """
    if not model.nodes:
        raise SolverAssemblyError("cannot assemble a model with no nodes")
    if not model.members:
        raise SolverAssemblyError("cannot assemble a model with no members")

    node_indices = _full_dof_indices(model)
    material_cache: Dict[str, MaterialProperties] = {}
    section_cache: Dict[str, SectionProperties] = {}
    row_chunks = []
    column_chunks = []
    value_chunks = []

    for member in model.members.values():
        if not member.material_label or not member.section_label:
            raise SolverAssemblyError(
                f"member {member.id} requires material and section assignments"
            )
        try:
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
            element = _global_stiffness_for_properties(
                member, model, material, section
            )
        except (ElementError, OSError, ValueError) as error:
            raise SolverAssemblyError(
                f"cannot assemble member {member.id}: {error}"
            ) from error

        element_dofs = np.asarray(
            node_indices[member.start] + node_indices[member.end],
            dtype=np.int64,
        )
        nonzero_rows, nonzero_columns = np.nonzero(element)
        if nonzero_rows.size:
            row_chunks.append(element_dofs[nonzero_rows])
            column_chunks.append(element_dofs[nonzero_columns])
            value_chunks.append(element[nonzero_rows, nonzero_columns])

    if not value_chunks:
        raise SolverAssemblyError("assembled stiffness matrix has no nonzero entries")
    total_dofs = _DOFS_PER_NODE * len(model.nodes)
    stiffness = coo_matrix(
        (
            np.concatenate(value_chunks),
            (np.concatenate(row_chunks), np.concatenate(column_chunks)),
        ),
        shape=(total_dofs, total_dofs),
        dtype=float,
    ).tocsc()
    stiffness.sum_duplicates()
    stiffness = ((stiffness + stiffness.T) * 0.5).tocsc()

    if report:
        dof_maps = build_dof_maps(
            model,
            use_diaphragms=use_diaphragms,
            disabled_diaphragm_floors=disabled_diaphragm_floors,
        )
        density = stiffness.nnz / (total_dofs * total_dofs)
        print(
            f"DOF={total_dofs:,}; independent DOF="
            f"{dof_maps.independent_dofs:,}; free DOF={len(dof_maps.free_dofs):,}; "
            f"matrix density={density:.8%}"
        )
    return stiffness


def _normalize_load_vectors(
    load_vectors: Union[ArrayLike, Mapping[str, ArrayLike]],
    expected_size: int,
) -> Dict[str, NDArray[np.float64]]:
    if isinstance(load_vectors, Mapping):
        if not load_vectors:
            raise SolverError("at least one named load vector is required")
        cases = {}
        for name, vector in load_vectors.items():
            if not isinstance(name, str) or not name.strip():
                raise SolverError("load case names must be nonempty strings")
            cases[name] = _validated_load_vector(vector, expected_size, name)
        return cases
    return {
        "Load Case 1": _validated_load_vector(
            load_vectors, expected_size, "Load Case 1"
        )
    }


def _validated_load_vector(
    vector: ArrayLike,
    expected_size: int,
    case_name: str,
) -> NDArray[np.float64]:
    values = np.asarray(vector, dtype=float)
    if values.shape != (expected_size,):
        raise SolverError(
            f"load case {case_name!r} must have shape ({expected_size},), "
            f"got {values.shape}"
        )
    if not np.all(np.isfinite(values)):
        raise SolverError(f"load case {case_name!r} contains non-finite values")
    return values


def _describe_dof(full_dof: int, dof_maps: DofMaps) -> str:
    dof_name = ("UX", "UY", "UZ", "RX", "RY", "RZ")[
        full_dof % _DOFS_PER_NODE
    ]
    node_position = full_dof // _DOFS_PER_NODE
    node_id = next(
        (
            candidate
            for candidate, indices in dof_maps.node_dof_indices.items()
            if indices[0] // _DOFS_PER_NODE == node_position
        ),
        None,
    )
    return f"node {node_id} {dof_name}" if node_id is not None else f"DOF {full_dof}"


def _singularity_message(
    stiffness_free: csc_matrix,
    dof_maps: DofMaps,
    factorization: SuperLU | None = None,
) -> str:
    implicated: list[str] = []
    row_counts = np.asarray(stiffness_free.getnnz(axis=1)).ravel()
    zero_rows = np.flatnonzero(row_counts == 0)
    if zero_rows.size:
        implicated.extend(
            _describe_dof(
                dof_maps.reduced_to_full_dofs[int(dof_maps.free_dofs[index])],
                dof_maps,
            )
            for index in zero_rows[:8]
        )
    elif factorization is not None:
        pivots = np.abs(factorization.U.diagonal())
        if pivots.size:
            threshold = np.finfo(float).eps * float(np.max(pivots))
            for pivot_index in np.flatnonzero(pivots <= threshold)[:8]:
                reduced_index = int(factorization.perm_c[pivot_index])
                free_index = int(dof_maps.free_dofs[reduced_index])
                full_dof = dof_maps.reduced_to_full_dofs[free_index]
                implicated.append(_describe_dof(full_dof, dof_maps))
    detail = (
        f" Likely mechanism DOFs: {', '.join(implicated)}."
        if implicated
        else ""
    )
    return (
        "The free stiffness matrix is singular or numerically singular; "
        "check supports, connectivity, releases, and diaphragm constraints."
        + detail
    )


def _recover_diaphragm_reactions(
    model: StructuralModel,
    dof_maps: DofMaps,
    residual: NDArray[np.float64],
) -> Dict[int, DiaphragmReaction]:
    """Recover slave and balancing master reactions from full residuals."""
    reactions: Dict[int, DiaphragmReaction] = {}
    node_indices = dof_maps.node_dof_indices
    dof_names = ("UX", "UY", "UZ", "RX", "RY", "RZ")
    for diaphragm in dof_maps.diaphragms:
        master = model.nodes[diaphragm.master_node]
        node_reactions: Dict[int, NDArray[np.float64]] = {
            node_id: np.zeros(_DOFS_PER_NODE, dtype=float)
            for node_id in diaphragm.node_ids
        }
        master_reaction = node_reactions[diaphragm.master_node]
        for node_id in diaphragm.node_ids:
            if node_id == diaphragm.master_node:
                continue
            node = model.nodes[node_id]
            slave_indices = node_indices[node_id]
            master_indices = node_indices[diaphragm.master_node]
            if set(diaphragm.dofs) == set(_DIAPHRAGM_DOFS):
                relations = {
                    "UX": ((master_indices[_DOF_INDEX["UX"]], 1.0),),
                    "UY": ((master_indices[_DOF_INDEX["UY"]], 1.0),),
                    "RZ": ((master_indices[_DOF_INDEX["RZ"]], 1.0),),
                }
                relations["UX"] += (
                    (master_indices[_DOF_INDEX["RZ"]], -(node.y - master.y)),
                )
                relations["UY"] += (
                    (master_indices[_DOF_INDEX["RZ"]], node.x - master.x),
                )
            else:
                relations = {
                    dof: ((master_indices[_DOF_INDEX[dof]], 1.0),)
                    for dof in diaphragm.dofs
                }
            for dof_name, master_terms in relations.items():
                dof = _DOF_INDEX[dof_name]
                slave_reaction = float(residual[slave_indices[dof]])
                node_reactions[node_id][dof] = slave_reaction
                for master_index, coefficient in master_terms:
                    master_dof = master_index % _DOFS_PER_NODE
                    master_reaction[master_dof] -= coefficient * slave_reaction
        reactions[diaphragm.id] = DiaphragmReaction(
            diaphragm_id=diaphragm.id,
            node_reactions={
                node_id: values
                for node_id, values in node_reactions.items()
                if np.any(values != 0.0)
            },
        )
    return reactions


def solve(
    model: StructuralModel,
    load_vectors: Union[ArrayLike, Mapping[str, ArrayLike], None] = None,
    *,
    use_diaphragms: bool = True,
    disabled_diaphragm_floors: Iterable[int] = _DEFAULT_DISABLED_DIAPHRAGM_FLOORS,
    material_path: Optional[CatalogPath] = None,
    section_path: Optional[CatalogPath] = None,
) -> SolverResult:
    """Solve one or more named full-model load vectors.

    If ``load_vectors`` is omitted, the cases stored on ``model`` are solved.
    Input vectors are flattened in the same sorted-node order and
    ``(UX, UY, UZ, RX, RY, RZ)`` DOF order as the global stiffness matrix.
    A mapping of case names to vectors is preferred; a single vector is also
    accepted. The constrained free stiffness is assembled and factorized once
    for all cases in this call. Returned reactions are nonzero only at DOFs
    restrained by model supports; ``residual`` contains the full ``K u - F``
    vector and ``free_residual_norm`` checks the unconstrained equilibrium.
    """
    dof_maps = build_dof_maps(
        model,
        use_diaphragms=use_diaphragms,
        disabled_diaphragm_floors=disabled_diaphragm_floors,
    )
    if load_vectors is None:
        if not model.load_cases:
            raise SolverError(
                "No load vectors supplied and the model has no stored load cases."
            )
        load_vectors = model.get_load_vectors()
    cases = _normalize_load_vectors(load_vectors, dof_maps.total_dofs)
    full_stiffness = assemble_global_stiffness(
        model,
        report=False,
        use_diaphragms=use_diaphragms,
        disabled_diaphragm_floors=disabled_diaphragm_floors,
        material_path=material_path,
        section_path=section_path,
    )
    reduced_stiffness = reduce_global_stiffness(full_stiffness, dof_maps)
    free = dof_maps.free_dofs
    stiffness_free = reduced_stiffness[free, :][:, free].tocsc()

    nonzero_free_positions = np.flatnonzero(stiffness_free.getnnz(axis=1))
    zero_free_positions = np.flatnonzero(stiffness_free.getnnz(axis=1) == 0)
    if zero_free_positions.size:
        nodal_loads_by_case = np.column_stack(
            [
                np.asarray(dof_maps.transformation.T @ vector).ravel()[free]
                for vector in cases.values()
            ]
        )
        loaded_zero_positions = zero_free_positions[
            np.any(nodal_loads_by_case[zero_free_positions] != 0.0, axis=1)
        ]
        if loaded_zero_positions.size:
            reduced_dof = int(free[loaded_zero_positions[0]])
            full_dof = dof_maps.reduced_to_full_dofs[reduced_dof]
            raise SolverError(
                "A load is applied to an unconstrained zero-stiffness DOF; "
                f"likely mechanism at {_describe_dof(full_dof, dof_maps)}."
            )
        unsupported_zero_positions = [
            position
            for position in zero_free_positions
            if dof_maps.reduced_to_full_dofs[int(free[position])]
            % _DOFS_PER_NODE
            < 3
        ]
        if unsupported_zero_positions:
            raise SolverError(_singularity_message(stiffness_free, dof_maps))
    active_free = free[nonzero_free_positions]
    stiffness_active = stiffness_free[
        nonzero_free_positions, :
    ][:, nonzero_free_positions].tocsc()
    factorization: SuperLU | None = None
    if active_free.size:
        try:
            with threadpool_limits(
                limits=_solver_thread_count(),
                user_api="blas",
            ):
                factorization = splu(stiffness_active)
        except RuntimeError as error:
            raise SolverError(_singularity_message(stiffness_free, dof_maps)) from error
        pivots = np.abs(factorization.U.diagonal())
        if (
            not pivots.size
            or not np.all(np.isfinite(pivots))
            or np.min(pivots) <= np.finfo(float).eps * np.max(pivots)
        ):
            raise SolverError(_singularity_message(
                stiffness_free, dof_maps, factorization
            ))

    right_hand_sides = np.column_stack(
        [
            np.asarray(dof_maps.transformation.T @ vector).ravel()[
                active_free
            ]
            for vector in cases.values()
        ]
    )
    if factorization is not None:
        try:
            with threadpool_limits(
                limits=_solver_thread_count(),
                user_api="blas",
            ):
                free_displacements = np.asarray(
                    factorization.solve(right_hand_sides)
                )
        except RuntimeError as error:
            raise SolverError(
                "The free stiffness factorization failed during back-substitution."
            ) from error
        if free_displacements.ndim == 1:
            free_displacements = free_displacements[:, np.newaxis]
        if not np.all(np.isfinite(free_displacements)):
            raise SolverError(
                "The free stiffness solve produced non-finite displacements."
            )
    else:
        free_displacements = np.empty((0, len(cases)), dtype=float)

    support_mask = np.zeros(dof_maps.total_dofs, dtype=bool)
    for node_id, support in model.supports.items():
        indices = dof_maps.node_dof_indices[node_id]
        for dof_index, restrained in enumerate(support.restraints):
            if restrained:
                support_mask[indices[dof_index]] = True

    results: Dict[str, LoadCaseResult] = {}
    for case_index, (case_name, load_vector) in enumerate(cases.items()):
        reduced_displacement = np.zeros(dof_maps.independent_dofs, dtype=float)
        reduced_displacement[active_free] = free_displacements[:, case_index]
        displacement = np.asarray(
            dof_maps.transformation @ reduced_displacement
        ).ravel()
        residual = np.asarray(full_stiffness @ displacement - load_vector).ravel()
        generalized_residual = np.asarray(
            dof_maps.transformation.T @ residual
        ).ravel()
        reactions = np.zeros(dof_maps.total_dofs, dtype=float)
        reactions[support_mask] = residual[support_mask]
        diaphragm_reactions = _recover_diaphragm_reactions(
            model, dof_maps, residual
        )
        results[case_name] = LoadCaseResult(
            displacements=displacement,
            reactions=reactions,
            residual=residual,
            residual_norm=float(np.linalg.norm(residual)),
            free_residual_norm=float(np.linalg.norm(generalized_residual[free])),
            diaphragm_reactions=diaphragm_reactions,
        )
    result = SolverResult(
        load_cases=results,
        stiffness=full_stiffness,
        dof_maps=dof_maps,
    )
    model._mark_results_current()
    return result


def global_equilibrium_check(
    model: StructuralModel,
    loads: ArrayLike,
    reactions: ArrayLike,
    ref_point: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> EquilibriumResult:
    """Sum applied loads and support reactions about a global reference point.

    ``loads`` and ``reactions`` are full flattened nodal vectors in sorted-node
    order. The returned residual is the sum of both external actions; a
    balanced model has force and moment residuals close to zero.
    """
    total_dofs = _DOFS_PER_NODE * len(model.nodes)
    load_vector = _validated_load_vector(loads, total_dofs, "loads")
    reaction_vector = _validated_load_vector(reactions, total_dofs, "reactions")
    reference = np.asarray(ref_point, dtype=float)
    if reference.shape != (3,) or not np.all(np.isfinite(reference)):
        raise SolverError("ref_point must contain three finite global coordinates")

    force_residual = np.zeros(3, dtype=float)
    moment_residual = np.zeros(3, dtype=float)
    for node_id, indexes in _full_dof_indices(model).items():
        node = model.nodes[node_id]
        position = np.asarray((node.x, node.y, node.z), dtype=float) - reference
        external = load_vector[list(indexes)] + reaction_vector[list(indexes)]
        force = external[:3]
        moment = external[3:]
        force_residual += force
        moment_residual += moment + np.cross(position, force)
    return EquilibriumResult(
        force_residual=force_residual,
        moment_residual=moment_residual,
        reference_point=(float(reference[0]), float(reference[1]), float(reference[2])),
    )
