"""Z-up 3D frame-element axes, stiffness, and end-release operations.

Element DOFs are ordered ``(ux, uy, uz, rx, ry, rz)`` at each node. A
release mask uses the same order in the member's local coordinate system.
Positive rotations follow the right-hand rule about the corresponding axis.
"""

from typing import Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from petronas_solver.core.model import Member, StructuralModel
from petronas_solver.properties.libraries import (
    MaterialProperties,
    SectionProperties,
    load_material,
    load_section,
)


_VECTOR_TOLERANCE = 1e-12
_VERTICAL_TOLERANCE = 1e-10
_MATRIX_SHAPE = (12, 12)


class ElementError(ValueError):
    """Raised when an element geometry, property, or stiffness is invalid."""


def _unit_vector(vector: ArrayLike, name: str) -> NDArray[np.float64]:
    result = np.asarray(vector, dtype=float)
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ElementError(f"{name} must be a finite three-dimensional vector")
    length = float(np.linalg.norm(result))
    if length <= _VECTOR_TOLERANCE:
        raise ElementError(f"{name} must have nonzero length")
    return result / length


def local_axes(
    p_i: ArrayLike,
    p_j: ArrayLike,
    beta_deg: float = 0.0,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return right-handed ``(ex, ey, ez)`` local unit axes for a Z-up member.

    ``ex`` points from end i to end j. For a member parallel (within tolerance)
    to global Z, global X is the reference vector; otherwise global Z is used.
    ``ey`` is the reference vector crossed with ``ex``, and ``ez = ex x ey``.
    A positive ``beta_deg`` rotates ``ey`` toward ``ez`` about positive ``ex``
    using the right-hand rule.
    """
    start = np.asarray(p_i, dtype=float)
    end = np.asarray(p_j, dtype=float)
    if (
        start.shape != (3,)
        or end.shape != (3,)
        or not np.all(np.isfinite(start))
        or not np.all(np.isfinite(end))
    ):
        raise ElementError("p_i and p_j must be finite three-dimensional points")
    if not np.isfinite(beta_deg):
        raise ElementError("beta_deg must be finite")

    delta = end - start
    ex = _unit_vector(delta, "member direction")
    vertical = np.linalg.norm(np.cross(ex, np.array([0.0, 0.0, 1.0])))
    reference = (
        np.array([1.0, 0.0, 0.0])
        if vertical <= _VERTICAL_TOLERANCE
        else np.array([0.0, 0.0, 1.0])
    )
    ey = _unit_vector(np.cross(reference, ex), "local y axis")
    ez = _unit_vector(np.cross(ex, ey), "local z axis")

    beta = np.deg2rad(float(beta_deg))
    cosine = float(np.cos(beta))
    sine = float(np.sin(beta))
    ey_rotated = cosine * ey + sine * ez
    ez_rotated = -sine * ey + cosine * ez
    return ex, ey_rotated, ez_rotated


def local_stiffness(
    E: float,
    G: float,
    A: float,
    Iy: float,
    Iz: float,
    J: float,
    L: float,
) -> NDArray[np.float64]:
    """Build the Euler-Bernoulli 12x12 3D frame stiffness matrix.

    Properties use SI units: Pa, m², m⁴, and m. Local DOFs are
    ``(u, v, w, rx, ry, rz)`` at each end. ``Iy`` governs bending in local
    x-z and ``Iz`` governs bending in local x-y.
    """
    properties = np.asarray([E, G, A, Iy, Iz, J, L], dtype=float)
    if not np.all(np.isfinite(properties)) or np.any(properties <= 0.0):
        raise ElementError("E, G, A, Iy, Iz, J, and L must be positive finite values")

    stiffness = np.zeros(_MATRIX_SHAPE, dtype=float)
    axial = E * A / L
    torsional = G * J / L
    stiffness[np.ix_([0, 6], [0, 6])] = axial * np.array([[1.0, -1.0], [-1.0, 1.0]])
    stiffness[np.ix_([3, 9], [3, 9])] = torsional * np.array(
        [[1.0, -1.0], [-1.0, 1.0]]
    )

    # Bending in the local x-y plane: transverse v and rotation rz.
    v_rz_dofs = [1, 5, 7, 11]
    stiffness[np.ix_(v_rz_dofs, v_rz_dofs)] = (
        E
        * Iz
        / L**3
        * np.array(
            [
                [12.0, 6.0 * L, -12.0, 6.0 * L],
                [6.0 * L, 4.0 * L**2, -6.0 * L, 2.0 * L**2],
                [-12.0, -6.0 * L, 12.0, -6.0 * L],
                [6.0 * L, 2.0 * L**2, -6.0 * L, 4.0 * L**2],
            ]
        )
    )

    # Bending in the local x-z plane: transverse w and rotation ry.
    w_ry_dofs = [2, 4, 8, 10]
    stiffness[np.ix_(w_ry_dofs, w_ry_dofs)] = (
        E
        * Iy
        / L**3
        * np.array(
            [
                [12.0, -6.0 * L, -12.0, -6.0 * L],
                [-6.0 * L, 4.0 * L**2, 6.0 * L, 2.0 * L**2],
                [-12.0, 6.0 * L, 12.0, 6.0 * L],
                [-6.0 * L, 2.0 * L**2, 6.0 * L, 4.0 * L**2],
            ]
        )
    )
    return stiffness


def apply_releases(
    k_local: ArrayLike,
    releases_start: Tuple[bool, ...],
    releases_end: Tuple[bool, ...],
) -> NDArray[np.float64]:
    """Statically condense released local DOFs from a 12x12 element matrix.

    Released end actions are zero. The returned matrix retains the original
    12-DOF layout, with released rows and columns zeroed after condensation.
    """
    stiffness = np.asarray(k_local, dtype=float)
    if stiffness.shape != _MATRIX_SHAPE or not np.all(np.isfinite(stiffness)):
        raise ElementError("k_local must be a finite 12x12 matrix")
    if not np.allclose(stiffness, stiffness.T, rtol=1e-10, atol=1e-12):
        raise ElementError("k_local must be symmetric")
    if (
        len(releases_start) != 6
        or len(releases_end) != 6
        or any(type(value) is not bool for value in releases_start + releases_end)
    ):
        raise ElementError("release masks must each contain six boolean values")

    released = np.asarray(releases_start + releases_end, dtype=bool)
    released_dofs = np.flatnonzero(released)
    if not released_dofs.size:
        return stiffness.copy()

    retained_dofs = np.flatnonzero(~released)
    k_rr = stiffness[np.ix_(retained_dofs, retained_dofs)]
    k_rq = stiffness[np.ix_(retained_dofs, released_dofs)]
    k_qq = stiffness[np.ix_(released_dofs, released_dofs)]
    if np.linalg.matrix_rank(k_qq) < len(released_dofs):
        raise ElementError(
            "released DOFs cannot be statically condensed because their "
            "stiffness submatrix is singular"
        )
    try:
        condensed = k_rr - k_rq @ np.linalg.solve(k_qq, k_rq.T)
    except np.linalg.LinAlgError as error:
        raise ElementError(
            "released DOFs cannot be statically condensed because their "
            "stiffness submatrix is singular"
        ) from error

    result = np.zeros(_MATRIX_SHAPE, dtype=float)
    result[np.ix_(retained_dofs, retained_dofs)] = condensed
    return 0.5 * (result + result.T)


def transformation_matrix(
    ex: ArrayLike,
    ey: ArrayLike,
    ez: ArrayLike,
) -> NDArray[np.float64]:
    """Return the 12x12 matrix mapping global element DOFs into local DOFs."""
    axes = np.vstack(
        (
            _unit_vector(ex, "ex"),
            _unit_vector(ey, "ey"),
            _unit_vector(ez, "ez"),
        )
    )
    if not np.allclose(axes @ axes.T, np.eye(3), rtol=1e-10, atol=1e-10):
        raise ElementError("ex, ey, and ez must be mutually orthonormal")
    if np.linalg.det(axes) <= 0.0:
        raise ElementError("ex, ey, and ez must form a right-handed coordinate system")

    transform = np.zeros(_MATRIX_SHAPE, dtype=float)
    for offset in (0, 6):
        transform[offset : offset + 3, offset : offset + 3] = axes
        transform[offset + 3 : offset + 6, offset + 3 : offset + 6] = axes
    return transform


def global_stiffness(
    member: Member,
    model: StructuralModel,
) -> NDArray[np.float64]:
    """Return the member's 12x12 stiffness matrix in global coordinates.

    The member must reference section and material labels present in the
    project catalogs. End releases are interpreted in the local element axes.
    """
    if member.start not in model.nodes or member.end not in model.nodes:
        raise ElementError(
            f"member {member.id} references a node missing from the model"
        )
    if not member.section_label:
        raise ElementError(f"member {member.id} has no section assignment")
    if not member.material_label:
        raise ElementError(f"member {member.id} has no material assignment")

    material = load_material(member.material_label)
    section = load_section(member.section_label)
    return _global_stiffness_for_properties(member, model, material, section)


def _global_stiffness_for_properties(
    member: Member,
    model: StructuralModel,
    material: MaterialProperties,
    section: SectionProperties,
) -> NDArray[np.float64]:
    node_i = model.nodes[member.start]
    node_j = model.nodes[member.end]
    p_i = np.array([node_i.x, node_i.y, node_i.z], dtype=float)
    p_j = np.array([node_j.x, node_j.y, node_j.z], dtype=float)
    length = float(np.linalg.norm(p_j - p_i))
    ex, ey, ez = local_axes(p_i, p_j, member.beta_deg)
    k_local = local_stiffness(
        material.E_pa,
        material.G_pa,
        section.A_m2,
        section.Iy_m4,
        section.Iz_m4,
        section.J_m4,
        length,
    )
    k_local = apply_releases(
        k_local,
        member.releases_start,
        member.releases_end,
    )
    transform = transformation_matrix(ex, ey, ez)
    k_global = transform.T @ k_local @ transform
    return 0.5 * (k_global + k_global.T)
