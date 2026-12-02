import numpy as np
import pytest

from petronas_solver.core.elements import (
    ElementError,
    apply_releases,
    global_stiffness,
    local_axes,
    local_stiffness,
    transformation_matrix,
)
from petronas_solver.core.model import Member, Node, StructuralModel
from petronas_solver.properties.libraries import load_material, load_section


def _assert_orthonormal_axes(axes) -> None:
    matrix = np.vstack(axes)
    np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(matrix) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "p_i,p_j",
    [
        ((0.0, 0.0, 0.0), (0.0, 0.0, 3.0)),
        ((0.0, 0.0, 0.0), (2.0, -1.0, 3.0)),
    ],
)
def test_vertical_and_inclined_member_axes_are_orthonormal(p_i, p_j) -> None:
    _assert_orthonormal_axes(local_axes(p_i, p_j))


def test_beta_rotates_local_axes_about_positive_ex() -> None:
    ex, ey, ez = local_axes((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 90.0)

    np.testing.assert_allclose(ex, (1.0, 0.0, 0.0), atol=1e-12)
    np.testing.assert_allclose(ey, (0.0, 0.0, 1.0), atol=1e-12)
    np.testing.assert_allclose(ez, (0.0, -1.0, 0.0), atol=1e-12)
    _assert_orthonormal_axes((ex, ey, ez))


def test_local_stiffness_is_symmetric() -> None:
    stiffness = local_stiffness(
        E=200e9,
        G=77.2e9,
        A=0.02,
        Iy=8e-5,
        Iz=6e-5,
        J=1e-5,
        L=3.0,
    )

    assert stiffness.shape == (12, 12)
    np.testing.assert_allclose(stiffness, stiffness.T, rtol=1e-12, atol=1e-8)


def test_global_stiffness_has_no_force_for_rigid_body_translation() -> None:
    model = StructuralModel()
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, 1.0, 2.0, 3.0))
    member = Member(1, 1, 2, "TEST", beta_deg=17.0)
    model.add_member(member)

    axes = local_axes((0.0, 0.0, 0.0), (1.0, 2.0, 3.0), 17.0)
    transform = transformation_matrix(*axes)
    material = load_material("A992")
    section = load_section("W14X730")
    local_k = local_stiffness(
        material.E_pa,
        material.G_pa,
        section.A_m2,
        section.Iy_m4,
        section.Iz_m4,
        section.J_m4,
        np.sqrt(14),
    )
    expected_global = transform.T @ local_k @ transform
    member.section_label = "W14X730"
    member.material_label = "A992"
    actual_global = global_stiffness(member, model)
    np.testing.assert_allclose(actual_global, expected_global, rtol=1e-11, atol=1e-6)

    translation = np.array([0.3, -1.2, 2.5])
    displacement = np.zeros(12)
    displacement[:3] = translation
    displacement[6:9] = translation
    np.testing.assert_allclose(
        actual_global @ displacement,
        np.zeros(12),
        atol=3e-6,
    )


def test_pinned_pinned_member_has_zero_end_bending_moments() -> None:
    stiffness = local_stiffness(
        E=200e9,
        G=77.2e9,
        A=0.02,
        Iy=8e-5,
        Iz=6e-5,
        J=1e-5,
        L=3.0,
    )
    pinned = (False, False, False, False, True, True)
    released_stiffness = apply_releases(stiffness, pinned, pinned)
    displacement = np.arange(12, dtype=float) / 10.0
    end_forces = released_stiffness @ displacement

    np.testing.assert_allclose(
        end_forces[[4, 5, 10, 11]],
        np.zeros(4),
        atol=1e-12,
    )
    assert released_stiffness[3, 9] != 0.0


def test_release_condensation_preserves_symmetry_and_rejects_singular_case() -> None:
    stiffness = local_stiffness(200e9, 77.2e9, 0.02, 8e-5, 6e-5, 1e-5, 3.0)
    released = apply_releases(
        stiffness,
        (False, False, False, False, True, True),
        (False, False, False, False, True, True),
    )
    np.testing.assert_allclose(released, released.T, rtol=1e-12, atol=1e-8)

    with pytest.raises(ElementError, match="singular"):
        apply_releases(
            stiffness,
            (True, False, False, False, False, False),
            (True, False, False, False, False, False),
        )


def test_local_axes_reject_zero_length_and_transform_rejects_left_handed_axes() -> None:
    with pytest.raises(ElementError, match="nonzero"):
        local_axes((1.0, 2.0, 3.0), (1.0, 2.0, 3.0))
    with pytest.raises(ElementError, match="right-handed"):
        transformation_matrix((1, 0, 0), (0, 1, 0), (0, 0, -1))
