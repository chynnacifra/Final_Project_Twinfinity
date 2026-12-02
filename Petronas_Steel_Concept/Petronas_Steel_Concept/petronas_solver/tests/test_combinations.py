import numpy as np
import pytest

from petronas_solver.core.model import Member, Node, StructuralModel, Support
from petronas_solver.core.solver import solve
from petronas_solver.loads.combinations import (
    CombinationDefinition,
    CombinationError,
    CombinationTable,
    CombinationTerm,
    ResponseKey,
    SolvedBasicCase,
    build_envelope,
    combine_solved_cases,
    governing_summary,
)
from petronas_solver.loads.demo_inputs import demo_combination_table


def _cantilever() -> StructuralModel:
    model = StructuralModel(project_name="Combination linearity check")
    model.add_node(Node(1, 0.0, 0.0, 0.0))
    model.add_node(Node(2, 4.0, 0.0, 0.0))
    model.add_member(
        Member(
            1,
            1,
            2,
            "BEAM_CORE",
            section_label="W14X730",
            material_label="A992",
        )
    )
    model.add_support(Support(1, (True, True, True, True, True, True)))
    return model


def test_combination_factors_are_unset_and_verification_is_explicit() -> None:
    table = CombinationTable()
    row = CombinationDefinition(
        "LRFD-1",
        "Editable strength row",
        "LRFD",
        {"D": CombinationTerm(), "WX": CombinationTerm(direction=-1)},
    )
    table.add(row)

    assert row.status == "UNVERIFIED"
    assert row.factors["D"].factor is None
    assert "UNSET" in table.rows()[0]
    with pytest.raises(CombinationError, match="no factor"):
        combine_solved_cases(
            row,
            {
                "D": SolvedBasicCase("D", np.zeros(2), np.zeros(2)),
                "WX": SolvedBasicCase("WX", np.zeros(2), np.zeros(2)),
            },
        )
    with pytest.raises(ValueError, match="source citation"):
        CombinationDefinition(
            "ASD-1",
            "Incorrectly verified",
            "ASD",
            {"D": CombinationTerm(1.0)},
            status="VERIFIED",
        )


def test_demo_combinations_are_not_mislabeled_as_nscp_verified() -> None:
    definitions = demo_combination_table().definitions

    assert len(definitions) == 27
    assert all(
        definition.status == "UNVERIFIED"
        for definition in definitions.values()
    )
    assert "applicability" in definitions["1.2D+1.2SD+1.6L"].source
    assert "requires Em" in definitions["1.2D+1.0E+0.5L"].source


def test_static_wind_strength_combinations_use_both_signs_and_dead_loads() -> None:
    definitions = demo_combination_table().definitions
    for axis in ("X", "Y"):
        alias = f"W{axis}"
        for sign, direction in (("+", 1), ("-", -1)):
            combination_id = (
                f"1.2D+1.2SD{sign}1.0{alias}+0.5L"
            )
            definition = definitions[combination_id]
            assert definition.category == "LRFD"
            assert definition.status == "UNVERIFIED"
            assert definition.factors["D"].factor == pytest.approx(1.2)
            assert definition.factors["SD"].factor == pytest.approx(1.2)
            assert definition.factors[alias].factor == pytest.approx(1.0)
            assert definition.factors[alias].direction == direction
            assert definition.factors["L"].factor == pytest.approx(0.5)
            assert "203-4" in definition.source

            uplift_id = f"0.9D+0.9SD{sign}1.0{alias}"
            uplift = definitions[uplift_id]
            assert uplift.factors["D"].factor == pytest.approx(0.9)
            assert uplift.factors["SD"].factor == pytest.approx(0.9)
            assert uplift.factors[alias].direction == direction
            assert "Equation 203-6" in uplift.source


def test_superposition_matches_direct_combined_load_solve() -> None:
    model = _cantilever()
    size = 6 * len(model.nodes)
    dead = np.zeros(size)
    wind = np.zeros(size)
    dead[8] = -1000.0
    wind[6] = 2500.0
    combination = CombinationDefinition(
        "SLS-1",
        "Test linear combination",
        "Serviceability",
        {
            "D": CombinationTerm(1.25),
            "WX": CombinationTerm(0.8, direction=-1),
        },
    )

    basic = solve(model, {"D": dead, "WX": wind}, use_diaphragms=False)
    combined_vector = 1.25 * dead - 0.8 * wind
    direct = solve(model, {"combined": combined_vector}, use_diaphragms=False)
    superposed = combine_solved_cases(
        combination,
        {
            "D": SolvedBasicCase.from_solver_result("D", basic),
            "WX": SolvedBasicCase.from_solver_result("WX", basic),
        },
    )

    np.testing.assert_allclose(
        superposed.displacements, direct.load_cases["combined"].displacements
    )
    np.testing.assert_allclose(
        superposed.reactions, direct.load_cases["combined"].reactions
    )


def test_envelopes_track_governing_combination_and_response_location() -> None:
    member = ResponseKey("member", 12, "Mz", "end j")
    story = ResponseKey("story", 4, "drift", "floor 4")
    support = ResponseKey("support", 2, "Rz", "base")

    def result(
        combination_id: str, member_value: float, drift: float, reaction: float
    ):
        definition = CombinationDefinition(
            combination_id,
            combination_id,
            "Serviceability",
            {"D": CombinationTerm(1.0)},
        )
        return combine_solved_cases(
            definition,
            {
                "D": SolvedBasicCase(
                    "D",
                    np.zeros(1),
                    np.zeros(1),
                    member_responses={member: member_value},
                    story_responses={story: drift},
                    support_responses={support: reaction},
                )
            },
        )

    envelope = build_envelope(
        {
            "C1": result("C1", 10.0, -0.003, 5.0),
            "C2": result("C2", -14.0, 0.005, -8.0),
        }
    )

    assert envelope.maxima[member].combination_id == "C1"
    assert envelope.minima[member].combination_id == "C2"
    assert envelope.minima[member].location == "end j"
    assert envelope.maxima[support].combination_id == "C1"
    assert governing_summary(envelope, "drift")[0][0] == story


def test_envelope_rejects_missing_force_recovery_responses() -> None:
    definition = CombinationDefinition(
        "C1", "No force results", "ASD", {"D": CombinationTerm(1.0)}
    )
    result = combine_solved_cases(
        definition,
        {"D": SolvedBasicCase("D", np.zeros(1), np.zeros(1))},
    )
    with pytest.raises(CombinationError, match="does not recover member forces"):
        build_envelope({"C1": result})
