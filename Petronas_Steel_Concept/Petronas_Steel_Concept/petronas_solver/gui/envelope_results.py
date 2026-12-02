"""Postprocess solved combinations for member-force and story-drift envelopes."""

from dataclasses import dataclass, replace
from typing import Dict, Mapping, Optional, Tuple

from numpy.linalg import LinAlgError

from petronas_solver.core.model import StructuralModel
from petronas_solver.core.results import (
    DisplacementDriftResult,
    displacement_drift_report,
    member_end_forces,
)
from petronas_solver.core.solver import SolverResult
from petronas_solver.loads.combinations import (
    CombinationDefinition,
    CombinationError,
    CombinedResult,
    ResponseKey,
    SolvedBasicCase,
    combine_solved_cases,
)


_MEMBER_FORCE_QUANTITIES = (
    "axial",
    "shear_y",
    "shear_z",
    "torsion",
    "moment_y",
    "moment_z",
)


@dataclass(frozen=True)
class CombinationPreparation:
    results: Dict[str, CombinedResult]
    combination_errors: Tuple[str, ...]
    envelope_warnings: Tuple[str, ...]
    member_response_cache: Dict[str, Dict[ResponseKey, float]]


def _recover_member_responses(
    model: StructuralModel,
    displacements,
) -> Dict[ResponseKey, float]:
    # Solver load cases contain nodal loads only. With no element loads in the
    # solved model, axial/shear/torsion are constant and bending is linear
    # between ends, so the two end stations contain the exact extrema.
    recovery = member_end_forces(model, displacements, stations=2)
    if set(recovery.stations) != set(model.members):
        raise ValueError("member-force recovery did not return every member")

    responses: Dict[ResponseKey, float] = {}
    for member_id in sorted(model.members):
        stations = recovery.stations[member_id]
        if (
            len(stations) != 2
            or stations[0].position_ratio != 0.0
            or stations[1].position_ratio != 1.0
        ):
            raise ValueError(
                f"member-force recovery returned invalid end stations for member {member_id}"
            )
        for location, station in zip(("end i", "end j"), stations):
            for quantity in _MEMBER_FORCE_QUANTITIES:
                key = ResponseKey("member", member_id, quantity, location)
                responses[key] = station.value(quantity)
    return responses


def _recover_story_responses(
    report: DisplacementDriftResult,
) -> Dict[ResponseKey, float]:
    responses: Dict[ResponseKey, float] = {}
    for row in report.inter_story_drifts:
        location = (
            f"Tower {row.tower}, floors {row.lower_floor}-{row.upper_floor}"
        )
        for quantity, value in (
            ("drift_x", row.drift_x),
            ("drift_y", row.drift_y),
            ("resultant_drift", row.resultant_drift),
        ):
            key = ResponseKey("story", row.upper_floor, quantity, location)
            responses[key] = value
    if not responses:
        raise ValueError("story-drift recovery returned no inter-story responses")
    return responses


def prepare_combination_results(
    model: StructuralModel,
    solver_result: SolverResult,
    definitions: Mapping[str, CombinationDefinition],
    case_aliases: Mapping[str, str],
    *,
    disabled_diaphragm_floors: Tuple[int, ...] = (41, 42),
    member_response_cache: Optional[
        Mapping[str, Mapping[ResponseKey, float]]
    ] = None,
) -> CombinationPreparation:
    """Build combinations with complete, comparable member and story responses."""
    cache = {
        case_name: dict(responses)
        for case_name, responses in (member_response_cache or {}).items()
    }
    warnings = []
    combination_errors = []

    required_cases = {
        case_aliases[alias]
        for definition in definitions.values()
        for alias in definition.factors
        if alias in case_aliases
    }
    recovery_errors: Dict[str, str] = {}
    if model.members:
        for case_name in sorted(required_cases - set(cache)):
            try:
                case = solver_result.load_cases[case_name]
                cache[case_name] = _recover_member_responses(
                    model, case.displacements
                )
            except (
                KeyError,
                LinAlgError,
                OSError,
                ValueError,
                TypeError,
                RuntimeError,
            ) as error:
                recovery_errors[case_name] = str(error)
    elif required_cases:
        recovery_errors["model"] = "the model contains no members"

    if recovery_errors:
        warnings.extend(
            f"Member envelope unavailable for basic case {case_name!r}: {message}"
            for case_name, message in sorted(recovery_errors.items())
        )
    member_responses_available = bool(model.members) and not recovery_errors

    results: Dict[str, CombinedResult] = {}
    for definition in definitions.values():
        basic_cases: Dict[str, SolvedBasicCase] = {}
        missing_aliases = sorted(set(definition.factors) - set(case_aliases))
        if missing_aliases:
            combination_errors.append(
                f"Combination {definition.id!r} not evaluated: no solved basic "
                f"case is available for alias(es) {missing_aliases}."
            )
            continue
        try:
            for alias in definition.factors:
                case_name = case_aliases[alias]
                basic_cases[alias] = SolvedBasicCase.from_solver_result(
                    case_name,
                    solver_result,
                    member_responses=(
                        cache[case_name]
                        if member_responses_available
                        else {}
                    ),
                )
            results[definition.id] = combine_solved_cases(
                definition,
                basic_cases,
            )
        except (CombinationError, KeyError) as error:
            combination_errors.append(
                f"Combination {definition.id!r} not evaluated: {error}"
            )

    if results:
        try:
            story_reports = displacement_drift_report(
                model,
                results,
                disabled_floors=disabled_diaphragm_floors,
            )
            story_response_maps = {
                combination_id: _recover_story_responses(report)
                for combination_id, report in story_reports.items()
            }
            for combination_id, story_responses in story_response_maps.items():
                results[combination_id] = replace(
                    results[combination_id],
                    story_responses=story_responses,
                )
        except (OSError, ValueError, TypeError, RuntimeError, KeyError) as error:
            warnings.append(f"Story envelope unavailable: {error}")

    return CombinationPreparation(
        results=results,
        combination_errors=tuple(combination_errors),
        envelope_warnings=tuple(warnings),
        member_response_cache=cache,
    )
