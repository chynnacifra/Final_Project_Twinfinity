"""Editable load-combination tables and linear result superposition.

No NSCP 2015 combination factors are supplied here. Combination rows are
explicit user data and remain UNVERIFIED until checked against the approved
code copy. Superposition is valid only for linear analysis with unchanged
stiffness, supports, releases, and boundary conditions.
"""

from dataclasses import dataclass, field
import math
from typing import Dict, Literal, Mapping, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from petronas_solver.core.solver import SolverResult


CombinationCategory = Literal["LRFD", "ASD", "Serviceability"]
VerificationStatus = Literal["UNVERIFIED", "VERIFIED"]
ResponseKind = Literal["member", "story", "support"]
_BASIC_CASES = {"D", "SD", "L", "WX", "WY", "EX", "EY"}
_CATEGORIES = {"LRFD", "ASD", "Serviceability"}
_RESPONSE_KINDS = {"member", "story", "support"}


class CombinationError(ValueError):
    """Raised when a combination table or solved case set is invalid."""


@dataclass(frozen=True)
class CombinationTerm:
    """Factor and direction for one basic case; direction is +1 or -1."""

    factor: Optional[float] = None
    direction: int = 1

    def __post_init__(self) -> None:
        if self.factor is not None and (
            isinstance(self.factor, bool)
            or not math.isfinite(self.factor)
            or self.factor < 0.0
        ):
            raise ValueError("combination factor must be finite and nonnegative")
        if self.direction not in (-1, 1):
            raise ValueError("combination direction must be +1 or -1")

    def signed_factor(self, case_name: str) -> float:
        if self.factor is None:
            raise CombinationError(
                f"combination term {case_name!r} has no factor; "
                "enter an NSCP-checked value before evaluating"
            )
        return self.factor * self.direction


@dataclass(frozen=True)
class CombinationDefinition:
    """One editable LRFD, ASD, or serviceability combination row."""

    id: str
    name: str
    category: CombinationCategory
    factors: Mapping[str, CombinationTerm]
    status: VerificationStatus = "UNVERIFIED"
    source: str = ""

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.name.strip():
            raise ValueError("combination ID and name must not be empty")
        if self.category not in _CATEGORIES:
            raise ValueError(f"category must be one of {sorted(_CATEGORIES)}")
        if self.status not in ("UNVERIFIED", "VERIFIED"):
            raise ValueError("combination status must be UNVERIFIED or VERIFIED")
        if self.status == "VERIFIED" and not self.source.strip():
            raise ValueError("verified combinations require a source citation")
        if not self.factors:
            raise ValueError("combination must contain at least one basic-case term")
        unknown = set(self.factors) - _BASIC_CASES
        if unknown:
            raise ValueError(
                f"unknown basic case(s) {sorted(unknown)}; expected "
                f"{sorted(_BASIC_CASES)}"
            )
        if any(not isinstance(term, CombinationTerm) for term in self.factors.values()):
            raise TypeError("combination factors must be CombinationTerm values")

    def table_row(self) -> str:
        terms = ", ".join(
            f"{case}:{term.direction:+d}*"
            f"{'UNSET' if term.factor is None else f'{term.factor:g}'}"
            for case, term in sorted(self.factors.items())
        )
        return f"{self.id} | {self.name} | {self.category} | {self.status} | {terms}"


@dataclass
class CombinationTable:
    """Editable user-owned table; intentionally contains no assumed rows."""

    definitions: Dict[str, CombinationDefinition] = field(default_factory=dict)

    def add(self, definition: CombinationDefinition) -> None:
        if definition.id in self.definitions:
            raise CombinationError(
                f"combination ID {definition.id!r} is already in the table"
            )
        self.definitions[definition.id] = definition

    def replace(self, definition: CombinationDefinition) -> None:
        if definition.id not in self.definitions:
            raise CombinationError(
                f"cannot replace unknown combination ID {definition.id!r}"
            )
        self.definitions[definition.id] = definition

    def rows(self) -> Tuple[str, ...]:
        return tuple(self.definitions[key].table_row() for key in sorted(self.definitions))

    def require_all_categories(self) -> None:
        present = {definition.category for definition in self.definitions.values()}
        missing = _CATEGORIES - present
        if missing:
            raise CombinationError(
                f"combination table is missing categories {sorted(missing)}"
            )


@dataclass(frozen=True, order=True)
class ResponseKey:
    """One scalar response and its reporting location."""

    kind: ResponseKind
    entity_id: int
    quantity: str
    location: str = ""

    def __post_init__(self) -> None:
        if self.kind not in _RESPONSE_KINDS:
            raise ValueError(f"response kind must be one of {sorted(_RESPONSE_KINDS)}")
        if type(self.entity_id) is not int or self.entity_id < 0:
            raise ValueError("response entity ID must be a nonnegative integer")
        if not self.quantity.strip():
            raise ValueError("response quantity must not be empty")


@dataclass(frozen=True)
class SolvedBasicCase:
    """Solved case plus optional postprocessed member/story/support responses.

    The current frame solver supplies displacement and reaction vectors but
    does not recover member end forces itself. Populate those response maps
    from a force-recovery or story-response postprocessor when available.
    """

    name: str
    displacements: NDArray[np.float64]
    reactions: NDArray[np.float64]
    member_responses: Mapping[ResponseKey, float] = field(default_factory=dict)
    story_responses: Mapping[ResponseKey, float] = field(default_factory=dict)
    support_responses: Mapping[ResponseKey, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("solved basic case name must not be empty")
        for label in ("displacements", "reactions"):
            array = np.asarray(getattr(self, label), dtype=float)
            if array.ndim != 1 or not np.all(np.isfinite(array)):
                raise ValueError(f"{label} must be a finite one-dimensional vector")
            object.__setattr__(self, label, array.copy())
        for kind, values in (
            ("member", self.member_responses),
            ("story", self.story_responses),
            ("support", self.support_responses),
        ):
            for key, value in values.items():
                if key.kind != kind:
                    raise ValueError(
                        f"{kind}_responses contains key of kind {key.kind!r}"
                    )
                if not math.isfinite(value):
                    raise ValueError(f"response {key} must be finite")

    @classmethod
    def from_solver_result(
        cls,
        case_name: str,
        result: SolverResult,
        *,
        member_responses: Optional[Mapping[ResponseKey, float]] = None,
        story_responses: Optional[Mapping[ResponseKey, float]] = None,
        support_responses: Optional[Mapping[ResponseKey, float]] = None,
    ) -> "SolvedBasicCase":
        try:
            case = result.load_cases[case_name]
        except KeyError as error:
            raise CombinationError(
                f"solver result has no case named {case_name!r}"
            ) from error
        return cls(
            name=case_name,
            displacements=case.displacements,
            reactions=case.reactions,
            member_responses=member_responses or {},
            story_responses=story_responses or {},
            support_responses=support_responses or {},
        )


@dataclass(frozen=True)
class CombinedResult:
    """Superposed response for one named combination."""

    definition: CombinationDefinition
    displacements: NDArray[np.float64]
    reactions: NDArray[np.float64]
    member_responses: Mapping[ResponseKey, float]
    story_responses: Mapping[ResponseKey, float]
    support_responses: Mapping[ResponseKey, float]


@dataclass(frozen=True)
class EnvelopeExtreme:
    """Maximum or minimum response with its governing combination/location."""

    value: float
    combination_id: str
    location: str


@dataclass(frozen=True)
class Envelope:
    """Maximum/minimum values grouped by entity and response quantity."""

    maxima: Mapping[ResponseKey, EnvelopeExtreme]
    minima: Mapping[ResponseKey, EnvelopeExtreme]


def combine_solved_cases(
    definition: CombinationDefinition,
    basic_cases: Mapping[str, SolvedBasicCase],
) -> CombinedResult:
    """Linearly superpose solved basic cases for one combination."""
    displacement: Optional[NDArray[np.float64]] = None
    reactions: Optional[NDArray[np.float64]] = None
    response_sums: Dict[str, Dict[ResponseKey, float]] = {
        "member": {},
        "story": {},
        "support": {},
    }
    response_keys: Dict[str, Optional[set[ResponseKey]]] = {
        "member": None,
        "story": None,
        "support": None,
    }
    for case_name, term in definition.factors.items():
        if case_name not in basic_cases:
            raise CombinationError(
                f"combination {definition.id!r} requires unsolved basic case "
                f"{case_name!r}"
            )
        factor = term.signed_factor(case_name)
        basic = basic_cases[case_name]
        if displacement is None:
            displacement = np.zeros_like(basic.displacements)
            reactions = np.zeros_like(basic.reactions)
        if basic.displacements.shape != displacement.shape:
            raise CombinationError(
                f"displacement vector size mismatch in basic case {case_name!r}"
            )
        if basic.reactions.shape != reactions.shape:
            raise CombinationError(
                f"reaction vector size mismatch in basic case {case_name!r}"
            )
        displacement += factor * basic.displacements
        reactions += factor * basic.reactions

        for kind, values in (
            ("member", basic.member_responses),
            ("story", basic.story_responses),
            ("support", basic.support_responses),
        ):
            keys = set(values)
            if response_keys[kind] is None:
                response_keys[kind] = keys
            elif keys != response_keys[kind]:
                raise CombinationError(
                    f"{kind} response keys differ between basic cases; "
                    "response vectors must represent matching entities and locations"
                )
            for key, value in values.items():
                response_sums[kind][key] = (
                    response_sums[kind].get(key, 0.0) + factor * value
                )

    if displacement is None or reactions is None:
        raise CombinationError("combination contains no terms")
    return CombinedResult(
        definition=definition,
        displacements=displacement,
        reactions=reactions,
        member_responses=response_sums["member"],
        story_responses=response_sums["story"],
        support_responses=response_sums["support"],
    )


def combine_solver_results(
    definition: CombinationDefinition,
    solver_results: Mapping[str, SolverResult],
    *,
    case_aliases: Optional[Mapping[str, str]] = None,
) -> CombinedResult:
    """Extract and superpose displacement/reaction results from solver cases.

    ``case_aliases`` maps combination abbreviations to the corresponding
    result case names when model-facing load-case names differ.
    """
    basic_cases: Dict[str, SolvedBasicCase] = {}
    for alias in definition.factors:
        case_name = (case_aliases or {}).get(alias, alias)
        solver_result = solver_results.get(alias)
        if solver_result is None:
            raise CombinationError(
                f"no SolverResult was supplied for basic case alias {alias!r}"
            )
        basic_cases[alias] = SolvedBasicCase.from_solver_result(
            case_name,
            solver_result,
        )
    return combine_solved_cases(definition, basic_cases)


def combine_all(
    table: CombinationTable,
    basic_cases: Mapping[str, SolvedBasicCase],
) -> Dict[str, CombinedResult]:
    """Evaluate every row in the table, preserving its verification status."""
    table.require_all_categories()
    return {
        combination_id: combine_solved_cases(definition, basic_cases)
        for combination_id, definition in sorted(table.definitions.items())
    }


def build_envelope(combinations: Mapping[str, CombinedResult]) -> Envelope:
    """Build scalar envelopes for all supplied member, story, and support values."""
    if not combinations:
        raise CombinationError("cannot build an envelope with no combinations")
    maxima: Dict[ResponseKey, EnvelopeExtreme] = {}
    minima: Dict[ResponseKey, EnvelopeExtreme] = {}
    expected_keys: Optional[set[ResponseKey]] = None
    for combination_id, result in combinations.items():
        responses: Dict[ResponseKey, float] = {}
        for mapping in (
            result.member_responses,
            result.story_responses,
            result.support_responses,
        ):
            overlap = set(responses) & set(mapping)
            if overlap:
                raise CombinationError(
                    f"duplicate response key across response kinds: {sorted(overlap)}"
                )
            responses.update(mapping)
        keys = set(responses)
        if expected_keys is None:
            expected_keys = keys
        elif keys != expected_keys:
            raise CombinationError(
                "combination response keys differ; complete comparable response "
                "sets are required for an envelope"
            )
        for key, value in responses.items():
            location = key.location or f"{key.kind} {key.entity_id}"
            if key not in maxima or value > maxima[key].value:
                maxima[key] = EnvelopeExtreme(value, combination_id, location)
            if key not in minima or value < minima[key].value:
                minima[key] = EnvelopeExtreme(value, combination_id, location)
    if not expected_keys:
        raise CombinationError(
            "no member, story, or support scalar responses were supplied; "
            "the solver currently does not recover member forces or story results"
        )
    return Envelope(maxima=maxima, minima=minima)


def governing_summary(
    envelope: Envelope,
    quantity: str,
    *,
    top_n: int = 10,
) -> Tuple[Tuple[ResponseKey, EnvelopeExtreme, EnvelopeExtreme], ...]:
    """Return top absolute maxima/minima for a named response quantity."""
    if type(top_n) is not int or top_n <= 0:
        raise ValueError("top_n must be a positive integer")
    if not quantity.strip():
        raise ValueError("quantity must not be empty")
    keys = [key for key in envelope.maxima if key.quantity == quantity]
    keys.sort(
        key=lambda response_key: max(
            abs(envelope.maxima[response_key].value),
            abs(envelope.minima[response_key].value),
        ),
        reverse=True,
    )
    return tuple(
        (key, envelope.maxima[key], envelope.minima[key])
        for key in keys[:top_n]
    )


def envelope_from_combinations(
    combinations: Mapping[str, CombinedResult],
) -> Envelope:
    """Convenience alias for :func:`build_envelope`."""
    return build_envelope(combinations)
