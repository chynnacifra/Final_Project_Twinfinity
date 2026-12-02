"""Multiprocess precomputation for member-force result diagrams."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import get_context
import os
from typing import Callable, Dict, Mapping, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from petronas_solver.core.model import StructuralModel
from petronas_solver.core.results import member_end_forces


FORCE_QUANTITIES = (
    "axial",
    "shear_y",
    "shear_z",
    "torsion",
    "moment_y",
    "moment_z",
)
_MIN_PARALLEL_MEMBERS = 1000
_MAX_PARALLEL_WORKERS = 4
_PROCESS_MODEL: Optional[StructuralModel] = None


@dataclass(frozen=True)
class MemberForceDiagramData:
    """Compact end-station forces used to draw a result diagram."""

    member_ids: NDArray[np.int64]
    end_values: NDArray[np.float64]

    def __post_init__(self) -> None:
        member_ids = np.asarray(self.member_ids, dtype=np.int64)
        end_values = np.asarray(self.end_values, dtype=np.float64)
        expected_shape = (member_ids.size, 2, len(FORCE_QUANTITIES))
        if member_ids.ndim != 1 or end_values.shape != expected_shape:
            raise ValueError(
                "member force diagram data must have shape "
                f"({member_ids.size}, 2, {len(FORCE_QUANTITIES)})"
            )
        if len(set(member_ids.tolist())) != member_ids.size:
            raise ValueError("member force diagram data contains duplicate IDs")
        if member_ids.size > 1 and np.any(member_ids[1:] <= member_ids[:-1]):
            raise ValueError("member force diagram IDs must be sorted")
        if not np.all(np.isfinite(end_values)):
            raise ValueError("member force diagram data contains non-finite values")
        member_ids = member_ids.copy()
        end_values = end_values.copy()
        member_ids.setflags(write=False)
        end_values.setflags(write=False)
        object.__setattr__(self, "member_ids", member_ids)
        object.__setattr__(self, "end_values", end_values)


def recommended_worker_count(
    member_count: int,
    task_count: int,
    *,
    cpu_count: Optional[int] = None,
) -> int:
    """Choose a bounded process count, avoiding spawn overhead on small models."""
    available_cpus = os.cpu_count() if cpu_count is None else cpu_count
    available_cpus = max(1, available_cpus or 1)
    if member_count < _MIN_PARALLEL_MEMBERS or task_count < 2:
        return 1
    return min(_MAX_PARALLEL_WORKERS, available_cpus, task_count)


def recover_member_force_diagram_data(
    model: StructuralModel,
    displacements: ArrayLike,
) -> MemberForceDiagramData:
    """Recover the two exact end stations needed for nodal-load diagrams."""
    recovery = member_end_forces(model, displacements, stations=2)
    member_ids = np.asarray(sorted(model.members), dtype=np.int64)
    end_values = np.empty(
        (member_ids.size, 2, len(FORCE_QUANTITIES)),
        dtype=np.float64,
    )
    for row, member_id in enumerate(member_ids):
        stations = recovery.stations[int(member_id)]
        if len(stations) != 2:
            raise ValueError(
                f"member-force recovery returned invalid end stations for "
                f"member {int(member_id)}"
            )
        for end, station in enumerate(stations):
            end_values[row, end] = tuple(
                station.value(quantity) for quantity in FORCE_QUANTITIES
            )
    return MemberForceDiagramData(member_ids, end_values)


def _initialize_process_model(model: StructuralModel) -> None:
    global _PROCESS_MODEL
    _PROCESS_MODEL = model


def _recover_process_case(displacements: NDArray[np.float64]) -> MemberForceDiagramData:
    if _PROCESS_MODEL is None:
        raise RuntimeError("member-force worker has no initialized model")
    return recover_member_force_diagram_data(_PROCESS_MODEL, displacements)


def recover_member_force_diagrams(
    model: StructuralModel,
    displacement_cases: Mapping[str, ArrayLike],
    *,
    max_workers: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, MemberForceDiagramData]:
    """Precompute display data in separate processes when multiple workers fit."""
    if not displacement_cases:
        return {}
    if max_workers is not None and (
        type(max_workers) is not int or max_workers < 1
    ):
        raise ValueError("max_workers must be a positive integer")

    worker_count = (
        recommended_worker_count(len(model.members), len(displacement_cases))
        if max_workers is None
        else min(max_workers, len(displacement_cases))
    )
    if worker_count == 1:
        results = {}
        for completed, (case_id, displacements) in enumerate(
            displacement_cases.items(), start=1
        ):
            results[case_id] = recover_member_force_diagram_data(
                model, displacements
            )
            if progress_callback is not None:
                progress_callback(completed, len(displacement_cases))
        return results

    vectors = {
        case_id: np.ascontiguousarray(displacements, dtype=np.float64)
        for case_id, displacements in displacement_cases.items()
    }
    results: Dict[str, MemberForceDiagramData] = {}
    with ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=get_context("spawn"),
        initializer=_initialize_process_model,
        initargs=(model,),
    ) as executor:
        future_cases = {
            executor.submit(_recover_process_case, vector): case_id
            for case_id, vector in vectors.items()
        }
        for completed, future in enumerate(as_completed(future_cases), start=1):
            results[future_cases[future]] = future.result()
            if progress_callback is not None:
                progress_callback(completed, len(future_cases))
    return {
        case_id: results[case_id]
        for case_id in displacement_cases
    }
