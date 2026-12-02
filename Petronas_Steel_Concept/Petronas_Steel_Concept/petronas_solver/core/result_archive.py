"""Read and write model-specific analysis results without executable serialization."""

from dataclasses import dataclass, fields
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.sparse import csc_matrix

from petronas_solver.core.model import Diaphragm, StructuralModel, model_payload
from petronas_solver.core.parallel import MemberForceDiagramData
from petronas_solver.core.solver import DiaphragmReaction, DofMaps, LoadCaseResult, SolverResult
from petronas_solver.loads.combinations import (
    CombinationDefinition,
    CombinationTerm,
    CombinedResult,
    ResponseKey,
)
from petronas_solver.properties.libraries import _DEFAULT_MATERIAL_FILE, _DEFAULT_SECTION_FILE


@dataclass(frozen=True)
class SavedResults:
    use_diaphragms: bool
    use_skybridge_diaphragms: bool
    definitions: dict[str, CombinationDefinition]
    solver_result: SolverResult
    combinations: dict[str, CombinedResult]
    member_responses: dict[str, dict[ResponseKey, float]]
    diagrams: dict[str, MemberForceDiagramData]


_RECORD_TYPES = {
    record.__name__: record
    for record in (
        SavedResults, SolverResult, LoadCaseResult, DiaphragmReaction, DofMaps,
        Diaphragm, CombinationDefinition, CombinationTerm, CombinedResult,
        ResponseKey, MemberForceDiagramData,
    )
}
_FORMAT_VERSION = 1
_SOLVER_PACKAGE = Path(__file__).resolve().parents[1]


def results_path(model_path: Path) -> Path:
    return model_path.with_suffix(".results.zip")


def read_results_id(model_path: Path) -> str | None:
    value = json.loads(model_path.read_text(encoding="utf-8")).get("results_id")
    return value if isinstance(value, str) and value else None


def model_fingerprint(model: StructuralModel, results_id: str) -> str:
    payload = json.dumps(model_payload(model), sort_keys=True, allow_nan=False)
    digest = sha256(results_id.encode("utf-8"))
    digest.update(payload.encode("utf-8"))
    inputs = (
        _DEFAULT_MATERIAL_FILE,
        _DEFAULT_SECTION_FILE,
        _SOLVER_PACKAGE / "core" / "elements.py",
        _SOLVER_PACKAGE / "core" / "solver.py",
        _SOLVER_PACKAGE / "core" / "results.py",
        _SOLVER_PACKAGE / "core" / "parallel.py",
        _SOLVER_PACKAGE / "loads" / "combinations.py",
        _SOLVER_PACKAGE / "gui" / "envelope_results.py",
    )
    for source in inputs:
        digest.update(sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def save_results(path: Path, fingerprint: str, results: SavedResults) -> None:
    """Atomically replace the companion file after writing a complete archive."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with ZipFile(temporary, "w", allowZip64=True) as archive:
            array_count = 0
            response_indices: dict[ResponseKey, int] = {}

            def encode(value):
                nonlocal array_count
                if isinstance(value, np.ndarray):
                    if value.size <= 16:
                        return ["small", value.dtype.str, value.shape, value.ravel().tolist()]
                    name = f"array-{array_count}.npy"
                    array_count += 1
                    with archive.open(name, "w", force_zip64=True) as handle:
                        np.lib.format.write_array(handle, value, allow_pickle=False)
                    return ["array", name]
                if isinstance(value, np.generic):
                    return value.item()
                if isinstance(value, csc_matrix):
                    return ["csc", encode(value.data), encode(value.indices),
                            encode(value.indptr), value.shape]
                if isinstance(value, dict):
                    if all(isinstance(key, str) for key in value):
                        return {key: encode(item) for key, item in value.items()}
                    if isinstance(next(iter(value)), ResponseKey):
                        indices = np.fromiter(
                            (response_indices.setdefault(key, len(response_indices))
                             for key in value),
                            dtype=np.int64, count=len(value),
                        )
                        values = np.fromiter(value.values(), dtype=float, count=len(value))
                        return ["responses", encode(indices), encode(values)]
                    return ["mapping", [[encode(key), encode(item)] for key, item in value.items()]]
                if isinstance(value, tuple):
                    return ["tuple", [encode(item) for item in value]]
                if type(value).__name__ in _RECORD_TYPES:
                    return ["record", type(value).__name__,
                            [encode(getattr(value, field.name))
                             for field in fields(value) if field.init]]
                return value

            encoded_results = encode(results)
            metadata = json.dumps(
                {"version": _FORMAT_VERSION, "model": fingerprint,
                 "response_keys": [encode(key) for key in response_indices],
                 "results": encoded_results},
                separators=(",", ":"), allow_nan=False,
            )
            archive.writestr("results.json", metadata, compress_type=ZIP_DEFLATED, compresslevel=1)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_results(path: Path, fingerprint: str) -> SavedResults:
    """Restore data only when the archive format and model fingerprint match."""
    with ZipFile(path) as archive:
        metadata = json.loads(archive.read("results.json"))
        if metadata["version"] != _FORMAT_VERSION or metadata["model"] != fingerprint:
            raise ValueError("saved results are for a different model or archive version")

        def decode(value):
            if isinstance(value, dict):
                return {key: decode(item) for key, item in value.items()}
            if not isinstance(value, list):
                return value
            tag, *items = value
            if tag == "small":
                dtype, shape, data = items
                return np.asarray(data, dtype=dtype).reshape(shape)
            if tag == "array":
                with archive.open(items[0]) as handle:
                    return np.lib.format.read_array(handle, allow_pickle=False)
            if tag == "csc":
                data, indices, indptr, shape = items
                matrix = csc_matrix(
                    (decode(data), decode(indices), decode(indptr)), shape=tuple(shape)
                )
                matrix.check_format(full_check=True)
                return matrix
            if tag == "mapping":
                return {decode(key): decode(item) for key, item in items[0]}
            if tag == "responses":
                indices, values = (decode(item).tolist() for item in items)
                return {response_keys[index]: value
                        for index, value in zip(indices, values, strict=True)}
            if tag == "tuple":
                return tuple(decode(item) for item in items[0])
            if tag == "record":
                name, attributes = items
                return _RECORD_TYPES[name](*(decode(item) for item in attributes))
            raise ValueError(f"unknown saved result field {tag!r}")

        response_keys = tuple(decode(key) for key in metadata["response_keys"])
        result = decode(metadata["results"])
        if not isinstance(result, SavedResults):
            raise ValueError("archive does not contain analysis results")
        return result
