"""Core structural model data classes.

Node coordinates and member lengths are stored in meters. Rotations and
``Member.beta_deg`` are expressed in degrees. The global coordinate system is
right-handed, with Z vertical and positive upward.
"""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Callable, ClassVar, Dict, Mapping, Optional, Tuple, Union


_ChangeCallback = Callable[[], None]
_DOF_COUNT = 6
_FALSE_RELEASES = (False, False, False, False, False, False)
_MODEL_FORMAT_VERSION = 1
_ModelPath = Union[str, Path]


def _validate_six_bools(values: Tuple[bool, ...], name: str) -> None:
    if len(values) != _DOF_COUNT or any(type(value) is not bool for value in values):
        raise ValueError(f"{name} must contain exactly six boolean values")


class _ChangeTracked:
    """Attach callbacks so edits to an entity invalidate model results."""

    _identity_fields: ClassVar[Tuple[str, ...]] = ("id",)
    _change_callbacks: list[_ChangeCallback]

    def __setattr__(self, name: str, value: object) -> None:
        if (
            name in self._identity_fields
            and getattr(self, "_identity_locked", False)
        ):
            raise AttributeError("entity IDs cannot be changed after adding to a model")
        previous = getattr(self, name, None)
        had_previous = hasattr(self, name)
        object.__setattr__(self, name, value)
        if (
            had_previous
            and not name.startswith("_")
            and previous != value
            and hasattr(self, "_change_callbacks")
        ):
            for callback in self._change_callbacks:
                callback()

    def _attach_change_callback(self, callback: _ChangeCallback) -> None:
        if callback not in self._change_callbacks:
            self._change_callbacks.append(callback)

    def _lock_identity(self) -> None:
        object.__setattr__(self, "_identity_locked", True)


@dataclass
class Node(_ChangeTracked):
    """A structural node with global coordinates ``x``, ``y``, ``z`` in meters."""

    id: int
    x: float
    y: float
    z: float
    story: Optional[int] = None
    grid: Optional[str] = None
    _change_callbacks: list[_ChangeCallback] = field(
        default_factory=list,
        init=False,
        repr=False,
        compare=False,
    )
    _identity_locked: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.id <= 0:
            raise ValueError("node id must be a positive integer")
        if any(not math.isfinite(value) for value in (self.x, self.y, self.z)):
            raise ValueError("node coordinates must be finite values in meters")
        if self.story is not None and self.story < 0:
            raise ValueError("node story must be nonnegative when supplied")
        if self.grid is not None and not self.grid.strip():
            raise ValueError("node grid must be a nonempty string when supplied")


@dataclass
class Member(_ChangeTracked):
    """A two-node member and its section, material, orientation, and end releases."""

    id: int
    start: int
    end: int
    member_type: str
    section_label: Optional[str] = None
    material_label: Optional[str] = None
    beta_deg: float = 0.0
    releases_start: Tuple[bool, ...] = _FALSE_RELEASES
    releases_end: Tuple[bool, ...] = _FALSE_RELEASES
    _change_callbacks: list[_ChangeCallback] = field(
        default_factory=list,
        init=False,
        repr=False,
        compare=False,
    )
    _identity_locked: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.id <= 0:
            raise ValueError("member id must be a positive integer")
        if self.start <= 0 or self.end <= 0:
            raise ValueError("member endpoint IDs must be positive integers")
        if self.start == self.end:
            raise ValueError("member start and end node IDs must differ")
        if not self.member_type.strip():
            raise ValueError("member_type must not be empty")
        if not math.isfinite(self.beta_deg):
            raise ValueError("beta_deg must be finite")
        _validate_six_bools(self.releases_start, "releases_start")
        _validate_six_bools(self.releases_end, "releases_end")


@dataclass
class Support(_ChangeTracked):
    """Boolean restraints ordered ``(ux, uy, uz, rx, ry, rz)``."""

    _identity_fields: ClassVar[Tuple[str, ...]] = ("node_id",)
    node_id: int
    restraints: Tuple[bool, ...] = _FALSE_RELEASES
    _change_callbacks: list[_ChangeCallback] = field(
        default_factory=list,
        init=False,
        repr=False,
        compare=False,
    )
    _identity_locked: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.node_id <= 0:
            raise ValueError("support node_id must be a positive integer")
        _validate_six_bools(self.restraints, "restraints")


@dataclass
class Release:
    """Member-end release flags ordered ``(ux, uy, uz, rx, ry, rz)``."""

    releases_start: Tuple[bool, ...] = _FALSE_RELEASES
    releases_end: Tuple[bool, ...] = _FALSE_RELEASES

    def __post_init__(self) -> None:
        _validate_six_bools(self.releases_start, "releases_start")
        _validate_six_bools(self.releases_end, "releases_end")


@dataclass
class Diaphragm(_ChangeTracked):
    """A floor constraint linking selected node DOFs to a master node."""

    id: int
    name: str
    tower: str
    floor: int
    master_node: int
    node_ids: Tuple[int, ...]
    dofs: Tuple[str, ...] = ("UX", "UY", "RZ")
    _change_callbacks: list[_ChangeCallback] = field(
        default_factory=list,
        init=False,
        repr=False,
        compare=False,
    )
    _identity_locked: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.id <= 0:
            raise ValueError("diaphragm id must be a positive integer")
        if not self.name.strip():
            raise ValueError("diaphragm name must not be empty")
        if not self.tower.strip():
            raise ValueError("diaphragm tower must not be empty")
        if self.floor < 0:
            raise ValueError("diaphragm floor must not be negative")
        if self.master_node <= 0:
            raise ValueError("diaphragm master_node must be a positive integer")
        if not self.node_ids or any(node_id <= 0 for node_id in self.node_ids):
            raise ValueError("diaphragm node_ids must contain positive node IDs")
        if len(set(self.node_ids)) != len(self.node_ids):
            raise ValueError("diaphragm node_ids must not contain duplicates")
        if self.master_node not in self.node_ids:
            raise ValueError("diaphragm master_node must be included in node_ids")
        valid_dofs = {"UX", "UY", "UZ", "RX", "RY", "RZ"}
        if not self.dofs or any(dof not in valid_dofs for dof in self.dofs):
            raise ValueError("diaphragm dofs must be nonempty valid DOF names")
        if len(set(self.dofs)) != len(self.dofs):
            raise ValueError("diaphragm dofs must not contain duplicates")


class ModelFileError(ValueError):
    """Raised when a saved JSON model is invalid or unsupported."""


@dataclass
class StructuralModel:
    """Container for structural entities and result-validity state.

    Entity dictionaries are keyed by node/member/diaphragm ID; supports are
    keyed by their restrained ``node_id``. Use the ``add_*`` methods to insert
    entities. Editing an attached :class:`Node` or :class:`Member` directly
    automatically marks existing analysis results stale.
    """

    project_name: str = "Untitled model"
    unit_system_name: str = "SI (m, N, Pa)"
    nodes: Dict[int, Node] = field(default_factory=dict)
    members: Dict[int, Member] = field(default_factory=dict)
    supports: Dict[int, Support] = field(default_factory=dict)
    diaphragms: Dict[int, Diaphragm] = field(default_factory=dict)
    load_cases: Dict[str, Dict[int, Tuple[float, ...]]] = field(default_factory=dict)
    display_unit_profile: Dict[str, str] = field(default_factory=dict)
    load_case_unit_profiles: Dict[str, Dict[str, str]] = field(default_factory=dict)
    analysis_assumptions: Dict[str, str] = field(default_factory=dict)
    analysis_limits: Dict[str, str] = field(default_factory=dict)
    _results_stale: bool = field(default=True, init=False, repr=False)

    def __setattr__(self, name: str, value: object) -> None:
        previous = getattr(self, name, None)
        had_previous = hasattr(self, name)
        object.__setattr__(self, name, value)
        if (
            name in {"project_name", "unit_system_name"}
            and had_previous
            and previous != value
            and hasattr(self, "results_stale")
        ):
            self.mark_stale()

    def __post_init__(self) -> None:
        if not self.project_name.strip():
            raise ValueError("project_name must not be empty")
        if not self.unit_system_name.strip():
            raise ValueError("unit_system_name must not be empty")
        for node_id, node in self.nodes.items():
            if node_id != node.id:
                raise ValueError("nodes dictionary keys must match node IDs")
            node._lock_identity()
            node._attach_change_callback(self.mark_stale)
        for member_id, member in self.members.items():
            if member_id != member.id:
                raise ValueError("members dictionary keys must match member IDs")
            member._lock_identity()
            member._attach_change_callback(self.mark_stale)
        for node_id, support in self.supports.items():
            if node_id != support.node_id:
                raise ValueError("supports dictionary keys must match support node IDs")
            support._lock_identity()
            support._attach_change_callback(self.mark_stale)
        for diaphragm_id, diaphragm in self.diaphragms.items():
            if diaphragm_id != diaphragm.id:
                raise ValueError("diaphragms dictionary keys must match diaphragm IDs")
            diaphragm._lock_identity()
            diaphragm._attach_change_callback(self.mark_stale)
        existing_load_cases = self.load_cases
        existing_load_case_unit_profiles = self.load_case_unit_profiles
        self.load_cases = {}
        self.load_case_unit_profiles = {}
        for name, nodal_loads in existing_load_cases.items():
            self.set_load_case(name, nodal_loads)
        for name, units in existing_load_case_unit_profiles.items():
            self.set_load_case_unit_profile(name, units)
        if self.display_unit_profile:
            self.set_display_unit_profile(self.display_unit_profile)

    def add_node(self, node: Node) -> None:
        """Add a node, rejecting duplicate IDs and invalidating prior results."""
        if node.id in self.nodes:
            raise ValueError(f"node {node.id} already exists")
        node._lock_identity()
        node._attach_change_callback(self.mark_stale)
        self.nodes[node.id] = node
        self.mark_stale()

    def add_member(self, member: Member) -> None:
        """Add a member whose endpoint nodes already exist."""
        if member.id in self.members:
            raise ValueError(f"member {member.id} already exists")
        for node_id in (member.start, member.end):
            if node_id not in self.nodes:
                raise ValueError(
                    f"member {member.id} references missing node {node_id}"
                )
        member._lock_identity()
        member._attach_change_callback(self.mark_stale)
        self.members[member.id] = member
        self.mark_stale()

    def add_support(self, support: Support) -> None:
        """Add restraints for an existing node, rejecting duplicates."""
        if support.node_id not in self.nodes:
            raise ValueError(f"support references missing node {support.node_id}")
        if support.node_id in self.supports:
            raise ValueError(f"support for node {support.node_id} already exists")
        support._lock_identity()
        support._attach_change_callback(self.mark_stale)
        self.supports[support.node_id] = support
        self.mark_stale()

    def add_diaphragm(self, diaphragm: Diaphragm) -> None:
        """Add a diaphragm whose master and linked nodes exist."""
        if diaphragm.id in self.diaphragms:
            raise ValueError(f"diaphragm {diaphragm.id} already exists")
        for node_id in diaphragm.node_ids:
            if node_id not in self.nodes:
                raise ValueError(
                    f"diaphragm {diaphragm.id} references missing node {node_id}"
                )
        diaphragm._lock_identity()
        diaphragm._attach_change_callback(self.mark_stale)
        self.diaphragms[diaphragm.id] = diaphragm
        self.mark_stale()

    def set_load_case(
        self,
        name: str,
        nodal_loads: Mapping[int, Tuple[float, ...]],
    ) -> None:
        """Store a named case as nodal ``(Fx,Fy,Fz,Mx,My,Mz)`` values."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("load case name must be a nonempty string")
        if not isinstance(nodal_loads, Mapping):
            raise TypeError("nodal_loads must map node IDs to six-component loads")
        normalized: Dict[int, Tuple[float, ...]] = {}
        for node_id, values in nodal_loads.items():
            if type(node_id) is not int or node_id not in self.nodes:
                raise ValueError(f"load case {name!r} references unknown node {node_id}")
            load = tuple(float(value) for value in values)
            if len(load) != _DOF_COUNT or any(not math.isfinite(value) for value in load):
                raise ValueError(
                    f"load case {name!r} at node {node_id} must contain six "
                    "finite force/moment values"
                )
            normalized[node_id] = load
        self.load_cases[name] = normalized
        self.mark_stale()

    def set_load_case_unit_profile(
        self,
        name: str,
        units: Mapping[str, str],
    ) -> None:
        """Store display-unit metadata without invalidating analysis results."""
        if name not in self.load_cases:
            raise ValueError(f"unknown load case {name!r}")
        if not isinstance(units, Mapping) or not units:
            raise TypeError("units must be a nonempty mapping of names to symbols")
        normalized: Dict[str, str] = {}
        for category, symbol in units.items():
            if (
                not isinstance(category, str)
                or not category.strip()
                or not isinstance(symbol, str)
                or not symbol.strip()
            ):
                raise ValueError("unit categories and symbols must be nonempty strings")
            normalized[category] = symbol
        self.load_case_unit_profiles[name] = normalized

    def set_display_unit_profile(self, units: Mapping[str, str]) -> None:
        """Store editor display-unit metadata without invalidating results."""
        if not isinstance(units, Mapping) or not units:
            raise TypeError("units must be a nonempty mapping of names to symbols")
        normalized: Dict[str, str] = {}
        for category, symbol in units.items():
            if (
                not isinstance(category, str)
                or not category.strip()
                or not isinstance(symbol, str)
                or not symbol.strip()
            ):
                raise ValueError("unit categories and symbols must be nonempty strings")
            normalized[category] = symbol
        self.display_unit_profile = normalized

    def remove_load_case(self, name: str) -> None:
        """Remove a named load case and mark prior results stale."""
        try:
            del self.load_cases[name]
        except KeyError as error:
            raise KeyError(f"unknown load case {name!r}") from error
        self.load_case_unit_profiles.pop(name, None)
        self.mark_stale()

    def get_load_case_vector(self, name: str) -> Tuple[float, ...]:
        """Return a full flattened vector in sorted-node and six-DOF order."""
        try:
            nodal_loads = self.load_cases[name]
        except KeyError as error:
            raise KeyError(f"unknown load case {name!r}") from error
        vector = [0.0] * (_DOF_COUNT * len(self.nodes))
        for position, node_id in enumerate(sorted(self.nodes)):
            node_load = nodal_loads.get(node_id, _FALSE_RELEASES)
            start = position * _DOF_COUNT
            vector[start : start + _DOF_COUNT] = node_load
        return tuple(vector)

    def get_load_vectors(self) -> Dict[str, Tuple[float, ...]]:
        """Return all named cases as full flattened vectors."""
        return {
            name: self.get_load_case_vector(name)
            for name in self.load_cases
        }

    def member_length(self, member_id: int) -> float:
        """Return the member's geometric length in meters."""
        try:
            member = self.members[member_id]
        except KeyError as error:
            raise KeyError(f"unknown member ID {member_id}") from error
        start = self.nodes[member.start]
        end = self.nodes[member.end]
        return math.sqrt(
            (end.x - start.x) ** 2
            + (end.y - start.y) ** 2
            + (end.z - start.z) ** 2
        )

    def mark_stale(self) -> None:
        """Mark analysis results invalid after a model change."""
        self.results_stale = True

    @property
    def results_stale(self) -> bool:
        """Whether stored analysis results predate the current model state."""
        return self._results_stale

    @results_stale.setter
    def results_stale(self, value: bool) -> None:
        if type(value) is not bool:
            raise TypeError("results_stale must be a boolean")
        if not value:
            raise ValueError(
                "results_stale can be cleared only after a successful solve"
            )
        self._results_stale = True

    def _mark_results_current(self) -> None:
        """Clear stale state after a solver has completed successfully."""
        object.__setattr__(self, "_results_stale", False)

    def set_analysis_assumption(self, key: str, value: str) -> None:
        """Record a model assumption or analytical statement for traceability."""
        if not isinstance(key, str) or not key.strip():
            raise ValueError("analysis assumption key must be a nonempty string")
        if not isinstance(value, str) or not value.strip():
            raise ValueError("analysis assumption value must be a nonempty string")
        self.analysis_assumptions[key.strip()] = value.strip()
        self.mark_stale()

    def set_analysis_limit(self, key: str, value: str) -> None:
        """Record a declared model limitation or design scope boundary."""
        if not isinstance(key, str) or not key.strip():
            raise ValueError("analysis limit key must be a nonempty string")
        if not isinstance(value, str) or not value.strip():
            raise ValueError("analysis limit value must be a nonempty string")
        self.analysis_limits[key.strip()] = value.strip()
        self.mark_stale()

    def summary(self) -> Dict[str, int]:
        """Return entity counts for nodes, members, and supports."""
        return {
            "nodes": len(self.nodes),
            "members": len(self.members),
            "supports": len(self.supports),
        }


def model_payload(model: StructuralModel) -> dict:
    """Return the model's persisted fields."""
    return {
        "format_version": _MODEL_FORMAT_VERSION,
        "project_name": model.project_name,
        "unit_system_name": model.unit_system_name,
        "display_unit_profile": dict(model.display_unit_profile),
        "load_case_unit_profiles": {
            name: dict(units)
            for name, units in sorted(model.load_case_unit_profiles.items())
        },
        "nodes": [
            {
                "id": node.id,
                "x": float(node.x),
                "y": float(node.y),
                "z": float(node.z),
                "story": node.story,
                "grid": node.grid,
            }
            for _, node in sorted(model.nodes.items())
        ],
        "members": [
            {
                "id": member.id,
                "start": member.start,
                "end": member.end,
                "member_type": member.member_type,
                "section_label": member.section_label,
                "material_label": member.material_label,
                "beta_deg": float(member.beta_deg),
                "releases_start": list(member.releases_start),
                "releases_end": list(member.releases_end),
            }
            for _, member in sorted(model.members.items())
        ],
        "supports": [
            {"node_id": support.node_id, "restraints": list(support.restraints)}
            for _, support in sorted(model.supports.items())
        ],
        "diaphragms": [
            {
                "id": diaphragm.id,
                "name": diaphragm.name,
                "tower": diaphragm.tower,
                "floor": diaphragm.floor,
                "master_node": diaphragm.master_node,
                "node_ids": list(diaphragm.node_ids),
                "dofs": list(diaphragm.dofs),
            }
            for _, diaphragm in sorted(model.diaphragms.items())
        ],
        "load_cases": {
            name: {
                str(node_id): [float(value) for value in values]
                for node_id, values in sorted(nodal_loads.items())
            }
            for name, nodal_loads in sorted(model.load_cases.items())
        },
        "analysis_assumptions": dict(model.analysis_assumptions),
        "analysis_limits": dict(model.analysis_limits),
    }


def save_model(
    model: StructuralModel, path: _ModelPath, *, results_id: Optional[str] = None
) -> None:
    """Write a versioned, human-readable JSON model file."""
    destination = Path(path)
    try:
        payload = model_payload(model)
        if results_id is not None:
            payload["results_id"] = results_id
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, TypeError, ValueError) as error:
        raise ModelFileError(f"Cannot save model to '{destination}': {error}") from error


def _require_object(value: object, context: str) -> dict:
    if not isinstance(value, dict):
        raise ModelFileError(f"{context} must be a JSON object")
    return value


def _require_list(value: object, context: str) -> list:
    if not isinstance(value, list):
        raise ModelFileError(f"{context} must be a JSON array")
    return value


def _require_int(value: object, context: str) -> int:
    if type(value) is not int:
        raise ModelFileError(f"{context} must be an integer")
    return value


def _require_number(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelFileError(f"{context} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ModelFileError(f"{context} must be finite")
    return number


def _require_string(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise ModelFileError(f"{context} must be a string")
    return value


def _require_bool_tuple(value: object, context: str) -> Tuple[bool, ...]:
    values = _require_list(value, context)
    if len(values) != _DOF_COUNT or any(type(item) is not bool for item in values):
        raise ModelFileError(f"{context} must contain exactly six booleans")
    return tuple(values)


def load_model(path: _ModelPath) -> StructuralModel:
    """Load a versioned JSON model; loaded results are always marked stale."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except OSError as error:
        raise ModelFileError(f"Cannot read model file '{source}': {error}") from error
    except json.JSONDecodeError as error:
        raise ModelFileError(
            f"Cannot parse model JSON '{source}' at line {error.lineno}, "
            f"column {error.colno}: {error.msg}"
        ) from error

    root = _require_object(payload, "model file")
    version = _require_int(root.get("format_version"), "format_version")
    if version != _MODEL_FORMAT_VERSION:
        raise ModelFileError(
            f"Unsupported model format version {version}; "
            f"supported version is {_MODEL_FORMAT_VERSION}"
        )
    project_name = _require_string(root.get("project_name"), "project_name")
    unit_system_name = _require_string(
        root.get("unit_system_name"), "unit_system_name"
    )
    model = StructuralModel(
        project_name=project_name,
        unit_system_name=unit_system_name,
    )

    try:
        for index, record_value in enumerate(_require_list(root.get("nodes"), "nodes")):
            record = _require_object(record_value, f"nodes[{index}]")
            story_value = record.get("story")
            grid_value = record.get("grid")
            if story_value is not None:
                story_value = _require_int(story_value, f"nodes[{index}].story")
            if grid_value is not None:
                grid_value = _require_string(grid_value, f"nodes[{index}].grid")
            model.add_node(
                Node(
                    id=_require_int(record.get("id"), f"nodes[{index}].id"),
                    x=_require_number(record.get("x"), f"nodes[{index}].x"),
                    y=_require_number(record.get("y"), f"nodes[{index}].y"),
                    z=_require_number(record.get("z"), f"nodes[{index}].z"),
                    story=story_value,
                    grid=grid_value,
                )
            )

        for index, record_value in enumerate(
            _require_list(root.get("members"), "members")
        ):
            record = _require_object(record_value, f"members[{index}]")
            section_label = record.get("section_label")
            material_label = record.get("material_label")
            if section_label is not None:
                section_label = _require_string(
                    section_label, f"members[{index}].section_label"
                )
            if material_label is not None:
                material_label = _require_string(
                    material_label, f"members[{index}].material_label"
                )
            model.add_member(
                Member(
                    id=_require_int(record.get("id"), f"members[{index}].id"),
                    start=_require_int(record.get("start"), f"members[{index}].start"),
                    end=_require_int(record.get("end"), f"members[{index}].end"),
                    member_type=_require_string(
                        record.get("member_type"), f"members[{index}].member_type"
                    ),
                    section_label=section_label,
                    material_label=material_label,
                    beta_deg=_require_number(
                        record.get("beta_deg", 0.0), f"members[{index}].beta_deg"
                    ),
                    releases_start=_require_bool_tuple(
                        record.get("releases_start", list(_FALSE_RELEASES)),
                        f"members[{index}].releases_start",
                    ),
                    releases_end=_require_bool_tuple(
                        record.get("releases_end", list(_FALSE_RELEASES)),
                        f"members[{index}].releases_end",
                    ),
                )
            )

        for index, record_value in enumerate(
            _require_list(root.get("supports", []), "supports")
        ):
            record = _require_object(record_value, f"supports[{index}]")
            model.add_support(
                Support(
                    node_id=_require_int(
                        record.get("node_id"), f"supports[{index}].node_id"
                    ),
                    restraints=_require_bool_tuple(
                        record.get("restraints"), f"supports[{index}].restraints"
                    ),
                )
            )

        for index, record_value in enumerate(
            _require_list(root.get("diaphragms", []), "diaphragms")
        ):
            record = _require_object(record_value, f"diaphragms[{index}]")
            node_ids_value = _require_list(
                record.get("node_ids"), f"diaphragms[{index}].node_ids"
            )
            dofs_value = _require_list(
                record.get("dofs", list(("UX", "UY", "RZ"))),
                f"diaphragms[{index}].dofs",
            )
            model.add_diaphragm(
                Diaphragm(
                    id=_require_int(record.get("id"), f"diaphragms[{index}].id"),
                    name=_require_string(
                        record.get("name"), f"diaphragms[{index}].name"
                    ),
                    tower=_require_string(
                        record.get("tower"), f"diaphragms[{index}].tower"
                    ),
                    floor=_require_int(
                        record.get("floor"), f"diaphragms[{index}].floor"
                    ),
                    master_node=_require_int(
                        record.get("master_node"),
                        f"diaphragms[{index}].master_node",
                    ),
                    node_ids=tuple(
                        _require_int(value, f"diaphragms[{index}].node_ids")
                        for value in node_ids_value
                    ),
                    dofs=tuple(
                        _require_string(value, f"diaphragms[{index}].dofs")
                        for value in dofs_value
                    ),
                )
            )

        load_cases = _require_object(root.get("load_cases", {}), "load_cases")
        for name, nodal_loads_value in load_cases.items():
            nodal_loads_object = _require_object(
                nodal_loads_value, f"load_cases[{name!r}]"
            )
            nodal_loads: Dict[int, Tuple[float, ...]] = {}
            for node_id_text, load_value in nodal_loads_object.items():
                try:
                    node_id = int(node_id_text)
                except (TypeError, ValueError) as error:
                    raise ModelFileError(
                        f"load_cases[{name!r}] has invalid node ID "
                        f"{node_id_text!r}"
                    ) from error
                load_values = _require_list(
                    load_value, f"load_cases[{name!r}][{node_id}]"
                )
                nodal_loads[node_id] = tuple(
                    _require_number(value, f"load_cases[{name!r}][{node_id}]")
                    for value in load_values
                )
            model.set_load_case(
                _require_string(name, "load case name"), nodal_loads
            )

        display_units = _require_object(
            root.get("display_unit_profile", {}), "display_unit_profile"
        )
        if display_units:
            model.set_display_unit_profile(
                {
                    _require_string(category, "display unit category"):
                    _require_string(symbol, f"display_unit_profile[{category!r}]")
                    for category, symbol in display_units.items()
                }
            )
        case_units = _require_object(
            root.get("load_case_unit_profiles", {}),
            "load_case_unit_profiles",
        )
        for name, units_value in case_units.items():
            units = _require_object(
                units_value, f"load_case_unit_profiles[{name!r}]"
            )
            model.set_load_case_unit_profile(
                _require_string(name, "load case unit profile name"),
                {
                    _require_string(category, "load case unit category"):
                    _require_string(
                        symbol,
                        f"load_case_unit_profiles[{name!r}][{category!r}]",
                    )
                    for category, symbol in units.items()
                },
            )

        assumptions = _require_object(
            root.get("analysis_assumptions", {}), "analysis_assumptions"
        )
        for key, value in assumptions.items():
            model.analysis_assumptions[_require_string(key, "analysis assumption key")] = _require_string(
                value, "analysis assumption value"
            )

        limits = _require_object(root.get("analysis_limits", {}), "analysis_limits")
        for key, value in limits.items():
            model.analysis_limits[_require_string(key, "analysis limit key")] = _require_string(
                value, "analysis limit value"
            )
    except ModelFileError:
        raise
    except (TypeError, ValueError, KeyError) as error:
        raise ModelFileError(f"Invalid model file '{source}': {error}") from error

    model.results_stale = True
    return model
