"""Export model and analysis-run data to unit-labelled CSV files."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import csv
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from petronas_solver.core.model import StructuralModel
from petronas_solver.core.results import (
    DisplacementDriftResult,
    MemberForceRecovery,
    BuildingResponseForCase,
)
from petronas_solver.core.solver import SolverResult
from petronas_solver.loads.combinations import Envelope


@dataclass(frozen=True)
class CSVExportRun:
    """Data from one analysis run used by :func:`export_csv_results`."""

    run_id: str = "RUN-UNSET"
    run_date: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    solver_result: Optional[SolverResult] = None
    member_forces: Mapping[str, MemberForceRecovery] = field(default_factory=dict)
    envelopes: Optional[Envelope] = None
    floor_displacements: Mapping[str, DisplacementDriftResult] = field(default_factory=dict)
    building_responses: Mapping[str, BuildingResponseForCase] = field(default_factory=dict)


def _attr(value: Any, name: str, default: Any = "") -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _write(
    path: Path,
    run: CSVExportRun,
    units: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> Path:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["# run_id", run.run_id, "run_date", run.run_date, "units", units])
        writer.writerow(columns)
        writer.writerows(rows)
    return path


def _envelope_rows(envelope: Optional[Envelope]) -> list[list[Any]]:
    if envelope is None:
        return []
    rows = []
    for kind, values in (("maximum", envelope.maxima), ("minimum", envelope.minima)):
        for key, extreme in sorted(values.items(), key=lambda item: (item[0].kind, item[0].entity_id, item[0].quantity)):
            rows.append([
                kind,
                key.kind,
                key.entity_id,
                key.quantity,
                key.location,
                extreme.value,
                extreme.combination_id,
                extreme.location,
            ])
    return rows


def _drift_rows(reports: Mapping[str, DisplacementDriftResult]) -> list[list[Any]]:
    rows = []
    for combination_id, report in sorted(reports.items()):
        for row in report.floor_displacements:
            rows.append([
                combination_id, "floor", row.tower, row.floor, row.master_node,
                row.elevation_m, row.ux_m, row.uy_m, row.rz_rad,
                row.adjusted_ux_m, row.adjusted_uy_m, row.adjusted_rz_rad,
                row.adjustment_status,
            ])
        for row in report.inter_story_drifts:
            rows.append([
                combination_id, "drift", row.tower, row.lower_floor, row.upper_floor,
                row.story_height_m, row.delta_x_m, row.delta_y_m, row.drift_x,
                row.drift_y, row.resultant_drift, row.adjusted_drift_x,
                row.adjusted_drift_y, row.adjusted_resultant_drift,
                row.governing_axis, row.criterion_value, row.criterion_status,
            ])
    return rows


def _story_rows(responses: Mapping[str, BuildingResponseForCase]) -> list[list[Any]]:
    rows = []
    for case_id, response in sorted(responses.items()):
        for row in response.story_responses:
            rows.append([
                case_id, "story", row.tower, row.lower_floor, row.upper_floor,
                row.cut_elevation_m, row.story_shear_x_n, row.story_shear_y_n,
                row.overturning_moment_x_n_m, row.overturning_moment_y_n_m,
            ])
        for row in response.base_shear:
            rows.append([
                case_id, "base", row.tower, row.applied_x_n, row.applied_y_n,
                row.support_reaction_x_n, row.support_reaction_y_n,
                row.resisted_x_n, row.resisted_y_n, row.residual_x_n, row.residual_y_n,
            ])

    return rows


def export_csv_results(
    model: StructuralModel,
    output_directory: str | Path,
    run: Optional[CSVExportRun] = None,
    *,
    run_id: Optional[str] = None,
    **run_data: Any,
) -> Mapping[str, Path]:
    """Export all requested CSV schedules using one run ID in every filename."""
    if not isinstance(model, StructuralModel):
        raise TypeError("model must be a StructuralModel")
    if run is not None and run_data:
        raise ValueError("pass either run or run_data, not both")
    if run is None:
        if run_id is not None:
            run_data["run_id"] = run_id
        run = CSVExportRun(**run_data)
    if not run.run_id.strip():
        raise ValueError("run_id must not be empty")
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"petronas_{run.run_id}"
    outputs: dict[str, Path] = {}

    outputs["nodes"] = _write(
        directory / f"{stem}_nodes.csv", run, "coordinates: m",
        ("node_id", "x_m", "y_m", "z_m"),
        [[node.id, node.x, node.y, node.z] for node in sorted(model.nodes.values(), key=lambda item: item.id)],
    )
    outputs["members"] = _write(
        directory / f"{stem}_members.csv", run, "coordinates: m; angles: deg",
        ("member_id", "start_node", "end_node", "member_type", "section", "material", "beta_deg", "releases_start", "releases_end"),
        [[member.id, member.start, member.end, member.member_type, member.section_label or "",
          member.material_label or "", member.beta_deg, "".join("1" if flag else "0" for flag in member.releases_start),
          "".join("1" if flag else "0" for flag in member.releases_end)]
         for member in sorted(model.members.values(), key=lambda item: item.id)],
    )

    reaction_rows = []
    displacement_rows = []
    if run.solver_result is not None:
        for case_id, result in sorted(run.solver_result.load_cases.items()):
            reaction_values = np.asarray(result.reactions, dtype=float)
            displacement_values = np.asarray(result.displacements, dtype=float)
            for position, node_id in enumerate(sorted(model.nodes)):
                start = position * 6
                reaction_rows.append([case_id, node_id, *reaction_values[start : start + 6]])
                displacement_rows.append([case_id, node_id, *displacement_values[start : start + 6]])
    outputs["reactions"] = _write(
        directory / f"{stem}_reactions.csv", run, "forces: N; moments: N*m",
        ("case_id", "support_or_node_id", "fx_n", "fy_n", "fz_n", "mx_n_m", "my_n_m", "mz_n_m"),
        reaction_rows,
    )
    outputs["displacements"] = _write(
        directory / f"{stem}_displacements.csv", run, "translations: m; rotations: rad",
        ("case_id", "node_id", "ux_m", "uy_m", "uz_m", "rx_rad", "ry_rad", "rz_rad"),
        displacement_rows,
    )

    member_rows = []
    for case_id, recovery in sorted(run.member_forces.items()):
        for member_id, forces in sorted(recovery.end_forces.items()):
            values = np.asarray(forces.local_end_forces, dtype=float)
            member_rows.append([case_id, member_id, "end", "start", "", "", *values[:6]])
            member_rows.append([case_id, member_id, "end", "end", "", "", *values[6:]])
        for member_id, stations in sorted(recovery.stations.items()):
            for station in stations:
                member_rows.append([
                    case_id, member_id, "station", "station", station.position_m,
                    station.position_ratio,
                    station.axial_n, station.shear_y_n, station.shear_z_n,
                    station.torsion_n_m, station.moment_y_n_m, station.moment_z_n,
                ])
    outputs["member_end_forces"] = _write(
        directory / f"{stem}_member_end_forces.csv", run, "forces: N; moments: N*m; station position: m and ratio",
        ("case_id", "member_id", "record_type", "location", "position_m", "position_ratio", "axial_n", "shear_y_n", "shear_z_n", "torsion_n_m", "moment_y_n_m", "moment_z_n_m"),
        member_rows,
    )
    outputs["envelopes"] = _write(
        directory / f"{stem}_envelopes.csv", run, "response units follow quantity; governing location is recorded",
        ("extreme", "response_kind", "entity_id", "quantity", "response_location", "value", "governing_combination_id", "governing_location"),
        _envelope_rows(run.envelopes),
    )
    outputs["floor_displacements"] = _write(
        directory / f"{stem}_floor_displacements.csv", run, "translations: m; rotation: rad; drift ratios: dimensionless",
        ("combination_id", "record_type", "tower", "lower_or_floor", "upper_or_master_node", "elevation_or_story_height_m", "ux_or_delta_x_m", "uy_or_delta_y_m", "rz_or_drift_x", "drift_y", "resultant_drift", "adjusted_x", "adjusted_y", "adjusted_resultant", "governing_axis", "criterion", "status"),
        _drift_rows(run.floor_displacements),
    )
    outputs["story_shears"] = _write(
        directory / f"{stem}_story_shears.csv", run, "forces: N; moments: N*m",
        ("case_id", "record_type", "tower", "lower_floor_or_applied_x_n", "upper_floor_or_applied_y_n", "cut_elevation_or_support_reaction_x_n", "story_shear_x_n_or_support_reaction_y_n", "story_shear_y_n_or_resisted_x_n", "overturning_x_n_m_or_resisted_y_n", "overturning_y_n_m_or_residual_x_n", "residual_y_n"),
        _story_rows(run.building_responses),
    )
    return outputs


write_csv_exports = export_csv_results

__all__ = ["CSVExportRun", "export_csv_results", "write_csv_exports"]
