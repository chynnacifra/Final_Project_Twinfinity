from pathlib import Path

import ezdxf
import pytest

from petronas_solver.core.io_csv import load_petronas_csv
from petronas_solver.core.io_dxf import compare_dxf_to_model, read_dxf_lines


PETRONAS_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "petronas"


def test_petronas_dxf_matches_every_csv_member(capsys) -> None:
    model = load_petronas_csv(
        PETRONAS_DATA_DIR / "nodes.csv",
        PETRONAS_DATA_DIR / "member_incidences.csv",
    )
    report = compare_dxf_to_model(
        model,
        PETRONAS_DATA_DIR / "petronas_steel_concept.dxf",
    )

    assert report.dxf_line_count == 13806
    assert report.matched_count == 13806
    assert report.unmatched_lines == ()
    assert report.model_members_without_dxf == ()
    assert "DXF lines: 13,806; matched: 13,806; unmatched lines: 0" in (
        capsys.readouterr().out
    )


def test_reads_line_endpoints_as_six_coordinates(tmp_path: Path) -> None:
    drawing = ezdxf.new()
    drawing.modelspace().add_line((1, 2, 3), (4, 5, 6))
    dxf_path = tmp_path / "line.dxf"
    drawing.saveas(dxf_path)

    assert read_dxf_lines(dxf_path) == [(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)]


def test_matches_line_with_reversed_endpoints(tmp_path: Path) -> None:
    model = load_petronas_csv(
        PETRONAS_DATA_DIR / "nodes.csv",
        PETRONAS_DATA_DIR / "member_incidences.csv",
    )
    target_member = next(iter(model.members.values()))
    start = model.nodes[target_member.start]
    end = model.nodes[target_member.end]
    drawing = ezdxf.new()
    drawing.modelspace().add_line((end.x, end.y, end.z), (start.x, start.y, start.z))
    dxf_path = tmp_path / "reversed.dxf"
    drawing.saveas(dxf_path)

    report = compare_dxf_to_model(model, dxf_path)

    assert report.dxf_line_count == 1
    assert report.matched_count == 1
    assert report.unmatched_lines == ()
    assert len(report.model_members_without_dxf) == len(model.members) - 1


def test_reports_unmatched_line_and_missing_model_members(tmp_path: Path) -> None:
    model = load_petronas_csv(
        PETRONAS_DATA_DIR / "nodes.csv",
        PETRONAS_DATA_DIR / "member_incidences.csv",
    )
    drawing = ezdxf.new()
    drawing.modelspace().add_line((1e6, 1e6, 1e6), (1e6 + 1, 1e6, 1e6))
    dxf_path = tmp_path / "unmatched.dxf"
    drawing.saveas(dxf_path)

    report = compare_dxf_to_model(model, dxf_path)

    assert report.dxf_line_count == 1
    assert report.matched_count == 0
    assert report.unmatched_lines == (1,)
    assert len(report.model_members_without_dxf) == len(model.members)


def test_rejects_nonpositive_tolerance() -> None:
    model = load_petronas_csv(
        PETRONAS_DATA_DIR / "nodes.csv",
        PETRONAS_DATA_DIR / "member_incidences.csv",
    )

    with pytest.raises(ValueError, match="positive finite"):
        compare_dxf_to_model(model, PETRONAS_DATA_DIR / "petronas_steel_concept.dxf", 0)
