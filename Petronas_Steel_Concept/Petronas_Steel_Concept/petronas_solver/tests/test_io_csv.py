from pathlib import Path

import pytest

from petronas_solver.core.io_csv import CSVImportError, load_petronas_csv
from petronas_solver.core.model import StructuralModel


PETRONAS_DATA_DIR = (
    Path(__file__).resolve().parents[1] / "data" / "petronas"
)

EXPECTED_MEMBER_COUNTS = {
    "COLUMN_PERIMETER": 2816,
    "BEAM_PERIMETER": 2816,
    "GIRDER_RADIAL": 2816,
    "BEAM_CORE": 2112,
    "COLUMN_CORE": 1584,
    "BRACE_CORE": 1408,
    "BRACE_OUTRIGGER": 128,
    "BRIDGE_CHORD": 32,
    "BRIDGE_CROSS": 22,
    "BRIDGE_POST": 18,
    "BRIDGE_PLAN_BRACE": 16,
    "BRIDGE_DIAGONAL": 16,
    "SPIRE_LEG": 8,
    "SPIRE_MAST": 6,
    "BRIDGE_LEG": 4,
    "BRIDGE_LEG_TIE": 4,
}


def test_imports_petronas_model_with_exact_project_counts(capsys) -> None:
    model = load_petronas_csv(
        PETRONAS_DATA_DIR / "nodes.csv",
        PETRONAS_DATA_DIR / "member_incidences.csv",
    )

    assert isinstance(model, StructuralModel)
    assert len(model.nodes) == 4496
    assert len(model.members) == 13806
    assert len(model.supports) == 50
    assert all(
        support.restraints == (True, True, True, True, True, True)
        for support in model.supports.values()
    )
    assert all(abs(model.nodes[node_id].z) <= 1e-6 for node_id in model.supports)
    actual_counts = {}
    for member in model.members.values():
        actual_counts[member.member_type] = (
            actual_counts.get(member.member_type, 0) + 1
        )
    assert actual_counts == EXPECTED_MEMBER_COUNTS

    report = capsys.readouterr().out
    assert "nodes=4,496" in report
    assert "members=13,806" in report
    assert "supports=50" in report
    for member_type, count in EXPECTED_MEMBER_COUNTS.items():
        assert f"{member_type}: {count:,}" in report


def write_csv_pair(tmp_path: Path, nodes: str, members: str) -> tuple[Path, Path]:
    nodes_path = tmp_path / "nodes.csv"
    members_path = tmp_path / "member_incidences.csv"
    nodes_path.write_text(nodes, encoding="utf-8")
    members_path.write_text(members, encoding="utf-8")
    return nodes_path, members_path


def test_applies_fixed_support_to_base_within_z_tolerance(tmp_path: Path) -> None:
    nodes_path, members_path = write_csv_pair(
        tmp_path,
        "NodeID,X,Y,Z\n1,0,0,0.0000005\n2,1,0,0.000002\n",
        "MemberID,StartNodeID,EndNodeID,MemberType\n1,1,2,BEAM_CORE\n",
    )

    model = load_petronas_csv(nodes_path, members_path)

    assert list(model.supports) == [1]
    assert model.supports[1].restraints == (True, True, True, True, True, True)


def test_rejects_duplicate_node_ids(tmp_path: Path) -> None:
    nodes_path, members_path = write_csv_pair(
        tmp_path,
        "NodeID,X,Y,Z\n1,0,0,0\n1,1,0,0\n",
        "MemberID,StartNodeID,EndNodeID,MemberType\n1,1,1,BEAM_CORE\n",
    )

    with pytest.raises(CSVImportError, match="duplicate NodeID 1"):
        load_petronas_csv(nodes_path, members_path)


def test_rejects_duplicate_member_ids(tmp_path: Path) -> None:
    nodes_path, members_path = write_csv_pair(
        tmp_path,
        "NodeID,X,Y,Z\n1,0,0,0\n2,1,0,0\n3,2,0,0\n",
        "MemberID,StartNodeID,EndNodeID,MemberType\n"
        "1,1,2,BEAM_CORE\n"
        "1,2,3,BEAM_CORE\n",
    )

    with pytest.raises(CSVImportError, match="duplicate MemberID 1"):
        load_petronas_csv(nodes_path, members_path)


def test_rejects_missing_member_endpoint(tmp_path: Path) -> None:
    nodes_path, members_path = write_csv_pair(
        tmp_path,
        "NodeID,X,Y,Z\n1,0,0,0\n",
        "MemberID,StartNodeID,EndNodeID,MemberType\n1,1,2,BEAM_CORE\n",
    )

    with pytest.raises(CSVImportError, match="references missing node 2"):
        load_petronas_csv(nodes_path, members_path)


def test_rejects_zero_length_member(tmp_path: Path) -> None:
    nodes_path, members_path = write_csv_pair(
        tmp_path,
        "NodeID,X,Y,Z\n1,0,0,0\n2,0,0,0\n",
        "MemberID,StartNodeID,EndNodeID,MemberType\n1,1,2,BEAM_CORE\n",
    )

    with pytest.raises(CSVImportError, match="member 1 has zero length"):
        load_petronas_csv(nodes_path, members_path)


def test_requires_exact_csv_columns(tmp_path: Path) -> None:
    nodes_path, members_path = write_csv_pair(
        tmp_path,
        "NodeID,X,Y,Z,Extra\n1,0,0,0,ignored\n",
        "MemberID,StartNodeID,EndNodeID,MemberType\n1,1,2,BEAM_CORE\n",
    )

    with pytest.raises(CSVImportError, match="expected columns"):
        load_petronas_csv(nodes_path, members_path)
