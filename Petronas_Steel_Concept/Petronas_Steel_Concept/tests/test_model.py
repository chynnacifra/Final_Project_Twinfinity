import tempfile
import unittest
from pathlib import Path

from petronas_solver import ModelValidationError, load_model


PETRONAS_DATA_DIR = (
    Path(__file__).resolve().parents[1]
    / "petronas_solver"
    / "data"
    / "petronas"
)


class LoadBundledModelTests(unittest.TestCase):
    def test_loads_supplied_model_and_checks_project_totals(self):
        model = load_model(
            PETRONAS_DATA_DIR / "nodes.csv",
            PETRONAS_DATA_DIR / "member_incidences.csv",
        )

        self.assertEqual(len(model.nodes), 4496)
        self.assertEqual(len(model.members), 13806)
        self.assertEqual(model.dof_count, 26976)
        self.assertEqual(len(model.base_node_ids), 50)
        self.assertEqual(model.bounds_m[2], (0.0, 337.5))
        self.assertEqual(len(model.nodes_by_id), 4496)


class ModelValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.directory = Path(self.temp_dir.name)
        self.nodes_path = self.directory / "nodes.csv"
        self.members_path = self.directory / "member_incidences.csv"

    def write_model(self, nodes, members):
        self.nodes_path.write_text(nodes, encoding="utf-8")
        self.members_path.write_text(members, encoding="utf-8")

    def test_loads_valid_noncontiguous_ids_and_coordinates_in_meters(self):
        self.write_model(
            "NodeID,X,Y,Z\n10,0,0,0\n20,3,0,0\n",
            "MemberID,StartNodeID,EndNodeID,MemberType\n"
            "7,10,20,COLUMN_CORE\n",
        )

        model = load_model(self.nodes_path, self.members_path)

        self.assertEqual(model.nodes_by_id[20].x_m, 3.0)
        self.assertEqual(model.dof_count, 12)

    def test_rejects_nonfinite_coordinate(self):
        self.write_model(
            "NodeID,X,Y,Z\n1,nan,0,0\n2,0,0,3\n",
            "MemberID,StartNodeID,EndNodeID,MemberType\n"
            "1,1,2,COLUMN_CORE\n",
        )

        with self.assertRaisesRegex(ModelValidationError, "finite coordinate"):
            load_model(self.nodes_path, self.members_path)

    def test_rejects_missing_endpoint(self):
        self.write_model(
            "NodeID,X,Y,Z\n1,0,0,0\n2,3,0,0\n",
            "MemberID,StartNodeID,EndNodeID,MemberType\n"
            "1,1,3,COLUMN_CORE\n",
        )

        with self.assertRaisesRegex(ModelValidationError, "references missing node 3"):
            load_model(self.nodes_path, self.members_path)

    def test_rejects_duplicate_member_pair_even_if_reversed(self):
        self.write_model(
            "NodeID,X,Y,Z\n1,0,0,0\n2,3,0,0\n",
            "MemberID,StartNodeID,EndNodeID,MemberType\n"
            "1,1,2,COLUMN_CORE\n"
            "2,2,1,BEAM_CORE\n",
        )

        with self.assertRaisesRegex(ModelValidationError, "duplicate member"):
            load_model(self.nodes_path, self.members_path)

    def test_rejects_orphan_node(self):
        self.write_model(
            "NodeID,X,Y,Z\n1,0,0,0\n2,3,0,0\n3,6,0,0\n",
            "MemberID,StartNodeID,EndNodeID,MemberType\n"
            "1,1,2,COLUMN_CORE\n",
        )

        with self.assertRaisesRegex(ModelValidationError, "unreferenced node"):
            load_model(self.nodes_path, self.members_path)


if __name__ == "__main__":
    unittest.main()
