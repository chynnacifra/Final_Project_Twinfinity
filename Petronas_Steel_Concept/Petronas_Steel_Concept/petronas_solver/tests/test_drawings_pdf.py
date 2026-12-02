from pathlib import Path

from pypdf import PdfReader

from petronas_solver.core.model import Member, Node, StructuralModel
from petronas_solver.outputs.drawings_pdf import DrawingOptions, generate_drawings_pdf


def _model() -> StructuralModel:
    model = StructuralModel(project_name="Drawing test model")
    for node in (
        Node(1, -10.0, 0.0, 0.0),
        Node(2, -10.0, 0.0, 3.0),
        Node(3, 10.0, 0.0, 0.0),
        Node(4, 10.0, 0.0, 3.0),
        Node(5, 0.0, 0.0, 123.0),
        Node(6, 20.0, 0.0, 123.0),
        Node(7, -10.0, 10.0, 3.0),
    ):
        model.add_node(node)
    model.add_member(Member(1, 1, 2, "COLUMN", section_label="W12"))
    model.add_member(Member(2, 3, 4, "COLUMN", section_label="W14"))
    model.add_member(Member(3, 5, 6, "BRIDGE_GIRDER", section_label="W18"))
    model.add_member(Member(4, 2, 7, "FLOOR_GIRDER", section_label="W12"))
    return model


def test_drawing_set_has_nine_vector_sheets_and_required_metadata(tmp_path: Path) -> None:
    output = tmp_path / "drawings.pdf"
    generate_drawings_pdf(
        _model(),
        output,
        DrawingOptions(project_name="Drawing test model", drawn_by="Test"),
    )

    reader = PdfReader(output)
    assert len(reader.pages) == 9
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    for sheet in ("S-101", "S-102", "S-103", "S-201", "S-202", "S-301"):
        assert sheet in text
    assert text.count("Conceptual analysis model, not construction-ready.") == 9
    assert "Scale:" in text
    assert "M4" in text
    assert "W12" in text
