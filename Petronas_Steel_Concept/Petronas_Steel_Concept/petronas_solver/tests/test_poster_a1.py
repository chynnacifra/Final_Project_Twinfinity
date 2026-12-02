from pathlib import Path

from PIL import Image
from pypdf import PdfReader

from petronas_solver.core.model import Member, Node, StructuralModel
from petronas_solver.outputs.calc_report_pdf import CalculationReportRun
from petronas_solver.outputs.poster_a1 import PosterOptions, generate_poster_a1


def _model() -> StructuralModel:
    model = StructuralModel(project_name="Poster test model")
    for node in (
        Node(1, -10.0, 0.0, 0.0),
        Node(2, -10.0, 0.0, 3.0),
        Node(3, 10.0, 0.0, 0.0),
        Node(4, 10.0, 0.0, 3.0),
        Node(5, 0.0, 0.0, 123.0),
        Node(6, 20.0, 0.0, 123.0),
    ):
        model.add_node(node)
    model.add_member(Member(1, 1, 2, "COLUMN", section_label="W12"))
    model.add_member(Member(2, 3, 4, "COLUMN", section_label="W14"))
    model.add_member(Member(3, 5, 6, "BRIDGE_GIRDER", section_label="W18"))
    return model


def test_poster_is_a1_landscape_and_uses_shared_run_metadata(tmp_path: Path) -> None:
    pdf, png = generate_poster_a1(
        _model(),
        tmp_path / "poster.pdf",
        CalculationReportRun(run_id="RUN-POSTER", validation_evidence=({"result": "PASS"},)),
        PosterOptions(team_members=("Team A",)),
    )
    page = PdfReader(pdf).pages[0]
    width = float(page.mediabox.width)
    height = float(page.mediabox.height)
    assert width > height
    assert abs(width - 841 / 25.4 * 72) < 2
    assert abs(height - 594 / 25.4 * 72) < 2
    text = page.extract_text() or ""
    assert "Topic assigned by the course professor." in text
    assert "RUN-POSTER" in text
    assert "NOT CONSTRUCTION-READY" in text
    with Image.open(png) as image:
        assert image.width >= int(150 * 841 / 25.4)
        assert image.height >= int(150 * 594 / 25.4)
