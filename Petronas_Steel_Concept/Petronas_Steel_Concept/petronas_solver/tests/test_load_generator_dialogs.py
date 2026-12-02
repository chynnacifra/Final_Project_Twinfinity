import csv
import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog, QTableWidget

from petronas_solver.gui.load_generator_dialogs import (
    LoadGeneratorReportDialog,
    SpreadsheetSheet,
    SpreadsheetTableWidget,
    gravity_calculation_sheet,
    gravity_report_tables,
    seismic_calculation_sheet,
    seismic_report_tables,
    wind_calculation_sheet,
    wind_report_tables,
)
from petronas_solver.loads.cases import FloorAreaLoad
from petronas_solver.loads.seismic import SeismicFloorRow, SeismicFloorWeight
from petronas_solver.loads.wind import WindFloorRow


def test_generator_report_uses_spreadsheet_tabs_and_exports_csv(
    tmp_path, monkeypatch
) -> None:
    application = QApplication.instance() or QApplication([])
    report_sheet = SpreadsheetSheet(
        "Summary",
        ("Case", "Total load (kN)"),
        (("D", "125.000000"),),
        "Unfactored load summary.",
    )
    calculation_sheet = SpreadsheetSheet(
        "Equations",
        ("Formula", "Result"),
        (("F = p × A", "125.000000 kN"),),
    )
    dialog = LoadGeneratorReportDialog(
        "Generator report",
        (report_sheet,),
        (calculation_sheet,),
    )
    assert dialog.tabs.count() == 1
    table_view = dialog.tabs.widget(0)
    assert isinstance(table_view.table, QTableWidget)
    assert table_view.table.item(0, 0).text() == "D"

    export_path = tmp_path / "summary.csv"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *args: (str(export_path), "CSV spreadsheet (*.csv)"),
    )
    spreadsheet = SpreadsheetTableWidget(report_sheet)
    spreadsheet.export_csv()

    with export_path.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.reader(source))
    assert rows == [
        ["Case", "Total load (kN)"],
        ["D", "125.000000"],
    ]
    dialog.close()
    spreadsheet.close()
    application.processEvents()


def test_all_generator_reports_build_spreadsheet_schedules() -> None:
    def parameter(value):
        return SimpleNamespace(value=value)

    def gravity_case(name, total_kn, pressure_pa):
        floor_load = FloorAreaLoad(1, pressure_pa, {1: 2.0})
        return SimpleNamespace(
            load_case=SimpleNamespace(name=name, loads=(floor_load,)),
            vector=np.array((0.0, 0.0, -total_kn * 1000.0, 0, 0, 0)),
            total_vertical_load_kN=total_kn,
            loaded_member_count=1,
            input_status="VERIFIED",
        )

    gravity = SimpleNamespace(
        dead=gravity_case("D", 5.0, 1000.0),
        super_dead=gravity_case("SDL", 2.0, 1000.0),
        live=gravity_case("L", 4.0, 2000.0),
    )
    gravity_report = gravity_report_tables(gravity)
    gravity_calculations = gravity_calculation_sheet(gravity)
    assert gravity_report[0].rows[0][-1] == "PASS"
    assert gravity_report[1].rows[0][4] == "2.000000"
    assert gravity_calculations[1].rows[0][4] == "p × Atrib"

    wind_row = WindFloorRow(
        direction="WindX",
        floor=1,
        tower="A",
        z_m=3.0,
        exposure_coefficient_kz=0.85,
        turbulence_intensity=0.2,
        background_response_factor=1.0,
        resonant_response_factor=0.0,
        velocity_pressure_pa=500.0,
        gust_effect_factor=0.85,
        exposed_width_m=10.0,
        tributary_height_m=3.0,
        projected_area_m2=30.0,
        force_n=1000.0,
        torsional_moment_nm=0.0,
        windward_pressure_pa=100.0,
        leeward_pressure_pa=-50.0,
        side_pressure_pa=-25.0,
    )

    def wind_case(name, category, component):
        vector = np.zeros(6)
        vector[component] = 1000.0
        return SimpleNamespace(
            load_case=SimpleNamespace(name=name, category=category),
            vector=vector,
            rows=(wind_row,),
            base_shear_n=1000.0,
            overturning_moment_nm=3000.0,
        )

    wind_inputs = SimpleNamespace(
        risk_category=parameter("II"),
        basic_wind_speed=parameter(35.0),
        exposure_category=parameter("C"),
        topographic_factor=parameter(1.0),
        directionality_factor=parameter(0.85),
        overall_gust_factor=parameter(0.85),
        enclosure_classification=parameter("Enclosed"),
        windward_pressure_coefficient=parameter(0.8),
        leeward_pressure_coefficient=parameter(-0.5),
        internal_pressure_coefficient=parameter(0.18),
    )
    wind = SimpleNamespace(
        wind_x=wind_case("Wind X", "WindX", 0),
        wind_y=wind_case("Wind Y", "WindY", 1),
        inputs=wind_inputs,
        simple_procedure_allowed=True,
        applicability_notes=(),
        input_status="VERIFIED",
    )
    wind_report = wind_report_tables(wind)
    wind_calculations = wind_calculation_sheet(wind)
    assert wind_report[0].rows[0][-1] == "PASS"
    assert wind_report[1].rows[0][7] == "500.000"
    assert wind_calculations[0].rows[0][1] == "qz = 0.613 Kz Kzt Kd V²"

    seismic_row = SeismicFloorRow(
        direction="SeismicX",
        floor=1,
        height_m=3.0,
        floor_weight_kn=10.0,
        vertical_distribution_factor=1.0,
        floor_force_kn=1.0,
        top_force_kn=0.0,
        story_shear_kn=1.0,
        overturning_moment_kn_m=3.0,
        torsional_moment_kn_m=0.0,
    )

    def seismic_case(name, category, component):
        vector = np.zeros(6)
        vector[component] = 1000.0
        return SimpleNamespace(
            load_case=SimpleNamespace(name=name, category=category),
            vector=vector,
            rows=(seismic_row,),
            base_shear_kn=1.0,
            top_force_kn=0.0,
            raw_base_shear_coefficient=0.1,
            minimum_base_shear_coefficient=0.1,
            maximum_base_shear_coefficient=0.5,
            selected_base_shear_coefficient=0.1,
        )

    seismic_inputs = SimpleNamespace(
        zone_factor=parameter(0.4),
        soil_profile=parameter("SD"),
        near_source_factor_na=parameter(1.0),
        near_source_factor_nv=parameter(1.0),
        importance_factor=parameter(1.0),
        response_modification_factor_r=parameter(5.0),
        spectral_coefficient_ca=parameter(0.3),
        spectral_coefficient_cv=parameter(0.4),
        live_load_fraction=parameter(0.25),
        period_coefficient_ct=parameter(0.0488),
        period_exponent=parameter(0.75),
    )
    seismic = SimpleNamespace(
        seismic_x=seismic_case("Seismic X", "SeismicX", 0),
        seismic_y=seismic_case("Seismic Y", "SeismicY", 1),
        floor_weights=(
            SeismicFloorWeight(1, 3.0, 5.0, 3.0, 2.0, 10.0),
        ),
        approximate_period_s=0.2,
        period_upper_limit_s=1.3,
        design_period_s=0.2,
        vertical_distribution_exponent=1.0,
        equivalent_static_applicable=False,
        applicability_notes=("Education only",),
        input_status="UNVERIFIED",
        inputs=seismic_inputs,
    )
    seismic_report = seismic_report_tables(seismic)
    seismic_calculations = seismic_calculation_sheet(seismic)
    assert seismic_report[0].rows[0][-1] == "PASS"
    assert seismic_report[1].rows[0][-1] == "10.000000"
    assert seismic_calculations[0].rows[2][-1] == "V = 1.000000 kN"
