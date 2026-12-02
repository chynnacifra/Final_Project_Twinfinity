"""Mixed source-backed and illustrative inputs for Petronas demonstrations.

Values selected from the supplied NSCP 2015 reference are marked VERIFIED.
Site, occupancy, terrain, and structural-system selections remain UNVERIFIED
because they are project assumptions rather than facts established by the code.
These inputs must not be used for design, permitting, procurement, or
construction decisions.
"""

from typing import Dict

from petronas_solver.core.model import StructuralModel
from petronas_solver.core.results import DisplacementDriftInputs, DisplacementInput
from petronas_solver.loads.cases import (
    GravityLoadInputs,
    GravityPressureInput,
)
from petronas_solver.loads.combinations import (
    CombinationDefinition,
    CombinationTable,
    CombinationTerm,
)
from petronas_solver.loads.seismic import SeismicInputs, SeismicParameter
from petronas_solver.loads.wind import WindInputs, WindParameter


_DEMO_SOURCE = "Illustrative demonstration assumption; not NSCP-verified"
_NSCP_WIND_PRESSURE_SOURCE = (
    "NSCP 2015, Section 207B.3.2, PDF p. 139; numerical coefficient 0.613"
)
_NSCP_WIND_DIRECTIONALITY_SOURCE = (
    "NSCP 2015, Section 207A.6, Table 207A.6-1, PDF p. 114; "
    "main wind-force-resisting system Kd = 0.85"
)
_NSCP_SEISMIC_COEFFICIENT_SOURCE = (
    "NSCP 2015, Section 208.4.4.4, Table 208-7, PDF p. 278; "
    "conditional on the selected SD soil profile and Zone 4 coefficients"
)
_NSCP_PARTITION_SOURCE = (
    "NSCP 2015, Section 204.3, PDF p. 86; office partition allowance = 1.0 kPa"
)
_NSCP_OFFICE_LIVE_SOURCE = (
    "NSCP 2015, Section 205.3, Table 205-1, PDF p. 90; office live load = 2.4 kPa"
)
_NSCP_FLAT_ROOF_LIVE_SOURCE = (
    "NSCP 2015, Section 205.4, Table 205-3, PDF p. 94; flat roof live load = 1.0 kPa"
)
_NSCP_LRFD_SOURCE = (
    "NSCP 2015, Section 203.3.1, Equation 203-2, PDF p. 85; "
    "applicability to the entered load cases remains unverified"
)
_NSCP_WIND_LRFD_SOURCE = (
    "NSCP 2015, Section 203.3.1, Equations 203-4 and 203-6, PDF p. 85; "
    "uses psi_1=0.5 for ordinary live load and combines the modeled roof-live "
    "component at 0.5; assumes H=0 for Equation 203-6. Verify load "
    "classification and applicability before use"
)
_NSCP_SEISMIC_COMBINATION_SOURCE = (
    "NSCP 2015, Section 203.5, Equations 203-19 and 203-20, PDF p. 85; "
    "requires Em per Section 208.6.1, which demo cases do not establish"
)


def demo_wind_inputs(model: StructuralModel) -> WindInputs:
    """Return complete illustrative wind inputs for the supplied model."""
    elevations = {float(floor * 3) for floor in range(1, 89)}
    spire_nodes = {
        node_id: node
        for node_id, node in model.nodes.items()
        if node.z > 264.0
    }
    elevations.update(node.z for node in spire_nodes.values())
    height_terms = {
        z: WindParameter(1.0, "dimensionless", source=_DEMO_SOURCE)
        for z in elevations
    }
    eccentricities = {
        (direction, floor): WindParameter(
            0.1, "m", source=_DEMO_SOURCE
        )
        for direction in ("WindX", "WindY")
        for floor in range(1, 89)
    }
    spire_areas = {
        direction: {
            node_id: WindParameter(0.5, "m^2", source=_DEMO_SOURCE)
            for node_id in spire_nodes
        }
        for direction in ("WindX", "WindY")
    }
    return WindInputs(
        basic_wind_speed=WindParameter(35.0, "m/s", source=_DEMO_SOURCE),
        risk_category=WindParameter("II", source=_DEMO_SOURCE),
        exposure_category=WindParameter("C", source=_DEMO_SOURCE),
        importance_factor=WindParameter(1.0, "dimensionless", source=_DEMO_SOURCE),
        topographic_factor=WindParameter(1.1, "dimensionless", source=_DEMO_SOURCE),
        directionality_factor=WindParameter(
            0.85,
            "dimensionless",
            status="VERIFIED",
            source=_NSCP_WIND_DIRECTIONALITY_SOURCE,
        ),
        enclosure_classification=WindParameter("Enclosed", source=_DEMO_SOURCE),
        natural_frequency_estimate=WindParameter(0.2, "Hz", source=_DEMO_SOURCE),
        damping_ratio=WindParameter(0.02, "dimensionless", source=_DEMO_SOURCE),
        velocity_pressure_coefficient=WindParameter(
            0.613,
            "Pa/(m/s)^2",
            status="VERIFIED",
            source=_NSCP_WIND_PRESSURE_SOURCE,
        ),
        exposure_coefficient_by_z=height_terms,
        gust_overall_multiplier=WindParameter(0.9, "dimensionless", source=_DEMO_SOURCE),
        gust_response_multiplier=WindParameter(1.7, "dimensionless", source=_DEMO_SOURCE),
        gust_speed_multiplier=WindParameter(0.8, "dimensionless", source=_DEMO_SOURCE),
        gust_peak_factor_background=WindParameter(3.4, "dimensionless", source=_DEMO_SOURCE),
        gust_peak_factor_resonant=WindParameter(3.4, "dimensionless", source=_DEMO_SOURCE),
        turbulence_intensity_by_z={
            z: WindParameter(0.2, "dimensionless", source=_DEMO_SOURCE)
            for z in elevations
        },
        background_response_by_z={
            z: WindParameter(0.5, "dimensionless", source=_DEMO_SOURCE)
            for z in elevations
        },
        resonant_response_by_z={
            z: WindParameter(0.25, "dimensionless", source=_DEMO_SOURCE)
            for z in elevations
        },
        simple_procedure_height_limit=WindParameter(300.0, "m", source=_DEMO_SOURCE),
        simple_procedure_frequency_limit=WindParameter(0.1, "Hz", source=_DEMO_SOURCE),
        windward_pressure_coefficient=WindParameter(0.8, "dimensionless", source=_DEMO_SOURCE),
        leeward_pressure_coefficient=WindParameter(-0.5, "dimensionless", source=_DEMO_SOURCE),
        side_pressure_coefficient=WindParameter(-0.7, "dimensionless", source=_DEMO_SOURCE),
        internal_pressure_coefficient=WindParameter(0.18, "dimensionless", source=_DEMO_SOURCE),
        eccentricity_m_by_direction_and_floor=eccentricities,
        spire_projected_area_m2_by_direction_and_node=spire_areas,
    )


def demo_seismic_inputs() -> SeismicInputs:
    """Return complete illustrative equivalent-static seismic inputs."""
    eccentricities = {
        (direction, floor): SeismicParameter(0.5, "m", source=_DEMO_SOURCE)
        for direction in ("SeismicX", "SeismicY")
        for floor in range(1, 89)
    }
    values = {
        "zone_factor": (0.4, "dimensionless"),
        "soil_profile": ("SD", None),
        "near_source_factor_na": (1.0, "dimensionless"),
        "near_source_factor_nv": (1.0, "dimensionless"),
        "importance_factor": (1.0, "dimensionless"),
        "response_modification_factor_r": (5.0, "dimensionless"),
        "overstrength_factor": (3.0, "dimensionless"),
        "period_coefficient_ct": (0.02, "s/m^x"),
        "period_exponent": (0.75, "dimensionless"),
        "spectral_coefficient_ca": (0.44, "dimensionless"),
        "spectral_coefficient_cv": (0.64, "s"),
        "period_upper_limit_multiplier": (1.2, "dimensionless"),
        "base_shear_cv_multiplier": (1.0, "dimensionless"),
        "base_shear_max_ca_multiplier": (2.5, "dimensionless"),
        "base_shear_min_ca_multiplier": (0.11, "dimensionless"),
        "base_shear_min_zone_multiplier": (0.8, "dimensionless"),
        "live_load_fraction": (0.25, "dimensionless"),
        "vertical_k_low_period_s": (0.5, "s"),
        "vertical_k_high_period_s": (2.5, "s"),
        "vertical_k_low_period_exponent": (1.0, "dimensionless"),
        "vertical_k_high_period_exponent": (2.0, "dimensionless"),
        "equivalent_static_height_limit_m": (200.0, "m"),
    }
    parameters = {
        name: SeismicParameter(
            value,
            units,
            status=(
                "VERIFIED"
                if name in {"spectral_coefficient_ca", "spectral_coefficient_cv"}
                else "UNVERIFIED"
            ),
            source=(
                _NSCP_SEISMIC_COEFFICIENT_SOURCE
                if name in {"spectral_coefficient_ca", "spectral_coefficient_cv"}
                else _DEMO_SOURCE
            ),
        )
        for name, (value, units) in values.items()
    }
    return SeismicInputs(
        **parameters,
        eccentricity_m_by_direction_and_floor=eccentricities,
    )


def demo_gravity_inputs(model: StructuralModel) -> GravityLoadInputs:
    """Return illustrative floor pressures and explicit bridge tributary areas."""
    floor_types = {
        floor: ("roof" if floor == 88 else "office")
        for floor in range(1, 89)
    }
    pressure = {
        "floor_finish": {"office": 0.5, "roof": 0.5, "skybridge": 0.5},
        "ceiling": {"office": 0.25, "roof": 0.0, "skybridge": 0.25},
        "services": {"office": 0.25, "roof": 0.0, "skybridge": 0.25},
        "partitions": {"office": 1.0, "roof": 0.0, "skybridge": 0.5},
    }
    super_dead = {
        component: {
            floor_type:             GravityPressureInput(
                value,
                status=(
                    "VERIFIED"
                    if component == "partitions" and floor_type == "office"
                    else "UNVERIFIED"
                ),
                source=(
                    _NSCP_PARTITION_SOURCE
                    if component == "partitions" and floor_type == "office"
                    else _DEMO_SOURCE
                ),
            )
            for floor_type, value in values.items()
        }
        for component, values in pressure.items()
    }
    live = {
        floor_type: GravityPressureInput(
            2.4 if floor_type == "office" else 1.0 if floor_type == "roof" else 0.5,
            status="VERIFIED" if floor_type in {"office", "roof"} else "UNVERIFIED",
            source=(
                _NSCP_OFFICE_LIVE_SOURCE
                if floor_type == "office"
                else _NSCP_FLAT_ROOF_LIVE_SOURCE
                if floor_type == "roof"
                else _DEMO_SOURCE
            ),
        )
        for floor_type in ("office", "roof", "skybridge")
    }
    bridge_areas: Dict[int, Dict[int, float]] = {41: {}, 42: {}}
    for node in model.nodes.values():
        if node.z in (123.0, 126.0) and any(
            member.member_type.startswith("BRIDGE_")
            and node.id in (member.start, member.end)
            for member in model.members.values()
        ):
            bridge_areas[int(round(node.z / 3.0))][node.id] = 1.0
    return GravityLoadInputs(
        super_dead_kpa_by_component_and_floor_type=super_dead,
        live_kpa_by_floor_type=live,
        skybridge_nodal_tributary_areas_m2_by_floor=bridge_areas,
        floor_type_by_floor=floor_types,
    )


def demo_drift_inputs() -> DisplacementDriftInputs:
    """Return illustrative drift reporting inputs."""
    return DisplacementDriftInputs(
        displacement_adjustment=DisplacementInput(
            1.0,
            "dimensionless multiplier",
            source=_DEMO_SOURCE,
        ),
        drift_criterion=DisplacementInput(
            0.002,
            "dimensionless drift ratio",
            source=_DEMO_SOURCE,
        ),
        serviceability_basis=(
            "Illustrative demonstration criterion; not an NSCP-verified limit."
        ),
    )


def demo_combination_table() -> CombinationTable:
    """Return illustrative combinations with explicit status and source metadata."""
    rows = [
        ("D", "Dead plus superimposed dead", "ASD", {"D": 1.0, "SD": 1.0}),
        (
            "D+L",
            "Dead, superimposed dead, and live",
            "ASD",
            {"D": 1.0, "SD": 1.0, "L": 1.0},
        ),
        (
            "D+W",
            "Dead, superimposed dead, and wind +X",
            "Serviceability",
            {"D": 1.0, "SD": 1.0, "WX": 1.0},
        ),
        (
            "D+E",
            "Dead, superimposed dead, and seismic +X",
            "Serviceability",
            {"D": 1.0, "SD": 1.0, "EX": 1.0},
        ),
        (
            "1.2D+1.2SD+1.6L",
            "Strength gravity (NSCP 203-2)",
            "LRFD",
            {"D": 1.2, "SD": 1.2, "L": 1.6},
        ),
        (
            "1.2D+1.2SD+1.0WX+0.5L",
            "Strength wind +X (NSCP 203-4)",
            "LRFD",
            {"D": 1.2, "SD": 1.2, "WX": 1.0, "L": 0.5},
        ),
        (
            "1.2D+1.2SD-1.0WX+0.5L",
            "Strength wind -X (NSCP 203-4)",
            "LRFD",
            {"D": 1.2, "SD": 1.2, "WX": -1.0, "L": 0.5},
        ),
        (
            "1.2D+1.2SD+1.0WY+0.5L",
            "Strength wind +Y (NSCP 203-4)",
            "LRFD",
            {"D": 1.2, "SD": 1.2, "WY": 1.0, "L": 0.5},
        ),
        (
            "1.2D+1.2SD-1.0WY+0.5L",
            "Strength wind -Y (NSCP 203-4)",
            "LRFD",
            {"D": 1.2, "SD": 1.2, "WY": -1.0, "L": 0.5},
        ),
        (
            "0.9D+0.9SD+1.0WX",
            "Wind uplift +X (NSCP 203-6; H=0)",
            "LRFD",
            {"D": 0.9, "SD": 0.9, "WX": 1.0},
        ),
        (
            "0.9D+0.9SD-1.0WX",
            "Wind uplift -X (NSCP 203-6; H=0)",
            "LRFD",
            {"D": 0.9, "SD": 0.9, "WX": -1.0},
        ),
        (
            "0.9D+0.9SD+1.0WY",
            "Wind uplift +Y (NSCP 203-6; H=0)",
            "LRFD",
            {"D": 0.9, "SD": 0.9, "WY": 1.0},
        ),
        (
            "0.9D+0.9SD-1.0WY",
            "Wind uplift -Y (NSCP 203-6; H=0)",
            "LRFD",
            {"D": 0.9, "SD": 0.9, "WY": -1.0},
        ),
        (
            "1.2D+1.0E+0.5L",
            "Special seismic strength +X",
            "LRFD",
            {"D": 1.2, "SD": 1.2, "EX": 1.0, "L": 0.5},
        ),
        (
            "0.9D+1.0E",
            "Special seismic uplift +X",
            "LRFD",
            {"D": 0.9, "SD": 0.9, "EX": 1.0},
        ),
    ]
    rows.extend(
        (
            (
                "D-WX",
                "Dead, superimposed dead, and reverse wind X",
                "Serviceability",
                {"D": 1.0, "SD": 1.0, "WX": -1.0},
            ),
            (
                "D+WY",
                "Dead, superimposed dead, and wind +Y",
                "Serviceability",
                {"D": 1.0, "SD": 1.0, "WY": 1.0},
            ),
            (
                "D-WY",
                "Dead, superimposed dead, and reverse wind Y",
                "Serviceability",
                {"D": 1.0, "SD": 1.0, "WY": -1.0},
            ),
            (
                "D-EX",
                "Dead, superimposed dead, and reverse seismic X",
                "Serviceability",
                {"D": 1.0, "SD": 1.0, "EX": -1.0},
            ),
            (
                "D+EY",
                "Dead, superimposed dead, and seismic +Y",
                "Serviceability",
                {"D": 1.0, "SD": 1.0, "EY": 1.0},
            ),
            (
                "D-EY",
                "Dead, superimposed dead, and reverse seismic Y",
                "Serviceability",
                {"D": 1.0, "SD": 1.0, "EY": -1.0},
            ),
        )
    )
    for axis, alias in (("X", "EX"), ("Y", "EY")):
        rows.extend(
            (
                (
                    f"1.2D-1.0E{axis}+0.5L",
                    f"Special reverse seismic strength {axis}",
                    "LRFD",
                    {"D": 1.2, "SD": 1.2, alias: -1.0, "L": 0.5},
                ),
                (
                    f"0.9D-1.0E{axis}",
                    f"Special reverse seismic uplift {axis}",
                    "LRFD",
                    {"D": 0.9, "SD": 0.9, alias: -1.0},
                ),
            )
        )
    rows.extend(
        (
            (
                "1.2D+1.0EY+0.5L",
                "Special seismic strength Y",
                "LRFD",
                {"D": 1.2, "SD": 1.2, "EY": 1.0, "L": 0.5},
            ),
            (
                "0.9D+1.0EY",
                "Special seismic uplift Y",
                "LRFD",
                {"D": 0.9, "SD": 0.9, "EY": 1.0},
            ),
        )
    )
    table = CombinationTable()
    for identifier, name, category, factors in rows:
        seismic = "E" in identifier
        table.add(
            CombinationDefinition(
                identifier,
                name,
                category,
                {
                    case: CombinationTerm(
                        abs(value),
                        direction=-1 if value < 0.0 else 1,
                    )
                    for case, value in factors.items()
                },
                status="UNVERIFIED",
                source=(
                    _NSCP_LRFD_SOURCE
                    if identifier == "1.2D+1.2SD+1.6L"
                    else _NSCP_WIND_LRFD_SOURCE
                    if category == "LRFD" and ("WX" in factors or "WY" in factors)
                    else _NSCP_SEISMIC_COMBINATION_SOURCE
                    if category == "LRFD" and seismic
                    else _DEMO_SOURCE
                ),
            )
        )
    return table
