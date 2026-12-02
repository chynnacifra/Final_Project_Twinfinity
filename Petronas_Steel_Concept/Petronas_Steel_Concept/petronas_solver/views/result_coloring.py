"""Shared result palettes and robust color normalization settings."""

import numpy as np
from matplotlib import colors


RESULT_COLOR_CONFIG = {
    "nonnegative": {
        "colors": (
            "#2b4fd8",
            "#1fa8c9",
            "#2eb84d",
            "#e6b800",
            "#f28c00",
            "#d62020",
        ),
        "percentiles": (2.0, 98.0),
        "power_gamma": 0.7,
    },
    "signed": {
        "colors": (
            "#1a3fb5",
            "#5b8def",
            "#c8c8c8",
            "#f5875a",
            "#b50f0f",
        ),
        "limit_percentile": 98.0,
    },
    "diagram_alpha": 0.75,
    "diagram_edge_color": "#263238",
    "diagram_edge_width": 0.15,
}

NONNEGATIVE_RESULT_COLORMAP = colors.LinearSegmentedColormap.from_list(
    "result_multihue_nonnegative",
    RESULT_COLOR_CONFIG["nonnegative"]["colors"],
    N=256,
)
MOMENT_RESULT_COLORMAP = NONNEGATIVE_RESULT_COLORMAP
SIGNED_RESULT_COLORMAP = colors.LinearSegmentedColormap.from_list(
    "result_signed_diverging",
    RESULT_COLOR_CONFIG["signed"]["colors"],
    N=257,
)
AXIAL_FORCE_COLORMAP = SIGNED_RESULT_COLORMAP


def _finite_values(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array[np.isfinite(array)]


def nonnegative_result_norm(values: np.ndarray) -> colors.PowerNorm:
    """Clip the tails and expand lower values for nonnegative result fields."""
    finite = _finite_values(values)
    gamma = RESULT_COLOR_CONFIG["nonnegative"]["power_gamma"]
    if not finite.size:
        return colors.PowerNorm(gamma, vmin=0.0, vmax=1.0, clip=True)
    if np.any(finite < 0.0):
        raise ValueError("nonnegative result colors require values >= 0")

    low_percentile, high_percentile = RESULT_COLOR_CONFIG["nonnegative"][
        "percentiles"
    ]
    lower, upper = np.percentile(finite, (low_percentile, high_percentile))
    lower = max(0.0, float(lower))
    upper = float(upper)
    if upper <= lower:
        lower = 0.0
        upper = float(np.max(finite))
    if upper <= 0.0:
        upper = 1.0
    return colors.PowerNorm(gamma, vmin=lower, vmax=upper, clip=True)


def signed_result_norm(
    values: np.ndarray,
) -> tuple[colors.TwoSlopeNorm, float]:
    """Use a symmetric percentile limit so zero remains the neutral color."""
    finite = _finite_values(values)
    nonzero_magnitudes = np.abs(finite[np.abs(finite) > 0.0])
    if nonzero_magnitudes.size:
        limit = float(
            np.percentile(
                nonzero_magnitudes,
                RESULT_COLOR_CONFIG["signed"]["limit_percentile"],
            )
        )
    else:
        limit = 1.0
    limit = max(limit, np.finfo(float).eps)
    return colors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit), limit
