"""The app's numbers must match the company's cabinet reference table."""
import copy

import pytest

from engine.calculator import SPECS
from engine.specs import load_specs, panels_per_cabinet, validate_specs
from ui.reference import pitch_table, size_table

# Copied from the company's reference table
TABLE_SIZE_MM = {2: "1200 × 675", 7: "4200 × 2362.5", 12: "7200 × 4050"}
TABLE_DIAGONAL = {2: "54", 3: "81", 4: "108", 5: "136", 6: "163", 7: "190",
                  8: "217", 9: "244", 10: "271", 11: "298", 12: "325"}
TABLE_AREA = {2: "0.81", 3: "1.82", 4: "3.24", 5: "5.06", 6: "7.29", 7: "9.92",
              8: "12.96", 9: "16.40", 10: "20.25", 11: "24.50", 12: "29.16"}
TABLE_PANEL_PIXELS = ["80 × 90", "96 × 108", "120 × 135", "160 × 180", "240 × 270"]
TABLE_SAMPLE_RESOLUTIONS = [  # (cabinets per side, pitch, resolution)
    (2, 0.625, "1920 × 1080"), (4, 0.625, "3840 × 2160"), (8, 0.625, "7680 × 4320"),
    (6, 1.875, "1920 × 1080"), (12, 1.875, "3840 × 2160"), (12, 0.9375, "7680 × 4320"),
    (5, 1.5625, "1920 × 1080"), (10, 1.5625, "3840 × 2160"), (12, 0.625, "11520 × 6480"),
]


@pytest.fixture(scope="module")
def table():
    return size_table(SPECS)


def test_cabinet_is_four_by_two_panels():
    assert panels_per_cabinet(SPECS) == (4, 2)


def test_panel_and_cabinet_pixels():
    pitches = pitch_table(SPECS)
    assert list(pitches["Panel pixels (W × H)"]) == TABLE_PANEL_PIXELS
    assert list(pitches["Cabinet pixels (W × H)"])[0] == "320 × 180"


@pytest.mark.parametrize("n", TABLE_DIAGONAL)
def test_diagonal_and_area_match_table(table, n):
    assert table[f"{n} × {n}"]["Diagonal (in)"] == TABLE_DIAGONAL[n]
    assert table[f"{n} × {n}"]["Area (m²)"] == TABLE_AREA[n]


@pytest.mark.parametrize("n", TABLE_SIZE_MM)
def test_size_matches_table(table, n):
    assert table[f"{n} × {n}"]["Size W × H (mm)"] == TABLE_SIZE_MM[n]


@pytest.mark.parametrize("n, pitch, expected", TABLE_SAMPLE_RESOLUTIONS)
def test_resolutions_match_table(table, n, pitch, expected):
    assert table[f"{n} × {n}"][f"P{pitch:g} resolution"] == expected


# The checks on the reference data catch mistakes

def _good():
    return copy.deepcopy(load_specs())


def test_reference_file_is_valid():
    validate_specs(load_specs())


def test_wrong_pixel_count_rejected():
    specs = _good()
    specs["pitches"][0]["pixels_w"] = 300  # 300 x 1.875 = 562.5 mm, cabinet is 600 mm
    with pytest.raises(ValueError, match="562.5"):
        validate_specs(specs)


def test_misspelt_field_rejected():
    specs = _good()
    specs["cabinet"]["widht_mm"] = 600
    with pytest.raises(ValueError, match="widht_mm"):
        validate_specs(specs)


def test_panel_that_does_not_divide_cabinet_rejected():
    specs = _good()
    specs["panel"]["width_mm"] = 160
    with pytest.raises(ValueError, match="whole number"):
        validate_specs(specs)