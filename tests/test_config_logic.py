import pytest

from ui.config_logic import (
    MODE_FIT, MODE_MANUAL, MODE_RESOLUTION,
    aspect_ratio_label, build_configuration, from_metres, spec_rows, to_metres,
)
from ui.preview import build_preview
from ui.report import build_pdf


# Units

def test_feet_round_trip():
    assert to_metres(10, "ft") == pytest.approx(3.048)
    assert from_metres(3.048, "ft") == pytest.approx(10)
    assert to_metres(4, "m") == 4


def test_unknown_unit_rejected():
    with pytest.raises(ValueError):
        to_metres(1, "yd")


# Aspect ratio

@pytest.mark.parametrize("w, h, label", [
    (10200, 5737.5, "16:9"), (4, 3, "4:3"), (1, 1, "1:1"), (15000, 5737.5, "2.61:1"),
])
def test_aspect_ratio_label(w, h, label):
    assert aspect_ratio_label(w, h) == label


# Fit the wall (must match the engine the chat uses)

def test_fit_mode_matches_engine():
    config = build_configuration(15, 6, 1.875, MODE_FIT)
    assert config["grid"] == {"cols": 25, "rows": 17, "cabinets": 425}
    assert config["size_mm"] == {"width": 15000, "height": 5737.5}
    assert config["resolution"] == {"width": 8000, "height": 3060}
    assert config["leftover_mm"] == {"width": 0.0, "height": 262.5}
    assert config["fits_wall"] and config["warnings"] == []


# Columns x rows chosen by hand

def test_manual_mode_16_by_9():
    config = build_configuration(15, 6, 1.875, MODE_MANUAL, cols=17, rows=17)
    assert config["aspect_ratio"] == "16:9"
    assert config["resolution"] == {"width": 5440, "height": 3060}


def test_manual_mode_too_big_warns():
    config = build_configuration(15, 6, 1.875, MODE_MANUAL, cols=30, rows=17)
    assert not config["fits_wall"]
    assert "larger than the wall" in config["warnings"][0]
    assert config["leftover_mm"]["width"] == 0.0


def test_manual_mode_needs_positive_grid():
    with pytest.raises(ValueError):
        build_configuration(15, 6, 1.875, MODE_MANUAL, cols=0, rows=5)


# Target resolution

def test_resolution_mode_8k_at_finest_pitch():
    config = build_configuration(15, 6, 0.625, MODE_RESOLUTION, target_px=(7680, 4320))
    assert config["grid"]["cols"] == 8 and config["grid"]["rows"] == 8
    assert config["resolution"] == {"width": 7680, "height": 4320}


def test_resolution_mode_rounds_up_cabinets():
    config = build_configuration(15, 6, 1.875, MODE_RESOLUTION, target_px=(3840, 2160))
    assert config["grid"]["cols"] == 12 and config["grid"]["rows"] == 12
    assert config["resolution"]["width"] >= 3840


# Viewing distance

def test_coarse_pitch_warns():
    config = build_configuration(15, 6, 1.875, viewing_distance_m=1.5)
    assert any("too coarse" in w for w in config["warnings"])


def test_fine_enough_pitch_no_warning():
    config = build_configuration(15, 6, 1.25, viewing_distance_m=4)
    assert config["warnings"] == []


# Weight and power appear only when the datasheet has them

def test_weight_and_power_hidden_without_data():
    config = build_configuration(6, 3.375, 1.875)
    assert config["weight_kg"] is None
    assert all(label not in ("Weight", "Power") for label, _ in spec_rows(config))


def test_weight_and_power_from_datasheet():
    from engine.calculator import SPECS
    specs = {**SPECS, "cabinet": {**SPECS["cabinet"], "weight_kg": 7.5,
                                  "power_max_w": 200, "power_typical_w": 70}}
    config = build_configuration(6, 3.375, 1.875, specs=specs)
    assert config["grid"]["cabinets"] == 100
    assert config["weight_kg"] == 750
    rows = dict(spec_rows(config))
    assert rows["Power"] == "20.00 kW max / 7.00 kW typical"


# Shared spec rows, preview and PDF

def test_spec_rows_in_feet():
    rows = dict(spec_rows(build_configuration(15, 6, 1.875), unit="ft"))
    assert rows["Screen size (W × H)"] == "49.21 × 18.82 ft"
    assert rows["Area"].endswith("sq ft")


def test_preview_draws_one_line_per_cabinet_edge():
    config = build_configuration(6, 3.375, 1.875)  # 10 x 10
    figure = build_preview(config)
    lines = [s for s in figure.layout.shapes if s.type == "line"]
    assert len(lines) == 1 + 9 + 9  # floor + column edges + row edges


def test_pdf_is_valid():
    pdf = build_pdf(build_configuration(15, 6, 1.875, viewing_distance_m=1.5))
    assert pdf.startswith(b"%PDF")