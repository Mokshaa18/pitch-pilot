import math

from engine import calculator
from engine.calculator import EPSILON, SPECS

METRES_PER_FOOT = 0.3048

COMMON_RATIOS = {
    "16:9": 16 / 9,
    "21:9": 21 / 9,
    "32:9": 32 / 9,
    "4:3": 4 / 3,
    "1:1": 1.0,
    "9:16": 9 / 16,
}

RESOLUTION_PRESETS = {
    "Full HD (1920 × 1080)": (1920, 1080),
    "4K UHD (3840 × 2160)": (3840, 2160),
    "8K UHD (7680 × 4320)": (7680, 4320),
}

MODE_FIT = "fit"
MODE_MANUAL = "manual"
MODE_RESOLUTION = "resolution"


def to_metres(value, unit):
    """Convert a length typed in the chosen unit ('m' or 'ft') to metres."""
    if unit == "m":
        return value
    if unit == "ft":
        return value * METRES_PER_FOOT
    raise ValueError(f"Unknown unit: {unit}")


def from_metres(value_m, unit):
    """Convert metres to the chosen unit ('m' or 'ft')."""
    if unit == "m":
        return value_m
    if unit == "ft":
        return value_m / METRES_PER_FOOT
    raise ValueError(f"Unknown unit: {unit}")


def aspect_ratio_label(width, height):
    """'16:9' when within 1 % of a common ratio, otherwise e.g. '2.61:1'."""
    ratio = width / height
    for label, value in COMMON_RATIOS.items():
        if abs(ratio - value) / value <= 0.01:
            return label
    return f"{ratio:.2f}:1"


def _grid_for_mode(wall_width_m, wall_height_m, pitch_mm, mode, cols, rows, target_px, specs):
    """Work out columns x rows for the chosen way of sizing the screen."""
    if mode == MODE_FIT:
        return calculator.fit_wall(wall_width_m, wall_height_m, specs)

    if mode == MODE_MANUAL:
        if cols is None or rows is None or cols < 1 or rows < 1:
            raise ValueError("Columns and rows must both be at least 1.")
        return int(cols), int(rows)

    if mode == MODE_RESOLUTION:
        if not target_px or target_px[0] <= 0 or target_px[1] <= 0:
            raise ValueError("Target resolution must be positive.")
        entry = calculator._pitch_entry(pitch_mm, specs)
        return (math.ceil(target_px[0] / entry["pixels_w"]),
                math.ceil(target_px[1] / entry["pixels_h"]))

    raise ValueError(f"Unknown sizing mode: {mode}")


def build_configuration(wall_width_m, wall_height_m, pitch_mm, mode=MODE_FIT,
                        cols=None, rows=None, target_px=None,
                        viewing_distance_m=None, specs=SPECS):
    """Everything the configurator shows, as one dictionary."""
    if wall_width_m <= 0 or wall_height_m <= 0:
        raise ValueError("Wall width and height must be positive.")

    cols, rows = _grid_for_mode(wall_width_m, wall_height_m, pitch_mm,
                                mode, cols, rows, target_px, specs)

    config = calculator.describe_grid(cols, rows, specs)
    width_mm, height_mm = config["size_mm"]["width"], config["size_mm"]["height"]
    res_w, res_h = calculator.resolution(cols, rows, pitch_mm, specs)

    wall_w_mm, wall_h_mm = wall_width_m * 1000, wall_height_m * 1000
    fits_wall = width_mm <= wall_w_mm + EPSILON and height_mm <= wall_h_mm + EPSILON

    warnings = []
    if not fits_wall:
        warnings.append(
            f"The screen ({width_mm / 1000:.2f} × {height_mm / 1000:.2f} m) is larger "
            f"than the wall ({wall_width_m:.2f} × {wall_height_m:.2f} m)."
        )

    max_pitch = None
    if viewing_distance_m is not None:
        max_pitch = calculator.max_pitch_for_distance(viewing_distance_m, specs)
        if pitch_mm > max_pitch + EPSILON:
            warnings.append(
                f"P{pitch_mm:g} is too coarse for viewers at {viewing_distance_m:g} m: "
                f"pixels will be visible. Choose P{max_pitch:g} or finer."
            )

    cabinet = specs["cabinet"]
    cabinets = cols * rows

    def per_screen(key):
        value = cabinet.get(key)
        return None if value is None else round(value * cabinets, 1)

    config.update({
        "pitch_mm": pitch_mm,
        "resolution": {"width": res_w, "height": res_h},
        "total_pixels": res_w * res_h,
        "aspect_ratio": aspect_ratio_label(width_mm, height_mm),
        "wall_mm": {"width": wall_w_mm, "height": wall_h_mm},
        "leftover_mm": {
            "width": round(max(0.0, wall_w_mm - width_mm), 1),
            "height": round(max(0.0, wall_h_mm - height_mm), 1),
        },
        "fits_wall": fits_wall,
        "max_pitch_mm": max_pitch,
        "weight_kg": per_screen("weight_kg"),
        "power_max_w": per_screen("power_max_w"),
        "power_typical_w": per_screen("power_typical_w"),
        "warnings": warnings,
    })
    return config


def _length(mm, unit):
    return f"{from_metres(mm / 1000, unit):.2f}"


def spec_rows(config, unit="m"):
    """(label, value) rows shared by the screen and the PDF, so both always agree."""
    size, wall, left = config["size_mm"], config["wall_mm"], config["leftover_mm"]
    grid, res = config["grid"], config["resolution"]
    area = config["area_m2"] if unit == "m" else round(config["area_m2"] / METRES_PER_FOOT ** 2, 1)
    area_unit = "m²" if unit == "m" else "sq ft"

    rows = [
        ("Wall (W × H)", f"{_length(wall['width'], unit)} × {_length(wall['height'], unit)} {unit}"),
        ("Pixel pitch", f"P{config['pitch_mm']:g} mm"),
        ("Configuration (columns × rows)", f"{grid['cols']} × {grid['rows']}"),
        ("Number of cabinets", f"{grid['cabinets']}"),
        ("Screen size (W × H)", f"{_length(size['width'], unit)} × {_length(size['height'], unit)} {unit}"),
        ("Area", f"{area:g} {area_unit}"),
        ("Diagonal", f"{config['diagonal_inches']} in"),
        ("Aspect ratio", config["aspect_ratio"]),
        ("Resolution", f"{res['width']} × {res['height']} px"),
        ("Total pixels", f"{config['total_pixels'] / 1_000_000:.2f} million"),
        ("Unused wall (W × H)", f"{_length(left['width'], unit)} × {_length(left['height'], unit)} {unit}"),
    ]
    if config["weight_kg"] is not None:
        rows.append(("Weight", f"{config['weight_kg']:g} kg"))
    if config["power_max_w"] is not None:
        power = f"{config['power_max_w'] / 1000:.2f} kW max"
        if config["power_typical_w"] is not None:
            power += f" / {config['power_typical_w'] / 1000:.2f} kW typical"
        rows.append(("Power", power))
    return rows