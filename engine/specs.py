import json
from pathlib import Path

from jsonschema import Draft202012Validator

SPECS_PATH = Path(__file__).resolve().parent.parent / "config" / "specs.json"
TOLERANCE = 0.01

POSITIVE = {"type": "number", "exclusiveMinimum": 0}
SIZE = {
    "type": "object",
    "required": ["width_mm", "height_mm"],
    "additionalProperties": False,
    "properties": {"width_mm": POSITIVE, "height_mm": POSITIVE},
}

SPECS_SCHEMA = {
    "type": "object",
    "required": ["cabinet", "pitches", "viewing_distance_rule"],
    "additionalProperties": False,
    "properties": {
        "source": {"type": "string"},
        "cabinet": SIZE,
        "panel": SIZE,
        "pitches": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["pitch_mm", "pixels_w", "pixels_h"],
                "additionalProperties": False,
                "properties": {
                    "pitch_mm": POSITIVE,
                    "pixels_w": {"type": "integer", "minimum": 1},
                    "pixels_h": {"type": "integer", "minimum": 1},
                },
            },
        },
        "viewing_distance_rule": {
            "type": "object",
            "required": ["max_pitch_mm_per_metre"],
            "properties": {
                "max_pitch_mm_per_metre": POSITIVE,
                "description": {"type": "string"},
            },
        },
    },
}
_VALIDATOR = Draft202012Validator(SPECS_SCHEMA)


def _close(a, b):
    return abs(a - b) <= b * TOLERANCE


def panels_per_cabinet(specs):
    """(across, down), e.g. (4, 2) for 600 x 337.5 mm cabinets of 150 x 168.75 mm panels."""
    cabinet, panel = specs["cabinet"], specs["panel"]
    return (round(cabinet["width_mm"] / panel["width_mm"]),
            round(cabinet["height_mm"] / panel["height_mm"]))


def validate_specs(specs):
    """Raise ValueError if the data has the wrong shape or its numbers disagree."""
    errors = sorted(_VALIDATOR.iter_errors(specs), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        where = "/".join(str(part) for part in first.path) or "top level"
        raise ValueError(f"Invalid cabinet data at {where}: {first.message}")

    cabinet = specs["cabinet"]
    for entry in specs["pitches"]:
        for pixels_key, size_key in (("pixels_w", "width_mm"), ("pixels_h", "height_mm")):
            implied = entry[pixels_key] * entry["pitch_mm"]
            if not _close(implied, cabinet[size_key]):
                raise ValueError(
                    f"Invalid cabinet data: pitch {entry['pitch_mm']} mm x {entry[pixels_key]} pixels "
                    f"= {implied:g} mm, but the cabinet is {cabinet[size_key]:g} mm ({size_key})."
                )

    if "panel" in specs:
        across, down = panels_per_cabinet(specs)
        panel = specs["panel"]
        if (across < 1 or down < 1
                or not _close(across * panel["width_mm"], cabinet["width_mm"])
                or not _close(down * panel["height_mm"], cabinet["height_mm"])):
            raise ValueError(
                f"Invalid cabinet data: a {cabinet['width_mm']:g} x {cabinet['height_mm']:g} mm cabinet "
                f"is not a whole number of {panel['width_mm']:g} x {panel['height_mm']:g} mm panels."
            )


def load_specs(path = SPECS_PATH):
    with open(path, encoding = "utf-8") as file:
        specs = json.load(file)
    validate_specs(specs)
    return specs