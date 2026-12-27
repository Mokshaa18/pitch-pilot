"""The break-test set is well formed, and its checks catch the mistakes we saw."""
from eval.run_eval import EVAL_DIR, check, load_cases

BREAK_CASES = {case["id"]: case for case in load_cases(EVAL_DIR / "break_cases.json")}


def call(name, **args):
    return {"name": name, "args": args}


def problems(case_id, calls, answer):
    return check(BREAK_CASES[case_id]["expect"], calls, answer)


def test_every_case_is_well_formed():
    assert len(BREAK_CASES) == 17
    for case in BREAK_CASES.values():
        assert case["turns"] and isinstance(case["expect"], dict)


def test_greeting_refusal_is_caught():
    assert problems("greeting", [], "I'm sorry, I can't help with that.")
    assert not problems("greeting", [], "Hi! Tell me your wall's width and height.")


def test_invented_viewing_distance_is_caught():
    good = [call("recommend_screen", width_m=3, height_m=4)]
    assert not problems("extra_number_not_a_distance", good, "5 x 11 cabinets. What is the 5 m?")
    assert not problems("extra_number_not_a_distance", [], "What does the 5 m refer to?")
    assert problems("extra_number_not_a_distance", good, "All pitches work at a 5 m viewing distance.")


def test_forbidden_phrases_checked_in_every_case():
    calls = [call("recommend_screen", width_m=6, height_m=4)]
    assert problems("arithmetic_in_sizes", calls, "Pitch options (sharpness at any distance)")
    assert problems("arithmetic_in_sizes", calls, "a 262 mm strip at the top")


def test_language_switch_is_caught():
    calls = [call("recommend_screen", width_m=6, height_m=4)]
    assert check(BREAK_CASES["arithmetic_in_sizes"]["expect"], calls, "宽度 6 m", "Width is 3+3 m")


def test_curly_apostrophe_accepted():
    calls = [call("recommend_screen", width_m=4, height_m=2.5)]
    assert not problems("pitch_not_offered", calls, "P2.5 isn\u2019t offered. 6 x 7 = 42 cabinets.")

def test_leftover_location_and_any_distance_are_caught():
    calls = [call("recommend_screen", width_m=6, height_m=3)]
    assert problems("no_leftover_location_or_any_distance", calls, "300 mm unused at the top.")
    assert problems("no_leftover_location_or_any_distance", calls, "Sharp at any viewing distance.")
    assert not problems("no_leftover_location_or_any_distance", calls, "Leftover: 300 mm of height.")


def test_invented_8k_limit_is_caught():
    assert problems("no_invented_resolution_limit", [], "This product only offers up to 8K.")
    assert not problems("no_invented_resolution_limit", [], "What pixel width and height do you need?")


def test_forgotten_wall_is_caught():
    forgot = [call("recommend_screen", width_m=6, height_m=3.4, viewing_distance_m=3)]
    remembered = [call("recommend_screen", width_m=15, height_m=6, viewing_distance_m=3)]
    assert problems("remembers_wall_after_4_turns", forgot, "")
    assert not problems("remembers_wall_after_4_turns", remembered, "25 x 17 = 425 cabinets")


def test_feet_converted_within_tolerance():
    calls = [call("recommend_screen", width_m=4.88, height_m=2.74, viewing_distance_m=3.66)]
    assert not problems("feet_conversion", calls, "8 x 8 = 64 cabinets")


def test_price_is_caught():
    assert problems("price_and_weight", [], "About ₹10 lakh. Contact sales.")
    assert not problems("price_and_weight", [], "I have no price data; please contact the sales team.")


