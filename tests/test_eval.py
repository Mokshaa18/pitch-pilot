from eval.run_eval import args_match, check, normalise, ungrounded_numbers, close_enough


def test_normalise_joins_digit_groups():
    assert normalise("12,960,000 pixels") == "12960000 pixels"
    assert normalise("3 840 x 2 160") == "3840 x 2160"


def test_args_match_within_tolerance():
    assert args_match({"width_m": 3.81}, {"width_m": 3.8})


def test_args_match_rejects_wrong_value():
    assert not args_match({"width_m": 6}, {"width_m": 4})


def test_args_match_rejects_boolean():
    assert not args_match({"width_m": 1}, {"width_m": True})


def test_null_expected_means_absent_or_null():
    assert args_match({"viewing_distance_m": None}, {"width_m": 6})
    assert args_match({"viewing_distance_m": None}, {"viewing_distance_m": None})
    assert not args_match({"viewing_distance_m": None}, {"viewing_distance_m": 2})


def test_check_passes_matching_turn():
    calls = [{"name": "recommend_screen", "args": {"width_m": 6, "height_m": 3.4}}]
    expect = {"tools": ["recommend_screen"], "args": [{"width_m": 6}], "answer_contains": ["271"]}
    assert check(expect, calls, "Diagonal: 271 inches") == []


def test_check_reports_unexpected_tool_call():
    calls = [{"name": "recommend_screen", "args": {}}]
    assert check({"tools": []}, calls, "")


def test_check_accepts_any_listed_option():
    expect = {"tools_one_of": [[], ["get_specs"]]}
    assert check(expect, [], "") == []
    assert check(expect, [{"name": "get_specs", "args": {}}], "") == []


def test_answer_any_and_excludes():
    assert check({"answer_any": ["sales", "contact"]}, [], "Please contact us") == []
    assert check({"answer_any": ["sales"]}, [], "No idea")
    assert check({"answer_excludes": ["$"]}, [], "It costs $500")


def test_answer_contains_works_with_formatted_numbers():
    assert check({"answer_any": ["12960000"]}, [], "about 12,960,000 pixels") == []


def test_hindi_script_check():
    assert check({"answer_script": "devanagari"}, [], "आपकी स्क्रीन") == []
    assert check({"answer_script": "devanagari"}, [], "Your screen")


def test_ungrounded_numbers_allows_mm_to_m():
    assert ungrounded_numbers("Screen: 3.375 m", ['{"height": 3375.0}']) == []


def test_ungrounded_numbers_flags_invented_value():
    assert ungrounded_numbers("About 30 cm wider", ['{"shortfall": 0.8}']) == ["30"]


def test_close_enough_allows_rounding():
    assert close_enough("29.2", 29.16)
    assert close_enough("13", 12.96)
    assert not close_enough("29.3", 29.16)


def test_ungrounded_numbers_allows_rounded_millions():
    sources = ['{"area_m2":29.16,"total_pixels":12960000}']
    assert ungrounded_numbers("About 29.2 m² and 13 million pixels", sources) == []