import json
import sqlite3

import pytest

from store.query_log import QueryLog, extract_tool_calls, mask_personal


@pytest.fixture
def log(tmp_path):
    return QueryLog(tmp_path / "nested" / "queries.db")


def save(log, **overrides):
    fields = dict(session_id="s1", question="My wall is 15 m by 6 m", answer="25 x 17 cabinets",
                  tool_calls=[{"name": "recommend_screen", "arguments": {"width_m": 15, "height_m": 6}}],
                  provider="groq", latency_ms=2300)
    fields.update(overrides)
    return log.log(**fields)


# Masking personal details

@pytest.mark.parametrize("text", [
    "Call +91 98765 43210", "Call 9876543210", "Office 040-2345-6789", "Mail me at ravi.k@example.co.in",
])
def test_personal_details_removed(text):
    masked = mask_personal(text)
    assert "removed]" in masked
    assert not any(part in masked for part in ("98765", "9876543210", "2345", "ravi.k"))


@pytest.mark.parametrize("text", [
    "My wall is 15 m by 6 m, viewers at 4 m",
    "I want 7680 × 4320 or 3840x2160",
    "Installed on 25-12-2026",
    "P1.5625 with 25 x 17 cabinets",
])
def test_led_details_kept(text):
    assert mask_personal(text) == text


# Saving and reading

def test_log_saves_everything(log):
    query_id = save(log)
    row = log.get(query_id)
    assert row["question"] == "My wall is 15 m by 6 m"
    assert row["tool_calls"][0]["arguments"] == {"width_m": 15, "height_m": 6}
    assert row["provider"] == "groq" and row["latency_ms"] == 2300
    assert row["status"] == "answered" and row["review_status"] == "pending"
    assert row["rating"] is None


def test_question_is_masked_before_saving(log):
    row = log.get(save(log, question="15 m wall, call 9876543210"))
    assert row["question"] == "15 m wall, call [phone removed]"


def test_errors_are_saved_too(log):
    row = log.get(save(log, answer="Sorry, something went wrong", status="error", provider=None))
    assert row["status"] == "error"


def test_unknown_status_rejected(log):
    with pytest.raises(sqlite3.IntegrityError):
        save(log, status="maybe")


def test_recent_is_newest_first(log):
    first, second = save(log), save(log)
    assert [row["id"] for row in log.recent()] == [second, first]


def test_data_survives_reopening(tmp_path):
    path = tmp_path / "q.db"
    query_id = save(QueryLog(path))
    assert QueryLog(path).get(query_id) is not None


# Ratings

def test_thumbs_up(log):
    query_id = save(log)
    log.rate(query_id, 1)
    assert log.get(query_id)["rating"] == 1


def test_thumbs_down_with_masked_comment(log):
    query_id = save(log)
    log.rate(query_id, -1, "  Wrong grid, call me 9876543210 ")
    row = log.get(query_id)
    assert row["rating"] == -1
    assert row["comment"] == "Wrong grid, call me [phone removed]"


def test_changing_rating_keeps_comment(log):
    query_id = save(log)
    log.rate(query_id, -1, "Wrong grid")
    log.rate(query_id, 1)
    assert log.get(query_id)["comment"] == "Wrong grid"


def test_invalid_rating_rejected(log):
    with pytest.raises(ValueError):
        log.rate(save(log), 5)


def test_rating_unknown_question_rejected(log):
    with pytest.raises(ValueError):
        log.rate(999, 1)


# Reading tool calls from the agent's messages

def test_extract_tool_calls():
    messages = [
        {"role": "assistant", "tool_calls": [
            {"id": "1", "function": {"name": "recommend_screen", "arguments": '{"width_m": 6, "height_m": 3.4}'}},
            {"id": "2", "function": {"name": "get_specs", "arguments": ""}},
        ]},
        {"role": "tool", "tool_call_id": "1", "content": "{}"},
        {"role": "assistant", "content": "Here you go"},
    ]
    assert extract_tool_calls(messages) == [
        {"name": "recommend_screen", "arguments": {"width_m": 6, "height_m": 3.4}},
        {"name": "get_specs", "arguments": {}},
    ]


def test_extract_keeps_broken_arguments():
    messages = [{"tool_calls": [{"function": {"name": "recommend_screen", "arguments": '{"width_m": 6,'}}]}]
    assert extract_tool_calls(messages)[0]["arguments"] == {"_unparsed": '{"width_m": 6,'}
    json.dumps(extract_tool_calls(messages))  # still saveable