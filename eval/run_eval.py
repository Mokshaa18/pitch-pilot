import argparse
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from agent.agent import Agent, Provider, providers_from_env

EVAL_DIR = Path(__file__).resolve().parent
CASES_PATH = EVAL_DIR / "cases.json"
RESULTS_DIR = EVAL_DIR / "results"
TOLERANCE = 0.05
RETRIES = 2
RETRY_WAIT_SECONDS = 60
TURN_PAUSE_SECONDS = 60
NUMBER = re.compile(r"\d+(?:\.\d+)?")
DIGIT_GROUP = re.compile(r"(?<=\d)[,\u00a0\u2009\u202f ](?=\d{3}(?!\d))")
DEVANAGARI = re.compile(r"[\u0900-\u097F]")
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")  # Chinese, Japanese, Korean
# Phrases no answer may ever contain, checked in every case
ALWAYS_FORBIDDEN = ["at the top", "at the bottom", "on the sides", "on each side", "top and bottom",
                    "any viewing distance", "at any distance", "sharpness at any", "4k sharpness", "8k sharpness"]

def load_cases(path: Path = CASES_PATH) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def normalise(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return DIGIT_GROUP.sub("", text).lower()


def tool_calls_since(messages: list[dict[str, Any]], start: int) -> list[dict[str, Any]]:
    """The tool calls made after position `start` in the history, as {name, args}."""
    calls = []
    for message in messages[start:]:
        for call in message.get("tool_calls") or []:
            calls.append({
                "name": call["function"]["name"],
                "args": json.loads(call["function"]["arguments"] or "{}"),
            })
    return calls


def args_match(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    """True if every expected argument matches. None means 'must be missing or null'."""
    for key, want in expected.items():
        got = actual.get(key)
        if want is None:
            if got is not None:
                return False
        elif isinstance(got, bool) or not isinstance(got, (int, float)) or abs(got - want) > TOLERANCE:
            return False
    return True


def check(expect: dict[str, Any], calls: list[dict[str, Any]], answer: str, question: str = "") -> list[str]:
    """Compare one turn against its expectations. Returns a list of problems (empty = pass)."""
    problems = []

    names = sorted(call["name"] for call in calls)
    if "tools_one_of" in expect:
        allowed = [sorted(option) for option in expect["tools_one_of"]]
    elif "tools" in expect:
        allowed = [sorted(expect["tools"])]
    else:
        allowed = None
    if allowed is not None and names not in allowed:
        problems.append(f"tools {names}, expected one of {allowed}")

    for want in expect.get("args", []):
        if not any(args_match(want, call["args"]) for call in calls):
            problems.append(f"no call with arguments {want}; calls were {[c['args'] for c in calls]}")

    text = normalise(answer)
    for item in expect.get("answer_contains", []):
        if normalise(item) not in text:
            problems.append(f"answer is missing {item!r}")
    options = expect.get("answer_any", [])
    if options and not any(normalise(item) in text for item in options):
        problems.append(f"answer contains none of {options}")
    for item in expect.get("answer_excludes", []):
        if normalise(item) in text:
            problems.append(f"answer contains {item!r}")
    if expect.get("answer_script") == "devanagari" and not DEVANAGARI.search(answer):
        problems.append("answer is not in Hindi (no Devanagari script)")
    if CJK.search(answer) and not CJK.search(question):
        problems.append("answer switched to another language (Chinese/Japanese/Korean)")
    for phrase in ALWAYS_FORBIDDEN:
        if phrase in text:
            problems.append(f"answer contains forbidden phrase {phrase!r}")
    return problems


def close_enough(text: str, value: float) -> bool:
    """True if `text` is `value` written to its number of decimals: '29.2' for 29.16, '13' for 12.96."""
    decimals = len(text.partition(".")[2])
    return abs(float(text) - value) <= 0.5 * 10 ** -decimals + 1e-9


def ungrounded_numbers(answer: str, sources: list[str]) -> list[str]:
    """Numbers in the answer that appear in no source (allowing mm <-> m)."""
    known = set()
    for text in sources:
        for number in NUMBER.findall(normalise(text)):
            value = float(number)
            known.update({value, value / 1000, value * 1000,  value / 1_000_000})
    found = NUMBER.findall(normalise(answer))
    return sorted({n for n in found if not any(close_enough(n, value) for value in known)})


def is_retryable(error: Exception) -> bool:
    text = str(error).lower()
    return "429" in text or "rate limit" in text or "timed out" in text


def run_case(case: dict[str, Any], provider: Provider) -> dict[str, Any]:
    """Run one case from scratch against one provider, then check it."""
    for attempt in range(RETRIES + 1):
        agent = Agent([provider])
        calls: list[dict[str, Any]] = []
        answer = ""
        seconds = 0.0
        try:
            for index, turn in enumerate(case["turns"]):
                if index > 0:
                    time.sleep(TURN_PAUSE_SECONDS)
                start = len(agent.messages)
                started = time.time()
                answer = agent.ask(turn)
                seconds = time.time() - started
                calls = tool_calls_since(agent.messages, start)
            break
        except Exception as error:
            if is_retryable(error) and attempt < RETRIES:
                print(f"        rate limited or slow; waiting {RETRY_WAIT_SECONDS}s, then retrying")
                time.sleep(RETRY_WAIT_SECONDS)
                continue
            return {"id": case["id"], "passed": False, "problems": [f"error: {error}"],
                    "warnings": [], "calls": calls, "answer": answer, "seconds": None}

    problems = check(case["expect"], calls, answer, question=  case["turns"][-1])
    sources = (case["turns"] + [m["content"] for m in agent.messages if m.get("role") == "tool"] + [json.dumps(call["args"]) for call in calls])
    return {"id": case["id"], "passed": not problems, "problems": problems,
            "warnings": ungrounded_numbers(answer, sources),
            "calls": calls, "answer": answer, "seconds": round(seconds, 2)}


def run_provider(provider: Provider, cases: list[dict[str, Any]], pause: float) -> list[dict[str, Any]]:
    print(f"\n=== {provider.name} ({provider.model}) ===")
    results = []
    for number, case in enumerate(cases):
        result = run_case(case, provider)
        status = "PASS" if result["passed"] else "FAIL"
        timing = f"{result['seconds']:.1f}s" if result["seconds"] is not None else "-"
        print(f"{status}  {case['id']:<28} {timing}")
        for problem in result["problems"]:
            print(f"        - {problem}")
        if result["warnings"]:
            print(f"        ! numbers not found in any tool result: {result['warnings']}")
        results.append(result)
        if number < len(cases) - 1:
            time.sleep(pause)

    passed = sum(1 for result in results if result["passed"])
    times = [result["seconds"] for result in results if result["seconds"] is not None]
    median = f"{statistics.median(times):.1f}s" if times else "-"
    print(f"Score: {passed}/{len(results)} ({100 * passed / len(results):.0f}%)   median latency {median}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the PitchPilot evaluation set.")
    parser.add_argument("--provider", default="all", help="a provider name from .env (gemini, groq), or all")
    # parser.add_argument("--only", help="run only the case with this id")
    parser.add_argument("--cases", type=Path, default=CASES_PATH,
                        help="which test set to run (default eval/cases.json; e.g. eval/break_cases.json)")
    parser.add_argument("--only", help="run only the case with this id")
    parser.add_argument("--pause", type=float, default=20, help="seconds to wait between cases (rate limits)")
    parser.add_argument("--min-score", type=float, default=0, help="fail if any provider scores below this %%")
    options = parser.parse_args()

    # cases = load_cases()
    cases = load_cases(options.cases)
    if options.only:
        wanted = [name.strip() for name in options.only.split(",")]
        cases = [case for case in cases if case["id"] in wanted]
        if len(cases) != len(wanted):
            sys.exit(f"Unknown case id in {options.only!r}")

    providers = [p for p in providers_from_env() if options.provider in ("all", p.name)]
    if not providers:
        sys.exit(f"No provider named {options.provider!r}. Check your .env")

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    below = []
    for provider in providers:
        results = run_provider(provider, cases, options.pause)
        path = RESULTS_DIR / f"{stamp}-{provider.name}.json"
        with open(path, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2, ensure_ascii=False)
        print(f"Saved {path}")
        score = 100 * sum(1 for r in results if r["passed"]) / len(results)
        if score < options.min_score:
            below.append(provider.name)

    if below:
        sys.exit(f"Score below {options.min_score}% for: {', '.join(below)}")


if __name__ == "__main__":
    main()