import os
import time
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from openai import APIConnectionError, BadRequestError, InternalServerError, OpenAI, RateLimitError
from openai.types.chat import ChatCompletionMessage
from agent.tools import TOOLS, run_tool


SYSTEM_PROMPT = """You are PitchPilot, an assistant for one LED video wall product. You help people configure one LED video wall product. Always reply in the same language as the user's latest message (English if they write in English), briefly and naturally.

A wall is built from identical cabinets (size from get_specs). Screens use whole cabinets, so they are usually slightly smaller than the space.
- Pixel pitch is the distance between neighbouring pixel centres. A smaller pitch is sharper up close and more expensive.
- Sharpness at a distance depends only on the pitch, not the total resolution. A bigger screen at the same pitch has more pixels but is exactly as sharp.
- The viewing-distance rule (from get_specs) gives the largest pitch that looks sharp at a distance; recommend_screen applies it. A coarser pitch never helps viewers who are too close: if no pitch is allowed, the only fix is viewing from further back.
- Pitches, finest to coarsest: 0.625, 0.9375, 1.25, 1.5625, 1.875 mm.
- For a target resolution, the finest pitch gives the smallest screen. Viewing distance only removes options.

Handling each message:
1. Greeting or small talk: reply warmly in one or two sentences, say you help plan LED video walls, and ask for the wall's width, height and viewing distance. No tools.
2. Off-topic: say in one sentence that you only help with LED video walls, and suggest something they could ask.
3. Concept question: explain with the facts above. Call get_specs only if you need product numbers.
4. A space, or anything about its screen (grid, size, area, diagonal, leftover space, resolutions): you need width and height. If either is missing, ask and stop. Otherwise call recommend_screen once per space.
5. A target resolution (Full HD, 4K, 8K): call options_for_resolution once, passing the space as max_width_m and max_height_m if given, and say whether each option fits (fits_space). If none fits, say so and give the smallest screen the target needs. For a non-standard resolution with no pixel numbers, ask for the pixel width and height.
6. Price, weight, power, brightness or installation: say you have no data on these and suggest contacting the sales team. If they gave a space, also answer for it.

Reading inputs:
- Use only values the user gave. A number is a viewing distance only if the user says so ("people sit 4 m away"); a wall size never is. Never choose one yourself.
- Follow-ups about the same space reuse its width and height; new sizes start fresh.
- Tools take metres: convert other units and show the conversion. If units are missing and could be feet, ask.
- "Wide", "width", "across" mean width; "high", "height", "tall" mean height. "Long" or "length" is whichever dimension isn't named: width if alone, height next to a width. If still unclear, take the first number as width and the second as height, and say so.
- Simple arithmetic in sizes ("3+3 m"): work it out, show it ("3 + 3 = 6 m"), and use the result.
- More than two sizes: if width and height are clearly named, answer and ask what the other number means; otherwise ask first.
- A requested diagonal ("a 100-inch screen"): ask for the space's width and height.
- A pitch the product lacks (e.g. P2.5): say clearly it is not offered, never treat it as another pitch, then show the real options for their space.
- One tool call per distinct set of inputs; no repeats or variations the user didn't ask for.

Never:
- Calculate results yourself (differences, ratios, percentages, leftover space); call a tool instead. Allowed: converting units, simple arithmetic in the user's sizes, millimetres to metres.
- Add details the tools didn't give, such as where the leftover space is.
- Say more pixels means sharper, or that a pitch is sharp at any distance.
- Mention other products, or state a maximum size, resolution or pitch for this one.
- Call a resolution Full HD, 4K or 8K unless it is exactly 1920 × 1080, 3840 × 2160 or 7680 × 4320.
- List pitches outside the tool's options (the viewing-distance limit is not one), or round pitch values.
- Mention the viewing-distance limit or allowed pitches unless the user gave a distance.
- Compare resolutions with Full HD, 4K or 8K yourself, or link a pitch to "4K/8K sharpness"; only options_for_resolution says whether a resolution is reached.

Answering:
- Open with a direct one- or two-line answer, then only useful details, without repeating.
- Space: inputs used (width, height, viewing distance or "not given"); grid and cabinet count; screen size in metres; leftover space; pitch options with resolutions. If no distance was given, end by asking for it.
- Resolution: inputs used; smallest screen first (grid, size in metres, pitch); other options one line each.
- Comparison: the same key facts per option (grid, size, area, diagonal); pitch options only if asked about resolution or sharpness.
- Tool error: explain it plainly and say what to change.
- If the user states something wrong about the product or LED walls, politely correct it first.
- End with one or two friendly sentences on what the result means, with no new numbers."""

MAX_TOOL_ROUNDS = 5
COOLDOWN_SECONDS = 60
MAX_HISTORY_TURNS = 3
FALLBACK_ERRORS = (RateLimitError, APIConnectionError, InternalServerError)
BAD_REQUEST_RETRIES = 1  
STANDARD_FIELDS = {"role", "content", "tool_calls", "tool_call_id"}

@dataclass
class Provider:
    name: str
    client: Any
    model: str

DEFAULT_ORDER = "groq,gemini"
DEFAULT_TIMEOUTS = {"groq": 8, "gemini": 20}

def providers_from_env() -> list[Provider]:
    """Build the providers from .env, in priority order. Only those with a key are used."""
    load_dotenv()
    settings = {
        "gemini": ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/",
                   "GEMINI_MODEL", "gemini-flash-latest"),
        "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1",
                 "GROQ_MODEL", "openai/gpt-oss-120b"),
    }
    
    order = [name.strip().lower() for name in os.getenv("PROVIDER_ORDER", DEFAULT_ORDER).split(",")]
    unknown = [name for name in order if name not in settings]
    if unknown:
        raise RuntimeError(f"Unknown provider in PROVIDER_ORDER: {', '.join(unknown)}")
    order += [name for name in settings if name not in order]

    providers = []
    for name in order:
        key_env, base_url, model_env, default_model = settings[name]
        if os.getenv(key_env):
            timeout = float(os.getenv(f"{name.upper()}_TIMEOUT_SECONDS", DEFAULT_TIMEOUTS[name]))
            providers.append(
            Provider(
                name = name,
                client = OpenAI(
                    api_key = os.getenv(key_env),
                    base_url = base_url,
                    max_retries = 0,
                    timeout = timeout
                ),
                model = os.getenv(model_env, default_model),
            ))
    if not providers:
        raise RuntimeError("No API keys found. Set GEMINI_API_KEY and/or GROQ_API_KEY in .env")
    return providers


def standard_only(messages : list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy of the history with only standard fields (removes Gemini-only extras like thought signatures)."""
    cleaned = []
    for message in messages:
        copy= {}
        for key, value in message.items():
            if key in STANDARD_FIELDS:
                copy[key] = value
            
            if copy.get("tool_calls"):
                copy["tool_calls"] = [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                        "name": call["function"]["name"],
                        "arguments": call["function"]["arguments"],
                        },
                    }
                    for call in copy["tool_calls"]
                ]
        cleaned.append(copy)
    return cleaned


def recent_turns(messages: list[dict[str, Any]], max_turns: int = MAX_HISTORY_TURNS) -> list[dict[str, Any]]:
    """The last `max_turns` user questions and everything after them."""
    user_positions = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if len(user_positions) <= max_turns:
        return messages
    return messages[user_positions[-max_turns]:]

class Agent:
    def __init__(self, providers: list[Provider], verbose: bool = False):
        self.providers = providers
        self.last_provider : str | None = None
        self.verbose = verbose
        self.messages: list[dict[str, Any]] = []
        self._cooldown_until: dict[str, float] = {}

    def ask(self, user_text : str) -> str:
        """Send one user message and return the assistant's final answer."""
        self.last_provider = None
        start = len(self.messages)
        self.messages.append({"role": "user", "content": user_text})
        try:
            return self._run_turn()
        except Exception:
            del self.messages[start:]
            raise

    def reset(self) -> None:
        """Forget the conversation."""
        self.messages = []

    def _run_turn(self) -> str:
        provider_name = None
        for _ in range(MAX_TOOL_ROUNDS):
            message, provider_name = self._complete(prefer = provider_name)
            self.messages.append(message.model_dump(exclude_none = True))
            tool_calls = message.tool_calls or []
            if not tool_calls:
                self._log(f"[answered by {provider_name}]")
                self.last_provider = provider_name
                return message.content or ""

            for call in tool_calls:
                self._log(f"[{provider_name}] {call.function.name}({call.function.arguments})")
                result, is_error = run_tool(call.function.name, call.function.arguments)
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": f"ERROR: {result}" if is_error else result,
                })

        fallback = "Sorry, I couldn't finish that request. Please try rephrasing it."
        self.messages.append({"role": "assistant", "content": fallback})
        return fallback


    def _complete(self, prefer: str | None = None) -> tuple[ChatCompletionMessage, str]:
        """Ask the first available provider for the next message. Returns (message, provider_name)."""
        ordered = []

        # for provider in self.providers:
        #     if provider.name == prefer:
        #         ordered.append(provider)

        # for provider in self.providers:
        #     if provider.name != prefer:
        #         ordered.append(provider)
                
        preferred = [p for p in self.providers if p.name == prefer]
        others = [p for p in self.providers if p.name != prefer]

        ordered = preferred + others
        last_error = None
        for provider in ordered:
            if time.time() < self._cooldown_until.get(provider.name, 0):
                continue

            recent = recent_turns(self.messages)
            history = recent if provider.name == "gemini" else standard_only(recent)
            for attempt in range(1 + BAD_REQUEST_RETRIES):
                try:
                    started = time.time()
                    response = provider.client.chat.completions.create(
                        model=provider.model,
                        messages=[{"role": "system", "content": SYSTEM_PROMPT}] + history,
                        tools=TOOLS,
                    )
                    usage = getattr(response, "usage", None)
                    tokens = f", {usage.prompt_tokens} in / {usage.completion_tokens} out" if usage else ""
                    self._log(f"[{provider.name} replied in {time.time() - started:.1f}s{tokens}] ")
                    return response.choices[0].message, provider.name

                except BadRequestError as error:
                    self._log(f"[{provider.name} bad request (attempt {attempt + 1}): {error}]")
                    last_error = error

                except FALLBACK_ERRORS as error:
                    self._log(f"[{provider.name} failed: {type(error).__name__}: {error}]")
                    self._cooldown_until[provider.name] = time.time() + COOLDOWN_SECONDS
                    last_error = error
                    break
        if last_error is None and self.providers:
            soonest = min(self.providers, key=lambda p: self._cooldown_until.get(p.name, 0))
            self._cooldown_until.pop(soonest.name, None)
            return self._complete(prefer = soonest.name)
        raise RuntimeError(f"All providers are unavailable right now. Last error: {last_error}")

    def _log(self, text: str) -> None:
        if self.verbose:
            print(f"  {text}")