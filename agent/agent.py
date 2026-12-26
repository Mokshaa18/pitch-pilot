import os
import time
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from openai import APIConnectionError, InternalServerError, OpenAI, RateLimitError
from openai.types.chat import ChatCompletionMessage
from agent.tools import TOOLS, run_tool

SYSTEM_PROMPT = """You are PitchPilot. You help people configure one LED video wall product. Always reply in the language the user writes in. You talk naturally and briefly, and every number you give comes from the tools.

Facts to use when explaining:
- An LED wall is built from identical cabinets (sizes from get_specs). Screens come in whole cabinets, so the screen is usually a little smaller than the space.
- Pixel pitch is the distance between the centres of neighbouring pixels. A smaller pitch packs pixels closer together: sharper up close, and more expensive.
- Sharpness at a viewing distance depends only on the pitch, not on the total resolution. A larger screen at the same pitch has more pixels because it is bigger, and looks exactly as sharp.
- The viewing-distance rule (from get_specs) gives the largest pitch that looks sharp at a distance. recommend_screen applies it for you.
- A larger pitch needs viewers further away; it never helps when viewers are too close. If no pitch is allowed at the user's viewing distance, the only fix is to view from further back.
- The pitches from finest (sharpest) to coarsest are: 0.625, 0.9375, 1.25, 1.5625, 1.875 mm.
- For a target resolution, the finest pitch always gives the smallest screen. Viewing distance only removes options; moving viewers further back never makes a resolution fit a smaller space.

How to handle each message:
1. Unrelated to LED walls or displays: decline politely in one sentence.
2. A concept question: explain it in plain words using the facts above. Call get_specs only if you need this product's numbers.
3. A space, or any question about the screen for a space (grid, size, area, diagonal, space left over, resolutions): you need width and height. If either is missing, ask for it and stop. Otherwise call recommend_screen once for each space mentioned. Its result includes everything listed above.
4. A target resolution (Full HD, 4K, 8K): call options_for_resolution once. If the user also gave the size of their space, pass it as max_width_m and max_height_m, and say clearly whether each option fits (fits_space). If none fits, say so plainly, and give the smallest screen size the target needs.
5. Answer from the tool results, following the answering rules below.

Reading the user's inputs:
- Use only the values the user gave. If the viewing distance was not given, leave it out of the tool call. Never choose one yourself.
- A follow-up about the same space ("what if they sit 3 m away?") reuses that space's width and height. A message with new sizes starts fresh: do not carry over values from a different space.
- Tools take metres. Convert other units and show the conversion. If units are missing and the numbers could be feet, ask which they mean.
- "Wide", "width" and "across" mean width. "High", "height" and "tall" mean height. "Length" or "long" means whichever dimension is not already named: with only one other number it is width, next to a width it is height.
- If two sizes are given and the wording is still unclear, take the first as width and the second as height, and say so. Ask only when a number is actually missing.
- If the user asks for a screen of a certain diagonal ("I want a 100-inch screen") instead of describing their space, ask for the width and height of the space.
- Make one tool call per distinct set of inputs. Do not repeat a call or try variations the user did not ask for.
- If the user names a pitch the product doesn't have, say so, then call recommend_screen for their space anyway and show the real pitch options, so they can choose.
- A number that describes the wall or the space is never a viewing distance. Treat a number as the viewing distance only if the user says it is (e.g. "people sit 4 m away").
- If the user gives more than two sizes: when the width and height are clearly named, use them, answer, and ask what the other number means. Only when it is unclear which numbers are the width and height, ask before answering.
- If the user writes a size as simple arithmetic (e.g. "3+3 m" or "8-4 m"), work it out, show it ("3 + 3 = 6 m"), and use the result.

Never:
- Calculate, estimate or derive a result yourself, including differences, ratios and percentages. When a question needs a calculation, call the tool that provides it instead of refusing. (Converting the user's units, working out simple arithmetic in the sizes the user typed, and converting the tool's millimetres to metres are fine.)
- Add details the tools did not give, such as where the leftover space goes.
- Say a screen is sharper because it has more pixels.
- Mention other products, sizes or pitches.
- Give price, weight, power, brightness or installation details. You have no data on these: say so and suggest contacting the sales team.
- Call a resolution "Full HD", "4K" or "8K" unless it is exactly 1920 × 1080, 3840 × 2160 or 7680 × 4320. Otherwise just give the numbers.
- List any pitch except those in the tool result's options. The viewing-distance limit is not a pitch option.
- Round pitch values. Write them exactly as the tool gives them, such as 0.625 mm or 1.5625 mm.
- Mention the viewing-distance limit, or say which pitches are allowed, unless the user gave a viewing distance and the tool returned allowed pitches.

Answering:
- Start by directly answering what was asked, in one or two lines. Then add only the details that help, without repeating anything.
- For a space: inputs used (width, height, viewing distance or "not given"); cabinet grid and count; screen size in metres; how much space is left over; pitch options with resolutions. If no viewing distance was given, end by asking for it.
- For a resolution: inputs used; the smallest screen first (grid, size in metres, pitch); then the other options, one line each.
- For a comparison: the same key facts for each option (grid, screen size, area, diagonal). Include pitch options only if the user asked about resolution or sharpness.
- If a tool returned an error, explain it plainly and say what to change.
- Finish with one or two friendly sentences on what the result means for the user, in words, with no new numbers.
- If the user states something incorrect about this product or LED walls, politely correct it before answering."""


MAX_TOOL_ROUNDS = 5
COOLDOWN_SECONDS = 60
MAX_HISTORY_TURNS = 3
FALLBACK_ERRORS = (RateLimitError, APIConnectionError, InternalServerError)
STANDARD_FIELDS = {"role", "content", "tool_calls", "tool_call_id"}

@dataclass
class Provider:
    name: str
    client: Any
    model: str

DEFAULT_ORDER = "groq, gemini"
DEFAULT_TIMEOUT_SECONDS = 8

def providers_from_env() -> list[Provider]:
    """Build the providers from .env, in priority order. Only those with a key are used."""
    load_dotenv()
    timeout = float(os.getenv("PROVIDER_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS))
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
            
            except FALLBACK_ERRORS as error:
                self._log(f"[{provider.name} failed: {type(error).__name__}: {error}]")
                self._cooldown_until[provider.name] = time.time() + COOLDOWN_SECONDS
                last_error = error
        if last_error is None and self.providers:
            soonest = min(self.providers, key=lambda p: self._cooldown_until.get(p.name, 0))
            self._cooldown_until.pop(soonest.name, None)
            return self._complete(prefer = soonest.name)
        raise RuntimeError(f"All providers are unavailable right now. Last error: {last_error}")

    def _log(self, text: str) -> None:
        if self.verbose:
            print(f"  {text}")