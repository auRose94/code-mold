"""Multi-turn conversation scaffolding on top of a trained NCA-LM.

Model-agnostic by duck typing: nothing here imports a model class. The
model needs ``generate(prompt, **kwargs) -> (B, P+G) ids`` (prompt echoed
back), and ``steps``/``stop_ids`` are forwarded only when its signature
accepts them, so architectures without the dial still chat. One
``generate`` call per turn is the right granularity — the field caches
every cell's trajectory, so old cells are never recomputed and a
token-by-token loop would only burn time.

Rendering is chosen by ``style``:

  * ``chatml``: the block format the distilled tiers are written in
    (``nca_lm/chatml.py``) -- ``<|im_start|>role\\n...<|im_end|>`` per
    message, an assistant's answer opening with an empty ``<think></think>``.
    This is the format a model taught on the teacher's answers expects,
    whatever template its tokenizer carries.
  * ``markers`` (the default): a chat template when the tokenizer exposes
    ``apply_chat_template`` and a template (an HF tokenizer, or a plain
    ``tokenizers`` wheel newer than the 0.22.2 installed here, which has no
    such method) -- the template owns the format, and since turn spans are
    then unknowable, trimming degrades to a token-level tail; otherwise each
    message becomes ``<role marker><content>\\n`` with configurable markers.

Outside a chat template the ids are the concatenation of per-message
encodings (a project tokenizer adds no special tokens of its own).
Encoding per message keeps the turn boundaries exact in token space,
which is what lets the rolling window cut between turns instead of
mid-turn. With ``add_generation_prompt`` the assistant turn is appended
bare, opening the assistant's answer.
"""

import inspect
import json
from collections.abc import Mapping, Sequence
from typing import NamedTuple, TypedDict

import torch

from . import chatml


STYLES = ("markers", "chatml")


class Message(TypedDict):
    """One transcript entry; the dict shape chat templates expect."""
    role: str
    content: str


# The plain rendering's role prefixes; a role without one cannot be told
# apart in the medium, which is the whole reason they exist.
DEFAULT_MARKERS: Mapping[str, str] = {
    "system": "System: ",
    "user": "User: ",
    "assistant": "Assistant: ",
}


class Reply(NamedTuple):
    """One conversational turn's outcome.

    ``prompt_tokens``/``generated_tokens`` count what the model actually
    saw and produced; a stop token counts as generated but is cut before
    decoding ``text``. ``trimmed_tokens`` is how much of the rendered
    context the rolling window dropped. ``steps`` is the settling depth
    the model used (the model's trained depth when ``None`` was asked).
    """
    text: str
    new_history: list[Message]
    prompt_tokens: int
    generated_tokens: int
    trimmed_tokens: int
    stop_reason: str
    steps: int | None


def _has_chat_template(tokenizer) -> bool:
    """Whether ``apply_chat_template`` is usable on this tokenizer.

    Feature detection doubles as the version check: plain ``tokenizers``
    wheels up to at least 0.22.2 ship no such method, and an HF tokenizer
    only counts when it actually declares a template.
    """
    if not hasattr(tokenizer, "apply_chat_template"):
        return False
    if hasattr(tokenizer, "chat_template"):
        return bool(tokenizer.chat_template)
    return True


def _turn_texts(messages: Sequence[Message], markers: Mapping[str, str],
                style: str) -> tuple[list[str], str]:
    """Each message's text, and the text that opens the assistant's turn."""
    if style == "chatml":
        return ([chatml.message_text(m["role"], m["content"]) for m in messages],
                chatml.generation_text())
    texts = []
    for m in messages:
        if m["role"] not in markers:
            raise ValueError(f"unknown role {m['role']!r}; known roles: "
                             f"{sorted(markers)}")
        texts.append(f"{markers[m['role']]}{m['content']}\n")
    return texts, markers["assistant"]


def _render_with_spans(messages: Sequence[Message], tokenizer,
                       markers: Mapping[str, str],
                       add_generation_prompt: bool,
                       style: str = "markers",
                       ) -> tuple[list[int], list[int] | None]:
    """Rendered ids plus each message's start offset (None: unknowable)."""
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}; choose from {list(STYLES)}")
    if style == "markers" and _has_chat_template(tokenizer):
        ids = tokenizer.apply_chat_template(
            list(messages), tokenize=True,
            add_generation_prompt=add_generation_prompt)
        return [int(i) for i in ids], None
    texts, opening = _turn_texts(messages, markers, style)
    ids: list[int] = []
    starts: list[int] = []
    for text in texts:
        starts.append(len(ids))
        ids.extend(tokenizer.encode(text).ids)
    if add_generation_prompt:
        ids.extend(tokenizer.encode(opening).ids)
    return ids, starts


def render(messages: Sequence[Message], tokenizer, *,
           markers: Mapping[str, str] | None = None,
           add_generation_prompt: bool = True,
           style: str = "markers") -> list[int]:
    """Token ids for a whole conversation, in ``style`` (see the module).

    In ``markers`` style a chat-template tokenizer renders itself;
    otherwise each message becomes ``<role marker><content>\\n`` with
    ``markers`` merged over ``DEFAULT_MARKERS``. Ends with the opened
    assistant turn when ``add_generation_prompt``.
    """
    merged = dict(DEFAULT_MARKERS)
    if markers:
        merged.update(markers)
    ids, _ = _render_with_spans(messages, tokenizer, merged,
                                add_generation_prompt, style)
    return ids


def trim_to_context(ids: Sequence[int], max_tokens: int,
                    protected_prefix: int = 0,
                    turn_starts: Sequence[int] | None = None) -> list[int]:
    """Rolling-window cut: protected prefix plus the newest whole turns.

    ``ids`` is the full rendered context and ``protected_prefix`` the
    number of leading tokens to always keep (the rendered system
    message). ``turn_starts`` lists the token offsets where droppable
    turns begin; without it the cut degrades to a plain token-level tail
    and may start mid-turn. The kept region always runs to the end of
    ``ids``, so the generation prompt survives every cut.

    Deterministic: earliest cut that fits wins, so the most recent
    complete turns are kept. A budget too small for even the final turn
    is served oversize — a chat still needs the current turn plus the
    generation prompt — and a budget below 1 raises.
    """
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    ids = list(ids)
    if len(ids) <= max_tokens:
        return ids
    cuts = sorted({s for s in (turn_starts or [])
                   if protected_prefix < s < len(ids)})
    for start in cuts:  # prefix + as many recent whole turns as fit
        if protected_prefix + len(ids) - start <= max_tokens:
            return ids[:protected_prefix] + ids[start:]
    for start in cuts:  # the prefix alone busts the budget: drop it too
        if len(ids) - start <= max_tokens:
            return ids[start:]
    if cuts:  # even the final turn does not fit; serve it whole
        return ids[cuts[-1]:]
    return ids[-max_tokens:]


def _generate_params(model) -> set[str]:
    """Parameter names the model's generate() accepts.

    Empty when introspection fails (e.g. a C-implemented callable), which
    then means "forward nothing but the base kwargs".
    """
    try:
        return set(inspect.signature(model.generate).parameters)
    except (TypeError, ValueError):
        return set()


def _model_device(model) -> torch.device:
    """Where the model lives; stand-ins without parameters count as cpu."""
    try:
        return next(model.parameters()).device
    except (AttributeError, RuntimeError, StopIteration):
        return torch.device("cpu")


def reply(model, tokenizer, history: Sequence[Message], user_text: str, *,
          context_tokens: int, max_new_tokens: int, steps: int | None = None,
          temperature: float = 0.8, top_k: int | None = 40,
          repetition_penalty: float = 1.0,
          stop_ids: Sequence[int] | None = None,
          seed: int | None = None, style: str = "markers") -> Reply:
    """One conversational turn: render, trim, generate once, cut, append.

    Renders ``history`` plus the new user message with the generation
    prompt opened (in ``style``, see the module), trims to
    ``context_tokens`` (system prefix and whole turns kept), and calls
    ``model.generate`` once for the whole turn. A sampled token in
    ``stop_ids`` ends the turn: the token stays in the returned ids and
    counts in ``generated_tokens``, but is cut before decoding ``text``.
    ``stop_reason`` is "stop" or "length".

    ``history`` is not mutated; the updated transcript is
    ``Reply.new_history``.
    """
    prompt_all, starts = _render_with_spans(
        list(history) + [{"role": "user", "content": user_text}],
        tokenizer, dict(DEFAULT_MARKERS), add_generation_prompt=True,
        style=style)
    if starts is None:  # template rendering: no exact turn spans
        prefix, cuts = 0, None
    else:
        # A leading system message is the protected prefix; every later
        # message boundary is a place the window may cut.
        prefix = starts[1] if history and history[0]["role"] == "system" else 0
        cuts = starts[1:]
    prompt_ids = trim_to_context(prompt_all, context_tokens, prefix, cuts)
    trimmed = len(prompt_all) - len(prompt_ids)

    gen_kwargs: dict = {"max_new_tokens": max_new_tokens,
                        "temperature": temperature, "top_k": top_k,
                        "repetition_penalty": repetition_penalty,
                        "seed": seed}
    params = _generate_params(model)
    if "steps" in params:
        gen_kwargs["steps"] = steps
    if stop_ids is not None and "stop_ids" in params:
        gen_kwargs["stop_ids"] = list(stop_ids)
    # What the model actually settled to: the dial only when it was both
    # asked for and accepted, else the model's trained depth.
    used_steps = steps if ("steps" in params and steps is not None) \
        else getattr(model, "n_steps", None)
    prompt = torch.tensor([prompt_ids], dtype=torch.long,
                          device=_model_device(model))
    out = model.generate(prompt, **gen_kwargs)

    gen_ids = out[0].tolist()[len(prompt_ids):]
    stops = set(stop_ids or ())
    stopped = bool(gen_ids) and gen_ids[-1] in stops
    text = tokenizer.decode(gen_ids[:-1] if stopped else gen_ids)
    new_history = list(history) + [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": text},
    ]
    return Reply(text=text, new_history=new_history,
                 prompt_tokens=len(prompt_ids),
                 generated_tokens=len(gen_ids), trimmed_tokens=trimmed,
                 stop_reason="stop" if stopped else "length",
                 steps=used_steps)


def run_chat(model, tokenizer, user_texts: Sequence[str], *,
             context_tokens: int, system: str | None = None,
             max_new_tokens: int = 160, steps: int | None = None,
             temperature: float = 0.8, top_k: int | None = 40,
             repetition_penalty: float = 1.0,
             stop_ids: Sequence[int] | None = None,
             seed: int | None = None, style: str = "markers") -> list[Reply]:
    """Non-interactive multi-turn chat: user strings in, replies out.

    ``replies[-1].new_history`` is the full transcript; ``system`` opens
    it as the protected system message when given. The seed, if any, is
    reused every turn — the prompts differ, so the streams differ.
    """
    history: list[Message] = (
        [{"role": "system", "content": system}] if system is not None else [])
    replies = []
    for user_text in user_texts:
        r = reply(model, tokenizer, history, user_text,
                  context_tokens=context_tokens,
                  max_new_tokens=max_new_tokens, steps=steps,
                  temperature=temperature, top_k=top_k,
                  repetition_penalty=repetition_penalty, stop_ids=stop_ids,
                  seed=seed, style=style)
        replies.append(r)
        history = r.new_history
    return replies


def load_transcript(path: str) -> list[Message]:
    """Read a JSONL transcript written by ``append_turn``.

    Blank lines are skipped; anything that is not a
    ``{"role": ..., "content": ...}`` object raises with its line number.
    """
    messages: list[Message] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: not JSON: {e}") from e
            if (not isinstance(obj, dict)
                    or not isinstance(obj.get("role"), str)
                    or not isinstance(obj.get("content"), str)):
                raise ValueError(f"{path}:{lineno}: expected a JSON object "
                                 f'with "role" and "content" strings')
            messages.append({"role": obj["role"], "content": obj["content"]})
    return messages


def append_turn(path: str, turn: Sequence[Message]) -> None:
    """Append one turn to a JSONL transcript, one message object per line."""
    with open(path, "a", encoding="utf-8") as f:
        for m in turn:
            f.write(json.dumps({"role": m["role"], "content": m["content"]},
                               ensure_ascii=False) + "\n")
