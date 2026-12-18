"""ChatML: the block format the teacher's server renders, as the student
reads it.

One block per message, opened by ``<|im_start|>`` and the role, closed by
``<|im_end|>``. An assistant turn opens with an empty ``<think></think>``:
that is where the server starts the teacher's answer when its thinking is
off, so the student's context is the teacher's minus the one thing that is
the teacher's alone. The server puts a system line of its own at the top of
every prompt (``Reasoning effort is set to <level>.``); it is left out here,
because it would name the tier, and the depth is meant to be the only thing
that does. The reconstruction was checked against the server's own input
token counts, for one turn and three, thinking on and off.
"""

START, END = "<|im_start|>", "<|im_end|>"
THINK_EMPTY = "<think></think>"
ASSISTANT = "assistant"


def message_text(role: str, content: str) -> str:
    """One message as its block. An assistant's answer opens with the empty
    ``<think></think>``."""
    if role == ASSISTANT:
        content = THINK_EMPTY + content
    return f"{START}{role}\n{content}{END}\n"


def generation_text() -> str:
    """The opened assistant turn, where the answer starts."""
    return f"{START}{ASSISTANT}\n{THINK_EMPTY}"


def render(messages: list, add_generation_prompt: bool = False) -> str:
    """Messages as one string. With ``add_generation_prompt`` the text ends
    where an assistant's answer starts, so a model may be asked to continue
    it."""
    parts = [message_text(m["role"], m["content"]) for m in messages]
    if add_generation_prompt:
        parts.append(generation_text())
    return "".join(parts)


def turn_ids(messages: list, tokenizer, add_generation_prompt: bool = False) -> list:
    """``render`` tokenised. The format's markers are ordinary vocabulary,
    so nothing is added or wrapped here."""
    return tokenizer.encode(render(messages, add_generation_prompt),
                            add_special_tokens=False).ids


def stop_ids(tokenizer) -> list[int]:
    """The tokens that end a turn, as far as the vocabulary has them."""
    return [i for i in (tokenizer.token_to_id(END), tokenizer.token_to_id("<|eos|>"))
            if i is not None]
