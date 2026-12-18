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


def render(messages: list, add_generation_prompt: bool = False) -> str:
    """Messages as one string. With ``add_generation_prompt`` the text ends
    where an assistant's answer starts, so a model may be asked to continue
    it."""
    parts = []
    for message in messages:
        content = message["content"]
        if message["role"] == ASSISTANT:
            content = THINK_EMPTY + content
        parts.append(f"{START}{message['role']}\n{content}{END}\n")
    if add_generation_prompt:
        parts.append(f"{START}{ASSISTANT}\n{THINK_EMPTY}")
    return "".join(parts)


def turn_ids(messages: list, tokenizer, add_generation_prompt: bool = False) -> list:
    """``render`` tokenised. The format's markers are ordinary vocabulary,
    so nothing is added or wrapped here."""
    return tokenizer.encode(render(messages, add_generation_prompt),
                            add_special_tokens=False).ids
