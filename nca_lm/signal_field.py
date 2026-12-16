"""Error-signal fields: flagging the cells where the mold went wrong.

When an attempt fails, the traceback names a line; that line maps to a
contiguous run of cells in the wrapped-grid field. Injecting a learned
disturbance vector at those cells lets the field's own amplification
propagate the failure signal across the medium — Rose's "flag the section
the stack trace mentioned", with the decay handled by the dynamics.
"""

import re

import torch

# "File ..., line 42" / 'line 42' patterns from CPython tracebacks.
_LINE_RE = re.compile(r"[Ff]ile \"[^\"]+\", line (\d+)")
_LINE_RE_BARE = re.compile(r"\bline (\d+)\b")


def error_line_from_traceback(stderr: str) -> int | None:
    """Extract the deepest frame's line number from a traceback, or None."""
    if not stderr:
        return None
    matches = _LINE_RE.findall(stderr)
    if not matches:
        matches = _LINE_RE_BARE.findall(stderr)
    if not matches:
        return None
    return int(matches[-1])


def line_token_spans(tokenizer, lines: list[str]) -> list[tuple[int, int]]:
    """Token index spans [start, end) for each line of a decoded text.

    Encoding line-by-line and accumulating lengths reconstructs the offsets
    well enough for flagging (boundary tokens can shift by one when a
    newline merges with the next line's first token — acceptable for a
    disturbance signal).
    """
    spans = []
    cursor = 0
    for line in lines:
        n = len(tokenizer.encode(line).ids)
        spans.append((cursor, cursor + n))
        cursor += n
    return spans


def build_signal_map(total_tokens: int, error_line: int | None,
                     spans: list[tuple[int, int]]) -> torch.Tensor:
    """Flag map (total_tokens, 1): 1.0 at cells of the failing line.

    ``error_line`` is 1-based (CPython convention) and indexes ``spans``.
    Out-of-range lines yield an all-zero map — the disturbance is honest:
    if we cannot localize it, we do not pretend to.
    """
    signal = torch.zeros(total_tokens, 1)
    if error_line is None or not (1 <= error_line <= len(spans)):
        return signal
    start, end = spans[error_line - 1]
    signal[start:end, 0] = 1.0
    return signal


def traceback_signal_map(tokenizer, generated_text: str,
                         stderr: str) -> torch.Tensor | None:
    """Signal map over a generated text's tokens, given its stderr.

    Returns a (n_tokens_of_text, 1) map, or None when the traceback carries
    no line info (caller treats the attempt as unflagged). The caller places
    this after its prompt's tokens; new cells beyond the text are unflagged.
    """
    lines = generated_text.splitlines()
    spans = line_token_spans(tokenizer, lines)
    err = error_line_from_traceback(stderr)
    if err is None:
        return None
    return build_signal_map(sum(e - s for s, e in spans), err, spans)