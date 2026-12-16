"""Tests for the agentic scaffolding: prompts, extraction, execution."""

import sys

import torch

from agent import (build_prompt, build_retry_prompt, extract_code, run_code)
from nca_lm.code_data import SOLUTION_HEADER, TASK_PREFIX
from nca_lm.signal_field import (build_signal_map, error_line_from_traceback,
                                 line_token_spans)


class TestBuildPrompt:
    def test_fresh_prompt_format(self):
        p = build_prompt("add two numbers")
        assert p.startswith(TASK_PREFIX + "add two numbers")
        assert SOLUTION_HEADER in p

    def test_retry_prompt_includes_error(self):
        p = build_prompt("add two numbers", error="Traceback\nNameError: x")
        assert "previous attempt failed" in p
        assert "NameError: x" in p

    def test_retry_prompt_truncates_long_error(self):
        err = "\n".join(f"line {i}" for i in range(50))
        p = build_prompt("t", error=err)
        assert "line 0" not in p      # only the tail survives
        assert "line 49" in p


class TestExtractCode:
    def test_continuation_after_solution_header(self):
        text = f"{TASK_PREFIX}t\n{SOLUTION_HEADER}\nprint('hi')\nprint('bye')"
        assert extract_code(text) == "print('hi')\nprint('bye')"

    def test_cuts_at_imagined_next_task(self):
        text = f"{SOLUTION_HEADER}\nx = 1\nprint(x)\n\n{TASK_PREFIX}Another thing\n{SOLUTION_HEADER}\ny = 2"
        code = extract_code(text)
        assert code == "x = 1\nprint(x)"

    def test_fenced_block(self):
        text = f"{SOLUTION_HEADER}\n```python\nprint(1)\n```\ntrailing prose"
        assert extract_code(text) == "print(1)"

    def test_whitespace_only_returns_none(self):
        assert extract_code(f"{SOLUTION_HEADER}\n\n\n") is None

    def test_no_header_uses_raw_text(self):
        assert extract_code("print('x')") == "print('x')"


class TestErrorSignal:
    """Rose's idea: flag the cells the traceback blamed."""

    def test_traceback_line_extracted(self):
        tb = 'File "candidate.py", line 4, in <module>\nSyntaxError: bad'
        assert error_line_from_traceback(tb) == 4

    def test_no_line_gives_none(self):
        assert error_line_from_traceback("just text") is None
        assert error_line_from_traceback("") is None

    def test_retry_prompt_embeds_code_and_flags_blamed_line(self):
        prev = "def f(a):\n    return a / 0\n    x = 1"
        err = 'File "candidate.py", line 2\nZeroDivisionError'
        tokenizer = None
        prompt, signal = build_retry_prompt("do the thing", prev, err,
                                            tokenizer)
        assert "def f(a):" in prompt
        assert "<-- failed here" in prompt
        assert signal is None  # needs a tokenizer for alignment

    def test_retry_prompt_signal_alignment(self):
        class Tok:
            def encode(self, text):
                class R:
                    pass
                r = R()
                # ~1 token per whitespace-split word for stable spans
                r.ids = list(range(len(text.split())))
                return r
        prev = "def f(a):\n    return a / 0\n    never_reached_token_here"
        err = 'File "candidate.py", line 2\nZeroDivisionError: division'
        prompt, signal = build_retry_prompt("do the thing", prev, err, Tok())
        assert signal is not None
        flagged = signal.view(-1).nonzero().flatten().tolist()
        assert flagged, "blamed line must be flagged"
        # The flagged run must be exactly the blamed line's words
        # (including the '<-- failed here' marker appended by the builder).
        words = prompt.split()
        assert words[flagged[0]] == "return"
        assert words[flagged[-1]] == "here"
        assert flagged == list(range(flagged[0], flagged[-1] + 1))

    def test_build_signal_map_1_based_and_range_safe(self):
        spans = [(0, 3), (3, 6)]
        s = build_signal_map(6, 1, spans)
        assert s[:3].sum() == 3 and s[3:].sum() == 0
        assert build_signal_map(6, 9, spans).sum() == 0  # out of range
        assert build_signal_map(6, None, spans).sum() == 0


class TestRunCode:
    def test_success(self):
        ok, out = run_code("print(2 + 3)")
        assert ok is True
        assert "5" in out

    def test_syntax_error_fails_with_output(self):
        ok, out = run_code("def f(:\n    pass")
        assert ok is False
        assert "SyntaxError" in out

    def test_runtime_error_reported(self):
        ok, out = run_code("x = 1 / 0")
        assert ok is False
        assert "ZeroDivisionError" in out

    def test_timeout_kills_run(self):
        ok, out = run_code("while True:\n    pass", timeout=2.0)
        assert ok is False
        assert "timeout" in out.lower()

    def test_isolation_cannot_see_caller_cwd(self):
        # -I mode + temp cwd: the subprocess must not import our project files.
        ok, out = run_code("import os; print(os.getcwd().split('/')[-1])")
        assert ok is True
        assert "alien-nca-lm" not in out


if __name__ == "__main__":
    sys.exit(0)