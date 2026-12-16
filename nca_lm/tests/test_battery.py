"""Tests for the correctness verifier: canonical code passes, hollow code fails."""

from nca_lm.battery import TASKS, score_correct

T_SUM, T_LEN, T_DOUBLE, T_HELLO, T_EVEN = TASKS

GOOD = {
    T_SUM: "def add(a, b):\n    return a + b\n",
    T_LEN: "def length(s):\n    return len(s)\n",
    T_DOUBLE: "def twice(n):\n    return n * 2\n",
    T_EVEN: "def is_even(x):\n    return x % 2 == 0\n",
    T_HELLO: 'print("hello world")\n',
}


class TestCorrectScoring:
    def test_all_canonical_implementations_pass(self):
        for task, code in GOOD.items():
            ok, detail = score_correct(code, task)
            assert ok, f"{task}: {detail}"

    def test_docstring_only_body_fails(self):
        # The hollow win that fooled the old metric.
        code = 'def count_vowels(text):\n    """Return something."""\n'
        ok, _ = score_correct(code, T_LEN)
        assert not ok

    def test_wrong_semantics_fails(self):
        ok, _ = score_correct("def add(a, b):\n    return a - b\n", T_SUM)
        assert not ok

    def test_syntax_error_fails(self):
        ok, _ = score_correct("def f(:\n    pass", T_SUM)
        assert not ok

    def test_irrelevant_function_fails(self):
        code = "def is_text(source, options):\n    return True\n"
        ok, _ = score_correct(code, T_EVEN)
        assert not ok

    def test_no_code_fails(self):
        ok, _ = score_correct(None, T_SUM)
        assert not ok

    def test_arity_mismatch_never_false_positive(self):
        # add takes 2 args; the length checker needs arity 1 — must not call.
        code = "def add(a, b):\n    return a + b\n"
        ok, _ = score_correct(code, T_LEN)
        assert not ok
