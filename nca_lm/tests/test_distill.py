"""Tests for the distillation harness (pure functions, no network)."""

from distill_pairs import parse_reply, solution_is_valid, build_task_list


class TestParseReply:
    def test_bare_code(self):
        code = parse_reply("def add(a, b):\n    return a + b")
        assert code.startswith("def add")

    def test_fenced_code(self):
        reply = "```python\ndef f():\n    return 1\n```"
        assert parse_reply(reply) == "def f():\n    return 1"

    def test_prose_preamble_rejected(self):
        assert parse_reply("Sure! Here is the code:\ndef f():\n    pass") is None

    def test_empty_rejected(self):
        assert parse_reply("") is None


class TestSolutionIsValid:
    def test_runnable_function_kept(self):
        assert solution_is_valid("def add(a, b):\n    return a + b", "sum")

    def test_module_level_crash_rejected(self):
        # run_code validates module-level execution: defining a function whose
        # body would crash is undetectable without calling it (unknown
        # signature), so crashes must happen at import time to be caught.
        assert not solution_is_valid("x = 1 / 0", "t")
        assert not solution_is_valid("raise ValueError('nope')", "t")

    def test_syntax_error_rejected(self):
        assert not solution_is_valid("def f(:\n    pass", "t")

    def test_too_long_rejected(self):
        code = "def f():\n" + "\n".join(f"    x{i} = {i}" for i in range(50))
        assert not solution_is_valid(code, "t")


class TestTaskList:
    def test_tasks_are_unique_and_capped(self):
        tasks = build_task_list(30)
        assert len(tasks) <= 30
        assert len(set(tasks)) == len(tasks)
