"""Tests for the code-corpus pipeline (pure functions on inline sources)."""

from nca_lm import code_data


SRC = '''
"""Module docstring."""

def documented(x):
    """Return twice the input.

    Longer description that should be ignored.
    """
    y = x * 2
    return y

def undocumented(x):
    return x

def _private(x):
    """Private helpers are skipped."""
    return x

def dunder_init(self):
    """Dunders are skipped."""
    return self

class Widget:
    """A widget."""

    def spin(self, rpm):
        """Spin the widget at the given rate."""
        self.rpm = rpm
        return self.rpm

def short():
    """Too short."""
    pass
'''


class TestExtractTaskPairs:
    def test_pairs_found_with_doc_and_code(self):
        pairs = code_data.extract_task_pairs(SRC)
        by_name = {p[0]: p[1] for p in pairs}
        assert any("twice the input" in k for k in by_name), by_name.keys()
        code = next(v for k, v in by_name.items() if "twice" in k)
        assert "return y" in code and "def documented" in code

    def test_undocumented_and_private_skipped(self):
        pairs = code_data.extract_task_pairs(SRC)
        all_code = "\n".join(c for _, c in pairs)
        assert "undocumented" not in all_code
        assert "_private" not in all_code

    def test_method_docstring_found(self):
        pairs = code_data.extract_task_pairs(SRC)
        assert any("Spin the widget" in t for t, _ in pairs)

    def test_syntax_error_returns_empty_not_crash(self):
        assert code_data.extract_task_pairs("def broken(:\n    pass\n") == []

    def test_old_escape_sequences_parse_quietly(self):
        # "\d" in a non-raw string still parses; the file is kept and the
        # compiler's warning is not passed on (one line per literal otherwise).
        import warnings
        src = ('def digits(s):\n    """Find the digits."""\n'
               '    import re\n    return re.findall("\\d+", s)\n'
               '    \n    \n')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pairs = code_data.extract_task_pairs(src)
        assert [t for t, _ in pairs] == ["Find the digits"]
        assert [w for w in caught if issubclass(w.category, SyntaxWarning)] == []

    def test_summary_strips_details(self):
        pairs = code_data.extract_task_pairs(SRC)
        task = next(t for t, _ in pairs if "twice" in t)
        assert "Longer description" not in task


class TestFindStdlibFiles:
    def test_skips_test_and_fixture_dirs(self):
        files = code_data.find_stdlib_files(code_data.stdlib_path())
        assert files, "stdlib should have files"
        assert not any("lib2to3" in f for f in files)
        assert not any(f"/{d}/" in f for d in ("test", "tests", "idletest")
                       for f in files)

    def test_all_python_files(self):
        files = code_data.find_stdlib_files(code_data.stdlib_path())
        assert all(f.endswith(".py") for f in files)


class TestCorpusFormat:
    def test_task_pair_format_roundtrip(self):
        text = f"{code_data.TASK_PREFIX}Do a thing\n{code_data.SOLUTION_HEADER}\ndef f():\n    pass\n"
        assert text.splitlines()[0] == "# Task: Do a thing"
        assert text.splitlines()[1] == "# Solution:"
