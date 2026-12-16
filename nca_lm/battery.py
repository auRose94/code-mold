"""Task battery with correctness scoring — measures what "runnable" cannot.

The historical battery counted a generated solution as success if it merely
executed; a docstring-only body "ran". This module adds behavior checks:
for each task, the generated code is executed and its functions are probed
with real inputs and expected outputs.

Honest limits, documented: probing is signature-based (functions are called
positionally by arity), so exotic signatures or classes fail to probe (=
scored incorrect, never falsely correct). "Print" tasks check stdout
case-insensitively.
"""

import inspect
import json
import subprocess
import sys
import tempfile
import os

import torch

TASKS = [
    "Return the sum of a and b.",
    "Return the length of the string s.",
    "Return n multiplied by 2.",
    "Print hello world.",
    "Return True if x is even, False otherwise.",
]

# task -> list of ("return", args, expected) or ("stdout", substring)
CHECKS = {
    TASKS[0]: [("return", (2, 3), 5), ("return", (10, -4), 6),
               ("return", (0.5, 0.25), 0.75)],
    TASKS[1]: [("return", ("hello",), 5), ("return", ("",), 0),
               ("return", ("abc",), 3)],
    TASKS[2]: [("return", (4,), 8), ("return", (-3,), -6), ("return", (0,), 0)],
    TASKS[3]: [("stdout", None, "hello world")],
    TASKS[4]: [("return", (4,), True), ("return", (7,), False),
               ("return", (0,), True)],
}


def _functions_and_arities(code: str) -> list[tuple[str, int]]:
    """List module-level function names and positional arity via a subprocess."""
    probe = code + """

import inspect, json
_out = []
for _name, _fn in sorted(globals().items()):
    if _name.startswith("_") or not inspect.isfunction(_fn):
        continue
    try:
        _params = list(inspect.signature(_fn).parameters.values())
        _required = sum(1 for _p in _params
                        if _p.default is _p.empty
                        and _p.kind in (_p.POSITIONAL_ONLY, _p.POSITIONAL_OR_KEYWORD))
        _out.append([_name, _required])
    except Exception:
        pass
print(json.dumps(_out))
"""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "probe.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(probe)
        try:
            proc = subprocess.run([sys.executable, "-I", path],
                                  capture_output=True, text=True, timeout=10,
                                  cwd=tmp)
        except subprocess.TimeoutExpired:
            return []
    if proc.returncode != 0:
        return []
    try:
        line = proc.stdout.strip().splitlines()[-1]
        return [(n, int(a)) for n, a in json.loads(line)]
    except (json.JSONDecodeError, ValueError, IndexError):
        return []


def _call_with_args(code: str, name: str, args: tuple) -> tuple[bool, object]:
    """Call `name(*args)` inside an isolated subprocess. (ok, value)"""
    call = code + f"""

import json
_result = {name}(*json.loads({json.dumps(json.dumps(list(args)))}))
print(json.dumps([_result]))
"""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "call.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(call)
        try:
            proc = subprocess.run([sys.executable, "-I", path],
                                  capture_output=True, text=True, timeout=10,
                                  cwd=tmp)
        except subprocess.TimeoutExpired:
            return False, None
    if proc.returncode != 0:
        return False, None
    try:
        last = proc.stdout.strip().splitlines()[-1]
        value = json.loads(last)[0]
        return True, value
    except (json.JSONDecodeError, ValueError, IndexError):
        return False, None


def _stdout_of(code: str) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "out.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            proc = subprocess.run([sys.executable, "-I", path],
                                  capture_output=True, text=True, timeout=10,
                                  cwd=tmp)
        except subprocess.TimeoutExpired:
            return ""
    return proc.stdout.lower()


def _matches(expected, got) -> bool:
    if isinstance(expected, bool):
        return isinstance(got, bool) and got == expected
    if isinstance(expected, (int, float)):
        try:
            return abs(float(got) - float(expected)) < 1e-6
        except (TypeError, ValueError):
            return False
    return got == expected


def score_correct(code: str, task: str) -> tuple[bool, str]:
    """True only if the code behaves correctly on the task's behavior checks."""
    if code is None:
        return False, "no code"
    checks = CHECKS.get(task)
    if checks is None:
        return False, "no verifier for this task"
    ok, fns = False, _functions_and_arities(code)
    for kind, args, expected in checks:
        if kind == "stdout":
            out = _stdout_of(code)
            if expected in out:
                ok = True
                continue
            return False, f"stdout missing '{expected}'"
        matched = False
        for name, arity in fns:
            if arity != len(args):
                continue
            call_ok, value = _call_with_args(code, name, args)
            if call_ok and _matches(expected, value):
                matched = True
                break
        if not matched:
            return False, f"no function behaves as {task!r} on {args}"
        ok = True
    return ok, "all behavior checks passed"


def run_battery(model, tok, device, temperature=0.0, repetition_penalty=1.2,
                top_k=None, max_new_tokens=70, seed=None) -> dict:
    """Full battery: generate for each task, score runnable AND correct."""
    from agent import extract_code, run_code
    results = []
    for task in TASKS:
        ids = tok.encode(f"# Task: {task}\n# Solution:").ids
        x = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model.generate(x, max_new_tokens=max_new_tokens,
                                 temperature=temperature, top_k=top_k,
                                 repetition_penalty=repetition_penalty,
                                 seed=seed)
        text = tok.decode(out[0].tolist()[len(ids):])
        code = extract_code(text)
        runnable, _ = run_code(code) if code else (False, "")
        correct, detail = score_correct(code, task)
        results.append({"task": task, "runnable": runnable,
                        "correct": correct, "detail": detail,
                        "code": code})
    return {"runnable": sum(r["runnable"] for r in results),
            "correct": sum(r["correct"] for r in results),
            "results": results}