"""Distill task→solution pairs from a local teacher model (e.g. Qwen via llama-server).

Uses the OpenAI-compatible endpoint of llama.cpp's `llama-server` to write
solutions for stdlib-docstring tasks, keeps only solutions that actually run,
and stores them as JSONL for `train.py --distilled`.

Usage:
    1. Start your local model:  llama-server -m <model.gguf> --port 8080
    2. python3 distill_pairs.py --count 500
"""

import argparse
import json
import os
import re
import urllib.request

from agent import run_code
from nca_lm.code_data import (TASK_PREFIX, SOLUTION_HEADER, extract_task_pairs,
                              find_stdlib_files, stdlib_path)

TEACHER_PROMPT = (
    "Write a short Python function that fulfills this task. "
    "Reply with ONLY the code, no explanation, no markdown fences.\n\n"
    "Task: {task}\n"
    "Start your reply with 'def ' or 'async def '."
)


def parse_reply(text: str) -> str | None:
    """Extract code from a teacher reply: strip fences, keep def-led lines."""
    text = text.strip()
    for fence in ("```python", "```"):
        if fence in text:
            parts = text.split(fence)
            text = parts[1].split("```")[0] if len(parts) > 1 else parts[0]
            break
    text = text.strip()
    if not re.match(r"^(async\s+)?def\s+\w+", text):
        return None
    return text


def solution_is_valid(code: str, task: str) -> bool:
    """A keepable solution: parses and executes at module level.

    Note the limit: a function whose *body* would crash is undetectable
    without calling it (unknown signature), so this filter guarantees the
    code runs, not that it works.
    """
    if code is None or "def " not in code:
        return False
    if len(code.splitlines()) > 40:
        return False
    ok, _ = run_code(code)
    return ok


def query_teacher(url: str, task: str, model: str, timeout: float = 60.0,
                  temperature: float = 0.2) -> str:
    """POST one chat completion to an OpenAI-compatible endpoint."""
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user",
                      "content": TEACHER_PROMPT.format(task=task)}],
        "temperature": temperature, "max_tokens": 400,
    }).encode()
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read())
    return payload["choices"][0]["message"]["content"]


def build_task_list(max_tasks: int) -> list[str]:
    """Unique docstring summaries from the stdlib, deduplicated."""
    seen, tasks = set(), []
    for path in find_stdlib_files(stdlib_path()):
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                pairs = extract_task_pairs(f.read())
        except OSError:
            continue
        for summary, _ in pairs:
            if summary not in seen:
                seen.add(summary)
                tasks.append(summary)
        if len(tasks) >= max_tasks:
            break
    return tasks[:max_tasks]


def distill(host: str, port: int, count: int, out_path: str,
            model: str = "Qwen4-35B-A3B-UD-Q4_K_XL-Loom") -> int:
    url = f"http://{host}:{port}/v1/chat/completions"
    tasks = build_task_list(count * 2)  # over-generate; filtering loses some
    kept = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for i, task in enumerate(tasks):
            try:
                reply = query_teacher(url, task, model)
            except Exception as e:  # noqa: BLE001 — teacher may be down/busy
                print(f"[{i}] teacher error: {e}")
                continue
            code = parse_reply(reply)
            if not solution_is_valid(code, task):
                continue
            out.write(json.dumps({"task": task, "code": code}) + "\n")
            out.flush()
            kept += 1
            print(f"[{i}] kept ({kept}/{count}): {task[:60]}")
            if kept >= count:
                break
    print(f"done: {kept} distilled pairs -> {out_path}")
    return kept


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=13305)
    p.add_argument("--model", default="Qwen4-35B-A3B-UD-Q4_K_XL-Loom")
    p.add_argument("--count", type=int, default=500)
    p.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data",
        "distilled_pairs.jsonl"))
    args = p.parse_args()
    distill(args.host, args.port, args.count, args.out, model=args.model)