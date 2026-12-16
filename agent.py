"""NCA-Coder: an agentic loop around the NCA language model.

The model proposes code for a task; the harness executes it in an isolated
subprocess and feeds any error back into the next attempt. The model is tiny
(~2.5M params) — expect beautifully wrong code — but the loop is real.

Usage:
    python3 agent.py --task "print the squares 1 to 5" --attempts 3
"""

import argparse
import os
import subprocess
import sys
import tempfile

import torch

from generate import load_model
from nca_lm.data import DATA_DIR
from nca_lm.signal_field import (build_signal_map, error_line_from_traceback,
                                 line_token_spans)

SOLUTION_HEADER = "# Solution:"
TASK_PREFIX = "# Task: "


def build_prompt(task: str, error: str | None = None) -> str:
    """Format the generation prompt; include the last error if retrying."""
    prompt = f"{TASK_PREFIX}{task.strip()}\n{SOLUTION_HEADER}\n"
    if error:
        err_lines = [ln for ln in error.strip().splitlines() if ln.strip()]
        tail = "\n".join(err_lines[-6:])
        prompt = (f"{TASK_PREFIX}{task.strip()} (previous attempt failed)\n"
                  f"# Previous error:\n# {tail.replace(chr(10), chr(10) + '# ')}\n"
                  f"{SOLUTION_HEADER}\n")
    return prompt


def build_retry_prompt(task: str, prev_code: str, error: str,
                       tokenizer) -> tuple[str, torch.Tensor | None]:
    """Retry prompt with the failed attempt embedded, plus a signal map.

    The failed code becomes part of the medium; the line the traceback
    blamed is flagged in the signal map so a signal-capable field feels
    exactly which region broke. Returns (prompt_text, signal (L,1)) —
    signal is None when no traceback line could be localized.
    """
    err_line = error_line_from_traceback(error)
    err_summary = next((ln.strip() for ln in error.strip().splitlines()
                        if ln.strip()), "unknown error")
    lines = [f"{TASK_PREFIX}{task.strip()} (fix the previous attempt)",
             "# Previous attempt:"]
    code_start = len(lines)  # 0-based line index where the code begins
    lines += prev_code.splitlines()
    code_end = len(lines)  # exclusive
    if err_line is not None and 1 <= err_line <= (code_end - code_start):
        blamed = code_start + err_line - 1
        lines[blamed] = f"{lines[blamed]}  # <-- failed here"
        flagged = blamed
    else:
        flagged = None
    lines += [f"# Error: {err_summary}", SOLUTION_HEADER]
    prompt = "\n".join(lines)
    if tokenizer is None or flagged is None:
        return prompt, None
    spans = line_token_spans(tokenizer, lines)
    total = sum(e - s for s, e in spans)
    signal = build_signal_map(total, flagged + 1, spans)  # 1-based for map
    return prompt, signal


def extract_code(text: str) -> str | None:
    """Pull Python code out of a generation.

    Handles fenced blocks if present, but our corpus has none — the expected
    form is a continuation after "# Solution:", ending at the next "# Task:"
    (the model imagining the next training example) or at the end.
    """
    if SOLUTION_HEADER in text:
        text = text.split(SOLUTION_HEADER, 1)[1]
    for fence in ("```python", "```"):
        if fence in text:
            text = text.split(fence, 1)[1].split("```", 1)[0]
            break
    for stop in ("\n# Task:", "\n\n# Task", "\n# Solution:"):
        if stop in text:
            text = text.split(stop, 1)[0]
    text = text.strip("\n")
    # A code-ish line must exist: an indent, a def, or a comment-free statement.
    if not any(ln.strip() for ln in text.splitlines()):
        return None
    return text


def run_code(code: str, timeout: float = 10.0) -> tuple[bool, str]:
    """Execute code in an isolated subprocess. Returns (ok, combined output)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "candidate.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", path],
                capture_output=True, text=True, timeout=timeout, cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return False, f"[timeout after {timeout}s]"
    out = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, out or "[no output]"


class CodeAgent:
    """Task -> generate -> extract -> execute -> retry, with a bounded loop."""

    def __init__(self, model, tok, seq_len: int = 320, max_attempts: int = 3,
                 gen_tokens: int = 160, temperature: float = 0.5, top_k: int = 40,
                 repetition_penalty: float = 1.25, timeout: float = 10.0,
                 device: str = "cpu"):
        self.model = model
        self.tok = tok
        self.seq_len = seq_len
        self.max_attempts = max_attempts
        self.gen_tokens = gen_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.repetition_penalty = repetition_penalty
        self.timeout = timeout
        self.device = device

    def _fit_prompt(self, task: str, error: str | None) -> str:
        """Prompt that fits the context window: truncate the task if needed."""
        prompt = build_prompt(task, error)
        budget = self.seq_len - self.gen_tokens - 2
        ids = self.tok.encode(prompt).ids
        if len(ids) <= budget:
            return prompt
        # Keep the task head and drop to a minimal error note.
        short = build_prompt(task[: budget * 3], None)
        if len(self.tok.encode(short).ids) <= budget:
            return short
        return short[: budget * 3]

    def run(self, task: str, seed: int | None = None) -> dict:
        signal_capable = getattr(self.model, "use_signal", False)
        attempts = []
        error = None
        last_code = None
        for i in range(self.max_attempts):
            signal = None
            if signal_capable and last_code is not None and error:
                # Signal path: failed code embedded in the medium, its
                # blamed line flagged for the field to feel.
                prompt, signal = build_retry_prompt(
                    task, last_code, error, self.tok)
                ids = self.tok.encode(prompt).ids
                if len(ids) > self.seq_len - self.gen_tokens - 2:
                    prompt, signal = self._fit_prompt(task, error), None
                    ids = self.tok.encode(prompt).ids
            else:
                prompt = self._fit_prompt(task, error)
                ids = self.tok.encode(prompt).ids
            x = torch.tensor([ids], dtype=torch.long, device=self.device)
            gen_kwargs = {"seed": (seed + i if seed is not None else None)}
            if signal is not None:
                gen_kwargs["signal"] = signal.view(1, -1, 1).to(self.device)
            with torch.no_grad():
                out = self.model.generate(
                    x, max_new_tokens=self.gen_tokens,
                    temperature=self.temperature, top_k=self.top_k,
                    repetition_penalty=self.repetition_penalty, **gen_kwargs)
            gen_ids = out[0].tolist()[len(ids):]
            gen_text = self.tok.decode(gen_ids)
            code = extract_code(gen_text)
            if code is None:
                attempts.append({"attempt": i + 1, "code": None,
                                 "ok": False, "output": "no code extracted"})
                error = "no code extracted from generation"
                continue
            ok, output = run_code(code, timeout=self.timeout)
            attempts.append({"attempt": i + 1, "code": code,
                             "ok": ok, "output": output})
            if ok:
                return {"task": task, "success": True, "attempts": attempts}
            error = output
            last_code = code
        return {"task": task, "success": False, "attempts": attempts}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--attempts", type=int, default=3)
    p.add_argument("--tokens", type=int, default=160)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--repetition-penalty", type=float, default=1.25)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--tokenizer", type=str, default=None)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_model(args.model, device, tokenizer_path=args.tokenizer)
    seq_len = 320  # keep in sync with the code-training run's seq_len
    agent = CodeAgent(model, tok, seq_len=seq_len, max_attempts=args.attempts,
                      gen_tokens=args.tokens, temperature=args.temperature,
                      repetition_penalty=args.repetition_penalty,
                      device=device)
    result = agent.run(args.task, seed=args.seed)
    for a in result["attempts"]:
        status = "OK" if a["ok"] else "FAIL"
        print(f"--- attempt {a['attempt']}: {status} ---")
        if a["code"] is not None:
            print(a["code"])
        print(f"[output] {a['output'][:500]}")
    print(f"\nresult: {'SUCCESS' if result['success'] else 'FAILURE'} "
          f"after {len(result['attempts'])} attempt(s)")
    return 0 if result["success"] else 1


if __name__ == "__main__":
    sys.exit(main())