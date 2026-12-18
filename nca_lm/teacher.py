"""A local teacher through Lemonade Server's OpenAI-compatible API.

Distillation asks three things of a teacher: an answer, with its thinking on
or off; a record of what was asked and answered; and a count of the tokens
it cost. Plain ``urllib``, no SDK, so the pipeline runs wherever the model
does. The server is single-model, so requests go one at a time; a journal of
finished exchanges lets an interrupted run carry on instead of paying twice.
"""

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field

DEFAULT_BASE = "http://localhost:13305/api/v1"


class TeacherError(RuntimeError):
    """The server refused or could not finish a request."""


@dataclass
class Reply:
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    finish_reason: str = "stop"
    reasoning: str = ""


@dataclass
class Journal:
    """Append-only JSONL of exchanges, keyed by the caller. Reopened, it
    answers the keys it already holds and appends the rest."""

    path: str
    records: dict = field(default_factory=dict)

    def __post_init__(self):
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        self.records[rec["key"]] = rec

    def __contains__(self, key: str) -> bool:
        return key in self.records

    def get(self, key: str) -> dict | None:
        return self.records.get(key)

    def add(self, key: str, record: dict) -> dict:
        record = {"key": key, **record}
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.records[key] = record
        return record


def health(base: str = DEFAULT_BASE, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(base + "/health", timeout=timeout) as r:
        return json.loads(r.read())


def loaded_model(base: str = DEFAULT_BASE) -> str | None:
    """The model the server holds, or None. One model at a time."""
    return health(base).get("model_loaded")


def _post(url: str, body: dict, timeout: float):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat(messages: list, *, model: str, base: str = DEFAULT_BASE,
         max_tokens: int = 512, temperature: float = 0.7,
         thinking: bool = False, effort: str | None = None, seed: int | None = None,
         timeout: float = 900.0, retries: int = 4, backoff: float = 5.0) -> Reply:
    """One exchange. ``thinking`` False asks the server to switch the model's
    thinking off; ``effort`` is its own dial where the model has one
    (``"low"``, ``"high"``, ``"xhigh"``).

    Retries on connection errors and server errors with a growing wait: a
    long distillation run should survive a server restart, but it must not
    retry a request the server rejected on purpose.
    """
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": thinking}}
    if effort is not None:
        body["reasoning_effort"] = effort
    if seed is not None:
        body["seed"] = seed
    last = None
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            out = _post(base + "/chat/completions", body, timeout)
        except urllib.error.HTTPError as e:
            if e.code == 404 and "model" in e.read().decode("utf-8", "replace").lower():
                raise TeacherError(
                    f"the server holds no model named {model!r} "
                    f"(loaded: {loaded_model(base)!r})") from None
            if 400 <= e.code < 500:
                raise TeacherError(f"server rejected the request: {e.code} "
                                   f"{e.read()[:200]!r}") from None
            last = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
        else:
            choice = out["choices"][0]
            message = choice["message"]
            usage = out.get("usage", {})
            return Reply(text=message.get("content") or "",
                         reasoning=message.get("reasoning_content") or "",
                         prompt_tokens=usage.get("prompt_tokens", 0),
                         completion_tokens=usage.get("completion_tokens", 0),
                         seconds=time.time() - t0,
                         finish_reason=choice.get("finish_reason", "stop"))
        if attempt < retries:
            time.sleep(backoff * (attempt + 1))
    raise TeacherError(f"no answer after {retries + 1} attempts: {last}")


def same_request(done: dict, messages: list, kw: dict) -> bool:
    """Whether a journaled reply was asked for the way this one is. A
    changed instruction, thinking switch or effort is a different
    question, and is asked again rather than served from the journal."""
    return (done.get("messages") == messages
            and bool(done.get("thinking")) == bool(kw.get("thinking", False))
            and done.get("effort") == kw.get("effort"))


def ask(journal: Journal, key: str, messages: list, log=print, **kw) -> Reply:
    """``chat`` behind the journal: a key already answered the way it is
    asked now is returned from it, anything else is asked once and written
    down with what it cost. A re-asked key supersedes its old reply."""
    done = journal.get(key)
    if done is not None and same_request(done, messages, kw):
        return Reply(**done["reply"])
    reply = chat(messages, **kw)
    journal.add(key, {"messages": messages,
                      "thinking": kw.get("thinking", False),
                      "effort": kw.get("effort"),
                      "model": kw.get("model"),
                      "reply": asdict(reply)})
    if log:
        log(f"{key}: {reply.completion_tokens} tokens, {reply.seconds:.1f}s, "
            f"{reply.finish_reason}")
    return reply


def tokens_per_second(replies: list) -> float:
    """Decode speed over a batch: completion tokens over the seconds spent."""
    seconds = sum(r.seconds for r in replies)
    return sum(r.completion_tokens for r in replies) / max(seconds, 1e-9)
