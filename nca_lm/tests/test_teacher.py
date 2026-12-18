"""The teacher client: what it asks for, how it retries, and what it remembers."""

import urllib.error

import pytest

from nca_lm import teacher


def _reply(text="Because air scatters sunlight.", tokens=4):
    return {"choices": [{"message": {"role": "assistant", "content": text,
                                     "reasoning_content": ""},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": tokens}}


def test_the_request_carries_the_thinking_switch_and_the_effort(monkeypatch):
    seen = []

    def fake_post(url, body, timeout):
        seen.append((url, body))
        return _reply()

    monkeypatch.setattr(teacher, "_post", fake_post)
    reply = teacher.chat([{"role": "user", "content": "hi"}], model="m", thinking=False)
    assert isinstance(reply, teacher.Reply) and reply.text.startswith("Because")
    assert reply.prompt_tokens == 12 and reply.completion_tokens == 4
    body = seen[0][1]
    assert seen[0][0].endswith("/chat/completions")
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in body
    teacher.chat([], model="m", thinking=True, effort="low", max_tokens=99)
    body = seen[1][1]
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["reasoning_effort"] == "low" and body["max_tokens"] == 99


def test_connection_errors_are_retried_with_a_wait(monkeypatch):
    calls, sleeps = [], []
    real_sleep, teacher.time.sleep = teacher.time.sleep, lambda s: sleeps.append(s)

    def flaky(url, body, timeout):
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.URLError("connection refused")
        return _reply()

    monkeypatch.setattr(teacher, "_post", flaky)
    teacher.chat([], model="m", retries=3, backoff=2.0)
    assert len(calls) == 3 and sleeps == [2.0, 4.0]
    teacher.time.sleep = real_sleep


def test_a_rejected_request_is_not_retried(monkeypatch):
    calls = []

    def rejected(url, body, timeout):
        calls.append(1)
        raise urllib.error.HTTPError(url, 400, "Bad Request", {}, _Bytes(b'"nope"'))

    monkeypatch.setattr(teacher, "_post", rejected)
    monkeypatch.setattr(teacher.time, "sleep", lambda s: pytest.fail("slept"))
    with pytest.raises(teacher.TeacherError, match="rejected"):
        teacher.chat([], model="m", retries=3)
    assert len(calls) == 1


class _Bytes:
    def __init__(self, data):
        self.data = data

    def read(self, n=-1):
        return self.data


def test_giving_up_says_so(monkeypatch):
    def down(url, body, timeout):
        raise ConnectionError("reset")

    monkeypatch.setattr(teacher, "_post", down)
    monkeypatch.setattr(teacher.time, "sleep", lambda s: None)
    with pytest.raises(teacher.TeacherError, match="attempts"):
        teacher.chat([], model="m", retries=2)


def test_a_missing_model_names_what_is_loaded(monkeypatch):
    def missing(url, body, timeout):
        raise urllib.error.HTTPError(url, 404, "Not Found", {},
                                     _Bytes(b'{"error": "model not found"}'))

    monkeypatch.setattr(teacher, "_post", missing)
    monkeypatch.setattr(teacher, "loaded_model", lambda base: "other-model")
    with pytest.raises(teacher.TeacherError, match="other-model"):
        teacher.chat([], model="m")


def test_the_journal_answers_what_it_already_has(tmp_path, monkeypatch):
    path = str(tmp_path / "nested" / "journal.jsonl")
    journal = teacher.Journal(path)
    assert "k" not in journal
    monkeypatch.setattr(teacher, "chat",
                        lambda *a, **k: teacher.Reply("text", 1, 2, 0.5))
    first = teacher.ask(journal, "k", [{"role": "user", "content": "q"}], model="m",
                        log=None)
    assert (first.text, first.completion_tokens) == ("text", 2)
    # reopened from disk, the same question is answered from the page, not
    # the server
    again = teacher.Journal(path)
    assert "k" in again
    monkeypatch.setattr(teacher, "chat",
                        lambda *a, **k: pytest.fail("asked the server again"))
    messages = [{"role": "user", "content": "q"}]
    assert teacher.ask(again, "k", messages, model="m").text == "text"
    record = again.get("k")
    assert record["messages"] == messages
    assert record["reply"]["completion_tokens"] == 2


def test_a_changed_question_is_asked_again(tmp_path, monkeypatch):
    # the same key under a changed instruction or effort: the page is not
    # the answer, and the new reply supersedes the old one
    path = str(tmp_path / "journal.jsonl")
    journal = teacher.Journal(path)
    monkeypatch.setattr(teacher, "chat",
                        lambda *a, **k: teacher.Reply("old", 1, 2, 0.5))
    brief = [{"role": "system", "content": "be brief"},
             {"role": "user", "content": "q"}]
    teacher.ask(journal, "k", brief, model="m", effort="low", log=None)
    assert teacher.ask(journal, "k", brief, model="m", effort="low",
                       log=None).text == "old"
    assert teacher.same_request(journal.get("k"), brief, {"effort": "low"})

    monkeypatch.setattr(teacher, "chat",
                        lambda *a, **k: teacher.Reply("new", 1, 3, 0.5))
    long = [brief[0] | {"content": "be thorough"}, brief[1]]
    assert teacher.ask(journal, "k", long, model="m", effort="low",
                       log=None).text == "new"
    # the same words at another effort are another question too
    assert not teacher.same_request(journal.get("k"), long, {"effort": "high"})
    assert teacher.ask(journal, "k", long, model="m", effort="high",
                       log=None).text == "new"
    assert teacher.Journal(path).get("k")["reply"]["text"] == "new"


def test_decode_speed_over_a_batch():
    replies = [teacher.Reply("a", 0, 10, 1.0), teacher.Reply("b", 0, 30, 1.0)]
    assert teacher.tokens_per_second(replies) == pytest.approx(20.0)
    assert teacher.tokens_per_second([]) == 0.0
