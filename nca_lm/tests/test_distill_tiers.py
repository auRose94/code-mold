"""Distillation: grading tiers, retrying what failed, and building the gardens."""

import dataclasses
import json
import os

import pytest
from tokenizers import pre_tokenizers

from nca_lm import chatml, distill, teacher


def test_questions_are_read_one_per_line_and_deduplicated():
    text = ('1. Why is the sky blue?\n- How do birds fly?\n"Why is the sky blue?"\n\n'
            'This is not a question.\nWhat is 2+2?')
    assert distill.parse_questions(text) == [
        "Why is the sky blue?", "How do birds fly?", "What is 2+2?"]


def test_counts():
    assert distill.word_count("a b  c") == 3
    assert distill.sentence_count("One. Two! Three?") == 3
    assert distill.sentence_count("no end") == 0
    assert distill.sentence_count('He said "Stop." Then left.') == 2


def test_an_answer_is_graded_against_its_tier():
    one = distill.TIERS[0]
    assert distill.grade("Air scatters blue light more than red.", one) == []
    assert any("sentences" in p for p in distill.grade("One sentence. Two sentences.", one))
    assert any("too short" in p for p in distill.grade("Yes.", one))
    assert any("too long" in p for p in distill.grade("word " * 45 + ".", one))
    assert "refusal" in distill.grade("I'm sorry, I can't help with that.", one)
    assert "empty" in distill.grade("   ", one)


def test_the_tiers_form_a_ladder():
    bands = [t.band for t in distill.TIERS]
    assert bands == [8, 16, 32, 64, 128]
    for low, high in zip(distill.TIERS, distill.TIERS[1:]):
        assert low.min_words < high.min_words
        assert low.max_words < high.max_words
        assert low.max_tokens < high.max_tokens
    assert distill.tiers_for([8, 32]) == [distill.TIERS[0], distill.TIERS[2]]
    assert distill.TIERS[0].thinking is False and distill.TIERS[0].effort is None
    # xhigh and max spent the whole budget on thinking; no tier asks for them
    assert all(t.effort in (None, "low", "high") for t in distill.TIERS)
    # the long tiers say their length in words, at the effort that finishes
    assert [t.effort for t in distill.TIERS[3:]] == ["low", "low"]
    assert "words" in distill.TIERS[3].instruction and "words" in distill.TIERS[4].instruction


def _answer(sentences: int) -> str:
    """``sentences`` sentences of ten words each."""
    return " ".join(" ".join(["word"] * 9 + ["end."]) for _ in range(sentences)).strip()


LENGTHS = {"one-sentence": 1, "two-or-three-sentences": 2, "paragraph": 6,
           "thorough": 32, "complete": 60}


def _passing(tier):
    return _answer(LENGTHS[tier.name])


class _Scripted:
    """Answers from a script: what to say for a key's first and second ask."""

    def __init__(self, first, second=None):
        self.first, self.second, self.asked = first, second or {}, []

    def __call__(self, journal, key, messages, **kw):
        retry = key.endswith("/retry1")
        self.asked.append(key)
        script = self.second if retry else self.first
        text = script.get(key.replace("/retry1", ""), _passing(_tier_of(key)))
        reply = teacher.Reply(text, 10, distill.word_count(text), 0.1)
        # kept the way the real client keeps an exchange
        journal.add(key, {"messages": messages, "thinking": kw.get("thinking", False),
                          "effort": kw.get("effort"),
                          "reply": dataclasses.asdict(reply)})
        return reply


def _tier_of(key):
    name = key.split("/", 1)[1].replace("/retry1", "")
    return next(t for t in distill.TIERS if t.name == name)


def _questions(tmp_path):
    path = str(tmp_path / "questions.jsonl")
    distill.write_questions(path, [{"id": "q000000", "domain": "d",
                                    "question": "Why is the sky blue?"},
                                   {"id": "q000001", "domain": "d",
                                    "question": "How do birds fly?"}])
    return path


def test_a_tier_that_fails_is_asked_again_and_only_it(tmp_path):
    path = _questions(tmp_path)
    journal = teacher.Journal(str(tmp_path / "answers.jsonl"))
    bad = {"q000000/one-sentence": "One. Two. Three."}
    scripted = _Scripted(bad)
    report = distill.stage_answers(path, journal, model="m", log=None, ask=scripted,
                                   limit=1)
    assert report["kept"] == 1 and report["dropped"] == 0
    asked = [k for k in scripted.asked if k.startswith("q000000")]
    assert len(asked) == 6 and "q000000/one-sentence/retry1" in asked
    assert "q000000/paragraph/retry1" not in asked
    answers = distill.answers_for(journal, "q000000", distill.TIERS)
    assert sorted(answers) == sorted(LENGTHS)
    # the passing retry is the answer, not the failed first try
    assert distill.best_answer(journal, "q000000", distill.TIERS[0]) == _answer(1)


def test_answers_that_do_not_grow_are_all_asked_again_then_dropped(tmp_path):
    path = _questions(tmp_path)
    journal = teacher.Journal(str(tmp_path / "answers.jsonl"))
    # each passes its own tier: one sentence of 20 words, then two of 10
    wide = " ".join(["word"] * 19 + ["end."])
    narrow = " ".join(" ".join(["word"] * 4 + ["end."]) for _ in range(2))
    assert distill.grade(wide, distill.TIERS[0]) == []
    assert distill.grade(narrow, distill.TIERS[1]) == []
    stunted = {"q000000/one-sentence": wide,
               "q000000/two-or-three-sentences": narrow}
    scripted = _Scripted(stunted, second=stunted)
    report = distill.stage_answers(path, journal, model="m", log=None, ask=scripted,
                                   limit=1)
    assert (report["kept"], report["dropped"]) == (0, 1)
    # every tier is asked again, because on its own each one passed
    assert len([k for k in scripted.asked if k.endswith("/retry1")]) == len(distill.TIERS)
    assert distill.answers_for(journal, "q000000", distill.TIERS) is None


def test_a_question_the_journal_already_answers_is_not_asked_again(tmp_path):
    path = _questions(tmp_path)
    journal = teacher.Journal(str(tmp_path / "answers.jsonl"))
    distill.stage_answers(path, journal, model="m", log=None, ask=_Scripted({}), limit=1)
    scripted = _Scripted({})
    again = distill.stage_answers(path, journal, model="m", log=None, ask=scripted,
                                  limit=1)
    assert again["kept"] == 1 and scripted.asked == []


def test_an_answer_made_for_another_tier_definition_does_not_serve(tmp_path):
    path = _questions(tmp_path)
    journal = teacher.Journal(str(tmp_path / "answers.jsonl"))
    distill.stage_answers(path, journal, model="m", log=None, ask=_Scripted({}), limit=1)
    thorough = distill.TIERS[3]
    record = journal.get("q000000/thorough")
    assert distill.serves(record, thorough)
    # the tier is redefined: the old reply stays on the page, but is no
    # longer its answer, and the next run asks again
    changed = dataclasses.replace(thorough, instruction="Say more.")
    assert not distill.asked_as(record, changed)
    assert not distill.asked_as(record, dataclasses.replace(thorough, effort="xhigh"))
    older = record | {"messages": [{"role": "system", "content": "Say less."},
                                   *record["messages"][1:]]}
    journal.add("q000000/thorough", older)
    assert distill.best_answer(journal, "q000000", thorough) is None
    scripted = _Scripted({})
    again = distill.stage_answers(path, journal, model="m", log=None, ask=scripted, limit=1)
    assert again["kept"] == 1 and "q000000/thorough" in scripted.asked
    # a reply cut by the token budget is no answer, whatever it weighs
    cut = record | {"reply": record["reply"] | {"finish_reason": "length"}}
    assert not distill.serves(cut, thorough)
    assert not distill.serves(None, thorough)


def test_garden_one_per_tier_with_the_holdout_split_by_question(tmp_path):
    path = _questions(tmp_path)
    journal = teacher.Journal(str(tmp_path / "answers.jsonl"))
    distill.stage_answers(path, journal, model="m", log=None, ask=_Scripted({}))
    from nca_lm.data import train_tokenizer
    tok = train_tokenizer(chatml.render([{"role": "user", "content": "word end." * 30},
                                         {"role": "assistant", "content": "word end." * 30}]),
                          vocab_size=300)
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    out = str(tmp_path / "garden")
    manifest = distill.stage_garden(journal, out, tok, path, holdout_share=0.5,
                                    log=lambda *_: None)
    assert sorted(manifest["gardens"]) == ["128", "16", "32", "64", "8"]
    assert manifest["questions"] == {"train": 1, "holdout": 1}
    train, holdout = manifest["gardens"]["8"]["train"], manifest["gardens"]["8"]["holdout"]
    assert train["questions"] == 1 and holdout["questions"] == 1
    # the deepest tier says the most
    assert (manifest["gardens"]["128"]["train"]["tokens"]
            > manifest["gardens"]["8"]["train"]["tokens"])
    assert os.path.exists(os.path.join(out, "tokenizer.json"))
    import glob
    import numpy as np
    shard = sorted(glob.glob(os.path.join(train["dir"], "shard_*.npy")))[0]
    text = tok.decode(np.load(shard).tolist())
    assert text.startswith("<|im_start|>user\n")
    assert "<think></think>" in text and "Reasoning effort" not in text
    with open(os.path.join(out, "garden.json")) as f:
        assert json.load(f)["tiers"]["8"]["name"] == "one-sentence"
