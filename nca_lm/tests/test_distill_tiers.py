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


def test_the_students_own_tokenizer_reads_the_garden_as_the_driver_will(tmp_path):
    from nca_lm import chatml
    from nca_lm.conversation import render as driver_render
    path = _questions(tmp_path)
    journal = teacher.Journal(str(tmp_path / "answers.jsonl"))
    distill.stage_answers(path, journal, model="m", log=None, ask=_Scripted({}))
    tok = distill.student_tokenizer(journal, path, log=None)
    # the markers are single tokens, and the vocabulary was learned from the
    # kept answers (more than the bytes and the markers)
    for marker in (chatml.START, chatml.END, "<|eos|>"):
        assert tok.token_to_id(marker) is not None
        assert len(tok.encode(marker, add_special_tokens=False).ids) == 1
    assert tok.get_vocab_size() > 256 + 5
    assert chatml.stop_ids(tok) == [tok.token_to_id(chatml.END),
                                    tok.token_to_id("<|eos|>")]
    messages = [{"role": "user", "content": "Why is the sky blue?"},
                {"role": "assistant", "content": "word " * 40}]
    # the garden's whole-document ids are what the chat driver renders
    # message by message, opening included
    whole = chatml.turn_ids(messages, tok, add_generation_prompt=True)
    assert whole == driver_render(messages, tok, style="chatml")
    # and they decode back to their own bytes: the byte level's prefix
    # space would put an invented one after every marker
    assert tok.decode(whole, skip_special_tokens=False) == chatml.render(
        messages, add_generation_prompt=True)


def test_a_tokenizer_may_keep_the_default_behaviour_and_open_with_its_own_specials(tmp_path):
    from nca_lm.data import SPECIAL_TOKENS, train_tokenizer
    plain = train_tokenizer("some text to tokenise " * 5, vocab_size=280)
    assert plain.token_to_id("<|eos|>") is not None
    opened = train_tokenizer("some text to tokenise " * 5, vocab_size=280,
                             special_tokens=(*SPECIAL_TOKENS, "<|x|>"))
    assert opened.token_to_id("<|x|>") is not None
    assert opened.get_vocab_size() >= plain.get_vocab_size()


def test_nearest_tier_is_a_ratio_not_a_difference():
    centers = {"short": 20, "long": 45}
    assert distill.nearest_tier(29, centers) == "short"
    assert distill.nearest_tier(31, centers) == "long"
    assert distill.nearest_tier(0, centers) == ""


def test_a_dial_report_counts_what_ended_and_serves_its_own_tier():
    tiers = {8: distill.TIERS[0], 16: distill.TIERS[1], 32: distill.TIERS[2]}
    centers = {t.name: n for t, n in zip(tiers.values(), (20, 50, 130))}
    one = "Air scatters blue light more than red."
    two = one + " This is called Rayleigh scattering."
    paragraph = "word " * 59 + "end."  # 60 words, and never ended
    answers = [{"depth": 8, "text": one, "ended": True},
               {"depth": 8, "text": two, "ended": True},
               {"depth": 8, "text": "", "ended": False},
               {"depth": 16, "text": two, "ended": True},
               {"depth": 32, "text": paragraph, "ended": False}]
    report = distill.dial_report(answers, tiers, centers)
    eight, sixteen, thirty_two = (report["depths"][str(d)] for d in (8, 16, 32))
    assert eight["asked"] == 3 and eight["ended"] == pytest.approx(2 / 3)
    assert eight["words"] == 7 and eight["words_range"] == [0, 12]
    assert eight["serves"] == {"one-sentence": pytest.approx(1 / 3),
                               "two-or-three-sentences": pytest.approx(1 / 3),
                               "paragraph": 0.0}
    # the two-sentence answer reads as the shortest tier by length alone
    assert eight["nearest"]["one-sentence"] == pytest.approx(2 / 3)
    assert sixteen["own"] == 1.0 and sixteen["nearest_own"] == 0.0
    # passing the grade is not enough: the turn never ended
    assert thirty_two["serves"]["paragraph"] == 1.0 and thirty_two["own"] == 0.0
    assert report["own"] == pytest.approx((1 / 3 + 1 + 0) / 3)
    assert report["nearest_own"] == pytest.approx(2 / 9)
    table = distill.dial_table(report, "student")
    assert "T8      " in table and "  T32      " in table
    assert "serves: passes the tier's grade" in table
    assert distill.dial_table(report | {"depths": {}}, "nobody") == "nobody: nothing was asked"


def test_the_dial_asks_each_question_at_every_depth_and_grades_it(tmp_path):
    from tokenizers import Tokenizer
    path = _questions(tmp_path)
    journal = teacher.Journal(str(tmp_path / "answers.jsonl"))
    distill.stage_answers(path, journal, model="m", log=None, ask=_Scripted({}))
    out = str(tmp_path / "garden")
    manifest = distill.stage_garden(journal, out, distill.student_tokenizer(
        journal, path, log=None), path, holdout_share=0.5, log=lambda *_: None)
    tok = Tokenizer.from_file(os.path.join(out, "tokenizer.json"))
    said = {8: _answer(1), 16: _answer(2), 32: _answer(6)}
    asked_with = []

    def generate(prompt, depth, max_new):
        asked_with.append((list(prompt), depth, max_new))
        ended = depth != 32  # the paragraph runs on and is cut
        return tok.encode(said.get(depth, " "), add_special_tokens=False).ids, ended

    report = distill.stage_dial("unused", out, path, journal, generate=generate, log=None)
    holdout_id = manifest["holdout_questions"][0]
    assert report["questions"] == 1 and report["split"] == "holdout"
    assert [a["question"] for a in report["answers"]] == [holdout_id] * 5
    prompt = chatml.turn_ids([{"role": "user", "content":
                               next(r["question"] for r in distill.load_questions(path)
                                    if r["id"] == holdout_id)}], tok,
                             add_generation_prompt=True)
    assert asked_with[0] == (prompt, 8, report["budget"][8])
    assert [depth for _, depth, _ in asked_with] == [8, 16, 32, 64, 128]
    # the runway is twice what the tier taught, never under 64 tokens
    taught = len(tok.encode(_answer(32), add_special_tokens=False).ids)
    assert report["budget"][64] == 2 * taught and report["budget"][8] == 64
    student = report["student"]["depths"]
    assert [student[str(d)]["own"] for d in (8, 16, 32, 64, 128)] == [1, 1, 0, 0, 0]
    assert report["student"]["own"] == pytest.approx(0.4)
    assert report["teacher"]["own"] == 1.0  # they were kept for passing
    assert report["teacher"]["depths"]["128"]["words"] == 600
    # the questions it was taught on can be asked too
    trained = distill.stage_dial("unused", out, path, journal, split="train",
                                 generate=generate, log=None)
    assert trained["split"] == "train" and trained["questions"] == 1
    assert trained["answers"][0]["question"] != holdout_id
    # one depth of a five-tier garden: the ladder that kept the questions
    # is still the whole ladder's
    shallow = distill.stage_dial("unused", out, path, journal, bands=[8],
                                 generate=generate, log=None)
    assert asked_with[-1][1] == 8
    assert list(shallow["student"]["depths"]) == ["8"]
    assert shallow["budget"] == {8: 64}
    with pytest.raises(SystemExit, match="keeps no taught question"):
        distill.stage_dial("unused", out, path, teacher.Journal(
            str(tmp_path / "elsewhere.jsonl")), generate=generate, log=None)


NILE = {"id": "geo-nile", "domain": "geography",
        "statement": "The Nile flows through Egypt.",
        "question": "Which country does the Nile flow through?",
        "accept": ["Egypt", "the Arab Republic of Egypt"], "reject": ["Kenya"]}

MOON = {"id": "space-moon", "domain": "space and astronomy",
        "statement": "The Moon is Earth's only natural satellite.",
        "question": "What is Earth's only natural satellite?",
        "accept": ["Moon"], "reject": ["Mars", "Venus"],
        "paraphrases": ["Earth has one natural satellite, the Moon"],
        "negations": ["Earth's only natural satellite is not the Moon"]}


def test_a_proposed_fact_has_to_hold_together_before_it_is_put_to_rose():
    fact, problems, trimmed = distill.check_fact(MOON)
    assert fact is not None and problems == [] and trimmed == []
    assert fact.id == "space-moon" and fact.reject == ["Mars", "Venus"]
    # an accepted form the statement does not vouch for is trimmed, and
    # with it one that only repeats the question's words
    fact, problems, trimmed = distill.check_fact(
        MOON | {"accept": ["Moon", "Luna", "natural satellite"]})
    assert fact is not None and problems == [] and fact.accept == ["Moon"]
    assert trimmed == ["accepted form 'Luna' is not in the statement",
                       "accepted form 'natural satellite' only repeats the question"]
    # a fact left with nothing accepted is refused
    assert distill.check_fact(MOON | {"accept": ["Luna"]})[:2] == \
        (None, ["no accepted form is left in the statement"])
    # a bare statement, accepted form trimmed away by nothing, reads as
    # food: a fact is always relevant to its own question
    assert distill.check_fact(MOON | {"question": "Why is the sky blue?"})[0] is not None
    # and no rejected form may be in the statement
    problems = distill.check_fact(MOON | {"reject": ["Earth's only natural satellite"]})[1]
    assert problems[0] == "the statement itself is salt for its question"
    assert problems[1].startswith("rejected form ") and problems[1].endswith(" is in the statement")
    assert distill.check_fact(MOON | {"reject": ["a star"]})[0] is not None
    # a malformed one never reaches the verifier
    assert distill.check_fact({"id": "x"})[0] is None
    assert distill.check_fact(MOON | {"accept": "Moon"})[0] is None
    # a negation the verifier would read as food is trimmed, not kept
    fact, problems, trimmed = distill.check_fact(
        MOON | {"negations": ["The Moon is not a planet", MOON["negations"][0]]})
    assert fact is not None and problems == []
    assert fact.negations == [MOON["negations"][0]]
    assert trimmed == ["negation 'The Moon is not a planet' reads as food"]


def test_proposed_facts_are_kept_once_and_the_rest_is_written_down(tmp_path, monkeypatch):
    from nca_lm import truth
    bones = {"id": "body-bones", "domain": "health",
             "statement": "The adult human body has 206 bones.",
             "question": "How many bones are in the adult human body?",
             "accept": ["206"], "reject": ["201"]}
    twice = MOON | {"id": "space-moon-again"}
    lines = [json.dumps(MOON), "```", "not json at all",
             json.dumps(bones), json.dumps(twice),
             json.dumps(MOON | {"id": "space-luna", "accept": ["Luna"]}),
             json.dumps(NILE)]
    calls = []

    def chat(messages, **kw):
        calls.append(kw["seed"])
        return teacher.Reply("\n".join(lines), 10, 100, 0.1)

    monkeypatch.setattr(teacher, "chat", chat)
    out = str(tmp_path / "facts.proposed.jsonl")
    journal = teacher.Journal(str(tmp_path / "facts.jsonl"))
    report = distill.stage_facts(out, journal, "m", seed=0, log=None,
                                 domains=["space and astronomy", "history"])
    assert calls == [0, 0]  # asked once a domain
    assert [f.id for f in report["kept"]] == ["space-moon", "body-bones", "geo-nile"]
    assert [f.domain for f in report["kept"]] == ["space and astronomy"] * 3
    # the second domain was handed the same lines: repeats are refused
    assert [d["problems"] for d in report["dropped"][:2]] == [
        ["the statement is already proposed"],
        ["no accepted form is left in the statement"]]
    assert len(report["dropped"]) == 7  # the same lines refused again
    assert [f.id for f in truth.load_facts(out)] == ["space-moon", "body-bones", "geo-nile"]
    assert os.path.exists(str(tmp_path / "facts.proposed.dropped.jsonl"))
    # a kept fact that lost a form says which
    assert report["trimmed"] == [{"id": "geo-nile", "trimmed": [
        "accepted form 'the Arab Republic of Egypt' is not in the statement"]}]
    with open(str(tmp_path / "facts.proposed.trimmed.jsonl")) as f:
        assert [json.loads(line)["id"] for line in f] == ["geo-nile"]
    # a journal that already holds the exchange asks nothing again
    again = distill.stage_facts(out, journal, "m", seed=0, log=None,
                                domains=["space and astronomy", "history"])
    assert calls == [0, 0] and len(again["kept"]) == 3
