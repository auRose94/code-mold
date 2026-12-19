"""Distil a tiered conversation set from the local teacher.

Five stages; the first three and the last resume through a journal:

    questions   the teacher writes questions across a list of domains
    answers     every question is answered at every tier: one sentence, two
                or three, a paragraph, a thorough answer, the most complete
                one the teacher can give
    garden      each tier's question-answer pairs become a garden, so that
                ``train.py --band-garden`` teaches band d on tier d
    dial        the student is asked each held-out question at every depth,
                and what it says is graded against every tier
    facts       the teacher proposes true statements for the reward
                (``nca_lm/truth.py``'s schema), each checked before it is
                put to Rose; nothing is a fact until she has read it

The student never sees what named the tier. The length instruction reaches
the teacher as a system message and is dropped from the student's document,
so at generation time only the field's depth says how much to answer. The
teacher's own effort dial (off, low, high) follows the tier up to a
paragraph; the two longest tiers ask for their length in words at effort
low, because past that a higher effort spends more on thinking than on
answering, and runs past the budget.

    python3 -m nca_lm.distill questions --out data/distill/questions.jsonl \\
        --journal data/distill/questions.journal.jsonl
    python3 -m nca_lm.distill answers --questions data/distill/questions.jsonl \\
        --journal data/distill/answers.journal.jsonl --limit 2000
    python3 -m nca_lm.distill garden --questions data/distill/questions.jsonl \\
        --journal data/distill/answers.journal.jsonl --out-dir data/distill/garden
    python3 -m nca_lm.distill dial --model model.pt --garden data/distill/garden \\
        --questions data/distill/questions.jsonl \\
        --journal data/distill/answers.journal.jsonl
    python3 -m nca_lm.distill facts --out data/distill/facts.proposed.jsonl \\
        --journal data/distill/facts.journal.jsonl
"""

import argparse
import dataclasses
import json
import math
import os
import random
import re
import statistics
import sys
from dataclasses import dataclass

DOMAINS = (
    "everyday science", "nature and animals", "the human body and health",
    "technology and computers", "programming", "history", "geography",
    "food and cooking", "mathematics and logic", "language and words",
    "art and music", "games and play", "feelings and getting along with people",
    "practical everyday advice", "space and astronomy", "sports and movement",
    "travel and places", "money and everyday economics", "crafts and making things",
    "philosophy for beginners", "books and stories", "music practice",
    "plants and gardening", "weather and climate", "transport and how machines work",
)

QUESTION_PROMPT = (
    "Write {n} clear, self-contained questions about {domain}, one per line, "
    "no numbering, no answers. Mix easy questions a child could ask with "
    "questions that need real explanation. Do not repeat a question.")


@dataclass(frozen=True)
class Tier:
    band: int
    name: str
    instruction: str
    min_words: int
    max_words: int
    max_tokens: int
    thinking: bool = True
    effort: str | None = None
    min_sentences: int = 0
    max_sentences: int = 0


TIERS = (
    Tier(8, "one-sentence",
         "Answer in one sentence of at most 25 words.",
         3, 40, 80, thinking=False, min_sentences=1, max_sentences=1),
    Tier(16, "two-or-three-sentences",
         "Answer in two or three sentences, at most 60 words.",
         10, 80, 200, thinking=True, effort="low",
         min_sentences=2, max_sentences=3),
    Tier(32, "paragraph",
         "Give a complete answer in one paragraph of about 80 to 150 words.",
         50, 220, 800, thinking=True, effort="high"),
    # The two longest tiers ask for their length in words, at effort low: on
    # the pilot it was the more reliable setting as well as the cheaper one.
    # At xhigh and max the teacher thought past every budget that left room
    # to answer (1,100 and 2,200 tokens, all spent before the first word); at
    # high it finished 11 of 24 answers inside the budget; at low, 24 of 24.
    Tier(64, "thorough",
         "Give a thorough answer of three to five paragraphs, about 300 to "
         "400 words, with at least one concrete example.",
         230, 460, 2000, thinking=True, effort="low"),
    Tier(128, "complete",
         "Give the most complete answer you can, about 600 to 800 words: "
         "the main points, examples, common misconceptions and caveats.",
         500, 1100, 4000, thinking=True, effort="low"),
)

_REFUSAL = re.compile(
    r"^(i('m| am)? (sorry|unable|not able)|i (can't|cannot|can not)|as an ai)\b",
    re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*(?=\s|$)")
_NUMBERED = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+")


def word_count(text: str) -> int:
    return len(text.split())


def sentence_count(text: str) -> int:
    """Sentence ends followed by a space or the end of the text. An
    approximation, fooled by abbreviations: enough to tell one sentence
    from three."""
    return len(_SENTENCE_END.findall(text.strip()))


def is_refusal(text: str) -> bool:
    return bool(_REFUSAL.match(text.strip()))


def parse_questions(text: str) -> list[str]:
    """One question per line, as asked. Numbering, bullets and surrounding
    quotes are dropped; blanks and repeats are not questions."""
    out, seen = [], set()
    for raw in text.splitlines():
        line = _NUMBERED.sub("", raw.strip()).strip().strip('"').strip()
        if not line or not line.endswith("?"):
            continue
        fingerprint = " ".join(line.lower().split())
        if fingerprint not in seen:
            seen.add(fingerprint)
            out.append(line)
    return out


def grade(answer: str, tier: Tier) -> list[str]:
    """Why an answer does not serve its tier; empty when it does."""
    problems = []
    words = word_count(answer)
    if not answer.strip():
        problems.append("empty")
    if is_refusal(answer):
        problems.append("refusal")
    if words < tier.min_words:
        problems.append(f"too short ({words} words, wants {tier.min_words})")
    if words > tier.max_words:
        problems.append(f"too long ({words} words, wants at most {tier.max_words})")
    if tier.max_sentences:
        sentences = sentence_count(answer)
        if not tier.min_sentences <= sentences <= tier.max_sentences:
            problems.append(f"{sentences} sentences, wants "
                            f"{tier.min_sentences} to {tier.max_sentences}")
    return problems


def ladder_ok(answers: dict) -> bool:
    """Each tier says more than the one before it."""
    counts = [word_count(answers[t.name]) for t in TIERS if t.name in answers]
    return len(counts) >= 2 and all(b > a for a, b in zip(counts, counts[1:]))


def key(question_id: str, tier: Tier) -> str:
    return f"{question_id}/{tier.name}"


def asked_as(record: dict, tier: Tier) -> bool:
    """Whether a journaled reply was asked for this tier as it is defined
    now: its instruction, thinking switch and effort. A tier changed since
    the reply was written leaves the reply on the page, out of the garden."""
    messages = record.get("messages") or []
    return (bool(messages) and messages[0].get("content") == tier.instruction
            and bool(record.get("thinking")) == tier.thinking
            and record.get("effort") == tier.effort)


def serves(record: dict | None, tier: Tier) -> bool:
    """Whether a journaled reply is the tier's answer: asked for the tier as
    defined now, ended on its own (not cut by the token budget, which can
    still land inside the word range), and passing the grade."""
    reply = record["reply"] if record is not None else None
    return bool(reply) and asked_as(record, tier) \
        and reply["finish_reason"] != "length" and not grade(reply["text"], tier)


def best_answer(journal, question_id: str, tier: Tier) -> str | None:
    """The tier's answer that serves: the second try if one does, else the
    first if it does, else nothing."""
    for suffix in ("/retry1", ""):
        record = journal.get(key(question_id, tier) + suffix)
        if serves(record, tier):
            return record["reply"]["text"].strip()
    return None


def answers_for(journal, question_id: str, tiers) -> dict | None:
    """``{tier name: answer}`` when every tier passed and each says more
    than the one before; None otherwise."""
    answers = {t.name: best_answer(journal, question_id, t) for t in tiers}
    if any(answer is None for answer in answers.values()):
        return None
    return answers if ladder_ok(answers) else None


def tiers_for(bands=None) -> list:
    return [t for t in TIERS if not bands or t.band in bands]


def load_questions(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_questions(path: str, rows: list) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# --- stage: questions -----------------------------------------------------


def stage_questions(out: str, journal, model: str, per_domain: int = 30,
                    limit: int | None = None, seed: int = 0, log=print, **kw) -> list:
    """The teacher's questions, deduplicated across domains, as
    ``{"id", "domain", "question"}`` rows."""
    from nca_lm import teacher
    log = log or (lambda *_: None)
    rng = random.Random(seed)
    domains = list(DOMAINS)
    rng.shuffle(domains)
    rows, seen = [], set()
    for domain in domains:
        if limit is not None and len(rows) >= limit:
            break
        reply = teacher.ask(
            journal, f"questions/{domain}",
            [{"role": "user",
              "content": QUESTION_PROMPT.format(n=per_domain, domain=domain)}],
            model=model, thinking=False, max_tokens=1200, temperature=0.9,
            seed=seed, log=None, **kw)
        found = parse_questions(reply.text)
        if log:
            log(f"questions/{domain}: {len(found)} questions")
        for question in found:
            fingerprint = " ".join(question.lower().split())
            if fingerprint not in seen:
                seen.add(fingerprint)
                rows.append({"id": f"q{len(rows):06d}", "domain": domain,
                             "question": question})
    rows = rows[:limit] if limit is not None else rows
    write_questions(out, rows)
    log(f"questions: {len(rows)} from {len({r['domain'] for r in rows})} domains -> {out}")
    return rows


# --- stage: answers -------------------------------------------------------


def stage_answers(questions_path: str, journal, model: str, bands=None,
                  limit: int | None = None, log=print, ask=None, **kw) -> dict:
    """Every question answered at every tier, written to the journal under
    ``<question id>/<tier name>``.

    A tier whose answer fails its grade is asked again, colder, under
    ``/retry1``; if every tier passed but the answers do not grow from tier
    to tier, all of them are asked again. A question is kept when, after
    that, every tier passes and each says more than the last. A question
    the journal already answers is not asked again.
    """
    from nca_lm import teacher
    log = log or (lambda *_: None)
    ask = ask or teacher.ask
    tiers = tiers_for(bands)
    rows = load_questions(questions_path)
    rows = rows[:limit] if limit is not None else rows
    kept, dropped, spent = 0, 0, 0
    for n, row in enumerate(rows, 1):
        question = [{"role": "user", "content": row["question"]}]

        def request(tier: Tier, retry: bool):
            messages = [{"role": "system", "content": tier.instruction}] + question
            return ask(journal, key(row["id"], tier) + ("/retry1" if retry else ""),
                       messages, model=model, thinking=tier.thinking,
                       effort=tier.effort, max_tokens=tier.max_tokens,
                       temperature=0.3 if retry else 0.7, log=None, **kw)

        if answers_for(journal, row["id"], tiers):
            kept += 1
            continue
        for tier in tiers:
            spent += request(tier, retry=False).completion_tokens
        if any(best_answer(journal, row["id"], t) is None for t in tiers):
            again = [t for t in tiers if best_answer(journal, row["id"], t) is None]
        else:
            # every tier passed on its own and still do not grow together
            again = [] if answers_for(journal, row["id"], tiers) else tiers
        for tier in again:
            spent += request(tier, retry=True).completion_tokens
        if answers_for(journal, row["id"], tiers):
            kept += 1
        else:
            dropped += 1
        if log and (n % 20 == 0 or n == len(rows)):
            log(f"answers: {n}/{len(rows)} questions, {kept} kept, {dropped} "
                f"dropped, {spent:,} completion tokens asked this run")
    log(f"answers: {kept} questions with every tier growing, {dropped} without")
    return {"kept": kept, "dropped": dropped, "completion_tokens": spent}


# --- stage: garden --------------------------------------------------------


def stage_garden(journal, out_dir: str, tokenizer, questions_path: str,
                 bands=None, holdout_share: float = 0.05, seed: int = 0,
                 shard_tokens: int = 262144, log=print) -> dict:
    """A garden per tier under ``out_dir``. The holdout is split by
    question and the split is shared by every tier, so the same question is
    never in one tier's training data and another's holdout."""
    from nca_lm import chatml
    from nca_lm.code_garden import ShardWriter
    log = log or (lambda *_: None)
    questions = {r["id"]: r["question"] for r in load_questions(questions_path)}
    tiers = tiers_for(bands)
    kept = [qid for qid in questions if answers_for(journal, qid, tiers)]
    rng = random.Random(seed)
    rng.shuffle(kept)
    n_hold = max(1, round(len(kept) * holdout_share))
    holdout, train = kept[:n_hold], kept[n_hold:]

    def document(question_id: str, tier: Tier) -> list:
        answer = best_answer(journal, question_id, tier)
        return chatml.turn_ids(
            [{"role": "user", "content": questions[question_id]},
             {"role": "assistant", "content": answer}], tokenizer)

    os.makedirs(out_dir, exist_ok=True)
    tokenizer.save(os.path.join(out_dir, "tokenizer.json"))
    gardens = {}
    for tier in tiers:
        info = {}
        for part, ids in (("train", train), ("holdout", holdout)):
            directory = os.path.join(out_dir, f"tier{tier.band}") + (
                "" if part == "train" else "/holdout")
            writer = ShardWriter(directory, shard_tokens)
            for question_id in ids:
                writer.add(document(question_id, tier))
            writer.close()
            info[part] = {"dir": directory, "shards": writer.n_shards,
                          "tokens": writer.total, "questions": len(ids)}
            log(f"tier {tier.band} {part}: {writer.total:,} tokens in "
                f"{writer.n_shards} shards ({len(ids)} questions)")
        gardens[str(tier.band)] = info
    manifest = {
        "tiers": {str(t.band): {"name": t.name, "instruction": t.instruction,
                                "effort": t.effort, "thinking": t.thinking}
                  for t in tiers},
        "questions": {"train": len(train), "holdout": len(holdout)},
        "gardens": gardens, "seed": seed, "holdout_questions": holdout,
    }
    with open(os.path.join(out_dir, "garden.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def student_tokenizer(journal, questions_path: str, bands=None,
                      vocab: int = 32768, log=print):
    """The student's own tokenizer: a byte-level BPE of ``vocab`` tokens
    trained on the garden it will read, with the ChatML markers as single
    tokens.

    Not the teacher's vocabulary: its 248,077 tokens read prose at 4.47
    bytes a token but spend 127M parameters on embedding and readout at
    D=256, where 32K spends 17M. Saved beside the gardens by
    ``stage_garden``, and read the same by ``chat.py --style chatml``.
    """
    from nca_lm import chatml
    from nca_lm.data import SPECIAL_TOKENS, train_tokenizer
    log = log or (lambda *_: None)
    questions = {r["id"]: r["question"] for r in load_questions(questions_path)}
    tiers = tiers_for(bands)
    kept = [qid for qid in questions if answers_for(journal, qid, tiers)]
    texts = [chatml.render([{"role": "user", "content": questions[qid]},
                            {"role": "assistant",
                             "content": best_answer(journal, qid, tier)}])
             for qid in kept for tier in tiers]
    tokenizer = train_tokenizer("\n\n".join(texts), vocab_size=vocab,
                                special_tokens=(*SPECIAL_TOKENS, chatml.START,
                                                 chatml.END),
                                prefix_space=False)
    log(f"student tokenizer: {tokenizer.get_vocab_size():,} tokens trained on "
        f"{len(texts):,} documents")
    return tokenizer


# --- stage: dial -----------------------------------------------------------


def nearest_tier(words: int, centers: dict) -> str:
    """The tier whose taught median length (in words) is nearest ``words``,
    as a ratio: thirty words is as near a tier centred on twenty as one
    centred on forty-five. Nothing said is nearest nothing."""
    if words <= 0:
        return ""
    return min(centers, key=lambda name: abs(math.log(words) - math.log(centers[name])))


def dial_report(answers: list, tiers: dict, centers: dict) -> dict:
    """What was said at each depth.

    ``answers`` holds one ``{"depth", "text", "ended"}`` a question
    (``ended``: the turn closed itself and was not cut by the token
    budget), ``tiers`` maps each depth to the tier its band was taught,
    and ``centers`` is each tier's taught median in words. An answer
    *serves* a tier when it passes that tier's grade, and is *nearest* the
    tier whose taught length it is closest to. ``own`` is the share that
    ended and serve their own tier: an answer that never ended is no hit,
    whatever it had said by then."""
    names = [t.name for t in tiers.values()]
    depths = {}
    for depth, tier in tiers.items():
        rows = [a for a in answers if a["depth"] == depth]
        if not rows:
            continue

        def share(test, rows=rows):
            return sum(test(a) for a in rows) / len(rows)

        counts = [word_count(a["text"]) for a in rows]
        near = {name: share(lambda a, name=name:
                            nearest_tier(word_count(a["text"]), centers) == name)
                for name in names}
        depths[str(depth)] = {
            "asked": len(rows),
            "ended": share(lambda a: a["ended"]),
            "words": statistics.median(counts),
            "words_range": [min(counts), max(counts)],
            "sentences": statistics.median(sentence_count(a["text"]) for a in rows),
            "serves": {t.name: share(lambda a, t=t: not grade(a["text"], t))
                       for t in tiers.values()},
            "nearest": near,
            "own": share(lambda a, tier=tier: a["ended"] and not grade(a["text"], tier)),
            "nearest_own": near[tier.name],
        }
    out = {"depths": depths}
    for name in ("own", "nearest_own"):
        out[name] = (sum(d[name] for d in depths.values()) / len(depths)
                     if depths else 0.0)
    return out


def dial_table(report: dict, label: str) -> str:
    """A report as text: a row a depth, then what each row serves and what
    it is nearest, as shares of the row."""
    depths = report["depths"]
    if not depths:
        return f"{label}: nothing was asked"
    lines = [f"{label}: ended and serving its own tier {report['own']:.0%}, "
             f"nearest its own {report['nearest_own']:.0%}"]
    lines.append(f"  {'depth':<8}{'ended':>7}  {'words median (range)':<20}{'sent':>5}"
                 f"{'own':>6}{'near':>6}")
    for depth, d in depths.items():
        words = f"{d['words']:.0f} ({d['words_range'][0]}-{d['words_range'][1]})"
        lines.append(f"  T{depth:<7}{d['ended']:>7.0%}  {words:<20}"
                     f"{d['sentences']:>5.0f}{d['own']:>6.0%}{d['nearest_own']:>6.0%}")
    first = next(iter(depths.values()))
    names = list(first["serves"])
    for title, key in (("serves: passes the tier's grade", "serves"),
                       ("nearest: closest to the tier's taught length", "nearest")):
        lines.append(f"  {title}")
        lines.append(f"  {'depth':<8}"
                     + "".join(f"{name.split('-')[0]:>11}" for name in names))
        for depth, d in depths.items():
            lines.append(f"  T{depth:<7}"
                         + "".join(f"{d[key][name]:>11.0%}" for name in names))
    return "\n".join(lines)


def stage_dial(model_path: str, garden_dir: str, questions_path: str, journal,
               bands=None, split: str = "holdout", limit: int | None = None,
               runway: float = 2.0, device: str = "auto", log=print,
               generate=None) -> dict:
    """Ask the student each question of the garden's ``split`` at every
    depth, greedily and until the block ends, and grade what it says
    against every tier; the teacher's own answers to the same questions are
    graded beside them.

    An answer is cut after ``runway`` times its tier's taught median, in
    the student's tokens, and then counts as never having ended.
    ``generate(prompt_ids, depth, max_new) -> (new ids, ended)`` stands in
    for the model."""
    from nca_lm import chatml
    from nca_lm.conversation import render
    from tokenizers import Tokenizer
    log = log or (lambda *_: None)
    with open(os.path.join(garden_dir, "garden.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    taught_tiers = {int(b): next(t for t in TIERS if t.name == info["name"])
                    for b, info in sorted(manifest["tiers"].items(),
                                          key=lambda kv: int(kv[0]))}
    tiers = {b: t for b, t in taught_tiers.items() if not bands or b in bands}
    tokenizer = Tokenizer.from_file(os.path.join(garden_dir, "tokenizer.json"))
    questions = {r["id"]: r["question"] for r in load_questions(questions_path)}
    holdout = sorted(manifest["holdout_questions"])
    # what the garden kept: every tier passing, against the whole ladder
    kept = [qid for qid in questions
            if answers_for(journal, qid, list(taught_tiers.values()))]
    taught = [qid for qid in kept if qid not in holdout]
    if not taught:
        raise SystemExit(f"{getattr(journal, 'path', 'the journal')} keeps no taught "
                         "question for this garden: is it the journal the garden "
                         "was built from?")
    asked = holdout if split == "holdout" else taught
    if limit is not None:
        asked = asked[:limit]
    # what each tier taught, on the questions it taught: its median answer,
    # in words and in the student's tokens
    centers, budget = {}, {}
    for depth, tier in tiers.items():
        said = [best_answer(journal, qid, tier) for qid in taught]
        centers[tier.name] = statistics.median(word_count(text) for text in said)
        budget[depth] = max(64, round(runway * statistics.median(
            len(tokenizer.encode(text, add_special_tokens=False).ids) for text in said)))
    if generate is None:
        import torch
        from generate import load_model
        model, tokenizer = load_model(
            model_path, device=("cuda" if device == "auto" and torch.cuda.is_available()
                                else "cpu" if device == "auto" else device),
            tokenizer_path=os.path.join(garden_dir, "tokenizer.json"))
        stops, place = chatml.stop_ids(tokenizer), next(model.parameters()).device

        def generate(prompt_ids, depth, max_new):
            out = model.generate(
                torch.tensor([prompt_ids], device=place), max_new_tokens=max_new,
                temperature=0.0, top_k=None, repetition_penalty=1.0, seed=0,
                steps=depth, stop_ids=stops)[0, len(prompt_ids):].tolist()
            end = next((i for i, t in enumerate(out) if t in stops), len(out))
            return out[:end], end < len(out)
    student, teacher = [], []
    for qid in asked:
        prompt = render([{"role": "user", "content": questions[qid]}], tokenizer,
                        add_generation_prompt=True, style="chatml")
        for depth, tier in tiers.items():
            ids, ended = generate(prompt, depth, budget[depth])
            student.append({"question": qid, "depth": depth, "ended": ended,
                            "tokens": len(ids),
                            "text": tokenizer.decode(ids, skip_special_tokens=True).strip()})
            teacher.append({"question": qid, "depth": depth, "ended": True,
                            "text": best_answer(journal, qid, tier)})
        done = len(student) // len(tiers)
        if done % 5 == 0 or done == len(asked):
            log(f"dial: {done}/{len(asked)} questions asked at {len(tiers)} depths")
    return {"model": model_path, "garden": garden_dir, "split": split,
            "questions": len(asked), "runway": runway, "budget": budget,
            "centers": centers, "answers": student,
            "student": dial_report(student, tiers, centers),
            "teacher": dial_report(teacher, tiers, centers)}


# --- stage: facts ----------------------------------------------------------

# Domains a checkable, settled fact can live in, each with the prefix its
# ids take. The rest of DOMAINS (advice, feelings, stories, play) hold few
# truths a lexical verifier can check.
FACT_DOMAINS = {
    "everyday science": "science", "nature and animals": "nature",
    "the human body and health": "body", "technology and computers": "tech",
    "programming": "programming", "history": "history", "geography": "geo",
    "food and cooking": "food", "mathematics and logic": "math",
    "language and words": "language", "space and astronomy": "space",
    "sports and movement": "sport",
    "money and everyday economics": "money", "plants and gardening": "plants",
    "weather and climate": "weather",
    "transport and how machines work": "transport", "art and music": "art",
}

FACT_PROMPT = (
    "Write {n} true facts about {domain}, one JSON object per line and no "
    "other text. Each object has exactly these fields: \"id\" (short, "
    "kebab-case, starting with \"{prefix}-\"), \"statement\" (one sentence), "
    "\"domain\" (\"{domain}\"), \"question\" (a natural question whose answer "
    "is the statement), \"accept\" (one to four short phrases, each appearing "
    "in the statement, any one of which shows that an answer states the "
    "fact: a number with what it counts, a name, a date), \"reject\" (up to "
    "four common wrong answers, each contradicting the statement), "
    "\"paraphrases\" (one or two restatements of the statement), "
    "\"negations\" (the statement denied, the denied phrase after the "
    "\"not\"). Every fact must be checkable, settled and uncontroversial: "
    "nothing that changes over time (prices, records, who holds an office, "
    "the ages of living people), nothing statistical without a source, no "
    "opinions. Mix ones a child could check with ones that need real "
    "knowledge, and do not repeat a fact.")


def parse_facts(text: str) -> list[dict]:
    """The JSON objects in the teacher's answer, one a line. A line that is
    not one (a fence, a stray sentence) is passed over."""
    out = []
    for line in text.splitlines():
        line = line.strip().strip("`")
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def check_fact(obj: dict) -> tuple:
    """``(fact, problems, trimmed)`` for one proposed fact: ``fact`` is None
    when a problem keeps it out.

    What is put to Rose has to hold together on its own terms. An accepted
    form is kept only if it is in the statement it vouches for (so "8
    minutes" goes when the statement says "eight minutes") and does not
    merely repeat the question's own words (so an answer that only echoes
    the question is never food); a fact left with no accepted form is
    refused. No rejected form may be in the statement, and the verifier
    has to read the statement as food for its question. A negation the
    verifier would not read as salt is trimmed too, since the fact stands
    without it. What was trimmed is said, and nothing trimmed is fatal
    unless it emptied the fact."""
    from nca_lm import truth
    problems = list(truth.validate_fact(obj))
    if problems:
        return None, problems, []
    lists = {name: [s.strip() for s in obj.get(name) or []]
             for name in ("accept", "reject", "paraphrases", "negations")}
    try:
        fact = truth.Fact(id=obj["id"].strip(), statement=obj["statement"].strip(),
                          domain=obj["domain"].strip(),
                          question=obj["question"].strip(), **lists)
    except (TypeError, AttributeError) as e:
        return None, [f"a field of the wrong kind ({e})"], []
    said = " ".join(fact.statement.casefold().split())
    asked = " ".join(fact.question.casefold().split())
    unbacked = [a for a in fact.accept
                if " ".join(a.casefold().split()) not in said]
    echo = [a for a in fact.accept if a not in unbacked
            and " ".join(a.casefold().split()) in asked]
    trimmed = [f"accepted form {a!r} is not in the statement" for a in unbacked]
    trimmed += [f"accepted form {a!r} only repeats the question" for a in echo]
    if unbacked or echo:
        fact = dataclasses.replace(
            fact, accept=[a for a in fact.accept if a not in unbacked and a not in echo])
    if not fact.accept:
        return None, ["no accepted form is left in the statement"], trimmed

    def verdict_label(text, fact=fact):
        return truth.verdict(text, fact.question, [fact]).label

    if verdict_label(fact.statement) != "food":
        problems.append(f"the statement itself is "
                        f"{verdict_label(fact.statement)} for its question")
    for form in fact.reject:
        if " ".join(form.casefold().split()) in said:
            problems.append(f"rejected form {form!r} is in the statement")
    weak = [form for form in fact.negations if verdict_label(form) != "salt"]
    trimmed += [f"negation {form!r} reads as {verdict_label(form)}" for form in weak]
    if weak:
        fact = dataclasses.replace(
            fact, negations=[n for n in fact.negations if n not in weak])
    return (None, problems, trimmed) if problems else (fact, [], trimmed)


def stage_facts(out: str, journal, model: str, per_domain: int = 20,
                domains=None, seed: int = 0, log=print, ask=None, **kw) -> dict:
    """The teacher's proposed facts, each one checked before it is
    proposed: ``{"kept": [Fact], "dropped": [...], "trimmed": [...]}``.
    What is kept is written to ``out``, what was refused with its reasons
    to ``out`` with ``.dropped`` before its suffix, and what was trimmed
    from a kept fact to the one with ``.trimmed``. Nothing here is a fact
    for the reward until Rose has read it."""
    from nca_lm import teacher
    log = log or (lambda *_: None)
    ask = ask or teacher.ask
    kept, dropped, trimmed_notes = [], [], []
    seen_ids, seen_statements = set(), set()
    for domain in (domains or FACT_DOMAINS):
        reply = ask(
            journal, f"facts/{domain}",
            [{"role": "user", "content": FACT_PROMPT.format(
                n=per_domain, domain=domain, prefix=FACT_DOMAINS[domain])}],
            model=model, thinking=False, max_tokens=2600, temperature=0.8,
            seed=seed, log=None, **kw)
        proposed = parse_facts(reply.text)
        good = 0
        for obj in proposed:
            fact, problems, trimmed = check_fact(obj | {"domain": domain})
            if fact is not None:
                said = " ".join(fact.statement.lower().split())
                if fact.id in seen_ids:
                    fact, problems = None, [f"the id {fact.id} is already taken"]
                elif said in seen_statements:
                    fact, problems = None, ["the statement is already proposed"]
            if fact is None:
                dropped.append({"domain": domain, "fact": obj, "problems": problems})
                continue
            seen_ids.add(fact.id)
            seen_statements.add(said)
            kept.append(fact)
            good += 1
            if trimmed:
                trimmed_notes.append({"id": fact.id, "trimmed": trimmed})
        log(f"facts/{domain}: {good} kept of {len(proposed)} lines")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for fact in kept:
            f.write(json.dumps(dataclasses.asdict(fact), ensure_ascii=False) + "\n")
    stem, dot, suffix = out.rpartition(".")
    for name, rows in (("dropped", dropped), ("trimmed", trimmed_notes)):
        with open(f"{stem}.{name}.{suffix}", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    log(f"facts: {len(kept)} kept, {len(dropped)} refused, "
        f"{len(trimmed_notes)} trimmed -> {out}")
    return {"kept": kept, "dropped": dropped, "trimmed": trimmed_notes}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    q = sub.add_parser("questions")
    q.add_argument("--out", required=True)
    q.add_argument("--journal", required=True)
    q.add_argument("--model", default="Qwen4-35B-A3B-UD-Q4_K_XL-Loom")
    q.add_argument("--per-domain", type=int, default=30)
    q.add_argument("--limit", type=int, default=None)
    q.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("answers")
    a.add_argument("--questions", required=True)
    a.add_argument("--journal", required=True)
    a.add_argument("--model", default="Qwen4-35B-A3B-UD-Q4_K_XL-Loom")
    a.add_argument("--bands", default=None, help="e.g. 8,16,32")
    a.add_argument("--limit", type=int, default=None)
    g = sub.add_parser("garden")
    g.add_argument("--journal", required=True)
    g.add_argument("--questions", required=True)
    g.add_argument("--tokenizer", default=None,
                   help="an existing tokenizer.json (default: train the "
                        "student's own, --vocab tokens, on the garden)")
    g.add_argument("--vocab", type=int, default=32768)
    g.add_argument("--out-dir", required=True)
    g.add_argument("--bands", default=None)
    g.add_argument("--holdout-share", type=float, default=0.05)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--shard-tokens", type=int, default=262144)
    d = sub.add_parser("dial")
    d.add_argument("--model", required=True)
    d.add_argument("--garden", required=True)
    d.add_argument("--questions", required=True)
    d.add_argument("--journal", required=True)
    d.add_argument("--bands", default=None, help="only these depths (default: the garden's)")
    d.add_argument("--split", choices=("holdout", "train"), default="holdout")
    d.add_argument("--limit", type=int, default=None)
    d.add_argument("--runway", type=float, default=2.0,
                   help="cut an answer after this many times its tier's taught "
                        "median, in tokens (default 2)")
    d.add_argument("--device", default="auto")
    d.add_argument("--json", default=None, help="write the whole report here")
    f = sub.add_parser("facts")
    f.add_argument("--out", required=True)
    f.add_argument("--journal", required=True)
    f.add_argument("--model", default="Qwen4-35B-A3B-UD-Q4_K_XL-Loom")
    f.add_argument("--per-domain", type=int, default=20)
    f.add_argument("--domains", default=None, help="a comma-separated subset")
    f.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from nca_lm import teacher
    bands = ([int(b) for b in args.bands.split(",")]
             if getattr(args, "bands", None) else None)
    if args.stage == "questions":
        stage_questions(args.out, teacher.Journal(args.journal), args.model,
                        per_domain=args.per_domain, limit=args.limit, seed=args.seed)
    elif args.stage == "answers":
        stage_answers(args.questions, teacher.Journal(args.journal), args.model,
                      bands=bands, limit=args.limit)
    elif args.stage == "facts":
        stage_facts(args.out, teacher.Journal(args.journal), args.model,
                    per_domain=args.per_domain, seed=args.seed,
                    domains=args.domains.split(",") if args.domains else None)
    elif args.stage == "dial":
        report = stage_dial(args.model, args.garden, args.questions,
                            teacher.Journal(args.journal), bands=bands,
                            split=args.split, limit=args.limit, runway=args.runway,
                            device=args.device)
        print(dial_table(report["teacher"], "teacher"))
        print(dial_table(report["student"], f"student ({args.split})"))
        if args.json:
            with open(args.json, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=1, ensure_ascii=False)
    else:
        journal = teacher.Journal(args.journal)
        if args.tokenizer:
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(args.tokenizer)
        else:
            tokenizer = student_tokenizer(journal, args.questions, bands, args.vocab)
        stage_garden(journal, args.out_dir, tokenizer, args.questions,
                     bands=bands, holdout_share=args.holdout_share,
                     seed=args.seed, shard_tokens=args.shard_tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
