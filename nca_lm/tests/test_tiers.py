"""The synthetic tier corpus: consistent tiers, a holdout by prompt, gardens."""

import json
import os
import random

import numpy as np
from tokenizers import Tokenizer

from nca_lm import tiers
from nca_lm.data_pipeline import ShardDataset


def test_shorter_tiers_are_prefixes_of_longer_ones():
    prompts = tiers.make_prompts(random.Random(0), 50)
    assert len(prompts) == 50
    for p in prompts:
        answers = p["answers"]
        assert answers[2].startswith(answers[1] + " ")
        assert answers[4].startswith(answers[2] + " ")
        for tier in tiers.TIERS:
            assert answers[tier].count(".") == tier


def test_every_statement_comes_from_the_bank():
    # Four or more things per attribute, so a prompt can draw four distinct.
    assert all(len(items) >= tiers.ITEMS_PER_PROMPT for items in tiers.THINGS.values())
    for p in tiers.make_prompts(random.Random(1), 200):
        bank = tiers.THINGS[p["attribute"]]
        assert len(p["items"]) == len(set(p["items"])) == tiers.ITEMS_PER_PROMPT
        longest = p["answers"][tiers.TIERS[-1]]
        for item in p["items"]:
            assert item in bank
            assert tiers.sentence(item, p["attribute"]) in longest


def test_seeded():
    assert (tiers.make_prompts(random.Random(3), 20)
            == tiers.make_prompts(random.Random(3), 20))
    assert (tiers.make_prompts(random.Random(3), 20)
            != tiers.make_prompts(random.Random(4), 20))


def test_the_question_is_the_same_at_every_tier():
    p = tiers.make_prompts(random.Random(5), 1)[0]
    documents = {t: tiers.tier_documents([p], t)[0] for t in tiers.TIERS}
    assert len({d[:len(p["prompt"])] for d in documents.values()}) == 1


def test_the_bank_reads_as_statements():
    assert tiers.sentence("a fire hydrant", "red") == "A fire hydrant is red."
    assert tiers.sentence("the ocean", "blue") == "The ocean is blue."


def _stream(directory):
    files = sorted(f for f in os.listdir(directory) if f.startswith("shard_"))
    return np.concatenate([np.load(os.path.join(directory, f)) for f in files])


def test_build_writes_a_garden_per_tier(tmp_path):
    out = str(tmp_path / "tiers")
    m = tiers.build(out, prompts=120, seed=0, vocab=300, shard_tokens=2048,
                    log=lambda *_: None)
    assert m["prompts"]["train"] + m["prompts"]["holdout"] == 120
    assert sorted(m["gardens"]) == [str(t) for t in tiers.TIERS]
    tok = Tokenizer.from_file(os.path.join(out, "tokenizer.json"))
    eos = tok.token_to_id("<|eos|>")

    with open(os.path.join(out, "tiers.json")) as f:
        assert json.load(f)["prompts"] == m["prompts"]
    holdout = tiers.load_prompts(os.path.join(out, "holdout_prompts.jsonl"))
    assert len(holdout) == m["prompts"]["holdout"]
    # The split is told back from the seed, so a training prompt can be
    # named. It holds out (question, sampled items) pairs: a wording is
    # asked by many names and answered with another sample of items, so
    # the words alone are never unseen.
    told_holdout, told_train = tiers.split_prompts(120, 0)
    assert [p["prompt"] for p in told_holdout] == [p["prompt"] for p in holdout]
    assert len(told_train) == m["prompts"]["train"]
    assert not {(p["prompt"], tuple(p["items"])) for p in told_train} \
        & {(p["prompt"], tuple(p["items"])) for p in holdout}
    # reloaded prompts answer at every tier, with integer tier keys
    assert sorted(holdout[0]["answers"]) == list(tiers.TIERS)

    for tier in tiers.TIERS:
        garden = m["gardens"][str(tier)]
        assert garden["train"]["tokens"] > garden["holdout"]["tokens"]
        # One document, one end token: the streams hold every prompt.
        train = _stream(garden["train"]["dir"])
        assert int((train == eos).sum()) == m["prompts"]["train"]
        held = _stream(garden["holdout"]["dir"])
        assert int((held == eos).sum()) == m["prompts"]["holdout"]
        # The holdout stream is the holdout prompts' tier answers, in order.
        first = tok.encode(tiers.tier_documents(holdout, tier)[0],
                           add_special_tokens=False).ids + [eos]
        assert held[:len(first)].tolist() == first


def test_windows_read_back_through_the_trainer_dataset(tmp_path):
    out = str(tmp_path / "tiers")
    m = tiers.build(out, prompts=120, seed=0, vocab=300, shard_tokens=2048,
                    log=lambda *_: None)
    directory = m["gardens"]["4"]["train"]["dir"]
    seq_len = 32
    ds = ShardDataset([os.path.join(directory, f) for f in sorted(os.listdir(directory))
                       if f.startswith("shard_")], seq_len=seq_len)
    assert len(ds) > 10
    x, y = ds[3]
    assert x.shape == y.shape == (seq_len,)
    # the target is the input one token on: inside the window, and across its
    # end into the next window
    assert np.array_equal(x[1:], y[:-1])
    assert y[-1] == ds[4][0][0]
