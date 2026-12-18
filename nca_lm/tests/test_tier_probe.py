"""Reading the dial: sentence counts, tiers, the confusion matrix, greedy answers."""

import pytest
import torch

from nca_lm import tier_probe as tp


def test_sentences_read_as_the_nearest_tier_on_a_log_scale():
    assert tp.count_sentences("A rose is red. A cherry is red.") == 2
    assert tp.count_sentences("") == 0
    # nothing said is no tier; three sentences is nearer four than two
    assert [tp.tier_for_count(n) for n in (0, 1, 2, 3, 4, 5, 9)] == [0, 1, 2, 4, 4, 4, 4]


def test_parse_map():
    assert tp.parse_map("8=1, 16=2,32=4") == {8: 1, 16: 2, 32: 4}
    with pytest.raises(SystemExit):
        tp.parse_map("8")


def test_confusion_and_the_dial_accuracy():
    pairs = [(8, 1), (8, 1), (8, 4), (16, 2), (16, 1), (32, 4)]
    matrix = tp.confusion(pairs, [8, 16, 32], [1, 2, 4])
    assert matrix == [[2, 0, 1], [1, 1, 0], [0, 0, 1]]
    assert tp.dial_accuracy(matrix, [0, 1, 2]) == pytest.approx(4 / 6)
    assert tp.dial_accuracy([[0, 0, 0]], [0]) == 0.0


class _FakeTokenizer:
    """Characters as tokens; 999 is the end token."""

    def encode(self, text, add_special_tokens=False):
        ids = [ord(c) for c in text]
        return _Ids(ids)

    def decode(self, ids):
        return "".join(chr(i) for i in ids)

    def token_to_id(self, token):
        return 999 if token == "<|eos|>" else None


class _Ids:
    def __init__(self, ids):
        self.ids = ids


class _FakeModel:
    def __init__(self, said):
        self.said, self.depths, self.n_steps = said, [], 8

    def generate(self, prompt, max_new_tokens, **kw):
        self.depths.append(self.n_steps)
        new = torch.tensor([self.said[:max_new_tokens]])
        return torch.cat([prompt, new], dim=1)


def test_an_answer_is_cut_at_the_end_token_and_depth_is_restored():
    text = "two words. more."
    ids = [ord(c) for c in text]
    model = _FakeModel(ids + [999] + [65, 66, 67])
    got = tp.answer_at(model, _FakeTokenizer(), "q", depth=16, max_new=50)
    assert got == text
    assert model.depths == [16] and model.n_steps == 8


def test_capped_perplexity_matches_the_hand_computation():
    from nca_lm.model_2d_attn import NCA2DAttn_LM
    import torch.nn.functional as F
    torch.manual_seed(0)
    model = NCA2DAttn_LM(vocab_size=32, d_model=8, hidden=16, grid_width=4, n_steps=2)
    x, y = torch.randint(0, 32, (12,)), torch.randint(0, 32, (12,))
    logits = model(x.unsqueeze(0), steps=2)[0]
    expected = F.cross_entropy(logits, y, reduction="none").clamp(max=tp.CAP).mean().exp()
    assert tp.capped_ppl(model, [(x.tolist(), y.tolist())], 2) == pytest.approx(expected.item(), rel=1e-4)
