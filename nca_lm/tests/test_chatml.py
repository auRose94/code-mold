"""The student's chat format, and its agreement with the teacher's vocabulary."""

import os

import pytest
from tokenizers import Tokenizer

from nca_lm import chatml

USER = {"role": "user", "content": "Why is the sky blue?"}
ANSWER = {"role": "assistant", "content": "Because air scatters sunlight."}
SYSTEM = {"role": "system", "content": "Be terse."}

TEACHER_TOKENIZER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "probes", "extrap", "qwen4-tokenizer.json")


def test_one_block_per_message_with_an_empty_think_in_each_answer():
    assert chatml.render([USER, ANSWER]) == (
        "<|im_start|>user\nWhy is the sky blue?<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>Because air scatters sunlight.<|im_end|>\n")


def test_a_system_message_passes_through_and_nothing_is_invented():
    assert chatml.render([SYSTEM, USER]).startswith(
        "<|im_start|>system\nBe terse.<|im_end|>\n<|im_start|>user\n")
    assert chatml.render([]) == ""
    assert "Reasoning effort" not in chatml.render([USER, ANSWER])


def test_the_generation_prompt_ends_where_an_answer_starts():
    assert chatml.render([USER], True) == (
        "<|im_start|>user\nWhy is the sky blue?<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>")
    # it is the prefix of the same conversation answered
    assert chatml.render([USER, ANSWER]).startswith(chatml.render([USER], True))


def test_turn_ids_are_the_rendered_text_tokenised():
    from tokenizers import pre_tokenizers
    from nca_lm.data import train_tokenizer
    text = chatml.render([USER, ANSWER], True) + "More text, so the vocab has something."
    tok = train_tokenizer(text, vocab_size=300)
    # this library version's byte-level pre-tokenizer adds a leading space by
    # default; the teacher's tokenizer does not, and neither should the test
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    ids = chatml.turn_ids([USER, ANSWER], tok)
    assert tok.decode(ids) == chatml.render([USER, ANSWER])
    # nothing is wrapped around a conversation
    assert ids == tok.encode(chatml.render([USER, ANSWER]),
                             add_special_tokens=False).ids


@pytest.mark.skipif(not os.path.exists(TEACHER_TOKENIZER), reason="teacher tokenizer not on disk")
def test_the_markers_are_single_tokens_in_the_teachers_vocabulary():
    tok = Tokenizer.from_file(TEACHER_TOKENIZER)
    for marker in (chatml.START, chatml.END, "<think>", "</think>"):
        assert len(tok.encode(marker, add_special_tokens=False).ids) == 1, marker
    # so a document is its prompt, the answer, and the closing marker, with
    # nothing merged across a marker
    prompt = chatml.turn_ids([USER], tok, add_generation_prompt=True)
    answer = tok.encode(ANSWER["content"], add_special_tokens=False).ids
    end = tok.encode(chatml.END + "\n", add_special_tokens=False).ids
    assert chatml.turn_ids([USER, ANSWER], tok) == prompt + answer + end
