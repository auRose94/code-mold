"""Tests for the chat driver and the generate() features it leans on.

The conversation half runs against duck-typed fakes (a byte-level
tokenizer whose id equals the utf-8 byte, and a model that echoes the
prompt then a scripted token list), so the scaffolding is verified
without any real field. The model half pins the steps dial and stop_ids
on the real fields, reference loops included.
"""

import types

import pytest
import torch

from nca_lm import chatml, core, core_2d, core_attn
from nca_lm.conversation import (DEFAULT_MARKERS, STYLES, _render_with_spans,
                                 append_turn, load_transcript, render, reply,
                                 run_chat, trim_to_context)
from nca_lm.model import NCA_LM, _sample_from
from nca_lm.model_2d_attn import NCA2DAttn_LM


class FakeTokenizer:
    """Byte-level stand-in: token id == utf-8 byte, so ids round-trip."""

    def encode(self, text: str):
        return types.SimpleNamespace(ids=list(text.encode("utf-8")))

    def decode(self, ids) -> str:
        return bytes(ids).decode("utf-8", errors="replace")


class FakeTemplateTokenizer(FakeTokenizer):
    """A tokenizer that declares a chat template and records its calls."""

    chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize=True,
                            add_generation_prompt=False):
        self.calls.append({"messages": [dict(m) for m in messages],
                           "tokenize": tokenize,
                           "add_generation_prompt": add_generation_prompt})
        # Scripted ids: the template owns the format, we only count turns.
        return [100 + i for i in range(len(messages))]


class FakeChatModel:
    """Duck-typed model: echoes the prompt, then a scripted token list.

    Honors the real generate() contract, stop_ids included (the stop
    token is kept); steps and the sampling knobs are only recorded.
    """

    def __init__(self, gen_tokens=(), n_steps=4):
        self.n_steps = n_steps
        self.gen_tokens = list(gen_tokens)
        self.calls = []

    def generate(self, prompt, max_new_tokens=64, temperature=1.0,
                 top_k=None, repetition_penalty=1.0, seed=None, steps=None,
                 stop_ids=None):
        self.calls.append({"prompt": prompt.tolist(),
                           "max_new_tokens": max_new_tokens,
                           "temperature": temperature, "top_k": top_k,
                           "repetition_penalty": repetition_penalty,
                           "seed": seed, "steps": steps,
                           "stop_ids": stop_ids})
        out = prompt[0].tolist()
        stops = set(stop_ids or ())
        for t in self.gen_tokens[:max_new_tokens]:
            out.append(t)
            if t in stops:
                break  # the stop token stays in the output
        return torch.tensor([out])


class OldStyleModel:
    """An architecture whose generate() predates steps/stop_ids."""

    n_steps = 8

    def __init__(self, gen_tokens=()):
        self.gen_tokens = list(gen_tokens)

    def generate(self, prompt, max_new_tokens=64, temperature=1.0,
                 top_k=None, repetition_penalty=1.0, seed=None):
        out = prompt[0].tolist() + self.gen_tokens[:max_new_tokens]
        return torch.tensor([out])


class TestRender:
    def test_plain_format_and_generation_prompt(self):
        tok = FakeTokenizer()
        msgs = [{"role": "system", "content": "be nice"},
                {"role": "user", "content": "hi"}]
        assert tok.decode(render(msgs, tok)) == \
            "System: be nice\nUser: hi\nAssistant: "

    def test_plain_ids_are_per_message_concatenation(self):
        # The contract that makes turn boundaries exact for trimming.
        tok = FakeTokenizer()
        msgs = [{"role": "system", "content": "be nice"},
                {"role": "user", "content": "hi"}]
        assert render(msgs, tok, add_generation_prompt=False) == \
            tok.encode("System: be nice\n").ids + tok.encode("User: hi\n").ids

    def test_no_generation_prompt_when_not_asked(self):
        tok = FakeTokenizer()
        out = tok.decode(render([{"role": "user", "content": "hi"}], tok,
                                add_generation_prompt=False))
        assert out == "User: hi\n"

    def test_markers_merge_over_defaults(self):
        tok = FakeTokenizer()
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]
        out = tok.decode(render(msgs, tok, markers={"user": "Q: "}))
        assert out == "System: s\nQ: hi\nAssistant: "

    def test_unknown_role_raises(self):
        tok = FakeTokenizer()
        with pytest.raises(ValueError, match="cat"):
            render([{"role": "cat", "content": "meow"}], tok)

    def test_empty_messages_still_open_the_turn(self):
        tok = FakeTokenizer()
        assert render([], tok) == tok.encode("Assistant: ").ids

    def test_template_tokenizer_owns_the_format(self):
        tok = FakeTemplateTokenizer()
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]
        assert render(msgs, tok) == [100, 101]
        call = tok.calls[0]
        assert call["messages"] == msgs  # plain dicts reach the template
        assert call["tokenize"] is True
        assert call["add_generation_prompt"] is True

    def test_template_generation_prompt_passthrough(self):
        tok = FakeTemplateTokenizer()
        render([{"role": "user", "content": "hi"}], tok,
               add_generation_prompt=False)
        assert tok.calls[0]["add_generation_prompt"] is False

    def test_default_markers_cover_the_three_roles(self):
        assert sorted(DEFAULT_MARKERS) == ["assistant", "system", "user"]

    def test_plain_fallback_for_tokenizers_without_the_method(self):
        # The installed tokenizers wheel (0.22.2) has no apply_chat_template;
        # feature detection, not a version literal, decides the mode.
        assert not hasattr(FakeTokenizer(), "apply_chat_template")
        tok = FakeTokenizer()
        assert tok.decode(render([{"role": "user", "content": "hi"}], tok)) \
            == "User: hi\nAssistant: "


class TestTrimToContext:
    # ids layout: prefix [0, 1], turns [10, 11, 12], [20, 21], [30];
    # turn_starts say where each droppable turn begins.
    IDS = [0, 1, 10, 11, 12, 20, 21, 30]
    STARTS = [2, 5, 7]

    def test_fits_unchanged(self):
        assert trim_to_context(self.IDS, 8, 2, self.STARTS) == self.IDS
        assert trim_to_context(self.IDS, 100, 2, self.STARTS) == self.IDS

    def test_drops_oldest_turn_first(self):
        # Budget 7: prefix + last two turns fit (5 tokens), first turn goes.
        assert trim_to_context(self.IDS, 7, 2, self.STARTS) == \
            [0, 1, 20, 21, 30]

    def test_keeps_the_most_turns_that_fit(self):
        # Ascending scan: the earliest start that fits wins. Budget 6 also
        # admits the last turn alone (start 7), but start 5 keeps more.
        assert trim_to_context(self.IDS, 6, 2, self.STARTS) == \
            [0, 1, 20, 21, 30]

    def test_exact_fit_boundary(self):
        assert trim_to_context(self.IDS, 5, 2, self.STARTS) == \
            [0, 1, 20, 21, 30]
        assert trim_to_context(self.IDS, 3, 2, self.STARTS) == [0, 1, 30]

    def test_prefix_dropped_when_it_alone_busts_the_budget(self):
        ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        assert trim_to_context(ids, 2, 6, [6, 9]) == [9]

    def test_oversize_final_turn_served_whole(self):
        # A chat needs the current turn plus the generation prompt, so the
        # floor keeps the final turn even when it busts the budget.
        ids = [0, 1, 10, 11, 12, 13, 14]
        assert trim_to_context(ids, 3, 0, [2]) == [10, 11, 12, 13, 14]

    def test_without_turn_starts_degrades_to_token_tail(self):
        assert trim_to_context(self.IDS, 3, 0, None) == [20, 21, 30]

    def test_out_of_range_and_in_prefix_starts_are_ignored(self):
        assert trim_to_context(self.IDS, 7, 1, [0, 2, 8, 100]) == \
            [0, 10, 11, 12, 20, 21, 30]

    def test_duplicate_and_unsorted_starts(self):
        assert trim_to_context(self.IDS, 7, 2, [7, 5, 5, 7]) == \
            [0, 1, 20, 21, 30]

    def test_deterministic(self):
        a = trim_to_context(self.IDS, 6, 2, self.STARTS)
        b = trim_to_context(self.IDS, 6, 2, self.STARTS)
        assert a == b and a is not self.IDS

    def test_budget_below_one_raises(self):
        with pytest.raises(ValueError, match="max_tokens"):
            trim_to_context(self.IDS, 0, 2, self.STARTS)


class TestReply:
    def test_basic_turn(self):
        tok = FakeTokenizer()
        m = FakeChatModel(gen_tokens=[104, 105])  # "hi"
        r = reply(m, tok, [], "hi", context_tokens=256, max_new_tokens=2)
        assert r.text == "hi"
        assert r.stop_reason == "length"
        assert r.generated_tokens == 2
        assert r.trimmed_tokens == 0
        assert r.steps == 4  # the fake's trained depth
        assert r.new_history == [{"role": "user", "content": "hi"},
                                 {"role": "assistant", "content": "hi"}]
        call = m.calls[0]
        # The rendered prompt is the user turn plus the opened assistant turn.
        assert bytes(call["prompt"][0]).decode() == "User: hi\nAssistant: "
        assert call["steps"] is None

    def test_stop_token_counts_but_is_cut_from_text(self):
        tok = FakeTokenizer()
        m = FakeChatModel(gen_tokens=[72, 33, 33])  # "H!!"
        r = reply(m, tok, [], "go", context_tokens=256, max_new_tokens=3,
                  stop_ids=[33])
        assert r.text == "H"  # the "!" stop token never reaches the text
        assert r.stop_reason == "stop"
        assert r.generated_tokens == 2  # stop token included
        assert m.calls[0]["stop_ids"] == [33]

    def test_trims_and_protects_the_system_prefix(self):
        tok = FakeTokenizer()
        m = FakeChatModel(gen_tokens=[111])
        history = [{"role": "system", "content": "sys"},
                   {"role": "user", "content": "hi"},
                   {"role": "assistant", "content": "ok"},
                   {"role": "user", "content": "again"}]
        # 66 rendered tokens; budget 48 fits system (12) + the last two
        # turns and the generation prompt (31), so "hi"/"ok" are dropped.
        r = reply(m, tok, history, "?", context_tokens=48, max_new_tokens=1)
        prompt_text = bytes(m.calls[0]["prompt"][0]).decode()
        assert prompt_text.startswith("System: sys\n")  # prefix survived
        assert "User: hi\n" not in prompt_text  # oldest turn dropped
        assert prompt_text.endswith("User: again\nUser: ?\nAssistant: ")
        assert r.prompt_tokens == 43
        assert r.trimmed_tokens == 23

    def test_single_turn_history_with_tiny_budget_keeps_the_tail(self):
        # No cut candidates exist, so the degrade path keeps the newest
        # tokens (generation prompt included) rather than failing.
        tok = FakeTokenizer()
        m = FakeChatModel(gen_tokens=[111])
        reply(m, tok, [], "hi", context_tokens=8, max_new_tokens=1)
        assert len(m.calls[0]["prompt"][0]) == 8

    def test_template_path_trims_as_plain_tail(self):
        tok = FakeTemplateTokenizer()
        m = FakeChatModel(gen_tokens=[111])
        history = [{"role": "user", "content": "a"},
                   {"role": "assistant", "content": "b"}]
        r = reply(m, tok, history, "c", context_tokens=2, max_new_tokens=1)
        assert m.calls[0]["prompt"] == [[101, 102]]  # newest ids only
        assert r.trimmed_tokens == 1
        assert tok.calls[0]["add_generation_prompt"] is True

    def test_steps_dial_forwarded_and_reported(self):
        tok = FakeTokenizer()
        m = FakeChatModel(gen_tokens=[111])
        r = reply(m, tok, [], "hi", context_tokens=256, max_new_tokens=1,
                  steps=7)
        assert m.calls[0]["steps"] == 7 and r.steps == 7

    def test_sampling_knobs_forwarded(self):
        tok = FakeTokenizer()
        m = FakeChatModel(gen_tokens=[111])
        reply(m, tok, [], "hi", context_tokens=256, max_new_tokens=1,
              temperature=0.3, top_k=5, repetition_penalty=1.2, seed=5)
        call = m.calls[0]
        assert (call["temperature"], call["top_k"],
                call["repetition_penalty"], call["seed"]) == \
            (0.3, 5, 1.2, 5)

    def test_architecture_without_the_dial_still_chats(self):
        # steps/stop_ids must not be passed to a generate() that predates
        # them; not raising is the assertion.
        tok = FakeTokenizer()
        m = OldStyleModel(gen_tokens=[104, 105])
        r = reply(m, tok, [], "hi", context_tokens=256, max_new_tokens=2,
                  steps=3, stop_ids=[104])
        assert r.text == "hi" and r.steps == 8

    def test_history_is_not_mutated(self):
        tok = FakeTokenizer()
        m = FakeChatModel(gen_tokens=[111])
        history = [{"role": "user", "content": "a"}]
        r = reply(m, tok, history, "b", context_tokens=256,
                  max_new_tokens=1)
        assert history == [{"role": "user", "content": "a"}]
        assert r.new_history is not history


class TestRunChat:
    def test_two_turns_chain(self):
        tok = FakeTokenizer()
        m = FakeChatModel(gen_tokens=[104, 105])  # "hi" every turn
        replies = run_chat(m, tok, ["a", "b"], context_tokens=256,
                           max_new_tokens=2)
        assert [r.text for r in replies] == ["hi", "hi"]
        assert replies[-1].new_history == [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "b"},
            {"role": "assistant", "content": "hi"}]
        # The second turn's medium carries the first exchange.
        second = bytes(m.calls[1]["prompt"][0]).decode()
        assert "Assistant: hi\nUser: b\n" in second

    def test_system_message_opens_the_transcript(self):
        tok = FakeTokenizer()
        m = FakeChatModel(gen_tokens=[111])
        replies = run_chat(m, tok, ["a"], context_tokens=256,
                           max_new_tokens=1, system="be nice")
        assert replies[0].new_history[0] == {"role": "system",
                                             "content": "be nice"}
        assert bytes(m.calls[0]["prompt"][0]).decode() \
            .startswith("System: be nice\n")

    def test_no_system_message_by_default(self):
        tok = FakeTokenizer()
        m = FakeChatModel(gen_tokens=[111])
        replies = run_chat(m, tok, ["a"], context_tokens=256,
                           max_new_tokens=1)
        assert replies[0].new_history[0]["role"] == "user"


class TestTranscript:
    def test_round_trip(self, tmp_path):
        path = str(tmp_path / "chat.jsonl")
        t1 = [{"role": "user", "content": "hello there"},
              {"role": "assistant", "content": "hi!"}]
        t2 = [{"role": "user", "content": "naïve — emoji free"},
              {"role": "assistant", "content": ""}]
        append_turn(path, t1)
        append_turn(path, t2)
        assert load_transcript(path) == t1 + t2

    def test_empty_file_loads_empty(self, tmp_path):
        path = str(tmp_path / "chat.jsonl")
        open(path, "w", encoding="utf-8").close()
        assert load_transcript(path) == []

    def test_blank_lines_skipped(self, tmp_path):
        path = str(tmp_path / "chat.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write('\n{"role": "user", "content": "a"}\n\n')
        assert load_transcript(path) == [{"role": "user", "content": "a"}]

    def test_malformed_json_raises_with_line_number(self, tmp_path):
        path = str(tmp_path / "chat.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"role": "user", "content": "a"}\nnot json\n')
        with pytest.raises(ValueError, match=":2:"):
            load_transcript(path)

    def test_wrong_shape_raises(self, tmp_path):
        path = str(tmp_path / "chat.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"role": "user"}\n')
        with pytest.raises(ValueError, match="role"):
            load_transcript(path)


class TestGenerateDial:
    """The steps dial on the 2D attention field."""

    def _scaled_model(self, vocab=19, d=12, hidden=16, n_steps=4):
        torch.manual_seed(0)
        m = NCA2DAttn_LM(vocab_size=vocab, d_model=d, hidden=hidden,
                         grid_width=4, n_steps=n_steps)
        with torch.no_grad():
            m.w1.mul_(6.0)
            m.w2.mul_(6.0)
            m.w_out.mul_(2.0)
        return m

    @staticmethod
    def _reference_generate(m, prompt, max_new_tokens, temperature,
                            top_k=None, repetition_penalty=1.0, seed=None):
        """The pre-dial generate loop, kept to pin the steps=None path."""
        if seed is not None:
            torch.manual_seed(seed)
        if prompt.ndim == 1:
            prompt = prompt.unsqueeze(0)
        idx = prompt.clone()
        traj = [m.emb(idx)]
        for _ in range(m.n_steps):
            traj.append(m._step(traj[-1], dropout=None))
        for _ in range(max_new_tokens):
            logits = core.readout(traj[-1], m.w_out, m.b_out)[:, -1]
            nxt = _sample_from(logits, idx, temperature, top_k,
                               repetition_penalty)
            new_traj = [m.emb(nxt)]  # (B, 1, D)
            for k in range(1, m.n_steps + 1):
                ctx = torch.cat([traj[k - 1], new_traj[k - 1]], dim=1)
                percept2d = core_2d.build_causal_percept_2d(ctx, m.grid_width)
                pooled = core_attn.causal_attention_pool(
                    ctx, *m.attn_params())
                new_traj.append(new_traj[-1] + core.mlp(
                    torch.cat([percept2d[:, -1:], pooled[:, -1:]], dim=-1),
                    *m.rule_params()))
            traj = [torch.cat([t, nt], dim=1) for t, nt in zip(traj, new_traj)]
            idx = torch.cat([idx, nxt], dim=1)
        return idx

    def test_steps_none_matches_the_old_loop(self):
        m = self._scaled_model()
        prompt = torch.randint(0, 19, (1, 6))
        gen = m.generate(prompt, max_new_tokens=5, temperature=1.0, seed=3)
        ref = self._reference_generate(m, prompt, 5, temperature=1.0, seed=3)
        assert torch.equal(gen, ref)

    def test_steps_none_equals_the_trained_depth(self):
        m = self._scaled_model()
        prompt = torch.randint(0, 19, (1, 6))
        a = m.generate(prompt, max_new_tokens=5, temperature=1.0, seed=3)
        b = m.generate(prompt, max_new_tokens=5, temperature=1.0, seed=3,
                       steps=m.n_steps)
        assert torch.equal(a, b)

    @pytest.mark.parametrize("d", [2, 6])
    def test_steps_d_greedy_matches_forward_argmax(self, d):
        m = self._scaled_model()
        prompt = torch.randint(0, 19, (1, 6))
        gen = m.generate(prompt, max_new_tokens=5, temperature=0, steps=d)
        cur = prompt
        for t in range(5):
            with torch.no_grad():
                full = m(cur, steps=d)
            assert int(full[0, -1].argmax()) == int(gen[0, 6 + t]), (
                f"depth {d}, step {t}: forward != incremental")
            cur = torch.cat([cur, gen[:, 6 + t: 7 + t]], dim=1)
        assert torch.equal(cur, gen)

    def test_the_dial_changes_the_output(self):
        m = self._scaled_model()
        prompt = torch.randint(0, 19, (1, 6))
        shallow = m.generate(prompt, max_new_tokens=5, temperature=0, steps=2)
        deep = m.generate(prompt, max_new_tokens=5, temperature=0, steps=6)
        assert not torch.equal(shallow, deep)


class TestGenerateStop:
    """stop_ids on the 2D attention field."""

    def _scaled_model(self):
        torch.manual_seed(0)
        m = NCA2DAttn_LM(vocab_size=19, d_model=12, hidden=16,
                         grid_width=4, n_steps=4)
        with torch.no_grad():
            m.w1.mul_(6.0)
            m.w2.mul_(6.0)
            m.w_out.mul_(2.0)
        return m

    def test_stops_early_and_prefix_matches_the_unstopped_run(self):
        m = self._scaled_model()
        prompt = torch.randint(0, 19, (1, 6))
        full = m.generate(prompt, max_new_tokens=10, temperature=1.0, seed=7)
        gen = full[0, 6:].tolist()
        # Stop on the first token value that is new to the stream: its
        # first occurrence is exactly where generation must end, so the
        # prefix check is exact.
        i = next(i for i in range(1, len(gen)) if gen[i] not in gen[:i])
        stopped = m.generate(prompt, max_new_tokens=10, temperature=1.0,
                             seed=7, stop_ids=[gen[i]])
        assert stopped.shape == (1, 6 + i + 1)
        assert torch.equal(stopped, full[:, : 6 + i + 1])
        assert int(stopped[0, -1]) == gen[i]  # stop token included

    def test_generate_with_info_reports_reason_and_count(self):
        m = self._scaled_model()
        prompt = torch.randint(0, 19, (1, 6))
        full, info = m.generate_with_info(prompt, max_new_tokens=10,
                                          temperature=1.0, seed=7)
        assert info == (10, "length")
        stop_tok = int(full[0, 6])  # stops at the very first token
        stopped, info = m.generate_with_info(prompt, max_new_tokens=10,
                                             temperature=1.0, seed=7,
                                             stop_ids=[stop_tok])
        assert info == (1, "stop")
        assert stopped.shape == (1, 7)

    def test_empty_stop_ids_never_stops(self):
        m = self._scaled_model()
        prompt = torch.randint(0, 19, (1, 6))
        out, info = m.generate_with_info(prompt, max_new_tokens=6,
                                         temperature=0, stop_ids=[])
        assert out.shape == (1, 12) and info == (6, "length")

    def test_stopping_keeps_prefix_identical_to_greedy(self):
        m = self._scaled_model()
        prompt = torch.randint(0, 19, (1, 6))
        full = m.generate(prompt, max_new_tokens=8, temperature=0)
        gen = full[0, 6:].tolist()
        # Same first-new-value trick as the sampled test: greedy streams
        # can repeat a token, and the stop fires on the first occurrence.
        i = next(i for i in range(1, len(gen)) if gen[i] not in gen[:i])
        stopped = m.generate(prompt, max_new_tokens=8, temperature=0,
                             stop_ids=[gen[i]])
        assert torch.equal(stopped, full[:, : 6 + i + 1])


class TestNCA_LMDialAndStop:
    """The same features on the 1D field, lightly."""

    def _scaled_model(self):
        torch.manual_seed(0)
        m = NCA_LM(vocab_size=19, d_model=12, hidden=12, radius=2, n_steps=4)
        with torch.no_grad():
            m.w1.mul_(6.0)
            m.w2.mul_(6.0)
            m.w_out.mul_(2.0)
        return m

    @staticmethod
    def _reference_generate(m, prompt, max_new_tokens, temperature, seed):
        """The pre-dial 1D loop, kept to pin the steps=None path."""
        torch.manual_seed(seed)
        if prompt.ndim == 1:
            prompt = prompt.unsqueeze(0)
        idx = prompt.clone()
        traj = [m.encode(idx)]
        for _ in range(m.n_steps):
            traj.append(core.step_field(traj[-1], m.radius,
                                        m.rule_params()))
        for _ in range(max_new_tokens):
            logits = core.readout(traj[-1], m.w_out, m.b_out)[:, -1]
            nxt = _sample_from(logits, idx, temperature, None, 1.0)
            new_traj = [m.encode(nxt)]  # (B, 1, D)
            for k in range(1, m.n_steps + 1):
                ctx = torch.cat([traj[k - 1], new_traj[k - 1]], dim=1)
                percept = core.build_causal_percept(ctx, m.radius)[:, -1:]
                new_traj.append(new_traj[-1] + core.mlp(
                    percept, *m.rule_params()))
            traj = [torch.cat([t, nt], dim=1) for t, nt in zip(traj, new_traj)]
            idx = torch.cat([idx, nxt], dim=1)
        return idx

    def test_steps_none_matches_the_old_loop(self):
        m = self._scaled_model()
        prompt = torch.randint(0, 19, (1, 6))
        assert torch.equal(m.generate(prompt, max_new_tokens=5,
                                      temperature=1.0, seed=3),
                           self._reference_generate(m, prompt, 5, 1.0, 3))

    def test_steps_d_matches_manual_batch(self):
        m = self._scaled_model()
        prompt = torch.randint(0, 19, (1, 6))
        gen = m.generate(prompt, max_new_tokens=4, temperature=0, steps=2)
        cur = prompt
        for t in range(4):
            # forward() has no steps param; settle at the dial depth directly.
            states = core.settle(m.encode(cur), m.radius, m.rule_params(), 2)
            logits = core.readout(states, m.w_out, m.b_out)
            assert int(logits[0, -1].argmax()) == int(gen[0, 6 + t])
            cur = torch.cat([cur, gen[:, 6 + t: 7 + t]], dim=1)

    def test_stop_early_prefix_matches_greedy(self):
        m = self._scaled_model()
        prompt = torch.randint(0, 19, (1, 6))
        full = m.generate(prompt, max_new_tokens=8, temperature=0)
        gen = full[0, 6:].tolist()
        i = next(i for i in range(1, len(gen)) if gen[i] not in gen[:i])
        stopped = m.generate(prompt, max_new_tokens=8, temperature=0,
                             stop_ids=[gen[i]])
        assert torch.equal(stopped, full[:, : 6 + i + 1])
        _, info = m.generate_with_info(prompt, max_new_tokens=8,
                                       temperature=0, stop_ids=[gen[i]])
        assert info == (i + 1, "stop")


class TestChatmlStyle:
    """``style="chatml"``: the distilled tiers' own format, turn-exact."""

    MSGS = [{"role": "system", "content": "be exact"},
            {"role": "user", "content": "why is the sky blue?"},
            {"role": "assistant", "content": "Rayleigh scattering."},
            {"role": "user", "content": "and at sunset?"}]

    @staticmethod
    def _tokenizer():
        from tokenizers import (Tokenizer, decoders, models, pre_tokenizers,
                                trainers)
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=400, min_frequency=1,
            special_tokens=["<|im_start|>", "<|im_end|>", "<|eos|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False)
        tok.train_from_iterator([
            "why is the sky blue? Rayleigh scattering scatters short light.",
            "and at sunset? the light crosses more air on its way to you."],
            trainer=trainer)
        return tok

    def test_the_ids_are_the_gardens_own(self):
        tok = self._tokenizer()
        assert render(self.MSGS, tok, style="chatml") == \
            chatml.turn_ids(self.MSGS, tok, add_generation_prompt=True)
        assert render(self.MSGS, tok, style="chatml",
                      add_generation_prompt=False) == \
            chatml.turn_ids(self.MSGS, tok)

    def test_turn_starts_land_on_block_opens(self):
        tok = self._tokenizer()
        ids, starts = _render_with_spans(self.MSGS, tok, {}, True,
                                         style="chatml")
        assert len(starts) == 4 and starts[0] == 0
        for start in starts:
            # special tokens decode to nothing unless asked for
            assert tok.decode(ids[start:start + 1],
                              skip_special_tokens=False) == "<|im_start|>"

    def test_the_window_cuts_between_blocks(self):
        tok = self._tokenizer()
        ids, starts = _render_with_spans(self.MSGS, tok, {}, True,
                                         style="chatml")
        prefix, last_turn = starts[1], starts[3]
        kept = trim_to_context(ids, prefix + len(ids) - last_turn, prefix,
                               starts[1:])
        assert kept == ids[:prefix] + ids[last_turn:]

    def test_a_template_on_the_tokenizer_does_not_take_over(self):
        # the teacher's server template names the reasoning effort, which
        # would name the tier; chatml is asked for by name
        tok = self._tokenizer()

        class Templated:
            chat_template = "unused"
            used = 0

            def apply_chat_template(self, *args, **kw):
                self.used += 1
                return [1, 2, 3]

            def encode(self, text):
                return tok.encode(text)

        wrapped = Templated()
        assert render(self.MSGS, wrapped, style="chatml") == \
            chatml.turn_ids(self.MSGS, tok, add_generation_prompt=True)
        assert wrapped.used == 0
        assert render(self.MSGS, wrapped) == [1, 2, 3]
        assert wrapped.used == 1

    def test_reply_speaks_it_and_cuts_at_the_block_end(self):
        tok = FakeTokenizer()
        # every byte a token, so the block end's "<" is the stop signal
        m = FakeChatModel(gen_tokens=tok.encode("Fine.<|im_end|>").ids)
        r = reply(m, tok, [{"role": "user", "content": "hi"}], "again",
                  context_tokens=256, max_new_tokens=20, stop_ids=[60],
                  style="chatml")
        assert bytes(m.calls[0]["prompt"][0]).decode() == chatml.render(
            [{"role": "user", "content": "hi"},
             {"role": "user", "content": "again"}], add_generation_prompt=True)
        assert r.text == "Fine." and r.stop_reason == "stop"
        # the transcript keeps the answer alone, and the next turn's medium
        # carries it behind the empty think block
        assert r.new_history[-1] == {"role": "assistant", "content": "Fine."}
        reply(m, tok, r.new_history, "more", context_tokens=256,
              max_new_tokens=20, stop_ids=[60], style="chatml")
        second = bytes(m.calls[1]["prompt"][0]).decode()
        assert "<think></think>Fine.<|im_end|>\n<|im_start|>user\nmore" in second

    def test_stop_ids_come_from_the_vocabulary(self):
        from tokenizers import Tokenizer, models
        tok = self._tokenizer()
        assert chatml.stop_ids(tok) == [tok.token_to_id("<|im_end|>"),
                                        tok.token_to_id("<|eos|>")]
        assert chatml.stop_ids(Tokenizer(models.BPE())) == []

    def test_unknown_style_is_refused(self):
        with pytest.raises(ValueError, match="style"):
            render([], FakeTokenizer(), style="plain")
        assert STYLES == ("markers", "chatml")
