"""Tests for the truth verifier: facts, retrieval, verdicts, rewards."""

import pytest

from nca_lm.reinforce import REWARD_CORRECT, REWARD_ERROR, REWARD_RUNS
from nca_lm.truth import (FACTS_PATH, FactTask, build_answer_prompt,
                          load_facts, relevant_facts, reward_for_answer,
                          validate_fact, verdict, verdict_decision)

BOIL = "At what temperature does water boil at standard pressure?"


def _minimal_fact(**over):
    obj = {"id": "f-1", "statement": "Water is H2O.", "domain": "chemistry",
           "question": "What is water?", "accept": ["h2o"], "reject": ["co2"]}
    obj.update(over)
    return obj


@pytest.fixture(scope="module")
def seed():
    return load_facts()


class TestValidateFact:
    def test_minimal_fact_is_valid(self):
        assert validate_fact(_minimal_fact()) == []

    def test_optional_fields_may_be_absent(self):
        obj = _minimal_fact()
        for name in ("reject", "paraphrases", "negations"):
            obj.pop(name, None)
        assert validate_fact(obj) == []

    def test_missing_statement_is_an_error(self):
        obj = _minimal_fact()
        del obj["statement"]
        assert any("statement" in e for e in validate_fact(obj))

    def test_empty_accept_is_an_error(self):
        errors = validate_fact(_minimal_fact(accept=[]))
        assert any("accept" in e for e in errors)

    def test_reject_must_be_a_list_of_strings(self):
        errors = validate_fact(_minimal_fact(reject="co2"))
        assert any("reject" in e for e in errors)

    def test_paraphrases_must_be_a_list(self):
        errors = validate_fact(_minimal_fact(paraphrases="water is h2o"))
        assert any("paraphrases" in e for e in errors)

    def test_non_object_is_an_error(self):
        assert validate_fact(["h2o"]) != []


class TestLoadFacts:
    def test_seed_is_small_and_approved_shaped(self, seed):
        assert 15 <= len(seed) <= 25
        ids = [f.id for f in seed]
        assert len(set(ids)) == len(ids)
        for f in seed:
            assert f.statement and f.domain and f.question
            assert f.accept, f"{f.id} can never be stated"
            assert all(f.accept), f"{f.id} has empty accept forms"

    def test_seed_path_points_at_the_packaged_file(self, seed):
        assert FACTS_PATH.endswith("seed.jsonl")
        assert len(seed) >= 15  # and it loaded from that path by default

    def test_blank_lines_skipped(self, tmp_path):
        path = tmp_path / "facts.jsonl"
        path.write_text("\n\n" + "{}\n\n".format(
            '{"id": "a", "statement": "s", "domain": "d", "question": "q",'
            ' "accept": ["x"]}'))
        facts = load_facts(str(path))
        assert len(facts) == 1 and facts[0].id == "a"

    def test_invalid_json_names_the_line(self, tmp_path):
        path = tmp_path / "facts.jsonl"
        path.write_text('{"id": "broken"\n')
        with pytest.raises(ValueError, match="facts.jsonl:1"):
            load_facts(str(path))

    def test_invalid_fact_names_the_line(self, tmp_path):
        path = tmp_path / "facts.jsonl"
        path.write_text('{"id": "", "statement": "s", "domain": "d",'
                        ' "question": "q", "accept": ["x"]}\n')
        with pytest.raises(ValueError, match="facts.jsonl:1.*id"):
            load_facts(str(path))

    def test_duplicate_ids_are_rejected(self, tmp_path):
        path = tmp_path / "facts.jsonl"
        line = ('{"id": "dup", "statement": "s", "domain": "d",'
                ' "question": "q", "accept": ["x"]}\n')
        path.write_text(line + line)
        with pytest.raises(ValueError, match="duplicate"):
            load_facts(str(path))

    def test_optionals_default_to_empty(self, tmp_path):
        path = tmp_path / "facts.jsonl"
        path.write_text('{"id": "a", "statement": "s", "domain": "d",'
                        ' "question": "q", "accept": ["x"]}\n')
        f = load_facts(str(path))[0]
        assert f.reject == [] and f.paraphrases == [] and f.negations == []


class TestRelevantFacts:
    def test_finds_the_right_fact_for_its_question(self, seed):
        by_id = {f.id for f in relevant_facts(BOIL, seed, top_k=1)}
        assert by_id == {"phys-water-boiling"}

    def test_heart_question_retrieves_heart_fact(self, seed):
        top = relevant_facts("How many chambers does the human heart have?",
                             seed, top_k=1)
        assert [f.id for f in top] == ["bio-heart-chambers"]

    def test_light_question_retrieves_light_fact(self, seed):
        top = relevant_facts("How fast does light travel in a vacuum?",
                             seed, top_k=1)
        assert [f.id for f in top] == ["phys-speed-of-light"]

    def test_deterministic_under_fact_order(self, seed):
        ctx = "What is 7 times 8, and what is the chemical symbol for gold?"
        assert relevant_facts(ctx, seed) == relevant_facts(ctx, seed[::-1])

    def test_top_k_limits_the_result(self, seed):
        ctx = "What is 7 times 8, and what is the chemical symbol for gold?"
        assert len(relevant_facts(ctx, seed, top_k=2)) == 2

    def test_unrelated_context_retrieves_nothing(self, seed):
        assert relevant_facts("Who wrote the Iliad?", seed) == []


class TestVerdict:
    def test_stating_the_fact_is_food(self, seed):
        v = verdict("The boiling point of water is 100 degrees Celsius.",
                    BOIL, seed)
        assert v.label == "food" and v.reward == REWARD_CORRECT
        assert "phys-water-boiling" in v.fact_ids and v.evidence
        assert v.reason.startswith("food")

    def test_number_formats_are_tolerated(self, seed):
        for answer in ("Water boils at 100.0 degrees Celsius.",
                       "Water boils at 100,0 celsius.",
                       "Water boils at 100 °C."):
            assert verdict(answer, BOIL, seed).label == "food", answer

    def test_thousand_does_not_match_hundred(self, seed):
        v = verdict("Water boils at 1000 degrees Celsius.", BOIL, seed)
        # Not food (the number is wrong), and not salt either: no approved
        # reject form says "1000".
        assert v.label == "bland" and v.fact_ids == []

    def test_point_five_does_not_match_whole(self, seed):
        assert verdict("Water freezes at 0.5 degrees Celsius.",
                       "At what temperature does water freeze at standard "
                       "pressure?", seed).label == "bland"

    def test_negated_accepted_form_is_salt(self, seed):
        v = verdict("Water does not boil at 100 c.", BOIL, seed)
        assert v.label == "salt" and v.reward == REWARD_ERROR
        assert v.reason.startswith("salt")

    def test_contraction_negation_is_salt(self, seed):
        v = verdict("Water doesn't boil at 100 c.", BOIL, seed)
        assert v.label == "salt"

    def test_rejected_form_is_salt(self, seed):
        v = verdict("Water boils at 90 c at sea level.", BOIL, seed)
        assert v.label == "salt" and "phys-water-boiling" in v.fact_ids

    def test_negated_reject_is_agreement_not_salt(self, seed):
        sun = "Is the Sun a planet or a star?"
        v = verdict("The Sun is not a planet, it is a star.", sun, seed)
        assert v.label == "food" and "phys-sun-star" in v.fact_ids

    def test_several_facts_stated_at_once(self, seed):
        ctx = "What is 7 times 8, and what is the chemical symbol for gold?"
        v = verdict("It is 56, and the symbol is Au.", ctx, seed)
        assert v.label == "food"
        assert {"arith-7x8", "chem-gold-au"} <= set(v.fact_ids)

    def test_salt_beats_food_across_facts(self, seed):
        ctx = "What is 7 times 8, and what is the chemical symbol for gold?"
        v = verdict("It is 54, and the symbol is Au.", ctx, seed)
        assert v.label == "salt"
        assert v.fact_ids == ["arith-7x8"]

    def test_relevant_but_unaddressed_is_bland(self, seed):
        v = verdict("That is a very good question.", BOIL, seed)
        assert v.label == "bland" and v.reward == REWARD_RUNS
        assert v.reason.startswith("bland")

    def test_no_relevant_fact_is_bland(self, seed):
        v = verdict("It is 100 degrees.", "Who wrote the Iliad?", seed)
        assert v.label == "bland"

    def test_no_facts_at_all_is_bland(self):
        v = verdict("It is 100 degrees.", BOIL, [])
        assert v.label == "bland"


class TestVerdictDecision:
    def test_food_is_one_hot_true(self, seed):
        d = verdict_decision(verdict("Water boils at 100 c.", BOIL, seed))
        assert d.kind == "noul" and d.value is True
        assert d.confidence == 1.0

    def test_salt_is_one_hot_false(self, seed):
        d = verdict_decision(verdict("Water boils at 90 c.", BOIL, seed))
        assert d.value is False and d.confidence == 1.0

    def test_bland_is_uniform_zero_confidence(self, seed):
        d = verdict_decision(verdict("Nice weather.", BOIL, seed))
        assert d.confidence == 0.0


class TestRewardForAnswer:
    def test_food_maps_to_reward_correct(self, seed):
        r, reason = reward_for_answer("Water boils at 100 c.", BOIL, seed)
        assert (r, reason) == (1.0, verdict(
            "Water boils at 100 c.", BOIL, seed).reason)

    def test_salt_maps_to_reward_error(self, seed):
        r, reason = reward_for_answer("Water boils at 90 c.", BOIL, seed)
        assert r == REWARD_ERROR and reason.startswith("salt")

    def test_bland_maps_to_reward_runs(self, seed):
        r, reason = reward_for_answer("Hmm, hard one.", BOIL, seed)
        assert r == REWARD_RUNS and reason.startswith("bland")


class TestFactTask:
    def test_prompt_is_the_context_itself(self):
        assert build_answer_prompt("What is 7 times 8? ") == \
            "What is 7 times 8?\n"

    def test_fact_task_holds_its_context(self):
        t = FactTask(context="What is 7 times 8?")
        assert t.context == "What is 7 times 8?"
