"""Tests for the guideline chatbot.

They use a fake embedder and a fake LLM, so they never download a model,
need an API key, or cost money. One test uses the real index if it exists.
"""

import re

import huggingface_hub
import numpy as np
import pytest

from diabetes_care.chatbot import llm as llm_module
from diabetes_care.chatbot import retrieve
from diabetes_care.chatbot.answer import (LOW_SUGAR_NOTE, MESSAGES, MIN_SCORE, TEASPOON_NOTE, answer_question,
                                           remove_unexplained_referral_level, safety_check, unsupported_numbers)
from diabetes_care.chatbot.chunking import split_words
from diabetes_care.chatbot.documents import GUIDELINES_BY_KEY, clean_text, read_pages
from diabetes_care.config import GUIDELINES_DIR
from diabetes_care.chatbot.index import INDEX_PATH
from diabetes_care.chatbot.llm import NO_DIRECT_ANSWER, NOT_FOUND, build_prompt, generate, keep_supported, tidy_answer
from diabetes_care.chatbot.retrieve import Retriever, expand_query
from diabetes_care.config import DISCLAIMER

# ---------- documents and chunking ----------

def test_clean_text_fixes_ligatures_and_spaces():
    assert clean_text("modi\ufb01cation  and\n\ufb02uid") == "modification and fluid"


def test_clean_text_joins_split_decimals():
    assert clean_text("HbA1c </= 7 .0%") == "HbA1c </= 7.0%"


ICMR = GUIDELINES_BY_KEY["icmr_stw_t2dm"]


@pytest.mark.skipif(not (GUIDELINES_DIR / ICMR.filename).exists(), reason="ICMR PDF not downloaded")
def test_flowchart_is_read_box_by_box():
    boxes = {b["section"]: b["text"] for b in read_pages(ICMR)}
    assert "Pre-prandial capillary plasma glucose: 80-130 mg/dl" in boxes["Metabolic targets"]
    # This line used to run into the next heading and was misread as advice for all adults.
    assert boxes["Prediabetes follow-up"] == "Prediabetes follow-up: • PREDIABETES: should be tested yearly"
    assert "yearly" not in boxes["Screening for diabetes in an apparently normal adult"]


def test_split_words_makes_overlapping_chunks():
    text = " ".join(str(i) for i in range(500))
    chunks = split_words(text, size=200, overlap=40)
    assert [len(c.split()) for c in chunks] == [200, 200, 180]
    assert chunks[1].split()[0] == "160"  # starts 40 words before the end of chunk 1
    assert chunks[-1].split()[-1] == "499"  # nothing lost at the end


def test_split_words_short_and_empty_text():
    assert split_words("one two three") == ["one two three"]
    assert split_words("") == []


# ---------- retrieval with a fake embedder ----------

def fake_embed(texts: list[str]) -> np.ndarray:
    """Bag of words hashed into 64 numbers: texts sharing words get similar vectors."""
    vectors = np.zeros((len(texts), 64), dtype="float32")
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            vectors[row, sum(map(ord, word)) % 64] += 1
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


CHUNKS = [
    {"doc_key": "who_hearts_d", "page": 19, "text": "Treat hypoglycaemia with glucose tablets or sugar"},
    {"doc_key": "nin_dgi_2024", "page": 91, "text": "Limit salt intake to five grams per day"},
    {"doc_key": "icmr_stw_t2dm", "page": 1, "text": "Screen pregnant women for gestational diabetes"},
]


def test_retriever_finds_the_matching_chunk():
    retriever = Retriever.from_chunks(CHUNKS, fake_embed, lambda q: fake_embed([q]))
    results = retriever.search("how much salt per day", k=3)
    assert results[0]["page"] == 91
    assert results[0]["title"].startswith("ICMR-NIN Dietary Guidelines")
    assert results[0]["url"] == GUIDELINES_BY_KEY["nin_dgi_2024"].url  # so the app can link to the document
    assert results[0]["score"] >= results[1]["score"]  # best first


def test_search_files_use_the_laptop_copy_first_then_the_hub(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, name, repo_type: asked.append((repo, name, repo_type)) or name)
    monkeypatch.setattr(retrieve, "HF_CHATBOT_REPO", "me/guidelines")
    index, chunks = tmp_path / "guidelines.index", tmp_path / "chunks.json"
    monkeypatch.setattr(retrieve, "INDEX_PATH", index)
    monkeypatch.setattr(retrieve, "CHUNKS_PATH", chunks)
    retrieve.search_files()
    assert asked == [("me/guidelines", "guidelines.index", "dataset"), ("me/guidelines", "chunks.json", "dataset")]

    index.write_text("index")
    chunks.write_text("[]")
    assert retrieve.search_files() == (index, chunks) and len(asked) == 2  # nothing downloaded


@pytest.mark.parametrize("question, added", [
    ("What should my blood sugar be before meals?", "pre-prandial"),
    ("Is my sugar low?", "hypoglycaemia"),
    ("How often should I get my eyes checked?", "retinopathy"),
    ("can i eat sugar less ice cream in diabetes", "sugar-free foods"),
    ("can i eat sugar less ice cream in diabetes", "ultra-processed foods"),
    ("Is diet cola okay for diabetes?", "sugar substitutes"),
])
def test_expand_query_adds_guideline_words(question, added):
    assert added in expand_query(question)


def test_expand_query_leaves_diet_sugar_alone():
    # In diet questions "sugar" means table sugar, so nothing is added.
    assert expand_query("How much sugar is allowed per day?") == "How much sugar is allowed per day?"


def test_sugar_less_than_a_number_is_not_about_sugar_free_food():
    assert "sugar-free" not in expand_query("Is blood sugar less than 70 dangerous?")


# ---------- answering, with fake retriever and fake LLM ----------

class FakeRetriever:
    def __init__(self, score: float):
        self.score = score

    def search(self, question, k=5):
        return [{"doc_key": "who_hearts_d", "title": "WHO HEARTS-D", "page": p,
                 "text": f"passage on page {p}", "score": self.score} for p in (19, 20, 21)]


GOOD = FakeRetriever(score=0.80)


@pytest.mark.parametrize("question, expected", [
    ("I have chest pain and feel dizzy", "emergency"),
    ("My sugar is below 50, what do I do?", "emergency"),
    ("What should I do if someone with diabetes passes out from low sugar?", "emergency"),
    ("My father collapsed and is not responding", "emergency"),
    ("How much insulin should I take?", "ask_doctor"),
    ("Can I double my metformin dose?", "ask_doctor"),
    ("What is the first medicine used for type 2 diabetes?", None),  # general question: allowed
    ("How can I increase my physical activity?", None),               # no medicine word
    ("What are the benefits of walking?", None),                      # "benefits" is not "fits"
])
def test_safety_check(question, expected):
    assert safety_check(question) == expected


def test_emergency_never_reaches_the_llm():
    def llm_must_not_run(*args):
        raise AssertionError("LLM was called")
    result = answer_question("I have chest pain", retriever=GOOD, llm=llm_must_not_run)
    assert result["mode"] == "emergency"
    assert result["disclaimer"] == DISCLAIMER


def test_below_relevance_gate_says_dont_know():
    result = answer_question("best laptop?", retriever=FakeRetriever(MIN_SCORE - 0.01), llm=lambda q, p: "x [1]")
    assert result["mode"] == "dont_know"
    assert result["answer"] == MESSAGES["dont_know"]


def test_no_llm_shows_sources_only():
    result = answer_question("How to treat low sugar?", retriever=GOOD, llm=lambda q, p: None)
    assert result["mode"] == "sources_only"
    assert [s["page"] for s in result["sources"]] == [19, 20, 21]
    assert result["disclaimer"] == DISCLAIMER


def test_llm_answer_keeps_only_cited_sources():
    answer = "See page 19 [1]. Then see page 21 [3]."
    result = answer_question("How to treat low sugar?", retriever=GOOD, llm=lambda q, p: answer)
    assert result["mode"] == "answer"
    assert [(s["number"], s["page"]) for s in result["sources"]] == [(1, 19), (3, 21)]


def test_unsupported_numbers_finds_made_up_numbers():
    cited = [{"text": "Do 30-60 minutes of activity on five days a week"}]
    assert unsupported_numbers("Do 30-60 minutes a day [1].", cited) == []
    assert unsupported_numbers("That is 150-300 minutes a week [1].", cited) == ["150", "300"]


@pytest.mark.parametrize("question, has_note", [
    ("How should low blood sugar be treated?", True),
    ("What to do in hypoglycaemia?", True),
    ("How much sugar is allowed per day?", False),
])
@pytest.mark.parametrize("llm_text, mode", [("See page 19 [1].", "answer"), (None, "sources_only")])
def test_low_sugar_replies_always_have_both_notes(question, has_note, llm_text, mode):
    result = answer_question(question, retriever=GOOD, llm=lambda q, p: llm_text)
    assert result["mode"] == mode
    assert (LOW_SUGAR_NOTE in result["answer"]) == has_note
    assert (TEASPOON_NOTE in result["answer"]) == has_note


def test_fact_check_drops_unsupported_sentences():
    answer = "Avoid commercial juice [1]. Fresh juice is also bad [1]. Whole fruit is better [1]."
    kept = keep_supported("Is juice okay?", [], answer, ask=lambda s, u: "A YES stated\nB NO not stated")
    assert kept == "Avoid commercial juice [1]."  # B failed, and C has no verdict, so it goes too
    assert keep_supported("Is juice okay?", [], answer, ask=lambda s, u: "A. YES\nB YES\n**C** YES") == answer


def test_citations_survive_when_the_sentence_holding_them_is_dropped():
    # Seen in the app: every citation came after the last sentence, which the fact-check then dropped.
    answer = f"{NO_DIRECT_ANSWER} Sugar-free foods may be loaded with fats. Ice cream is bad. [3][1]"
    kept = keep_supported("Can I eat it?", [], answer, ask=lambda s, u: "A YES\nB YES\nC NO")
    assert kept == f"{NO_DIRECT_ANSWER} Sugar-free foods may be loaded with fats [3][1]."


def test_nothing_left_after_fact_check_shows_sources():
    assert answer_question("Is juice okay?", retriever=GOOD, llm=lambda q, p: "")["mode"] == "sources_only"


def test_hospital_treatment_is_removed_from_answers():
    drink, inject = "If awake, drink juice, see page 19 [1].", "If unconscious, give 50 % glucose intravenously [1]."
    kept = answer_question("How is this treated?", retriever=GOOD, llm=lambda q, p: f"{drink} {inject}")
    assert kept["mode"] == "answer" and kept["answer"] == drink
    only_hospital = answer_question("How is this treated?", retriever=GOOD, llm=lambda q, p: inject)
    assert only_hospital["mode"] == "emergency"


@pytest.mark.parametrize("sentence, kept", [
    ("Total cholesterol above 8 mmol/L (310 mg/dL) is a concern [1].", False),
    ("WHO says to refer people with total cholesterol above 310 mg/dL [1].", True),
    ("Total cholesterol of 5.8 mmol/L is mentioned [1].", True),  # 5.8 is not 8
])
def test_cholesterol_referral_level_must_say_refer(sentence, kept):
    assert remove_unexplained_referral_level(sentence) == (sentence if kept else "")


def test_answer_with_only_an_unexplained_referral_level_shows_sources():
    result = answer_question("Is a cholesterol level of 300 okay?", retriever=GOOD,
                             llm=lambda q, p: "Above 310 mg/dL is a concern [1].")
    assert result["mode"] == "sources_only"


def test_answer_with_made_up_number_is_not_shown():
    # FakeRetriever passages say "passage on page 19": the number 15 is in none of them.
    result = answer_question("How to treat low sugar?", retriever=GOOD, llm=lambda q, p: "Take 15 g of sugar [1].")
    assert result["mode"] == "sources_only"


def test_llm_not_found_says_dont_know():
    result = answer_question("Is pasta healthy?", retriever=GOOD, llm=lambda q, p: NOT_FOUND)
    assert result["mode"] == "dont_know"


def test_llm_answer_without_citations_is_not_trusted():
    result = answer_question("How to treat low sugar?", retriever=GOOD, llm=lambda q, p: "Eat sugar.")
    assert result["mode"] == "sources_only"


def test_empty_question_is_an_error():
    with pytest.raises(Exception):
        answer_question("   ", retriever=GOOD, llm=lambda q, p: None)


# ---------- LLM layer (no network) ----------

def test_build_prompt_numbers_passages():
    prompt = build_prompt("Q?", GOOD.search("Q?")[:2])
    assert "[1] (WHO HEARTS-D, page 19)" in prompt and "[2] (WHO HEARTS-D, page 20)" in prompt
    assert prompt.endswith("Question: Q?")


def test_tidy_answer_converts_other_citation_styles():
    text = "Aim for 7.0\u202f% \u30101\u3011. Check feet \u30102\u2020L3-L5\u3011."
    assert tidy_answer(text) == "Aim for 7.0 % [1]. Check feet [2]."


def test_no_direct_answer_sentence_is_not_enough_alone():
    # It states no fact, so its citation is removed, and without any cited fact the passages are shown.
    text = tidy_answer(f"{NO_DIRECT_ANSWER} [1]")
    assert text == NO_DIRECT_ANSWER
    result = answer_question("Can I eat ice cream?", retriever=GOOD, llm=lambda q, p: text)
    assert result["mode"] == "sources_only"


def test_generate_without_key_returns_none(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert generate("Q?", [], provider="groq") is None
    assert generate("Q?", [], provider="none") is None


def test_generate_falls_back_when_provider_fails(monkeypatch):
    def broken(system, user):
        raise RuntimeError("rate limit")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setitem(llm_module.PROVIDERS, "groq", ("GROQ_API_KEY", broken))
    assert generate("Q?", [], provider="groq") is None


# ---------- real index (skipped until it is built) ----------

@pytest.mark.skipif(not INDEX_PATH.exists(), reason="run python -m diabetes_care.chatbot.index first")
def test_real_index_finds_the_right_documents():
    from diabetes_care.chatbot.evaluate import evaluate_retrieval
    from diabetes_care.chatbot.retrieve import get_retriever
    results = evaluate_retrieval(get_retriever())
    in_scope = results[results["in_scope"]]
    assert in_scope["hit_at_k"].mean() >= 0.9
    assert (in_scope["top_score"] >= MIN_SCORE).all()


@pytest.mark.skipif(not INDEX_PATH.exists(), reason="run python -m diabetes_care.chatbot.index first")
@pytest.mark.parametrize("question, words", [
    ("can i eat sugar less ice cream in diabetes", ["Sugar-free foods may be loaded", "ice creams"]),
    ("Are artificial sweeteners safe in diabetes?", ["non-calorie sugar substitutes"]),
    ("Is diet cola okay for diabetes?", ["non-calorie sugar substitutes"]),
    ("Can I eat sugar free biscuits?", ["Sugar-free foods may be loaded"]),
])
def test_real_index_finds_sugar_free_passages(question, words):
    from diabetes_care.chatbot.retrieve import get_retriever
    found = " ".join(p["text"] for p in get_retriever().search(question))
    assert all(w in found for w in words)
