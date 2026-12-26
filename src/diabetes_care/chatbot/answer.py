"""Answer a diabetes question from the guideline documents.

Usage:
    from diabetes_care.chatbot.answer import answer_question
    answer_question("How should low blood sugar be treated?")

Steps:
1. Safety check: emergencies and personal medicine/dose questions get a fixed reply.
2. Search: the closest guideline passages.
3. Relevance gate: if even the best passage is far from the question -> "I don't know".
4. Answer: an LLM writes an answer from those passages only, citing them;
   with no LLM available, the passages themselves are shown ("sources only").
Every reply lists its sources and ends with the disclaimer.
"""

import re
import sys

from diabetes_care.chatbot.llm import NOT_FOUND, generate, split_sentences
from diabetes_care.chatbot.retrieve import get_retriever
from diabetes_care.config import DISCLAIMER
from diabetes_care.exception import CustomException
from diabetes_care.logger import logging

# Chosen in notebooks/04_chatbot.ipynb: all 18 diabetes test questions scored 0.69 or more;
# 5 of 6 off-topic questions scored 0.52 or less. One food question (pasta, 0.65) gets
# through; the LLM's "not in the passages" rule is the second check for those.
MIN_SCORE = 0.55
SOURCES_SHOWN = 3

MESSAGES = {
    "emergency": ("This sounds like it could be an emergency. Please call 108 or go to the nearest "
                  "hospital now. If you think your sugar is very low and you can swallow, take "
                  "something sugary while you get help. Don't give food or drink to someone who is "
                  "unconscious or can't swallow."),
    "ask_doctor": ("I can't advise on your own medicine or dose. Please ask your doctor before "
                   "starting, stopping or changing any medicine."),
    "dont_know": ("I don't know. The guideline documents I use don't cover this question. "
                  "Please ask a doctor."),
    "sources_only": ("These are the guideline passages closest to your question. "
                     "They may not answer it exactly."),
}

# Words, not meaning: simple and predictable. A false alarm only adds a safety message.
EMERGENCY_PATTERN = re.compile(
    r"\b(?:chest pain|unconscious|faints|fainted|pass(?:es|ed|ing)? out|collaps\w*|unresponsive|"
    r"not responding|not waking up|(?:won'?t|can'?t) wake up|can'?t breathe|difficulty breathing|"
    r"seizure|fits|very low sugar|sugar is very low|sugar (?:is )?(?:below|under) \d+|"
    r"suicid\w*|kill myself)\b", re.IGNORECASE)

# Added by the code, not the LLM, to low-sugar replies that show guideline text: the guidelines describe
# what health workers do for an unconscious person, but someone at home needs to call for help.
LOW_SUGAR_PATTERN = re.compile(r"hypoglyc|low (?:blood )?(?:sugar|glucose)|(?:sugar|glucose) (?:is |gets |goes )?(?:low|drops?)",
                               re.IGNORECASE)
LOW_SUGAR_NOTE = ("If someone is unconscious or can't swallow, don't give them food or drink. "
                  "Call 108 immediately.")
# WHO HEARTS-D page 19 says 15-20 g of glucose, "e.g. 1-2 teaspoons of sugar", but that is only
# about 4-10 g. This line isn't from the guidelines, so it says it comes from the app.
TEASPOON_NOTE = ("Note from this app: a level teaspoon of sugar is about 4–5 g, "
                 "so 15 g is about 3–4 teaspoons.")

# Hospital-only treatment. The prompt forbids it, but the LLM still gave it in tests, so the
# code removes every sentence that mentions it.
HOSPITAL_PATTERN = re.compile(r"intravenous\w*|\bi\.?v\.?\b|\bdrips?\b|hypertonic|into a vein", re.IGNORECASE)


def remove_hospital_steps(answer: str) -> str:
    """Drop sentences about treatment only health workers can give. May return ""."""
    if not HOSPITAL_PATTERN.search(answer):
        return answer
    return " ".join(s for s in split_sentences(answer) if not HOSPITAL_PATTERN.search(s))


# WHO refers people to a specialist when total cholesterol is above 8 mmol/L (310 mg/dL). In tests the
# LLM called it just "a concern", which makes 300 sound fine. So a sentence with this level must say "refer".
REFERRAL_LEVEL_PATTERN = re.compile(r"\b310\b|(?<![\d.])8(?:\.0)? ?mmol", re.IGNORECASE)


def remove_unexplained_referral_level(answer: str) -> str:
    """Drop sentences that give the referral level without saying it is for referral. May return ""."""
    if not REFERRAL_LEVEL_PATTERN.search(answer):
        return answer
    return " ".join(s for s in split_sentences(answer)
                    if not REFERRAL_LEVEL_PATTERN.search(s) or "refer" in s.lower())


# A personal medicine question needs all three: a medicine word, "I/my/me", and an action.
# "What is the first medicine for type 2 diabetes?" is general, so it is allowed.
MEDICINE_PATTERN = re.compile(
    r"\b(?:insulin|metformin|medicines?|medications?|tablets?|pills?|doses?|dosage|drugs?|"
    r"glimepiride|gliclazide|sulfonylureas?|statins?)\b", re.IGNORECASE)
PERSONAL_PATTERN = re.compile(r"\b(?:i|my|me)\b", re.IGNORECASE)
ACTION_PATTERN = re.compile(
    r"\b(?:should|how much|how many|take|stop|start|increase|decrease|double|skip|change|reduce)\b",
    re.IGNORECASE)

CITATION_PATTERN = re.compile(r"\[\d+\]")


def safety_check(question: str) -> str | None:
    """"emergency", "ask_doctor", or None if the question can go ahead."""
    if EMERGENCY_PATTERN.search(question):
        return "emergency"
    if all(p.search(question) for p in (MEDICINE_PATTERN, PERSONAL_PATTERN, ACTION_PATTERN)):
        return "ask_doctor"
    return None


def source_list(passages: list[dict]) -> list[dict]:
    keys = ("title", "url", "page", "section", "text", "score")  # "section" only for flowchart boxes
    return [{k: p[k] for k in keys if k in p} for p in passages]


NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)?")


def unsupported_numbers(answer: str, cited: list[dict]) -> list[str]:
    """Numbers in the answer that appear in none of the cited passages.

    A wrong number is the most dangerous kind of mistake in a health answer, and this
    check is exact: if "130" is in the answer, "130" must be in a cited passage.
    """
    answer = CITATION_PATTERN.sub("", answer)  # [1], [2] are citations, not facts
    source_numbers = set(NUMBER_PATTERN.findall(" ".join(p["text"] for p in cited)))
    return [n for n in NUMBER_PATTERN.findall(answer) if n not in source_numbers]


def reply(mode: str, answer: str, sources: list[dict] | None = None) -> dict:
    return {"mode": mode, "answer": answer, "sources": sources or [], "disclaimer": DISCLAIMER}


def add_low_sugar_notes(question: str, text: str) -> str:
    """Add the 108 and teaspoon notes if the question is about low sugar."""
    if not LOW_SUGAR_PATTERN.search(question):
        return text
    return f"{text}\n\n{LOW_SUGAR_NOTE}\n\n{TEASPOON_NOTE}"


def sources_only(question: str, passages: list[dict]) -> dict:
    """Show the closest passages instead of a written answer."""
    text = add_low_sugar_notes(question, MESSAGES["sources_only"])
    return reply("sources_only", text, source_list(passages[:SOURCES_SHOWN]))


def answer_question(question: str, retriever=None, llm=generate) -> dict:
    """Answer from the guidelines, or say why not.

    Returns {"mode", "answer", "sources", "disclaimer"} where mode is one of:
    "answer", "sources_only", "dont_know", "emergency", "ask_doctor".
    `retriever` and `llm` can be swapped for fakes in tests.
    """
    try:
        question = question.strip()
        if not question:
            raise ValueError("Please type a question.")

        safety = safety_check(question)
        if safety:
            return reply(safety, MESSAGES[safety])

        passages = (retriever or get_retriever()).search(question)
        if not passages or passages[0]["score"] < MIN_SCORE:
            logging.info(f"Below relevance gate ({passages[0]['score'] if passages else None})")
            return reply("dont_know", MESSAGES["dont_know"])

        text = llm(question, passages)
        if text is None:  # no LLM available: show the closest passages
            return sources_only(question, passages)
        if NOT_FOUND in text:
            return reply("dont_know", MESSAGES["dont_know"])
        if not text:  # no sentence passed the fact-check
            return sources_only(question, passages)
        text = remove_hospital_steps(text)
        if not text:  # the whole answer was hospital treatment: this person needs help, not steps
            return reply("emergency", MESSAGES["emergency"])
        text = remove_unexplained_referral_level(text)
        if not CITATION_PATTERN.search(text):  # an answer that cites nothing can't be trusted
            logging.warning(f"LLM answer without citations, showing sources instead")
            return sources_only(question, passages)

        # Show only the passages the answer actually cites, keeping their [n] numbers meaningful.
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(passages)})
        missing = unsupported_numbers(text, [passages[n - 1] for n in cited])
        if missing:  # a number the cited passages don't contain: don't show the answer
            logging.warning(f"Numbers {missing} not in the cited passages, showing sources instead")
            return sources_only(question, passages)
        sources = [{**source_list([passages[n - 1]])[0], "number": n} for n in cited]
        return reply("answer", add_low_sugar_notes(question, text), sources)
    except Exception as e:
        raise CustomException(e, sys) from e
