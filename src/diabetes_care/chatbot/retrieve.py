"""Find the guideline chunks closest in meaning to a question.

Usage:
    from diabetes_care.chatbot.retrieve import get_retriever
    get_retriever().search("What HbA1c level means diabetes?")
"""

import json
import re
import sys
from functools import lru_cache
from typing import Callable

import faiss
import numpy as np

from diabetes_care.chatbot.documents import GUIDELINES_BY_KEY
from diabetes_care.chatbot.index import CHUNKS_PATH, INDEX_PATH, embed_passages, embed_query, make_index
from diabetes_care.exception import CustomException

TOP_K = 5

# People say "before meals"; the guidelines say "pre-prandial". The embedding model doesn't
# always connect the two, so we add the guideline's own words to the question before searching.
# Each pattern -> the words the documents use. Plain "sugar" is left alone: in diet questions
# it means table sugar, not blood glucose.
MEDICAL_TERMS = {
    r"before (?:meals?|food|eating)": "pre-prandial capillary plasma glucose target",
    r"after (?:meals?|food|eating)": "post-prandial capillary plasma glucose target",
    r"empty stomach": "fasting plasma glucose",
    r"low (?:blood )?sugar|sugar (?:is )?(?:low|drops?)": "hypoglycaemia",
    r"high (?:blood )?sugar|sugar (?:is )?high": "hyperglycaemia",
    r"blood sugar|sugar levels?|sugar test": "plasma glucose",
    r"\beyes?\b": "retinopathy retinal examination ophthalmology",
    r"\bkidneys?\b": "nephropathy renal",
    r"\bfeet\b|\bfoot\b": "foot examination",
    r"pregnan": "gestational diabetes",
    r"\bbp\b": "blood pressure",
    r"cholesterol": "lipid profile LDL",
    r"tests?\b.*\bdiagnosed": "investigations creatinine lipid profile urine albumin ECG",
    # "sugar less ice cream" is about food, but "sugar less than 70" is about blood glucose.
    (r"sugar[- ]?free|sugar[- ]?less(?! than)|zero[- ]sugar|no added sugar|artificial sugar|sweetener|"
     r"stevia|aspartame|saccharin|sucralose"): "sugar-free foods, sugar substitutes such as aspartame, saccharin",
    r"\bdiet (?:coke|cola|pepsi|soda|drinks?)": "sugar substitutes used to sweeten beverages such as aspartame",
    (r"ice[- ]?creams?\b|\bbiscuits?\b|\bcookies?\b|\bcakes?\b|\bchips\b|cold drinks?\b|soft drinks?\b|"
     r"\b(?:cola|coke|pepsi)\b"): "ultra-processed foods UPFs examples",
}


def expand_query(question: str) -> str:
    """Add guideline words for everyday words, e.g. 'before meals' -> '... (pre-prandial plasma glucose)'."""
    extra = [terms for pattern, terms in MEDICAL_TERMS.items() if re.search(pattern, question, re.IGNORECASE)]
    return f"{question} ({'; '.join(extra)})" if extra else question


class Retriever:
    """A FAISS index plus the chunk texts it was built from (same order)."""

    def __init__(self, index: faiss.Index, chunks: list[dict],
                 embed_query_fn: Callable[[str], np.ndarray] = embed_query):
        self.index = index
        self.chunks = chunks
        self.embed_query = embed_query_fn

    @classmethod
    def from_chunks(cls, chunks: list[dict], embed_passages_fn=embed_passages, embed_query_fn=embed_query):
        """Build in memory (used by tests with a fake embedder)."""
        vectors = embed_passages_fn([c["text"] for c in chunks])
        return cls(make_index(vectors), chunks, embed_query_fn)

    def search(self, question: str, k: int = TOP_K) -> list[dict]:
        """The k closest chunks, best first, each with its similarity score."""
        scores, ids = self.index.search(self.embed_query(expand_query(question)), k)
        results = []
        for score, i in zip(scores[0], ids[0]):
            if i == -1:  # FAISS pads with -1 when the index has fewer than k chunks
                continue
            chunk = self.chunks[i]
            title = GUIDELINES_BY_KEY[chunk["doc_key"]].title
            results.append({**chunk, "title": title, "score": round(float(score), 3)})
        return results


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    """Load the saved index once. Build it first with: python -m diabetes_care.chatbot.index"""
    try:
        if not INDEX_PATH.exists():
            raise FileNotFoundError(f"{INDEX_PATH} not found. Run: python -m diabetes_care.chatbot.index")
        chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
        return Retriever(faiss.read_index(str(INDEX_PATH)), chunks)
    except Exception as e:
        raise CustomException(e, sys) from e
