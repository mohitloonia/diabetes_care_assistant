"""Find the guideline chunks closest in meaning to a question.

Usage:
    from diabetes_care.chatbot.retrieve import get_retriever
    get_retriever().search("What HbA1c level means diabetes?")
"""

import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Callable

import faiss
import numpy as np

from diabetes_care.chatbot.documents import GUIDELINES_BY_KEY
from diabetes_care.chatbot.index import CHUNKS_PATH, INDEX_PATH, embed_passages, embed_query, make_index
from diabetes_care.config import HF_CHATBOT_REPO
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
            guideline = GUIDELINES_BY_KEY[chunk["doc_key"]]
            results.append({**chunk, "title": guideline.title, "url": guideline.url, "score": round(float(score), 3)})
        return results


def search_files() -> tuple[Path, Path]:
    """The local index and chunks if they exist, else download them from Hugging Face Hub."""
    if INDEX_PATH.exists() and CHUNKS_PATH.exists():
        return INDEX_PATH, CHUNKS_PATH
    if not HF_CHATBOT_REPO:
        raise FileNotFoundError("No search data: run python -m diabetes_care.chatbot.index, "
                                "or set HF_CHATBOT_REPO in .env")
    from huggingface_hub import hf_hub_download  # only needed when downloading
    return (Path(hf_hub_download(HF_CHATBOT_REPO, INDEX_PATH.name, repo_type="dataset")),
            Path(hf_hub_download(HF_CHATBOT_REPO, CHUNKS_PATH.name, repo_type="dataset")))


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    """Load the saved index once, then reuse it."""
    try:
        index_path, chunks_path = search_files()
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        return Retriever(faiss.read_index(str(index_path)), chunks)
    except Exception as e:
        raise CustomException(e, sys) from e
