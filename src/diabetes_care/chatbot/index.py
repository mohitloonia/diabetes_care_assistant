"""Turn guideline chunks into vectors and save a FAISS index.

Run once (and again whenever the document list changes):
    python -m diabetes_care.chatbot.index

Embedding model: BAAI/bge-small-en-v1.5. It is small (~130 MB, runs on a
laptop CPU) and strong at search for its size. Vectors are normalised to
length 1, so the inner product FAISS computes equals cosine similarity:
1 = same meaning, around 0 = unrelated.
"""

import json
import sys
from functools import lru_cache

import faiss
import numpy as np

from diabetes_care.chatbot.chunking import chunk_pages
from diabetes_care.chatbot.documents import GUIDELINES, download_guidelines, read_pages
from diabetes_care.config import CHATBOT_INDEX_DIR
from diabetes_care.exception import CustomException
from diabetes_care.logger import logging

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# bge models are trained to find passages for queries that start with this sentence.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

INDEX_PATH = CHATBOT_INDEX_DIR / "guidelines.index"
CHUNKS_PATH = CHATBOT_INDEX_DIR / "chunks.json"


@lru_cache(maxsize=1)
def get_embedder():
    """Load the embedding model once (downloaded from Hugging Face the first time)."""
    from sentence_transformers import SentenceTransformer  # slow import, so only when needed
    try:
        # The saved copy first: checking online for updates made the first question over a minute slower.
        return SentenceTransformer(EMBED_MODEL, device="cpu", local_files_only=True)
    except OSError:  # not downloaded yet
        return SentenceTransformer(EMBED_MODEL, device="cpu")


def embed_passages(texts: list[str]) -> np.ndarray:
    vectors = get_embedder().encode(texts, normalize_embeddings=True, batch_size=32)
    return np.asarray(vectors, dtype="float32")


def embed_query(question: str) -> np.ndarray:
    return embed_passages([QUERY_PREFIX + question])


def make_index(vectors: np.ndarray) -> faiss.Index:
    """Exact search by inner product (= cosine, since vectors have length 1)."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def collect_chunks() -> list[dict]:
    """Chunks of every guideline, in a fixed order."""
    chunks = []
    for guideline in GUIDELINES:
        doc_chunks = chunk_pages(guideline.key, read_pages(guideline))
        logging.info(f"{guideline.key}: {len(doc_chunks)} chunks")
        chunks.extend(doc_chunks)
    return chunks


def build_index() -> None:
    """Download the PDFs if needed, chunk, embed, and save the index + chunks."""
    try:
        download_guidelines()
        chunks = collect_chunks()
        vectors = embed_passages([c["text"] for c in chunks])
        CHATBOT_INDEX_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(make_index(vectors), str(INDEX_PATH))
        CHUNKS_PATH.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
        logging.info(f"Saved {len(chunks)} chunks to {INDEX_PATH}")
    except Exception as e:
        raise CustomException(e, sys) from e


if __name__ == "__main__":
    build_index()
