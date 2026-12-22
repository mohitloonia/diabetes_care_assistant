"""Split guideline pages into small overlapping chunks for search.

Why chunks: a whole page mixes several topics, so its vector is a blurry
average. A ~200-word chunk is usually about one thing, so a question finds it
more easily, and the LLM gets short, focused passages.

Chunks never cross a page boundary, so every chunk has one exact page number
to cite.
"""

CHUNK_WORDS = 200    # about 270 tokens: well inside the embedding model's 512-token limit
OVERLAP_WORDS = 40   # repeated between neighbours, so a sentence cut at a border appears whole in one


def split_words(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    """Split text into chunks of `size` words, each starting `size - overlap` words after the last."""
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):  # this chunk reached the end of the page
            break
    return chunks


def chunk_pages(doc_key: str, pages: list[dict]) -> list[dict]:
    """Chunks of one document, each tagged with its document and page."""
    chunks = []
    for page in pages:
        for text in split_words(page["text"]):
            chunk = {"doc_key": doc_key, "page": page["page"], "text": text}
            if "section" in page:  # flowchart box name, shown with the source
                chunk["section"] = page["section"]
            chunks.append(chunk)
    return chunks
