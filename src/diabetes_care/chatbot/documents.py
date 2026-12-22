"""The guideline documents the chatbot answers from: list, download, read.

Every document comes from its publisher's official website. The PDFs are
downloaded into docs/guidelines/ and are git-ignored, because we don't have
permission to redistribute them; anyone can download them again with:
    python -m diabetes_care.chatbot.documents
"""

import re
import sys
import urllib.request
from dataclasses import dataclass

from pypdf import PdfReader

from diabetes_care.config import GUIDELINES_DIR
from diabetes_care.exception import CustomException
from diabetes_care.logger import logging

# Pages with fewer words than this are covers or blank pages: skipped.
MIN_PAGE_WORDS = 30


@dataclass(frozen=True)
class Guideline:
    key: str          # short id used in the index, e.g. "who_hearts_d"
    title: str        # shown to the user as the source
    url: str          # official download link
    filename: str
    licence: str      # what the publisher allows, in short
    deployable: bool  # may its text go into a public app? (checked again at deploy)


GUIDELINES = [
    Guideline(
        key="who_hearts_d",
        title="WHO HEARTS-D: Diagnosis and management of type 2 diabetes (2020)",
        url="https://iris.who.int/server/api/core/bitstreams/2a0b4f68-7155-4ad1-b543-945791e31830/content",
        filename="WHO_HEARTS_D_2020.pdf",
        licence="CC BY-NC-SA 3.0 IGO: non-commercial reuse allowed with credit",
        deployable=True,
    ),
    Guideline(
        key="icmr_stw_t2dm",
        title="ICMR Standard Treatment Workflow: Diabetes Mellitus Type 2",
        url="https://www.icmr.gov.in/icmrobject/uploads/STWs/1726567245_diabetes_mellitus_type_2.pdf",
        filename="ICMR_STW_T2DM.pdf",
        licence="Copyright Dept. of Health Research, Govt. of India; no reuse terms stated",
        deployable=False,
    ),
    Guideline(
        key="nin_dgi_2024",
        title="ICMR-NIN Dietary Guidelines for Indians (2024)",
        url="https://www.nin.res.in/dietaryguidelines/pdfjs/locale/DGI_2024.pdf",
        filename="NIN_Dietary_Guidelines_2024.pdf",
        licence=("Personal use with credit; storing it electronically to create a product "
                 "needs written permission from NIN"),
        deployable=False,
    ),
]

GUIDELINES_BY_KEY = {g.key: g for g in GUIDELINES}


def download_guidelines(force: bool = False) -> None:
    """Download every guideline PDF that isn't already in docs/guidelines/."""
    try:
        GUIDELINES_DIR.mkdir(parents=True, exist_ok=True)
        for guideline in GUIDELINES:
            path = GUIDELINES_DIR / guideline.filename
            if path.exists() and not force:
                continue
            logging.info(f"Downloading {guideline.title}")
            # Some government sites refuse requests without a browser-like User-Agent.
            request = urllib.request.Request(guideline.url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=300) as response:
                data = response.read()
            if not data.startswith(b"%PDF"):
                raise ValueError(f"{guideline.url} did not return a PDF")
            path.write_bytes(data)
            logging.info(f"Saved {path} ({len(data) / 1e6:.1f} MB)")
    except Exception as e:
        raise CustomException(e, sys) from e


def clean_text(text: str) -> str:
    """Fix PDF extraction artefacts and squeeze whitespace."""
    text = text.replace("\ufb01", "fi").replace("\ufb02", "fl")     # ligatures: "ﬁ" -> "fi"
    text = text.replace("/guilsinglright.case", "-")               # a bullet glyph in the ICMR PDF
    text = re.sub(r"-\n(?=[a-z])", "", text)                       # words split across lines
    return re.sub(r"\s+", " ", text).strip()


def read_pages(guideline: Guideline) -> list[dict]:
    """Text of each useful page: [{"page": 1, "text": "..."}, ...].

    Page numbers are PDF page numbers (1 = first page of the file), which can
    differ from the numbers printed on the pages.
    """
    try:
        reader = PdfReader(GUIDELINES_DIR / guideline.filename)
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if len(text.split()) >= MIN_PAGE_WORDS:
                pages.append({"page": number, "text": text})
        logging.info(f"{guideline.key}: {len(pages)} of {len(reader.pages)} pages have text")
        return pages
    except Exception as e:
        raise CustomException(e, sys) from e


if __name__ == "__main__":
    download_guidelines()
