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
    boxes: tuple = ()  # for one-page flowcharts: read box by box (see FLOWCHART_BOXES)


# The ICMR workflow is a one-page flowchart. Read as normal text, its boxes run into each
# other ("PREDIABETES: should be tested yearly" ran into "IN AN APPARENTLY NORMAL ADULT"),
# and an LLM misread it. So we read each box separately, using where its text sits on the page.
# (name, x_min, x_max, y_min, y_max) in PDF points; y counts up from the bottom of the page.
# Measured from the text positions pypdf reports (notebooks/04_chatbot.ipynb).
ICMR_STW_BOXES = (
    ("Symptoms of diabetes", 0, 420, 1150, 1420),
    ("Diagnosis of diabetes", 420, 842, 1250, 1420),
    ("Prediabetes", 420, 842, 1150, 1250),
    ("Assess: examination and co-morbidities", 0, 842, 1030, 1150),
    ("Investigations", 0, 240, 780, 1030),
    ("Treatment", 240, 560, 780, 1030),
    ("Metabolic targets", 560, 842, 780, 1030),
    ("Monitoring", 0, 430, 640, 780),
    ("Referrals", 430, 842, 640, 780),
    ("Screening for diabetes in an apparently normal adult", 0, 280, 160, 610),
    ("Screening for diabetes in an adult with illness", 280, 842, 345, 610),
    ("Screening for diabetes in pregnancy", 280, 842, 185, 345),
    ("Prediabetes follow-up", 280, 842, 160, 185),
    ("Abbreviations", 0, 842, 60, 160),
    ("Notes", 0, 842, 0, 60),
)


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
        licence=("Copyright Dept. of Health Research, Govt. of India; ICMR's website policy "
                 "(icmr.gov.in/copyright-policy) allows free reuse with credit"),
        deployable=True,
        boxes=ICMR_STW_BOXES,
    ),
    Guideline(
        key="nin_dgi_2024",
        title="ICMR-NIN Dietary Guidelines for Indians (2024)",
        url="https://www.nin.res.in/dietaryguidelines/pdfjs/locale/DGI_2024.pdf",
        filename="NIN_Dietary_Guidelines_2024.pdf",
        licence=("Personal use with credit; storing it electronically to create a product "
                 "needs written permission from NIN (asked for in Dec 2026)"),
        deployable=True,  # my decision for a free, non-commercial college project; set to False if NIN objects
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
    text = re.sub(r"(\d) \.(\d)", r"\1.\2", text)                  # "7 .0%" -> "7.0%"
    return re.sub(r"\s+", " ", text).strip()


def read_boxes(page, boxes: tuple) -> list[dict]:
    """Text of each box of a one-page flowchart, labelled with the box name.

    pypdf calls `collect` for every piece of text with its position; each piece goes to the
    box it sits in, in the order the PDF draws it (which keeps numbers like "80-130" whole).
    """
    texts = {name: "" for name, *_ in boxes}
    last_y = {}

    def collect(text, cm, tm, font_dict, font_size):
        x = cm[4] + tm[4] * cm[0]  # position on the page = text position scaled by the page matrix
        y = cm[5] + tm[5] * cm[3]
        for name, x_min, x_max, y_min, y_max in boxes:
            if x_min <= x < x_max and y_min <= y < y_max:
                if name in last_y and abs(last_y[name] - y) > 3:  # a new line inside the box
                    texts[name] += " "
                texts[name] += text
                last_y[name] = y
                return

    page.extract_text(visitor_text=collect)
    return [{"page": 1, "section": name, "text": f"{name}: {clean_text(text)}"}
            for name, text in texts.items() if text.strip()]


def read_pages(guideline: Guideline) -> list[dict]:
    """Text of each useful page: [{"page": 1, "text": "..."}, ...].

    Page numbers are PDF page numbers (1 = first page of the file), which can
    differ from the numbers printed on the pages. Flowcharts give one entry per box,
    each with a "section" name.
    """
    try:
        reader = PdfReader(GUIDELINES_DIR / guideline.filename)
        if guideline.boxes:
            return read_boxes(reader.pages[0], guideline.boxes)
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
