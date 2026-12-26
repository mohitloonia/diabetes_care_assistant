"""Download and load the Indian Nutrient Databank (INDB).

INDB: 1,014 common Indian recipes with nutrients per 100 g and per serving,
built mainly from the ICMR-NIN Indian Food Composition Tables.
Source: https://github.com/lindsayjaacks/Indian-Nutrient-Databank-INDB-
Paper: Vijayakumar et al., Current Developments in Nutrition, 2024.
"""

import re
import shutil
import sys
import urllib.request

import pandas as pd

from diabetes_care.config import DATA_DIR
from diabetes_care.exception import CustomException
from diabetes_care.logger import logging

INDB_URL = (
    "https://raw.githubusercontent.com/lindsayjaacks/"
    "Indian-Nutrient-Databank-INDB-/main/INDB.xlsx"
)
INDB_PATH = DATA_DIR / "indb" / "INDB.xlsx"

# Above this, a recipe's weight wrongly includes the frying oil left in the kadhai
# (pure oil is ~900 kcal/100 g; real cooked dishes are rarely above ~450).
# For these foods the per-100 g values can't be trusted, only per-serving ones.
MAX_TRUSTED_KCAL_PER_100G = 550


def download_indb(path=INDB_PATH) -> None:
    """Download INDB.xlsx once. Skips if it already exists."""
    if path.exists():
        logging.info(f"INDB already at {path}, skipping download")
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        logging.info("Downloading INDB from GitHub...")
        partial = path.with_suffix(".part")  # renamed only when complete, so a broken download is never used
        # Give up after 30 seconds without any data, so nobody waits forever on a bad connection.
        with urllib.request.urlopen(INDB_URL, timeout=30) as response, open(partial, "wb") as file:
            shutil.copyfileobj(response, file)
        partial.replace(path)
        logging.info(f"Saved INDB to {path}")
    except Exception as e:
        raise CustomException(e, sys) from e


def normalise(text: str) -> str:
    """Lowercase, keep only letters/digits/spaces, single spaces."""
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return " ".join(text.split())


def expand_slashes(part: str) -> list:
    """Turn slash alternatives into separate names.

    INDB uses slashes in two ways, so we read them both ways:
    - whole names:   "Dahi bhaat/Dahi chawal"  -> "dahi bhaat", "dahi chawal"
    - single words:  "Suji/Rava upma"          -> "suji upma", "rava upma"
    A lone word from a whole-name split ("suji") is dropped, because on its own
    it is only part of a name.
    """
    pieces = [p.strip() for p in part.split("/") if p.strip()]
    single_words = [len(p.split()) == 1 for p in pieces]

    if all(single_words):
        return pieces  # e.g. "Chapati/Roti": every piece is a full name

    whole = [p for p, single in zip(pieces, single_words) if not single]
    if len(pieces) != 2 or not any(single_words):
        return whole  # e.g. "Dahi bhaat/Dahi chawal": whole names only

    # One slash next to a single word: it swaps one word, e.g. "Suji/Rava upma".
    first, second = pieces
    if len(first.split()) == 1:  # "Suji" / "Rava upma"
        return whole + [" ".join([first] + second.split()[1:])]
    return whole + [" ".join(first.split()[:-1] + [second])]  # "Plain parantha" / "paratha"


def make_aliases(food_name: str) -> list:
    """All the names a food can be called, normalised.

    "Curd rice (Dahi bhaat/Dahi chawal)" -> ["curd rice", "dahi bhaat", "dahi chawal"]
    """
    main = re.sub(r"\(.*?\)", "", food_name)  # name without brackets
    bracketed = re.findall(r"\((.*?)\)", food_name)  # local names inside brackets

    parts = [main] + [p for b in bracketed for p in b.split(",")]
    aliases = [normalise(name) for part in parts for name in expand_slashes(part)]
    # Remove empties and duplicates, keep order.
    return list(dict.fromkeys(a for a in aliases if a))


def load_food_table(path=INDB_PATH) -> pd.DataFrame:
    """INDB reduced to what the food log needs, one row per recipe."""
    try:
        download_indb(path)  # only if it isn't on this computer yet
        cols = ["food_code", "food_name", "carb_g", "energy_kcal",
                "servings_unit", "unit_serving_carb_g"]
        df = pd.read_excel(path, usecols=cols)

        foods = pd.DataFrame({
            "food_code": df["food_code"],
            "food_name": df["food_name"].str.strip(),
            "carbs_per_100g": df["carb_g"],
            "serving_unit": df["servings_unit"],
            "carbs_per_serving": df["unit_serving_carb_g"],
            # Serving weight isn't stored, but follows from the two carb values.
            "serving_g": df["unit_serving_carb_g"] / df["carb_g"] * 100,
            "weight_trusted": df["energy_kcal"] <= MAX_TRUSTED_KCAL_PER_100G,
        })
        foods["aliases"] = foods["food_name"].apply(make_aliases)
        logging.info(f"Loaded {len(foods):,} foods from INDB")
        return foods
    except Exception as e:
        raise CustomException(e, sys) from e
