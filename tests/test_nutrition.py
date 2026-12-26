"""Tests for the food log: names, parsing, matching and the carb maths.

Most tests use a tiny made-up food table, so they run without the INDB file.
"""

import io

import pandas as pd
import pytest

from diabetes_care.config import DISCLAIMER
from diabetes_care.exception import CustomException
from diabetes_care.nutrition import estimate as estimate_module
from diabetes_care.nutrition import data
from diabetes_care.nutrition.data import INDB_PATH, make_aliases
from diabetes_care.nutrition.estimate import estimate_carbs
from diabetes_care.nutrition.matcher import FoodMatcher
from diabetes_care.nutrition.parser import parse_item


def tiny_food_table() -> pd.DataFrame:
    rows = [
        # code, name, carbs/100 g, serving unit, carbs/serving, serving g, weight trusted
        ("ASC096", "Chapati/Roti", 35.6, "chapati", 12.8, 36, True),
        ("ASC113", "Boiled rice (Uble chawal)", 25.7, "plate", 77.2, 300, True),
        ("ASC107", "Poori", 8.2, "poori", 10.2, 125, False),  # fried: weight not trusted
        ("ASC282", "Rice kheer (Chawal ki kheer)", 10.0, "bowl", 40.3, 401, True),
        ("ASC283", "Makhana kheer", 12.9, "bowl", 35.8, 278, True),
        ("BFP003", "Kashmiri masala", 23.2, None, None, None, True),  # no serving size
        ("ASC021", "Sweet Lassi (Meethi lassi)", 7.0, "tall glass", 28.8, 411, True),
        ("ASC022", "Lassi (salted)", 1.9, "tall glass", 7.9, 423, True),
        ("BFP500", "Rasgulla", 25.8, "piece", 88.1, 342, True),  # unrealistic weight
        ("BFP154", "Beans and macaroni", 14.2, "plate", 36.2, 254, True),
    ]
    df = pd.DataFrame(rows, columns=["food_code", "food_name", "carbs_per_100g", "serving_unit",
                                     "carbs_per_serving", "serving_g", "weight_trusted"])
    df["aliases"] = df["food_name"].apply(make_aliases)
    return df


@pytest.fixture
def use_tiny_table(monkeypatch):
    """Make estimate_carbs() use the tiny table instead of INDB."""
    matcher = FoodMatcher(tiny_food_table())
    monkeypatch.setattr(estimate_module, "get_matcher", lambda: matcher)


# ---------- names ----------

def test_aliases_from_slashes_and_brackets():
    assert make_aliases("Chapati/Roti") == ["chapati", "roti"]
    assert make_aliases("Plain parantha/paratha") == ["plain parantha", "plain paratha"]
    assert make_aliases("Semolina upma (Suji/Rava upma)") == ["semolina upma", "rava upma", "suji upma"]
    assert "dahi chawal" in make_aliases("Curd rice (Dahi bhaat/Dahi chawal)")


# ---------- parsing ----------

@pytest.mark.parametrize("text, quantity, unit, food", [
    ("2 chapati", 2, "serving", "chapati"),
    ("half plate rice", 0.5, "serving", "rice"),
    ("1/2 bowl rajma", 0.5, "serving", "rajma"),
    ("200g rice", 200, "grams", "rice"),
    ("250ml lassi", 250, "grams", "lassi"),
    ("a cup of tea", 1, "serving", "tea"),
    ("rice", 1, "serving", "rice"),
    ("1 tsp chutney", 1, "spoon", "chutney"),
    ("rice 200g", 200, "grams", "rice"),
    ("gobi 65", 1, "serving", "gobi 65"),  # the number is part of the name
])
def test_parse_item(text, quantity, unit, food):
    item = parse_item(text)
    assert (item.quantity, item.unit, item.food) == (quantity, unit, food)


# ---------- matching ----------

def test_matcher_accepts_clear_names_and_spelling_variants():
    matcher = FoodMatcher(tiny_food_table())
    assert matcher.match("roti").food["food_code"] == "ASC096"
    assert matcher.match("chapathi").food["food_code"] == "ASC096"  # spelling variant
    assert matcher.match("rotis").food["food_code"] == "ASC096"  # plural
    assert matcher.match("rice").food["food_code"] == "ASC113"  # documented default


def test_matcher_does_not_guess():
    matcher = FoodMatcher(tiny_food_table())
    assert matcher.match("kheer").status == "did_you_mean"  # two kheers: ask
    assert matcher.match("pizza").status == "not_recognised"
    assert matcher.match("macaroni").status == "did_you_mean"  # dish has extra words


# ---------- carb estimates ----------

def test_estimate_counts_servings_and_grams(use_tiny_table):
    result = estimate_carbs("2 chapati, half plate rice, 100 g rice")
    carbs = [item["carbs_g"] for item in result["items"]]
    assert carbs == [25.6, 38.6, 25.7]
    assert result["total_carbs_g"] == 89.9
    assert result["all_items_counted"]
    assert result["disclaimer"] == DISCLAIMER


def test_fried_food_by_weight_is_refused(use_tiny_table):
    result = estimate_carbs("100 g poori")
    assert result["items"][0]["status"] == "needs_pieces"
    assert result["total_carbs_g"] == 0
    # ...but by count it works, using per-serving carbs
    assert estimate_carbs("2 poori")["total_carbs_g"] == 20.4


def test_unknown_and_unclear_items_are_listed_not_counted(use_tiny_table):
    result = estimate_carbs("2 chapati, kheer, pizza, 1 bowl kashmiri masala")
    statuses = [item["status"] for item in result["items"]]
    assert statuses == ["ok", "did_you_mean", "not_recognised", "needs_grams"]
    assert result["total_carbs_g"] == 25.6  # only the chapati
    assert not result["all_items_counted"]
    assert all("message" in item for item in result["items"][1:])


def test_unrealistic_pieces_are_not_counted(use_tiny_table):
    result = estimate_carbs("2 rasgulla")
    assert result["items"][0]["status"] == "unreliable"
    assert result["total_carbs_g"] == 0


@pytest.mark.parametrize("meal", ["1000 chapati", "0 chapati", "5000 g rice"])
def test_impossible_amounts_are_not_counted(use_tiny_table, meal):
    result = estimate_carbs(meal)
    assert result["items"][0]["status"] == "check_amount"
    assert result["total_carbs_g"] == 0


def test_lassi_asks_which_and_accepts_the_suggested_names(use_tiny_table):
    asked = estimate_carbs("lassi")["items"][0]
    assert asked["status"] == "did_you_mean"
    typed_back = [estimate_carbs(name)["total_carbs_g"] for name in asked["suggestions"]]
    assert typed_back == [28.8, 7.9]


def test_and_splits_only_when_needed(use_tiny_table):
    assert len(estimate_carbs("roti and rice")["items"]) == 2
    assert len(estimate_carbs("beans and macaroni")["items"]) == 1  # a real dish name


@pytest.mark.skipif(not INDB_PATH.exists(), reason="INDB not downloaded")
def test_real_indb_meal():
    result = estimate_carbs("2 chapati, 1 bowl rajma, half plate rice")
    assert result["all_items_counted"]
    assert 60 < result["total_carbs_g"] < 110
    assert result["disclaimer"] == DISCLAIMER


def test_food_data_is_downloaded_once_and_never_half_saved(tmp_path, monkeypatch):
    path = tmp_path / "indb" / "INDB.xlsx"

    class BrokenDownload(io.BytesIO):
        def read(self, size=-1):
            raise OSError("connection lost")

    monkeypatch.setattr(data.urllib.request, "urlopen", lambda url, timeout: BrokenDownload())
    with pytest.raises(CustomException):
        data.download_indb(path)
    assert not path.exists()  # so the next try downloads it again

    calls = []
    monkeypatch.setattr(data.urllib.request, "urlopen",
                        lambda url, timeout: calls.append(url) or io.BytesIO(b"the whole file"))
    data.download_indb(path)
    data.download_indb(path)
    assert path.read_text() == "the whole file" and len(calls) == 1
