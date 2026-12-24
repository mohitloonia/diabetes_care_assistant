"""Estimate the carbohydrates in a meal described in plain text.

Usage:
    from diabetes_care.nutrition.estimate import estimate_carbs
    estimate_carbs("2 chapati, 1 bowl rajma, half plate rice")

How each item is calculated (all values from INDB):
- a count or serving word ("2 chapati", "half plate rice"): quantity x INDB carbs per serving
- grams ("200 g rice"): grams x INDB carbs per 100 g / 100
  (refused for fried foods, whose per-100 g values are distorted by frying oil)
Anything we can't match or calculate is listed, never guessed.
"""

import sys
from functools import lru_cache

import pandas as pd

from diabetes_care.config import DISCLAIMER
from diabetes_care.exception import CustomException
from diabetes_care.logger import logging
from diabetes_care.nutrition.data import load_food_table
from diabetes_care.nutrition.matcher import FoodMatcher
from diabetes_care.nutrition.parser import parse_item, split_items, split_on_and

SOURCE = "Values from the Indian Nutrient Databank (INDB). Portions differ between homes, so this is an estimate."

MESSAGES = {
    "not_recognised": "Food not recognised. INDB has cooked Indian dishes, not raw foods like fruit or plain milk.",
    "did_you_mean": "Not sure which food you meant, so it was not counted.",
    "needs_pieces": "Can't estimate this fried food by weight. Please give the number of pieces instead.",
    "unreliable": "INDB's numbers for one piece of this food don't look right, so it was not counted.",
    "check_amount": "This amount doesn't look right for one meal, so it was not counted. Please check it.",
    "needs_grams": "INDB has no serving size for this amount. Please give the amount in grams.",
}

# One piece heavier than this can't be right: INDB says one rasgulla weighs 342 g and has 88 g of
# carbs, probably because the recipe counts all the sugar syrup. Foods with few carbs are left
# alone, because there the error hardly changes the estimate (e.g. butter chicken).
MAX_PIECE_GRAMS = {"cookie": 100, "biscuit": 130, "gulab jamun": 100, "piece": 200, "slice": 200, "large slice": 250}
FEW_CARBS = 20

# More than this in one meal is probably a typing mistake ("1000 chapati").
MAX_AMOUNT = {"serving": 30, "spoon": 30, "grams": 2000}


def is_unreliable(food: pd.Series) -> bool:
    """True if INDB's weight for one piece of this food is unrealistic and it has many carbs."""
    limit = MAX_PIECE_GRAMS.get(food["serving_unit"])
    return limit is not None and food["serving_g"] > limit and food["carbs_per_serving"] > FEW_CARBS


@lru_cache(maxsize=1)
def get_matcher() -> FoodMatcher:
    """Load INDB and build the matcher once, then reuse it."""
    return FoodMatcher(load_food_table())


def serving_text(food: pd.Series) -> str:
    """e.g. '1 serving = 1 plate, about 300 g' (weight left out when unreliable)."""
    text = f"1 serving = 1 {food['serving_unit']}"
    if food["weight_trusted"] and pd.notna(food["serving_g"]):
        text += f", about {food['serving_g']:.0f} g"
    return text


def calculate(item, food: pd.Series) -> dict:
    """Carbs for one matched item, or the reason we can't calculate it."""
    result = {"food": food["food_name"], "quantity": item.quantity, "unit": item.unit}
    if is_unreliable(food):
        return {**result, "status": "unreliable"}
    if not 0 < item.quantity <= MAX_AMOUNT[item.unit]:
        return {**result, "status": "check_amount"}

    if item.unit == "grams":
        if not food["weight_trusted"]:
            return {**result, "status": "needs_pieces"}
        carbs = item.quantity * food["carbs_per_100g"] / 100
        return {**result, "status": "ok", "carbs_g": round(float(carbs), 1),
                "basis": f"{item.quantity:g} g x {food['carbs_per_100g']:.1f} g carbs per 100 g"}

    no_serving = pd.isna(food["carbs_per_serving"])
    spoon_mismatch = item.unit == "spoon" and "spoon" not in str(food["serving_unit"])
    if no_serving or spoon_mismatch:
        return {**result, "status": "needs_grams"}
    carbs = item.quantity * food["carbs_per_serving"]
    return {**result, "status": "ok", "carbs_g": round(float(carbs), 1), "basis": serving_text(food)}


def estimate_item(text: str, matcher: FoodMatcher) -> list:
    """One piece of the meal -> one or more item results.

    If the whole piece isn't a known food ("dal and rice"), try splitting it on
    "and"/"with". Dish names containing those words ("Beans and macaroni") still
    match as a whole, because we try the whole piece first.
    """
    item = parse_item(text)
    match = matcher.match(item.food)
    parts = split_on_and(text)

    if match.status != "ok" and len(parts) > 1:
        return [r for part in parts for r in estimate_item(part, matcher)]

    if match.status != "ok":
        return [{"text": text, "status": match.status, "suggestions": match.suggestions}]
    return [{"text": text, **calculate(item, match.food)}]


def estimate_carbs(meal_text: str) -> dict:
    """Item-by-item carbs, the total of what could be counted, and what couldn't."""
    try:
        matcher = get_matcher()
        items = [r for piece in split_items(meal_text) for r in estimate_item(piece, matcher)]
        for item in items:
            if item["status"] != "ok":
                item["message"] = MESSAGES[item["status"]]

        counted = [i for i in items if i["status"] == "ok"]
        total = round(sum(i["carbs_g"] for i in counted), 1)
        logging.info(f"Food log: {len(counted)}/{len(items)} items counted, {total} g carbs")
        return {
            "items": items,
            "total_carbs_g": total,
            "all_items_counted": len(counted) == len(items),
            "source": SOURCE,
            "disclaimer": DISCLAIMER,
        }
    except Exception as e:
        raise CustomException(e, sys) from e
