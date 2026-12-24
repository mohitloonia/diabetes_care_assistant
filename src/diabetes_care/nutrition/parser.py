"""Turn meal text into items with a quantity, a unit and a food name.

    "2 chapati, half plate rice"  ->  [Item(2, None, "chapati"), Item(0.5, "serving", "rice")]

spaCy's tokenizer splits the text into words and spots numbers ("2", "1.5", "two").
We use only the tokenizer (spacy.blank), so no language model has to be downloaded.
"""

import re
from dataclasses import dataclass
from functools import lru_cache

import spacy

NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "half": 0.5, "quarter": 0.25, "dozen": 12,
}

# Container or count words: they all mean "one serving" of that food,
# using the serving size INDB gives for it (e.g. 1 plate of rice ≈ 300 g).
SERVING_WORDS = {
    "katori", "katoris", "bowl", "bowls", "plate", "plates", "cup", "cups",
    "glass", "glasses", "piece", "pieces", "pc", "pcs", "serving", "servings",
    "slice", "slices",
}

# Weight words. ml is treated as grams (close enough for drinks like lassi or tea).
GRAM_WORDS = {"g", "gm", "gms", "gram", "grams", "ml"}

# Spoons: only usable when INDB's own serving is a spoon (e.g. dips, chutneys).
SPOON_WORDS = {"tsp", "tbsp", "teaspoon", "teaspoons", "tablespoon", "tablespoons", "spoon", "spoons"}

# Words that don't change the calculation, so they are skipped.
# (Size words are ignored: the INDB serving size is used and shown to the user.)
FILLER_WORDS = {"of", "small", "medium", "large", "big", "full", "some"}


@dataclass
class Item:
    text: str  # the original words, e.g. "half plate rice"
    quantity: float  # 0.5
    unit: str  # "serving", "grams" or "spoon"
    food: str  # "rice"


@lru_cache(maxsize=1)
def tokenizer():
    return spacy.blank("en")


def split_items(text: str) -> list:
    """Split a meal on commas, semicolons, '+' and new lines."""
    return [part.strip() for part in re.split(r"[,;+\n]", text) if part.strip()]


def split_on_and(chunk: str) -> list:
    """Split "dal and rice" / "roti with sabzi" into parts.

    Used only when the whole chunk isn't a known food, because some dish names
    contain these words ("Beans and macaroni", "Cornflakes with milk").
    """
    return [p.strip() for p in re.split(r"\b(?:and|with)\b", chunk) if p.strip()]


def to_number(token) -> float | None:
    """'2' -> 2.0, '1.5' -> 1.5, '1/2' -> 0.5, 'two' -> 2.0, 'rice' -> None."""
    word = token.lower_
    if word in NUMBER_WORDS:
        return float(NUMBER_WORDS[word])
    if not token.like_num:
        return None
    try:
        if "/" in word:
            top, bottom = word.split("/")
            return float(top) / float(bottom)
        return float(word)
    except ValueError:  # like_num is also true for words like "tenth"
        return None


# "rice 200g" -> amount at the end. Only with a weight unit: in "gobi 65" the number is part of the name.
AMOUNT_AT_END = re.compile(r"^(\D+?)\s*(\d+(?:\.\d+)?\s*(?:grams?|gms?|g|ml))$", re.IGNORECASE)


def parse_item(text: str) -> Item:
    """Read quantity and unit from the start of an item; the rest is the food."""
    quantity, unit, food_words = None, "serving", []

    amount_first = AMOUNT_AT_END.sub(r"\2 \1", text.strip())  # "rice 200g" -> "200g rice"
    spaced = re.sub(r"(\d)([a-zA-Z])", r"\1 \2", amount_first)  # "250ml" -> "250 ml"
    for token in tokenizer()(spaced):
        word = token.lower_
        number = to_number(token)

        if number is not None and quantity is None and not food_words:
            quantity = number
        elif number is not None and quantity is not None and not food_words:
            quantity *= number  # "half dozen" -> 0.5 * 12
        elif word in GRAM_WORDS and not food_words:
            unit = "grams"
        elif word in SPOON_WORDS and not food_words:
            unit = "spoon"
        elif word in SERVING_WORDS and not food_words:
            unit = "serving"
        elif word in FILLER_WORDS or token.is_punct:
            continue
        else:
            food_words.append(word)

    return Item(
        text=text,
        quantity=quantity if quantity is not None else 1.0,  # "rice" means 1 serving
        unit=unit,
        food=" ".join(food_words),
    )
