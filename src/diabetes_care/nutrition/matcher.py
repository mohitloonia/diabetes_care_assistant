"""Find which INDB food a name like "chapathi" or "rajma" refers to.

Order of checks:
1. Common generic words ("rice", "dal") -> a fixed, documented default dish.
2. Exact name match (including local names, e.g. "dahi chawal" -> Curd rice).
3. Fuzzy match with RapidFuzz, for spelling variants ("chapathi" -> chapati).

If the best match is weak, or two different foods match about equally well,
we don't guess: the result is "did you mean ...?" or "not recognised".
"""

from dataclasses import dataclass, field

import pandas as pd
from rapidfuzz import fuzz, process

from diabetes_care.nutrition.data import normalise

# Generic words people use -> the INDB dish they most likely mean.
# The matched dish name is always shown, so the user can see this choice.
DEFAULT_DISHES = {
    "rice": "ASC113", "chawal": "ASC113", "plain rice": "ASC113", "steamed rice": "ASC113",
    "dal": "ASC155", "daal": "ASC155",  # Mixed dal
    "paratha": "ASC097", "parantha": "ASC097",  # Plain paratha
    "tea": "ASC001", "chai": "ASC001",  # Hot tea (with milk and sugar)
    "dosa": "BFP148", "dosai": "BFP148",  # Plain dosa
    "idly": "ASC144",  # Idli (common spelling)
    "rajmah": "ASC165",  # Kidney bean curry
    "khichdi": "BFP144", "khichri": "BFP144",  # Plain khichdi
    "rajma": "ASC165",  # Kidney bean curry
    "upma": "BFP039",  # Semolina upma
    "samosa": "ASC361",  # Potato samosa
    "puri": "ASC107",  # Poori
}

# Words where a wrong guess changes the carbs a lot, so we always ask.
ASK_WHICH = {"lassi": ["Sweet Lassi (Meethi lassi)", "Lassi (salted)"]}

ACCEPT_SCORE = 90  # fuzzy score needed to accept a match
SUGGEST_SCORE = 75  # between this and ACCEPT_SCORE: "did you mean ...?"
TIE_MARGIN = 3  # another food this close to the best one -> ambiguous

# Small joining words that don't change which dish is meant ("aloo ka paratha").
JOINING_WORDS = {"ka", "ki", "ke", "aur", "and", "with", "in", "of", "the"}


def content_words(text: str) -> set:
    return set(text.split()) - JOINING_WORDS


def adds_words(query: str, alias: str) -> bool:
    """True if the dish name has more words than the user typed.

    "pav" vs "pav bhaji": the dish adds "bhaji", so "pav" alone must not be
    counted as pav bhaji. Spelling differences ("gobi" vs "gobhi") are fine.
    """
    return len(content_words(alias)) > len(content_words(query))


WORD_SCORE = 85  # how alike two single words must be ("gobi"/"gobhi" = 89)


def words_match(query: str, alias: str) -> bool:
    """True if every word the user typed closely matches a word in the dish name.

    Stops "masala chai" being accepted as "chat masala": chai vs chat only scores 75.
    """
    alias_words = content_words(alias)
    return all(
        any(fuzz.ratio(q, a) >= WORD_SCORE for a in alias_words)
        for q in content_words(query)
    )


@dataclass
class Match:
    status: str  # "ok", "did_you_mean" or "not_recognised"
    food: pd.Series | None = None  # the matched INDB row when status is "ok"
    score: float = 0.0
    suggestions: list = field(default_factory=list)  # food names to offer


class FoodMatcher:
    def __init__(self, foods: pd.DataFrame):
        self.foods = foods.set_index("food_code", drop=False)
        # alias -> list of food codes (some names belong to more than one food)
        self.alias_to_codes = {}
        for code, aliases in zip(foods["food_code"], foods["aliases"]):
            for alias in aliases:
                self.alias_to_codes.setdefault(alias, []).append(code)
        self.alias_list = list(self.alias_to_codes)
        # Full names as we show them in "did you mean", so typing one back always works.
        self.full_names = {normalise(n): c for c, n in zip(foods["food_code"], foods["food_name"])}

    def _found(self, code: str, score: float = 100.0) -> Match:
        return Match("ok", food=self.foods.loc[code], score=score)

    def _ask(self, codes: list, score: float) -> Match:
        names = list(dict.fromkeys(self.foods.loc[c, "food_name"] for c in codes))[:3]
        return Match("did_you_mean", score=score, suggestions=names)

    def match(self, name: str) -> Match:
        query = normalise(name)
        if not query:
            return Match("not_recognised")

        if query in self.full_names and query not in ASK_WHICH:
            return self._found(self.full_names[query])

        # Try the word as typed, then without a plural "s" ("idlis" -> "idli").
        for q in dict.fromkeys([query, query.rstrip("s")]):
            if q in ASK_WHICH:
                return Match("did_you_mean", score=100.0, suggestions=ASK_WHICH[q])
            if q in DEFAULT_DISHES:
                return self._found(DEFAULT_DISHES[q])
            codes = self.alias_to_codes.get(q, [])
            if len(codes) == 1:
                return self._found(codes[0])
            if len(codes) > 1:
                return self._ask(codes, 100.0)

        # Fuzzy: compare words against every alias, best first.
        # token_set_ratio compares whole words, so "kheer" doesn't match "kheere" (cucumber).
        results = process.extract(query, self.alias_list, scorer=fuzz.token_set_ratio, limit=10)
        if not results or results[0][1] < SUGGEST_SCORE:
            return Match("not_recognised", score=results[0][1] if results else 0.0)

        best_alias, best_score, _ = results[0]
        best_codes = self.alias_to_codes[best_alias]
        # Other foods that scored almost as well -> we can't tell which one is meant.
        close_codes = [
            c for alias, score, _ in results if score >= best_score - TIE_MARGIN
            for c in self.alias_to_codes[alias]
        ]
        ambiguous = len(set(close_codes)) > 1

        confident = (
            best_score >= ACCEPT_SCORE
            and not ambiguous
            and not adds_words(query, best_alias)
            and words_match(query, best_alias)
        )
        if confident:
            return self._found(best_codes[0], best_score)
        return self._ask(close_codes if ambiguous else best_codes, best_score)
