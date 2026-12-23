"""Turn everyday answers (age, height, weight) into the survey's codes the risk model expects."""

import sys

from diabetes_care.exception import CustomException


def bmi_from(height_cm: float, weight_kg: float) -> int:
    """Body mass index = weight / height squared, as a whole number like in the survey."""
    return round(weight_kg / (height_cm / 100) ** 2)


def age_group(age: int) -> int:
    """The survey's age code: 1 = 18-24, then one code per 5 years, up to 13 = 80 or older."""
    if age < 18:
        raise ValueError("The risk check is for adults (18 or older)")
    return min(13, max(1, (age - 15) // 5))


def person_from_answers(age: int, height_cm: float, weight_kg: float, **answers) -> dict:
    """The input for predict_risk(). `answers` are the other features, already coded (1 = yes, 0 = no)."""
    try:
        return {"Age": age_group(age), "BMI": bmi_from(height_cm, weight_kg), **answers}
    except Exception as e:
        raise CustomException(e, sys) from e
