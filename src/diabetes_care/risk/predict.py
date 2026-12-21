"""Predict one person's diabetes risk and explain it with SHAP.

Usage:
    from diabetes_care.risk.predict import predict_risk
    result = predict_risk({"HighBP": 1, "BMI": 34, ...})

Note: because the model was trained with class weights, `risk_score` is a
score from 0 to 1, not a calibrated "% chance of having diabetes".
"""

import sys
from functools import lru_cache

import joblib
import pandas as pd

from diabetes_care.config import DISCLAIMER
from diabetes_care.exception import CustomException
from diabetes_care.logger import logging
from diabetes_care.risk.data import FEATURES
from diabetes_care.risk.train import MODEL_PATH

UNCERTAIN_LABEL = "Uncertain, needs expert review"

# The model still uses these features, but they are never shown as reasons.
# Their learned effects come from survey bias (e.g. who gets diagnosed), and
# shown to a user they would read like "smoking lowers your risk".
HIDDEN_FROM_REASONS = {
    "Smoker", "HvyAlcoholConsump", "CholCheck", "AnyHealthcare", "NoDocbcCost", "MentHlth",
}

# Only show a reason if it moved the score at least this much (SHAP, log-odds units).
MIN_IMPACT = 0.05

ADVICE = {
    "Higher risk": "Please talk to a doctor about a blood sugar test (HbA1c or fasting glucose).",
    "Lower risk": "This does not rule out diabetes. Get regular check-ups.",
    UNCERTAIN_LABEL: "Your answers are close to the line. Please ask a doctor for a blood sugar test.",
}

# Allowed (min, max) for every input, from the survey's coding.
VALID_RANGES = {f: (0, 1) for f in FEATURES}
VALID_RANGES.update({
    "BMI": (12, 98), "GenHlth": (1, 5), "MentHlth": (0, 30), "PhysHlth": (0, 30),
    "Age": (1, 13), "Education": (1, 6), "Income": (1, 8),
})

# Plain-English names for the explanation.
FEATURE_NAMES = {
    "HighBP": "High blood pressure", "HighChol": "High cholesterol",
    "CholCheck": "Cholesterol checked in last 5 years", "BMI": "BMI", "Smoker": "Has smoked 100+ cigarettes",
    "Stroke": "Had a stroke", "HeartDiseaseorAttack": "Heart disease or heart attack",
    "PhysActivity": "Physically active", "Fruits": "Eats fruit daily", "Veggies": "Eats vegetables daily",
    "HvyAlcoholConsump": "Heavy drinker", "AnyHealthcare": "Has health coverage",
    "NoDocbcCost": "Skipped a doctor due to cost", "GenHlth": "General health",
    "MentHlth": "Poor mental health days (of 30)", "PhysHlth": "Poor physical health days (of 30)",
    "DiffWalk": "Difficulty walking", "Sex": "Sex", "Age": "Age group",
    "Education": "Education level", "Income": "Income level",
}
AGE_GROUPS = {1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49", 7: "50-54",
              8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74", 12: "75-79", 13: "80+"}
GENERAL_HEALTH = {1: "excellent", 2: "very good", 3: "good", 4: "fair", 5: "poor"}


@lru_cache(maxsize=1)
def load_model():
    """Load the saved model and build the SHAP explainer once, then reuse them."""
    import shap  # slow import, so only when a prediction is actually needed

    saved = joblib.load(MODEL_PATH)
    saved["explainer"] = shap.TreeExplainer(saved["model"])
    logging.info(f"Loaded risk model from {MODEL_PATH}")
    return saved


def validate(person: dict) -> pd.DataFrame:
    """Check every feature is present and in range; return a 1-row DataFrame."""
    missing = [f for f in FEATURES if f not in person]
    if missing:
        raise ValueError(f"Missing inputs: {missing}")
    for f in FEATURES:
        low, high = VALID_RANGES[f]
        if not low <= person[f] <= high:
            raise ValueError(f"{f}={person[f]} is outside the allowed range {low}-{high}")
    return pd.DataFrame([person])[FEATURES]


def describe(feature: str, value) -> str:
    """Turn a feature and its value into readable text, e.g. 'Age group: 60-64'."""
    name = FEATURE_NAMES[feature]
    if feature == "Age":
        return f"{name}: {AGE_GROUPS[value]}"
    if feature == "GenHlth":
        return f"{name}: {GENERAL_HEALTH[value]}"
    if feature == "Sex":
        return f"{name}: {'male' if value == 1 else 'female'}"
    if VALID_RANGES[feature] == (0, 1):
        return f"{name}: {'yes' if value == 1 else 'no'}"
    return f"{name}: {value}"


def risk_label(score: float, threshold: float, margin: float) -> str:
    """'Higher risk', 'Lower risk', or 'Uncertain' when too close to call."""
    if abs(score - threshold) < margin:
        return UNCERTAIN_LABEL
    return "Higher risk" if score >= threshold else "Lower risk"


def pick_reasons(person: dict, shap_values, label: str, top_n: int = 3) -> list:
    """The few features that best explain this label, in plain English.

    Higher risk / Uncertain -> features that raised the score.
    Lower risk -> features that lowered it.
    Hidden features and tiny effects are left out.
    """
    impact = pd.Series(shap_values, index=FEATURES).drop(list(HIDDEN_FROM_REASONS))

    if label == "Lower risk":
        impact = -impact  # flip, so "lowered the most" becomes the largest number

    impact = impact[impact >= MIN_IMPACT].sort_values(ascending=False)
    return [describe(f, person[f]) for f in impact.index[:top_n]]


def predict_risk(person: dict, top_n: int = 3) -> dict:
    """Risk label, score, the main reasons for the label, and advice."""
    try:
        row = validate(person)
        saved = load_model()

        score = float(saved["model"].predict_proba(row)[0, 1])
        label = risk_label(score, saved["threshold"], saved["uncertain_margin"])

        # SHAP value per feature: how much it pushed this person's score up (+) or down (-).
        shap_values = saved["explainer"].shap_values(row)[0]
        reasons = pick_reasons(person, shap_values, label, top_n)

        logging.info(f"Risk prediction: {label} (score {score:.3f})")
        return {
            "label": label,
            "risk_score": round(score, 3),
            "threshold": round(saved["threshold"], 3),
            "reasons": reasons,
            "advice": ADVICE[label],
            "disclaimer": DISCLAIMER,
        }
    except Exception as e:
        raise CustomException(e, sys) from e
