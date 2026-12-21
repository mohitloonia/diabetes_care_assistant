"""Tests for the risk model's threshold, labels, input checks and prediction."""

import numpy as np
import pytest

from diabetes_care.config import DISCLAIMER
from diabetes_care.exception import CustomException
from diabetes_care.risk.data import FEATURES
from diabetes_care.risk.predict import (
    ADVICE,
    FEATURE_NAMES,
    HIDDEN_FROM_REASONS,
    UNCERTAIN_LABEL,
    describe,
    pick_reasons,
    predict_risk,
    risk_label,
    validate,
)
from diabetes_care.risk.train import MODEL_PATH, choose_threshold

PERSON = dict(HighBP=1, HighChol=1, CholCheck=1, BMI=36, Smoker=1, Stroke=0, HeartDiseaseorAttack=1,
              PhysActivity=0, Fruits=0, Veggies=1, HvyAlcoholConsump=0, AnyHealthcare=1, NoDocbcCost=0,
              GenHlth=4, MentHlth=5, PhysHlth=15, DiffWalk=1, Sex=1, Age=10, Education=4, Income=3)


def test_choose_threshold_reaches_target_recall():
    y = np.array([0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.6, 0.3, 0.5, 0.7, 0.9])
    threshold = choose_threshold(y, scores, target_recall=0.75)
    caught = (scores[y == 1] >= threshold).mean()
    assert caught >= 0.75
    assert threshold == 0.5  # the highest threshold that still catches 3 of 4


def test_risk_label():
    assert risk_label(0.90, threshold=0.5, margin=0.05) == "Higher risk"
    assert risk_label(0.10, threshold=0.5, margin=0.05) == "Lower risk"
    assert risk_label(0.52, threshold=0.5, margin=0.05) == UNCERTAIN_LABEL


def test_describe_is_readable():
    assert describe("Age", 9) == "Age group: 60-64"
    assert describe("HighBP", 1) == "High blood pressure: yes"
    assert describe("BMI", 36) == "BMI: 36"


def test_validate_rejects_missing_and_out_of_range():
    with pytest.raises(ValueError, match="Missing"):
        validate({"BMI": 30})
    with pytest.raises(ValueError, match="outside"):
        validate(dict(PERSON, Age=20))
    assert list(validate(PERSON).columns) == FEATURES


def fake_shap(values: dict):
    """SHAP values for all features: 0 except the ones given."""
    return np.array([values.get(f, 0.0) for f in FEATURES])


def test_hidden_features_never_shown_even_with_big_impact():
    # Give every hidden feature a huge push in both directions.
    big = {f: 2.0 for f in HIDDEN_FROM_REASONS}
    for label, sign in [("Higher risk", 1), ("Lower risk", -1)]:
        shap = fake_shap({f: sign * v for f, v in big.items()})
        reasons = pick_reasons(PERSON, shap, label)
        hidden_names = {FEATURE_NAMES[f] for f in HIDDEN_FROM_REASONS}
        assert not any(r.split(":")[0] in hidden_names for r in reasons)


def test_reasons_follow_the_label():
    shap = fake_shap({"BMI": 0.5, "HighBP": 0.3, "Age": -0.4, "GenHlth": -0.2})
    assert pick_reasons(PERSON, shap, "Higher risk") == ["BMI: 36", "High blood pressure: yes"]
    assert pick_reasons(PERSON, shap, "Lower risk") == ["Age group: 65-69", "General health: fair"]
    assert pick_reasons(PERSON, shap, UNCERTAIN_LABEL) == ["BMI: 36", "High blood pressure: yes"]


def test_tiny_effects_are_dropped():
    shap = fake_shap({"BMI": 0.5, "Sex": 0.01})
    assert pick_reasons(PERSON, shap, "Higher risk") == ["BMI: 36"]


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained yet")
def test_predict_risk_output():
    result = predict_risk(PERSON)

    assert result["label"] in {"Higher risk", "Lower risk", UNCERTAIN_LABEL}
    assert 0 <= result["risk_score"] <= 1
    assert result["advice"] == ADVICE[result["label"]]
    assert result["disclaimer"] == DISCLAIMER  # safety rule: always present
    assert len(result["reasons"]) <= 3


def test_predict_risk_bad_input_raises_custom_exception():
    with pytest.raises(CustomException):
        predict_risk({"BMI": 30})
