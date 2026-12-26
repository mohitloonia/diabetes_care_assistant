"""Tests for the risk model's threshold, labels, input checks and prediction."""

import huggingface_hub
import numpy as np
import pytest

from diabetes_care.config import DISCLAIMER
from diabetes_care.exception import CustomException
from diabetes_care.risk import predict
from diabetes_care.risk.data import FEATURES
from diabetes_care.risk.predict import (
    ADVICE,
    FEATURE_NAMES,
    UNCERTAIN_LABEL,
    describe,
    pick_reasons,
    predict_risk,
    risk_label,
    validate,
)
from diabetes_care.risk.train import MODEL_PATH, choose_threshold

PERSON = dict(HighBP=1, HighChol=1, BMI=36, Stroke=0, HeartDiseaseorAttack=1, PhysActivity=0, Fruits=0,
              Veggies=1, GenHlth=4, PhysHlth=15, DiffWalk=1, Sex=1, Age=10)


def test_choose_threshold_reaches_target_recall():
    y = np.array([0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.6, 0.3, 0.5, 0.7, 0.9])
    threshold = choose_threshold(y, scores, target_recall=0.75)
    caught = (scores[y == 1] >= threshold).mean()
    assert caught >= 0.75
    assert threshold == 0.5  # the highest threshold that still catches 3 of 4


def test_model_file_uses_the_laptop_copy_first_then_the_hub(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name: asked.append((repo, name)) or "from_hub")
    monkeypatch.setattr(predict, "HF_RISK_REPO", "me/risk")
    local = tmp_path / "risk_model.joblib"
    monkeypatch.setattr(predict, "MODEL_PATH", local)
    assert str(predict.model_file()) == "from_hub" and asked == [("me/risk", "risk_model.joblib")]

    local.write_text("model")
    assert predict.model_file() == local and len(asked) == 1  # nothing downloaded

    local.unlink()
    monkeypatch.setattr(predict, "HF_RISK_REPO", "")
    with pytest.raises(FileNotFoundError, match="HF_RISK_REPO"):
        predict.model_file()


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


def test_misleading_survey_features_are_not_used():
    # They would read like "smoking lowers your risk", or only make sense in the US.
    left_out = {"Smoker", "HvyAlcoholConsump", "CholCheck", "MentHlth",
                "Income", "Education", "AnyHealthcare", "NoDocbcCost"}
    assert not left_out & set(FEATURES)
    assert set(FEATURE_NAMES) == set(FEATURES)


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
