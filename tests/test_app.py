"""Tests for the website: they fill in the page and press the buttons, without a browser."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from diabetes_care.config import DISCLAIMER, PROJECT_ROOT
from diabetes_care.exception import CustomException
from diabetes_care.risk.data import FEATURES
from diabetes_care.risk.form import age_group, bmi_from, person_from_answers
from diabetes_care.risk.insights import diabetes_rate
from diabetes_care.risk.train import MODEL_PATH

NUMBERS = {"age": 67, "height": 165, "weight": 98, "PhysHlth": 15}
CHOICES = {"Sex": 1, "GenHlth": 4, "HighBP": 1, "HighChol": 1, "Stroke": 0, "HeartDiseaseorAttack": 1,
           "PhysActivity": 0, "Fruits": 0, "Veggies": 1, "DiffWalk": 1}


@pytest.mark.parametrize("age, code", [(18, 1), (24, 1), (25, 2), (64, 9), (65, 10), (79, 12), (80, 13), (99, 13)])
def test_age_group_matches_the_survey(age, code):
    assert age_group(age) == code


def test_person_has_every_feature_and_adults_only():
    assert bmi_from(165, 98) == 36
    answers = dict(CHOICES, PhysHlth=15)
    assert set(person_from_answers(67, 165, 98, **answers)) == set(FEATURES)
    with pytest.raises(CustomException, match="adults"):
        person_from_answers(12, 150, 40, **answers)


def test_diabetes_rate_is_a_percentage_per_group():
    df = pd.DataFrame({"HighBP": [0, 0, 1, 1], "Diabetes_binary": [0, 0, 0, 1]})
    assert diabetes_rate(df, "HighBP", {0: "no", 1: "yes"}) == {"no": 0.0, "yes": 50.0}


def open_app() -> AppTest:
    app = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not app.exception
    return app


def test_unanswered_questions_give_no_result():
    app = open_app()
    app.button[0].click().run()
    assert "14" in app.warning[0].value  # 13 features, but BMI needs two answers
    assert not app.error


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained yet")
def test_risk_check_shows_result_reasons_and_disclaimer():
    app = open_app()
    for key, value in NUMBERS.items():
        app.number_input(key=key).set_value(value)
    for key, value in CHOICES.items():
        app.segmented_control(key=key).set_value(value)
    app.button[0].click().run()
    assert not app.exception
    assert "doctor" in app.error[0].value  # this person is at higher risk
    shown = " ".join(m.value for m in app.markdown)
    assert DISCLAIMER in shown and "BMI: 36" in shown
