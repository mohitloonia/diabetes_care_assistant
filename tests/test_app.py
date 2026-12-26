"""Tests for the website: they fill in the page and press the buttons, without a browser."""

import io
import json
import re

import pandas as pd
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from diabetes_care.chatbot.answer import MESSAGES, reply
from diabetes_care.config import DISCLAIMER, PROJECT_ROOT
from diabetes_care.exception import CustomException
from diabetes_care.nutrition.data import INDB_PATH
from diabetes_care.retina.predict import decide
from diabetes_care.retina.train import METRICS_PATH as RETINA_METRICS_PATH
from diabetes_care.risk.data import FEATURES
from diabetes_care.risk.form import age_group, bmi_from, person_from_answers
from diabetes_care.risk.insights import diabetes_rate
from diabetes_care.risk.train import METRICS_PATH as RISK_METRICS_PATH, MODEL_PATH

NUMBERS = {"age": 67, "height_cm": 165, "weight_kg": 98, "PhysHlth": 15}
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


def tab(app: AppTest, name: str):
    """One tab only, so a test can't pass or fail because of something on another tab."""
    return next(t for t in app.tabs if t.label.endswith(name))


def press(app: AppTest, label: str) -> None:
    """Press the button with this text."""
    next(b for b in app.button if b.label == label).click().run()


def go_to(app: AppTest, name: str) -> None:
    """Open another page, like the menu does."""
    app.session_state["page"] = tab(app, name).label
    app.run()
    assert not app.exception


def test_3d_banner_has_a_backup_and_a_shape_for_every_tool():
    folder = PROJECT_ROOT / "app" / "banner3d"
    script = (folder / "banner.js").read_text(encoding="utf-8")
    assert (folder / "banner.html").read_text(encoding="utf-8").count("{picture}") == 1  # the normal banner goes here
    assert re.search(r"three@\d+\.\d+\.\d+/", script)  # a fixed version, so an update can't break the page
    for page in ("risk", "eyes", "food", "ask"):  # the same names as the Home cards
        assert f"  {page}: {{ make:" in script


def test_only_home_has_the_3d_page():
    app = open_app()
    for name in ("Risk", "Eyes", "Food", "Ask", "About"):
        go_to(app, name)
        assert "It never replaces a doctor." in tab(app, name).markdown[0].value
        assert not tab(app, "Home").children  # the 3D is switched off
    go_to(app, "Home")
    assert tab(app, "Home").children


def answer_step(app: AppTest) -> None:
    """Fill in the questions of the step on the page, for a person at higher risk."""
    risk = tab(app, "Risk")
    for box in risk.number_input:
        box.set_value(NUMBERS[box.key])
    for choice in risk.segmented_control:
        choice.set_value(CHOICES[choice.key])


def step_shown(app: AppTest) -> str:
    return tab(app, "Risk").subheader[0].value


def test_each_step_needs_every_answer():
    app = open_app()
    for title, questions in [("About you", 4), ("Your health", 7), ("Your habits", 3)]:  # 14 in total
        button = "Check my risk" if title == "Your habits" else "Next"
        press(app, button)
        assert step_shown(app) == title  # still on the same step
        assert f"Still empty: {questions}." in tab(app, "Risk").warning[0].value
        if button == "Next":
            answer_step(app)
            press(app, button)
            assert not app.exception and not tab(app, "Risk").warning
    assert "risk_result" not in app.session_state


def test_back_keeps_the_answers():
    app = open_app()
    answer_step(app)
    press(app, "Next")
    app.number_input(key="PhysHlth").set_value(0)  # half a step, and 0 must not be read as "empty"
    press(app, "Back")
    assert app.number_input(key="age").value == 67 and app.segmented_control(key="Sex").value == 1
    app.segmented_control(key="Sex").set_value(0)  # Female has the code 0
    press(app, "Next")
    assert app.number_input(key="PhysHlth").value == 0
    press(app, "Back")
    assert app.segmented_control(key="Sex").value == 0


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained yet")
def test_risk_check_shows_result_reasons_and_disclaimer():
    app = open_app()
    for button in ("Next", "Next", "Check my risk"):
        answer_step(app)
        press(app, button)
    assert not app.exception
    assert app.session_state["risk_answers"] == NUMBERS | CHOICES  # nothing lost between the steps
    assert "doctor" in tab(app, "Risk").error[0].value  # this person is at higher risk
    shown = " ".join(m.value for m in tab(app, "Risk").markdown)
    assert DISCLAIMER in shown and "BMI: 36" in shown

    go_to(app, "Food")  # opens another page: the result stays
    assert tab(app, "Risk").error
    press(app, "Back")  # the answers can change now, so the old result must go
    assert not tab(app, "Risk").error


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained yet")
def test_start_again_forgets_the_answers():
    app = open_app()
    for button in ("Next", "Next", "Check my risk"):
        answer_step(app)
        press(app, button)
    press(app, "Start again")
    assert step_shown(app) == "About you" and not tab(app, "Risk").error
    assert app.number_input(key="age").value is None


def png(colour="white") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (200, 200), colour).save(buffer, format="PNG")
    return buffer.getvalue()


def upload_photo(content: bytes) -> AppTest:
    app = open_app()
    app.file_uploader(key="retina_photo").upload("eye.png", content).run()
    assert not app.exception
    return app


def test_eye_tab_explains_the_possible_results_before_an_upload():
    eyes = tab(open_app(), "Eyes")
    titles = [box.proto.title for box in (*eyes.error, *eyes.warning, *eyes.info)]
    assert titles == ["See an eye doctor", "Uncertain", "Photo not checked", "No extra eye doctor visit suggested"]
    assert DISCLAIMER in " ".join(m.value for m in eyes.markdown)
    assert "Your result" not in [s.value for s in eyes.subheader]


def test_eye_tab_rejects_other_pictures_and_broken_files():
    wrong = upload_photo(png())
    assert "doesn't look like a retina photo" in tab(wrong, "Eyes").warning[0].value
    assert DISCLAIMER in " ".join(m.value for m in tab(wrong, "Eyes").markdown)
    broken = upload_photo(b"this is not a picture")
    assert "could not be opened" in tab(broken, "Eyes").error[0].value


@pytest.mark.parametrize("probs, box, shows_grade", [
    ([0.05, 0.05, 0.80, 0.05, 0.05], "error", False),    # refer: the grade must stay hidden
    ([0.60, 0.18, 0.12, 0.05, 0.05], "warning", False),  # too close to the threshold
    ([0.95, 0.03, 0.01, 0.005, 0.005], "info", True),
])
def test_eye_tab_shows_each_result_safely(monkeypatch, probs, box, shows_grade):
    # A made-up model answer, so the test doesn't need the trained model.
    result = decide(probs, threshold=0.227)
    concern = result["mode"] != "no_refer"
    result |= {"heatmap": Image.new("RGB", (50, 50)) if concern else None, "explanation": "Why"}
    monkeypatch.setattr("diabetes_care.retina.predict.predict_retina", lambda photo: result)

    eyes = tab(upload_photo(png()), "Eyes")
    assert getattr(eyes, box)[0].value == result["message"]  # the person's own result comes first
    assert "See all possible results" in [e.label for e in eyes.expander]
    shown = " ".join(m.value for m in eyes.markdown)
    assert DISCLAIMER in shown
    assert ("Closest grade" in shown) == shows_grade
    everything = shown + " ".join(c.value for c in eyes.caption)
    assert "Moderate" not in everything and str(result["referral_probability"]) not in everything


def test_eye_photo_is_checked_once_even_after_opening_another_page(monkeypatch):
    calls = []
    result = decide([0.95, 0.03, 0.01, 0.005, 0.005], threshold=0.227) | {"heatmap": None, "explanation": "Why"}
    monkeypatch.setattr("diabetes_care.retina.predict.predict_retina", lambda photo: calls.append(1) or result)
    app = upload_photo(png())
    go_to(app, "Food")
    assert tab(app, "Eyes").info[0].value == result["message"] and len(calls) == 1


@pytest.mark.skipif(not INDB_PATH.exists(), reason="INDB not downloaded")
@pytest.mark.parametrize("meal, total, complete", [
    ("2 chapati, dal", "43 g", True),
    ("2 chapati, lassi", "26 g", False),
    ("hello", None, False),  # nothing counted: no "0 g" that looks like a real answer
])
def test_food_tab_total_and_uncounted_foods(meal, total, complete):
    app = open_app()
    app.text_input(key="meal").set_value(meal)
    press(app, "Estimate carbs")
    assert not app.exception
    titles = [s.value for s in tab(app, "Food").subheader]
    assert titles == ([f"About {total} of carbs"] if total else [])
    shown = " ".join(m.value for m in tab(app, "Food").markdown)
    assert ("Not counted" in shown) == (not complete)
    assert DISCLAIMER in shown


@pytest.mark.skipif(not INDB_PATH.exists(), reason="INDB not downloaded")
def test_food_tab_still_shows_serving_sizes():
    app = open_app()
    app.text_input(key="meal").set_value("2 chapati")
    press(app, "Estimate carbs")
    details = next(e for e in app.expander if e.label == "See how this was calculated")
    assert "about 36 g" in details.markdown[0].value


@pytest.mark.skipif(not INDB_PATH.exists(), reason="INDB not downloaded")
def test_food_result_stays_after_opening_another_page_and_goes_when_replaced():
    app = open_app()
    app.text_input(key="meal").set_value("2 chapati, dal, 200 g rice")
    press(app, "Estimate carbs")
    go_to(app, "Risk")  # opens another page
    food = tab(app, "Food")
    assert food.subheader[0].value == "About 94 g of carbs"
    assert "Boiled rice" in food.info[0].value and "51 g of 94 g" in food.info[0].value
    app.text_input(key="meal").set_value(" ")
    press(app, "Estimate carbs")
    assert not tab(app, "Food").subheader  # an old result must not sit under a new meal


def test_carbs_by_food_adds_repeats_and_groups_small_foods():
    # The function is in the app file, so take it from a run of the page without drawing anything.
    source = (PROJECT_ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    start, end = source.index("MAX_SLICES ="), source.index("def show_carb_ring")
    names = {"pd": pd}
    exec(source[start:end], names)
    meal = [("rice", 50), ("dal", 17), ("rice", 10), ("egg", 0), ("a", 9), ("b", 8), ("c", 7), ("d", 6)]
    slices = names["carbs_by_food"]([{"food": f, "carbs_g": g} for f, g in meal])
    assert list(slices["food"]) == ["rice", "dal", "a", "b", "Other foods"]
    assert list(slices["carbs"]) == [60, 17, 9, 8, 13]


def confusion_text(path) -> list[str]:
    """The numbers the About tab must show, from a saved result file."""
    saved = json.loads(path.read_text())
    result = saved.get("xgboost") or saved["test"]
    counts = [f"{n:,}" for n in result["confusion_matrix"].values()]
    return [f"Recall {result['recall']:.1%}", f"Precision {result['precision']:.1%}", *counts]


@pytest.mark.parametrize("path", [RISK_METRICS_PATH, RETINA_METRICS_PATH])
def test_about_tab_matches_the_saved_results(path):
    if not path.exists():
        pytest.skip("model not trained yet")
    about = (PROJECT_ROOT / "app" / "about.md").read_text(encoding="utf-8")
    assert [text for text in confusion_text(path) if text not in about] == []


def ask(question: str) -> AppTest:
    app = open_app()
    app.text_input(key="question").set_value(question)
    press(app, "Ask")
    assert not app.exception
    return app


SOURCE = {"title": "WHO guide", "url": "https://example.org/who.pdf", "page": 7, "text": "Take ~15 g of sugar * now", "score": 0.8}


@pytest.mark.parametrize("mode, box", [
    ("emergency", "error"), ("ask_doctor", "warning"), ("dont_know", "info"), ("sources_only", "info")])
def test_chat_tab_shows_each_safe_reply(monkeypatch, mode, box):
    sources = [SOURCE] if mode == "sources_only" else []
    monkeypatch.setattr("diabetes_care.chatbot.answer.answer_question",
                        lambda question: reply(mode, MESSAGES[mode], sources))
    app = ask("a question")
    assert MESSAGES[mode] in [b.value for b in getattr(tab(app, "Ask"), box)]
    assert DISCLAIMER in " ".join(m.value for m in tab(app, "Ask").markdown)
    assert [t.value for t in app.text] == ["a question"] + [s["text"] for s in sources]


def test_chat_tab_shows_a_written_answer_with_its_sources(monkeypatch):
    monkeypatch.setattr("diabetes_care.chatbot.answer.answer_question",
                        lambda question: reply("answer", "Take ~15 g ~now [2].", [{**SOURCE, "number": 2}]))
    app = ask("a question")
    shown = " ".join(m.value for m in tab(app, "Ask").markdown)
    assert "Take \\~15 g \\~now [2]." in shown  # not shown as crossed-out text
    assert DISCLAIMER in shown
    assert "[2] WHO guide, page 7" in [e.label for e in app.expander]
    assert [t.value for t in app.text] == ["a question", SOURCE["text"]]
    assert any("(https://example.org/who.pdf#page=7)" in m.value for m in app.markdown)  # link to the source


def test_chat_tab_keeps_earlier_answers_until_cleared(monkeypatch):
    monkeypatch.setattr("diabetes_care.chatbot.answer.answer_question",
                        lambda question: reply("dont_know", f"Reply to {question}"))
    app = ask("one")
    app.text_input(key="question").set_value("two")
    press(app, "Ask")
    go_to(app, "Food")  # opens another page
    chat = tab(app, "Ask")
    assert [t.value for t in chat.text] == ["two", "one"]  # newest first
    assert [i.value for i in chat.info] == ["Reply to two", "Reply to one"]  # each under its own question
    press(app, "Clear chat")
    assert not tab(app, "Ask").text


def test_eye_tab_switches_between_heatmap_and_photo(monkeypatch):
    result = decide([0.05, 0.05, 0.80, 0.05, 0.05], threshold=0.227)
    result |= {"heatmap": Image.new("RGB", (50, 50)), "explanation": "Red areas"}
    monkeypatch.setattr("diabetes_care.retina.predict.predict_retina", lambda photo: result)
    app = upload_photo(png())
    captions = lambda: [image.captions[0] for image in tab(app, "Eyes").image]
    assert captions() == ["Red areas"]  # the explanation is there without pressing anything
    app.segmented_control(key="eye_view").set_value("Photo").run()
    assert not app.exception and captions() == ["Your photo, cropped to the eye"]


def test_chat_tab_empty_question_and_failure(monkeypatch):
    assert "type a question" in tab(ask("  "), "Ask").warning[0].value

    def broken(question):
        raise CustomException("secret detail")

    monkeypatch.setattr("diabetes_care.chatbot.answer.answer_question", broken)
    message = tab(ask("a question"), "Ask").error[0].value
    assert "108" in message and "secret detail" not in message


@pytest.mark.parametrize("example, box", [("2 idli, sambar", "meal"), ("What are the symptoms of diabetes?", "question")])
def test_example_button_fills_the_box_only(example, box):
    app = open_app()
    press(app, example)
    assert app.text_input(key=box).value == example
    assert not tab(app, "Food").subheader and "**Sources**" not in [m.value for m in app.markdown]  # nothing is sent until the person presses the main button
