"""The Diabetes Care Assistant website.

Run from the project folder:
    streamlit run app/streamlit_app.py

This file only draws the page. All the work happens in src/diabetes_care/, so the
website and the API give the same results. Nothing a person enters is saved.
"""

import json

import pandas as pd
import streamlit as st
from PIL import Image

from diabetes_care.exception import CustomException
from diabetes_care.logger import logging
from diabetes_care.retina.predict import predict_retina
from diabetes_care.risk.form import person_from_answers
from diabetes_care.risk.insights import INSIGHTS_PATH
from diabetes_care.risk.predict import GENERAL_HEALTH, predict_risk

YES_NO_QUESTIONS = {
    # model feature: the question, worded like the survey the model learned from
    "HighBP": "Has a doctor ever told you that you have high blood pressure?",
    "HighChol": "Has a doctor ever told you that you have high cholesterol?",
    "Stroke": "Have you ever had a stroke?",
    "HeartDiseaseorAttack": "Have you ever had heart disease or a heart attack?",
    "PhysActivity": "Did you do any physical activity in the past 30 days, apart from your job?",
    "Fruits": "Do you eat fruit at least once a day?",
    "Veggies": "Do you eat vegetables at least once a day?",
    "DiffWalk": "Do you have serious difficulty walking or climbing stairs?",
}
REASONS_TITLE = {
    "Higher risk": "What raised your score the most",
    "Lower risk": "What lowered your score the most",
}


def show_error(error: Exception) -> None:
    """A friendly message for the person; the details go to the log."""
    logging.error(str(error))
    st.error("Something went wrong, so there is no result. Please check your answers and try again.")


def risk_form() -> dict | None:
    """The 13 questions. Returns the answers when the button is pressed, else None.

    Nothing is filled in beforehand, so a skipped question can't count as an answer.
    """
    with st.form("risk_form"):
        left, right = st.columns(2)
        with left:
            age = st.number_input("Age (years)", 18, 110, value=None, key="age")
            sex = st.segmented_control("Sex", [0, 1], format_func=["Female", "Male"].__getitem__, key="Sex")
        with right:
            height = st.number_input("Height (cm)", 120, 220, value=None, key="height")
            weight = st.number_input("Weight (kg)", 30, 250, value=None, key="weight")

        health = st.segmented_control("How is your health in general?", list(GENERAL_HEALTH),
                                      format_func=lambda code: GENERAL_HEALTH[code].capitalize(), key="GenHlth")
        sick_days = st.number_input("In the past 30 days, on how many days was your physical health not good?",
                                    0, 30, value=None, key="PhysHlth")
        yes_no = {feature: st.segmented_control(question, [1, 0], key=feature,
                                                format_func=lambda code: "Yes" if code else "No")
                  for feature, question in YES_NO_QUESTIONS.items()}
        pressed = st.form_submit_button("Check my risk", type="primary")

    if not pressed:
        return None
    answers = {"age": age, "height_cm": height, "weight_kg": weight, "Sex": sex, "GenHlth": health,
               "PhysHlth": sick_days, **yes_no}
    missing = sum(value is None for value in answers.values())
    if missing:
        st.warning(f"Please answer every question. Still empty: {missing}.")
        return None
    return answers


def show_risk_result(result: dict) -> None:
    # "Lower risk" is blue, not green: it must not look like "all clear".
    box = {"Higher risk": st.error, "Lower risk": st.info}.get(result["label"], st.warning)
    box(result["advice"], title=result["label"])
    if result["reasons"]:
        st.markdown(f"**{REASONS_TITLE.get(result['label'], 'What raised your score the most')}**")
        st.markdown("\n".join(f"- {reason}" for reason in result["reasons"]))
        st.caption("These are patterns the model found in survey data. They are not proven causes.")
    st.markdown(f"**{result['disclaimer']}**")


def show_insights() -> None:
    insights = json.loads(INSIGHTS_PATH.read_text())
    st.subheader("What the survey data shows")
    st.caption("Share of people with diabetes among 253,680 US adults (CDC survey, 2015).")
    captions = {
        "General health": "The rate rises from 2.5% in excellent health to 37.9% in poor health.",
        "Age": "The rate rises with age and levels off after 70.",
        "High blood pressure": "People with high blood pressure had diabetes about 4 times as often.",
    }
    for column, (name, rates) in zip(st.columns(3), insights.items()):
        with column:
            st.markdown(f"**{name}**")
            table = pd.DataFrame({name: rates.keys(), "% with diabetes": rates.values()})
            st.bar_chart(table, x=name, y="% with diabetes", sort=False, height=260, alt=captions[name])
            st.caption(captions[name])


@st.fragment  # using another tab doesn't rerun this one, so its result stays on screen
def risk_tab() -> None:
    st.header("Check your diabetes risk")
    st.markdown("For adults who have **not** been told they have diabetes. Your answers are not saved.")
    st.caption("The model learned from a US survey and has not been validated for people in India, who can "
               "develop diabetes at a lower body weight. If you have never had your blood pressure or "
               "cholesterol checked, answer No, but your real risk may be higher than shown.")
    answers = risk_form()
    if answers:
        try:
            with st.spinner("Checking..."):
                result = predict_risk(person_from_answers(**answers))
            show_risk_result(result)
        except CustomException as error:
            show_error(error)
    st.divider()
    show_insights()


EYE_BOXES = {
    # mode: (box colour, title). "No referral" is blue, not green: it must not look like "all clear".
    "refer": (st.error, "See an eye doctor"),
    "uncertain": (st.warning, "Uncertain"),
    "no_refer": (st.info, "No referral suggested"),
    "not_retina": (st.warning, "Photo not checked"),
}


def show_eye_result(result: dict, photo: Image.Image) -> None:
    box, title = EYE_BOXES[result["mode"]]
    box(result["message"], title=title)
    if result["mode"] == "not_retina":
        return

    if result["heatmap"] is not None:
        left, right = st.columns(2)
        left.image(photo, caption="Your photo", alt="The uploaded retina photo")
        right.image(result["heatmap"], caption=result["explanation"],
                    alt="The same eye, with the areas that raised the referral score the most in red")
        st.caption("The heatmap helps explain the score. It does not mark disease.")
    else:
        st.markdown(result["explanation"])
        if result["grade"] is not None:
            st.markdown(f"Closest grade: **{result['grade_name']}**")
        st.caption("The model can miss disease: in our test, 5 of 202 eyes that needed a doctor got this "
                   "result. If your sight has changed, see an eye doctor whatever this says.")
    st.markdown(f"**{result['disclaimer']}**")


@st.fragment
def eye_tab() -> None:
    st.header("Screen a retina photo")
    st.markdown("Upload a photo of the back of the eye, taken with a retina (fundus) camera at a clinic. "
                "A normal phone photo of an eye will not work. Your photo is not saved.")
    st.caption("The model learned from one set of eye hospital photos in India. Photos from other cameras "
               "may give less reliable results.")
    upload = st.file_uploader("Retina photo", type=["png", "jpg", "jpeg"], key="retina_photo")
    if upload is None:
        return
    try:
        photo = Image.open(upload).convert("RGB")
    except (OSError, Image.DecompressionBombError):  # damaged, not really an image, or far too large
        st.error("This file could not be opened as a photo. Please try another one.")
        return
    try:
        with st.spinner("Checking the photo..."):
            result = predict_retina(photo)
        show_eye_result(result, photo)
    except CustomException as error:
        logging.error(str(error))
        st.error("Something went wrong, so there is no result. Please try again.")


st.set_page_config(page_title="Diabetes Care Assistant", page_icon=":material/health_and_safety:")
st.title("Diabetes Care Assistant")
st.markdown("A student project that supports decisions. It never replaces a doctor.")

risk, eyes, food, chat = st.tabs(["Risk check", "Eye screening", "Food log", "Ask the guidelines"])
with risk:
    risk_tab()
with eyes:
    eye_tab()
for tab in (food, chat):
    with tab:
        st.info("This part is being built.")
