"""The Diabetes Care Assistant website.

Run from the project folder:
    streamlit run app/streamlit_app.py

This file only draws the page. All the work happens in src/diabetes_care/, so the
website and the API give the same results. Nothing a person enters is saved.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from diabetes_care.chatbot.answer import answer_question
from diabetes_care.config import DISCLAIMER
from diabetes_care.exception import CustomException
from diabetes_care.logger import logging
from diabetes_care.nutrition.estimate import estimate_carbs
from diabetes_care.retina.predict import predict_retina
from diabetes_care.risk.form import person_from_answers
from diabetes_care.risk.insights import INSIGHTS_PATH
from diabetes_care.risk.predict import GENERAL_HEALTH, predict_risk

ABOUT_PATH = Path(__file__).with_name("about.md")
BANNER_PATH = Path(__file__).with_name("banner.svg")

HEALTH_QUESTIONS = {
    # model feature: the question, worded like the survey the model learned from
    "HighBP": "Has a doctor ever told you that you have high blood pressure?",
    "HighChol": "Has a doctor ever told you that you have high cholesterol?",
    "Stroke": "Have you ever had a stroke?",
    "HeartDiseaseorAttack": "Have you ever had heart disease or a heart attack?",
    "DiffWalk": "Do you have serious difficulty walking or climbing stairs?",
}
HABIT_QUESTIONS = {
    "PhysActivity": "Did you do any physical activity in the past 30 days, apart from your job?",
    "Fruits": "Do you eat fruit at least once a day?",
    "Veggies": "Do you eat vegetables at least once a day?",
}
REASONS_TITLE = {
    "Higher risk": "What raised your score the most",
    "Lower risk": "What lowered your score the most",
}


def show_error(error: Exception) -> None:
    """A friendly message for the person; the details go to the log."""
    logging.error(str(error))
    st.error("Something went wrong, so there is no result. Please check your answers and try again.")


def show_examples(examples: list[str], key: str) -> None:
    """One button per example. Clicking it fills the text box called `key`; the person still presses the main button."""
    st.caption("Try an example:")
    with st.container(horizontal=True):
        for example in examples:
            # on_click runs before the page is drawn again, so the text box already shows the example.
            st.button(example, key=f"{key}_{example}", on_click=st.session_state.update, args=({key: example},))


def yes_no_questions(questions: dict[str, str]) -> dict:
    """Yes/No questions, two per row. Returns {model feature: 1, 0 or None if not answered}."""
    answers = {}
    features = list(questions)
    for start in range(0, len(features), 2):
        for column, feature in zip(st.columns(2), features[start:start + 2]):
            answers[feature] = column.segmented_control(questions[feature], [1, 0], key=feature,
                                                        format_func=lambda code: "Yes" if code else "No")
    return answers


def risk_form() -> dict | None:
    """The 13 questions. Returns the answers when the button is pressed, else None.

    Nothing is filled in beforehand, so a skipped question can't count as an answer.
    """
    with st.form("risk_form"):
        st.subheader("About you", icon=":material/person:")
        left, right = st.columns(2)
        with left:
            age = st.number_input("Age (years)", 18, 110, value=None, key="age")
            sex = st.segmented_control("Sex", [0, 1], format_func=["Female", "Male"].__getitem__, key="Sex")
        with right:
            height = st.number_input("Height (cm)", 120, 220, value=None, key="height")
            weight = st.number_input("Weight (kg)", 30, 250, value=None, key="weight")

        st.subheader("Your health", icon=":material/favorite:")
        health = st.segmented_control("How is your health in general?", list(GENERAL_HEALTH),
                                      format_func=lambda code: GENERAL_HEALTH[code].capitalize(), key="GenHlth")
        sick_days = st.number_input("In the past 30 days, on how many days was your physical health not good?",
                                    0, 30, value=None, key="PhysHlth")
        yes_no = yes_no_questions(HEALTH_QUESTIONS)

        st.subheader("Your habits", icon=":material/directions_run:")
        yes_no |= yes_no_questions(HABIT_QUESTIONS)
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
    box(result["advice"], title=result["label"], icon=":material/monitor_heart:")
    if result["reasons"]:
        st.markdown(f"**{REASONS_TITLE.get(result['label'], 'What raised your score the most')}**")
        st.markdown("\n".join(f"- {reason}" for reason in result["reasons"]))
        st.caption("These are patterns the model found in survey data. They are not proven causes.")
    st.markdown(f"**{result['disclaimer']}**")


def show_insights() -> None:
    insights = json.loads(INSIGHTS_PATH.read_text())
    st.caption("Percentage of people with diabetes among 253,680 US adults (CDC survey, 2015).")
    captions = {
        "General health": "The rate rises from 2.5% in excellent health to 37.9% in poor health.",
        "Age": "The rate rises with age and levels off after 70.",
        "High blood pressure": "People with high blood pressure had diabetes about 4 times as often.",
    }
    for column, (name, rates) in zip(st.columns(3), insights.items()):
        with column:
            st.markdown(f"**{name}**")
            table = pd.DataFrame({name: rates.keys(), "% with diabetes": rates.values()})
            st.bar_chart(table, x=name, y="% with diabetes", x_label="", y_label="", sort=False, height=260, alt=captions[name])
            st.caption(captions[name])


@st.fragment  # using another tab doesn't rerun this one, so its result stays on screen
def risk_tab() -> None:
    st.header("Check your diabetes risk", icon=":material/monitor_heart:", divider="green")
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
    with st.expander("See what the survey data shows"):
        show_insights()


FOOD_EXAMPLES = ["2 chapati, dal, 200 g rice", "2 idli, sambar", "1 plate poha"]
CHAT_EXAMPLES = ["What are the symptoms of diabetes?", "How should low blood sugar be treated?",
                 "Can I eat sugar-free ice cream?"]

EYE_BOXES = {
    # mode: (box colour, title, icon). "no_refer" is blue, not green: it must not look like "all clear".
    "refer": (st.error, "See an eye doctor", ":material/stethoscope:"),
    "uncertain": (st.warning, "Uncertain", ":material/help:"),
    "no_refer": (st.info, "No extra eye doctor visit suggested", ":material/visibility:"),
    "not_retina": (st.warning, "Photo not checked", ":material/hide_image:"),
}

EYE_MEANINGS = {  # what each result means, for people who have not uploaded a photo yet
    "refer": "The photo shows signs of diabetic retinopathy. Please get your eyes checked.",
    "uncertain": "The model is not sure. An eye expert needs to look at the photo.",
    "no_refer": "We did not find signs that need an eye doctor. Small changes are still possible, so "
                "keep going for your regular eye checks.",
    "not_retina": "This doesn't look like a retina photo. Please upload another one.",
}


def show_possible_results() -> None:
    """The four possible results, two in each row, in the same colours as the real ones."""
    modes = list(EYE_BOXES)
    for pair in (modes[:2], modes[2:]):
        for column, mode in zip(st.columns(2), pair):
            box, title, icon = EYE_BOXES[mode]
            with column:
                box(EYE_MEANINGS[mode], title=title, icon=icon)


def show_eye_result(result: dict, photo: Image.Image) -> None:
    st.subheader("Your result")
    box, title, icon = EYE_BOXES[result["mode"]]
    box(result["message"], title=title, icon=icon)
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
    st.header("Screen a retina photo", icon=":material/visibility:", divider="orange")
    st.markdown("Upload a photo of the back of the eye, taken with a retina (fundus) camera at a clinic. "
                "A normal phone photo of an eye will not work. Your photo is not saved.")
    st.caption("The model learned from one set of eye hospital photos in India. Photos from other cameras "
               "may give less reliable results.")
    upload = st.file_uploader("Retina photo", type=["png", "jpg", "jpeg"], key="retina_photo")
    if upload is None:
        st.subheader("What your result can be")
        st.caption("You will get one of these four results.")
        show_possible_results()
        st.markdown(f"**{DISCLAIMER}**")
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
        with st.expander("See all possible results"):
            show_possible_results()
    except CustomException as error:
        logging.error(str(error))
        st.error("Something went wrong, so there is no result. Please try again.")


def show_food_result(result: dict) -> None:
    counted = [item for item in result["items"] if item["status"] == "ok"]
    skipped = [item for item in result["items"] if item["status"] != "ok"]

    if counted:
        st.metric("Estimated carbs", f"{result['total_carbs_g']:.0f} g", icon=":material/restaurant:", border=True)
        if skipped:
            st.warning("Some foods below were not counted, so your real total is probably higher.",
                       title="This total is not complete")
        table = pd.DataFrame({
            "You typed": [item["text"] for item in counted],
            "Counted as": [item["food"] for item in counted],
            "Carbs (g)": [f"{item['carbs_g']:.0f}" for item in counted],
        })
        st.table(table.set_index("You typed"), alt="Carbs for each food that was counted")
        with st.expander("See how this was calculated"):
            st.markdown("\n".join(f"- **{item['food']}**: {item['basis']}" for item in counted))
        st.caption("Check the \"Counted as\" names, and the serving sizes under \"See how this was calculated\". "
                   "If yours are different, so are your carbs.")

    if skipped:
        st.markdown("**Not counted**")
        for item in skipped:
            hint = f" Try typing: {' or '.join(item['suggestions'])}." if item.get("suggestions") else ""
            st.markdown(f"- **{item['text']}**: {item['message']}{hint}")

    st.caption(f"{result['source']} Do not use it to work out an insulin dose.")
    st.markdown(f"**{result['disclaimer']}**")


@st.fragment
def food_tab() -> None:
    st.header("Estimate the carbs in a meal", icon=":material/restaurant:", divider="yellow")
    st.markdown("Type what you ate, with amounts if you know them. Your meal is not saved.")
    show_examples(FOOD_EXAMPLES, key="meal")
    with st.form("food_form"):
        meal = st.text_input("Your meal", max_chars=300, key="meal", placeholder="2 chapati, dal, 200 g rice")
        pressed = st.form_submit_button("Estimate carbs", type="primary")
    if not pressed:
        return
    if not meal.strip():
        st.warning("Please type a meal first.")
        return
    try:
        with st.spinner("Looking up your foods..."):
            result = estimate_carbs(meal)
        show_food_result(result)
    except CustomException as error:
        logging.error(str(error))
        st.error("Something went wrong, so there is no estimate. Please try again.")


def show_answer(result: dict) -> None:
    mode, answer = result["mode"], result["answer"]
    if mode == "answer":
        # "~" and "$" have a special meaning in Streamlit text ("~5~" is crossed out), so switch it off.
        st.markdown(answer.replace("~", "\\~").replace("$", "\\$"))
        st.caption("Written by an AI model from the guideline passages below. It can leave things out, "
                   "so open the passages to check. The numbers in [ ] show which passage was used.")
    elif mode == "emergency":
        st.error(answer, title="Get help now", icon=":material/emergency:")
    elif mode == "ask_doctor":
        st.warning(answer, title="Please ask your doctor", icon=":material/stethoscope:")
    else:  # "dont_know" or "sources_only"
        st.info(answer)

    if result["sources"]:
        st.markdown("**Sources**")
    for source in result["sources"]:
        number = f"[{source['number']}] " if "number" in source else ""
        with st.expander(f"{number}{source['title']}, page {source['page']}"):
            st.text(source["text"])  # plain text, exactly as in the guideline

    st.markdown(f"**{result['disclaimer']}**")


@st.fragment
def chat_tab() -> None:
    st.header("Ask the diabetes guidelines", icon=":material/forum:", divider="violet")
    st.markdown("Answers come only from WHO and Indian (ICMR and NIN) guideline documents. "
                "If they don't cover your question, it says so.")
    st.caption("Each question is answered on its own, so write it in full. This website doesn't save it, but it is "
               "sent to an AI service (Groq) to write the answer. Don't include names or private details.")
    show_examples(CHAT_EXAMPLES, key="question")
    with st.form("chat_form"):
        question = st.text_input("Your question", max_chars=300, key="question",
                                 placeholder="What are the symptoms of diabetes?")
        pressed = st.form_submit_button("Ask", type="primary")
    if not pressed:
        return
    if not question.strip():
        st.warning("Please type a question first.")
        return
    try:
        with st.spinner("Searching the guidelines... The first question can take a minute."):
            result = answer_question(question)
        show_answer(result)
    except CustomException as error:
        logging.error(str(error))
        st.error("Something went wrong, so there is no answer. Please try again. In an emergency, call 108.")


st.set_page_config(page_title="Diabetes Care Assistant", page_icon=":material/health_and_safety:")
st.image(str(BANNER_PATH), width="stretch", alt="Four pictures: a drop of blood, an eye, a plate of food and a chat")
st.title("Diabetes Care Assistant")
st.markdown("Check your diabetes risk, screen a retina photo, estimate the carbs in an Indian meal, "
            "or ask the diabetes guidelines.")
st.markdown("**A student project that supports decisions. It never replaces a doctor.**")

risk, eyes, food, chat, about = st.tabs([":material/monitor_heart: Risk", ":material/visibility: Eyes",
                                  ":material/restaurant: Food", ":material/forum: Ask",
                                  ":material/info: About"])
with risk:
    risk_tab()
with eyes:
    eye_tab()
with food:
    food_tab()
with chat:
    chat_tab()
with about:
    st.header("About this project", icon=":material/info:", divider="blue")
    st.markdown(ABOUT_PATH.read_text(encoding="utf-8"))
