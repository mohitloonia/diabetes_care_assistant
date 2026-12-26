"""The Diabetes Care Assistant website.

Run from the project folder:
    streamlit run app/streamlit_app.py

This file only draws the page. All the work happens in src/diabetes_care/.
Nothing a person enters is saved: a result is kept in st.session_state (memory for this one
visit) so that it is still there after opening another page, and is gone when the visit ends.
"""

import base64
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

# Streamlit Cloud installs the packages in app/requirements.txt but not our own code, so show Python where it is.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diabetes_care.chatbot.answer import answer_question
from diabetes_care.config import DISCLAIMER
from diabetes_care.exception import CustomException
from diabetes_care.logger import logging
from diabetes_care.nutrition.estimate import estimate_carbs
from diabetes_care.retina.data import crop_to_square
from diabetes_care.retina.predict import predict_retina
from diabetes_care.risk.form import person_from_answers
from diabetes_care.risk.insights import INSIGHTS_PATH
from diabetes_care.risk.predict import GENERAL_HEALTH, predict_risk

ABOUT_PATH = Path(__file__).with_name("about.md")
BANNER_PATH = Path(__file__).with_name("banner.svg")
BANNER_3D_DIR = Path(__file__).with_name("banner3d")
ICONS_DIR = Path(__file__).with_name("icons")

PAGES = {  # name: the text on its tab
    "home": ":material/home: Home",
    "risk": ":material/monitor_heart: Risk",
    "eyes": ":material/visibility: Eyes",
    "food": ":material/restaurant: Food",
    "ask": ":material/forum: Ask",
    "about": ":material/info: About",
}
HOME_CARDS = {  # page: (title, what it does, button text)
    "risk": ("Risk check", "Answer 14 questions in 3 short steps and see what affects your score the most.", "Check your risk"),
    "eyes": ("Eye screening", "Upload a clinic's retina photo to look for signs of diabetic eye disease.",
             "Upload a photo"),
    "food": ("Food log", "Type an Indian meal and see which food has the most carbs.", "Add a meal"),
    "ask": ("Ask the guidelines", "Get answers from WHO and Indian guidelines, with the page numbers.",
            "Ask a question"),
}
BANNER_WORDS = {  # page: (headline, number, what the number means)
    "risk": ("Know your risk early.", "253,680", "people in the survey data behind the risk check"),
    "eyes": ("Small signs in the eye matter.", "195 of 202", "eyes that needed a doctor were flagged in our test"),
    "food": ("Know the carbs on your plate.", "1,014", "foods in the Indian food list"),
    "ask": ("Ask. See the source.", "3", "official guidelines behind the answers"),
}
# Every page uses the full width, with the menu at the top left, so nothing jumps when you change pages.
# On Home, the menu stays in front of the 3D scene.
# Streamlit's top bar becomes see-through and lets clicks pass, except on its own buttons.
PAGE_STYLE = """<style>
.stApp [data-testid="stHeader"] { background: transparent; }
.stApp [data-testid="stHeader"], .stApp [data-testid="stHeader"] * { pointer-events: none; }
.stApp [data-testid="stHeader"] button, .stApp [data-testid="stHeader"] button * { pointer-events: auto; }
.stApp [data-testid="stMainBlockContainer"] { max-width: 100%; padding: 0 28px 60px; }
.stApp [data-testid="stTabs"] [role="tablist"] { z-index: 1; width: fit-content; max-width: 100%; }
.stApp [data-testid="stTabs"] [role="tab"][aria-selected="true"],
.stApp [data-testid="stTabs"] [role="tab"] * { color: inherit; }
@media (max-width: 560px) { .stApp [data-testid="stMainBlockContainer"] { padding: 40px 16px 60px; } }
</style>"""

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
RISK_STEPS = [  # (title, icon, the questions in this step)
    ("About you", ":material/person:", ["age", "height_cm", "weight_kg", "Sex"]),
    ("Your health", ":material/favorite:", ["GenHlth", "PhysHlth", *HEALTH_QUESTIONS]),
    ("Your habits", ":material/directions_run:", list(HABIT_QUESTIONS)),
]
REASONS_TITLE = {
    "Higher risk": "What raised your score the most",
    "Lower risk": "What lowered your score the most",
}


def open_page(page: str) -> None:
    """Switch to another tab. "page" is the key of st.tabs, so changing it changes the open tab."""
    st.session_state["page"] = PAGES[page]


def open_banner_page() -> None:
    """A card on the Home page was pressed: open the page it names."""
    open_page(st.session_state["banner"]["open"])


def home_tab() -> None:
    """The full-page 3D scene: a small component of our own, because Streamlit has no 3D animation.

    Python sends it the words, numbers and icons, and it sends back the page to open.
    If 3D can't run, it shows banner.svg instead, and the cards still work.
    """
    def read(name: str) -> str:
        return (BANNER_3D_DIR / name).read_text(encoding="utf-8")

    banner = st.components.v2.component(
        "banner3d", html=read("banner.html").replace("{picture}", BANNER_PATH.read_text(encoding="utf-8")),
        css=read("banner.css"), js=read("shapes.js") + read("banner.js"))
    tools = []
    for page, (title, text, button) in HOME_CARDS.items():
        headline, number, meaning = BANNER_WORDS[page]
        icon = base64.b64encode((ICONS_DIR / f"{page}.svg").read_bytes()).decode()  # the picture as text
        tools.append({"page": page, "title": title, "text": text, "button": button, "headline": headline,
                      "number": number, "meaning": meaning, "icon": f"data:image/svg+xml;base64,{icon}"})
    banner(key="banner", data=tools, on_open_change=open_banner_page)


def show_app_name() -> None:
    """The app's name and warning at the top of a page. On Home, the 3D scene shows them in the same place."""
    st.markdown("**Diabetes Care Assistant**  \nA student project that supports decisions. It never replaces a doctor.")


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


def yes_no_questions(questions: dict[str, str], saved: dict) -> None:
    """Yes/No questions, two per row. The answer is 1, 0 or None if not answered."""
    features = list(questions)
    for start in range(0, len(features), 2):
        for column, feature in zip(st.columns(2), features[start:start + 2]):
            column.segmented_control(questions[feature], [1, 0], default=saved.get(feature), key=feature,
                                     format_func=lambda code: "Yes" if code else "No")


def draw_risk_questions(step: int, saved: dict) -> None:
    """The questions of one step. `saved` fills in earlier answers when someone comes back to a step."""
    if step == 0:
        left, right = st.columns(2)
        left.number_input("Age (years)", 18, 110, value=saved.get("age"), key="age")
        left.segmented_control("Sex", [0, 1], default=saved.get("Sex"), key="Sex",
                               format_func=["Female", "Male"].__getitem__)
        right.number_input("Height (cm)", 120, 220, value=saved.get("height_cm"), key="height_cm")
        right.number_input("Weight (kg)", 30, 250, value=saved.get("weight_kg"), key="weight_kg")
    elif step == 1:
        st.segmented_control("How is your health in general?", list(GENERAL_HEALTH), default=saved.get("GenHlth"),
                             format_func=lambda code: GENERAL_HEALTH[code].capitalize(), key="GenHlth")
        st.number_input("In the past 30 days, on how many days was your physical health not good?",
                        0, 30, value=saved.get("PhysHlth"), key="PhysHlth")
        yes_no_questions(HEALTH_QUESTIONS, saved)
    else:
        yes_no_questions(HABIT_QUESTIONS, saved)


def leave_risk_step(change: int) -> None:
    """Runs when Next (+1), Back (-1) or Check my risk (0) is pressed, before the page is drawn again.

    Streamlit forgets the answers of a step that is no longer on the page, so they are copied
    to "risk_answers" first. Next only works when every question in the step has an answer.
    """
    state = st.session_state
    answers = {key: state[key] for key in RISK_STEPS[state["risk_step"]][2]}
    state["risk_answers"] = state["risk_answers"] | answers
    state["risk_missing"] = 0 if change < 0 else sum(value is None for value in answers.values())
    state.pop("risk_result", None)  # the answers may have changed: the old result no longer applies
    if not state["risk_missing"]:
        state["risk_step"] += change


def restart_risk() -> None:
    """Forget all the answers and go back to the first step."""
    st.session_state.update(risk_step=0, risk_answers={}, risk_missing=0)
    st.session_state.pop("risk_result", None)


def risk_form() -> dict | None:
    """The 14 questions in 3 steps. Returns the answers when "Check my risk" is pressed, else None.

    Nothing is filled in beforehand, so a skipped question can't count as an answer.
    """
    if "risk_step" not in st.session_state:
        restart_risk()
    step = st.session_state["risk_step"]
    title, icon, _ = RISK_STEPS[step]
    last = step == len(RISK_STEPS) - 1

    st.progress((step + 1) / len(RISK_STEPS), text=f"Step {step + 1} of {len(RISK_STEPS)}")
    with st.form(f"risk_form_{step}"):
        st.subheader(title, icon=icon)
        draw_risk_questions(step, st.session_state["risk_answers"])
        with st.container(horizontal=True):
            # The main button comes first, because pressing Enter in a form presses its first button.
            pressed = st.form_submit_button("Check my risk" if last else "Next", type="primary",
                                            on_click=leave_risk_step, args=(0 if last else 1,))
            if step > 0:
                st.form_submit_button("Back", on_click=leave_risk_step, args=(-1,))

    if st.session_state["risk_missing"]:
        st.warning(f"Please answer every question. Still empty: {st.session_state['risk_missing']}.")
        return None
    return st.session_state["risk_answers"] if last and pressed else None


def show_risk_result(result: dict) -> None:
    # "Lower risk" is blue (grey in dark mode), not green: it must not look like "all clear".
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


@st.fragment  # pressing a button here reruns only this tab, which is faster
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
                st.session_state["risk_result"] = predict_risk(person_from_answers(**answers))
        except CustomException as error:
            show_error(error)
    if "risk_result" in st.session_state:
        show_risk_result(st.session_state["risk_result"])
        st.button("Start again", icon=":material/restart_alt:", on_click=restart_risk)
    with st.expander("See what the survey data shows"):
        show_insights()


FOOD_EXAMPLES = ["2 chapati, dal, 200 g rice", "2 idli, sambar", "1 plate poha"]
CHAT_EXAMPLES = ["What are the symptoms of diabetes?", "How should low blood sugar be treated?",
                 "Can I eat sugar-free ice cream?"]

EYE_BOXES = {
    # mode: (box colour, title, icon). "no_refer" is blue (grey in dark mode), not green: not "all clear".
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


EYE_PICTURE_WIDTH = 420  # pixels; narrower screens shrink it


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
    if result["mode"] == "not_retina":  # not checked, so there is no picture or score to explain
        st.markdown(f"**{result['disclaimer']}**")
        return

    if result["heatmap"] is not None:
        # The heatmap comes first, so everyone sees the explanation without having to press anything.
        view = st.segmented_control("Picture", ["Heatmap", "Photo"], default="Heatmap", required=True,
                                    key="eye_view", label_visibility="collapsed")
        if view == "Heatmap":
            st.image(result["heatmap"], width=EYE_PICTURE_WIDTH, caption=result["explanation"],
                     alt="Your eye, with the areas that raised the referral score the most in red")
        else:
            # Cropped like the heatmap, so the eye stays in the same place when switching.
            st.image(crop_to_square(photo), width=EYE_PICTURE_WIDTH, caption="Your photo, cropped to the eye",
                     alt="The uploaded retina photo")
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
        st.session_state.pop("eye_result", None)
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
        # Check each photo once: opening another page and coming back must not run the model again.
        checked_id, result = st.session_state.get("eye_result", (None, None))
        if checked_id != upload.file_id:
            with st.spinner("Checking the photo..."):
                result = predict_retina(photo)
            st.session_state["eye_result"] = (upload.file_id, result)
        show_eye_result(result, photo)
        with st.expander("See all possible results"):
            show_possible_results()
    except CustomException as error:
        logging.error(str(error))
        st.error("Something went wrong, so there is no result. Please try again.")


MAX_SLICES = 5  # more colours than this are hard to tell apart


def carbs_by_food(counted: list[dict]) -> pd.DataFrame:
    """Carbs per food, biggest first. Foods after the first few are added up as "Other foods"."""
    table = pd.DataFrame({"food": [item["food"] for item in counted],
                          "carbs": [item["carbs_g"] for item in counted]})
    table = table.groupby("food", as_index=False)["carbs"].sum()  # the same food typed twice is one slice
    table = table[table["carbs"] > 0].sort_values("carbs", ascending=False, ignore_index=True)
    if len(table) > MAX_SLICES:
        rest = table["carbs"][MAX_SLICES - 1:].sum()
        table = table.head(MAX_SLICES - 1)
        table.loc[len(table)] = ["Other foods", rest]
    return table


def show_carb_ring(counted: list[dict], total: float) -> None:
    """A ring with one slice per food and the total in the middle."""
    slices = carbs_by_food(counted)
    if slices.empty:  # nothing with carbs, so there is nothing to draw
        return
    slices["label"] = [f"{carbs:.0f} g" for carbs in slices["carbs"]]
    ring = alt.Chart(slices).mark_arc(innerRadius=70, outerRadius=105, padAngle=0.03, cornerRadius=4).encode(
        theta=alt.Theta("carbs:Q", stack=True),
        order=alt.Order("carbs:Q", sort="descending"),
        color=alt.Color("food:N", sort=None, title=None,
                        legend=alt.Legend(orient="bottom", columns=1, labelLimit=300, labelFontSize=14)),
        tooltip=[alt.Tooltip("food:N", title="Food"), alt.Tooltip("label:N", title="Carbs")])
    grey = "#64807C"  # readable on both the light and the dark background
    middle = alt.Chart().mark_text(text=f"{total:.0f} g", fontSize=30, fontWeight="bold", color=grey)
    description = ", ".join(f"{food} {label}" for food, label in zip(slices["food"], slices["label"]))
    st.altair_chart(ring + middle, height=250 + 24 * len(slices), alt=f"Carbs by food: {description}")


def show_biggest_food(counted: list[dict], total: float) -> None:
    """Name the food with the most carbs. Says nothing for one food, or when two foods tie."""
    slices = carbs_by_food(counted)
    grams = [round(carbs) for carbs in slices["carbs"]]
    if len(grams) > 1 and grams[0] > grams[1] and slices["food"][0] != "Other foods":
        st.info(f"**{slices['food'][0]}** has the most carbs here: {grams[0]} g of {total:.0f} g.",
                icon=":material/lightbulb:")


def show_food_result(result: dict) -> None:
    counted = [item for item in result["items"] if item["status"] == "ok"]
    skipped = [item for item in result["items"] if item["status"] != "ok"]

    if counted:
        total = result["total_carbs_g"]
        st.subheader(f"About {total:.0f} g of carbs")
        if skipped:
            st.warning("Some foods below were not counted, so your real total is probably higher.",
                       title="This total is not complete")
        table = pd.DataFrame({
            "You typed": [item["text"] for item in counted],
            "Counted as": [item["food"] for item in counted],
            "Carbs (g)": [f"{item['carbs_g']:.0f}" for item in counted],
        })
        left, right = st.columns(2, vertical_alignment="center")
        with left:
            show_carb_ring(counted, total)
        with right:
            show_biggest_food(counted, total)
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
    if pressed:
        st.session_state.pop("food_result", None)
        if not meal.strip():
            st.warning("Please type a meal first.")
            return
        try:
            with st.spinner("Looking up your foods..."):
                st.session_state["food_result"] = estimate_carbs(meal)
        except CustomException as error:
            logging.error(str(error))
            st.error("Something went wrong, so there is no estimate. Please try again.")
    if "food_result" in st.session_state:
        show_food_result(st.session_state["food_result"])


def word_by_word(text: str) -> Iterator[str]:
    """Give out the text one word at a time, so that st.write_stream looks like typing."""
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.02)


def show_answer(result: dict, typing: bool = False) -> None:
    mode, answer = result["mode"], result["answer"]
    if mode == "answer":
        # "~" and "$" have a special meaning in Streamlit text ("~5~" is crossed out), so switch it off.
        text = answer.replace("~", "\\~").replace("$", "\\$")
        if typing:
            st.write_stream(word_by_word(text))
        else:
            st.markdown(text)
        st.caption("Written by an AI model from the guideline passages below. It can leave things out, "
                   "so open the passages to check. The numbers in [ ] show which passage was used.")
    elif mode == "emergency":  # never typed out: this must be readable at once
        st.error(answer, title="Get help now", icon=":material/emergency:")
    elif mode == "ask_doctor":
        st.warning(answer, title="Please ask your doctor", icon=":material/stethoscope:")
    else:  # "dont_know" or "sources_only"
        st.info(answer)

    if result["sources"]:
        st.markdown("**Sources**")
    for source in result["sources"]:
        number = f"[{source['number']}] " if "number" in source else ""
        with st.expander(f"{number}{source['title']}, page {source['page']}", icon=":material/menu_book:"):
            st.text(source["text"])  # plain text, exactly as in the guideline
            # "#page=7" makes the browser open the PDF on page 7.
            st.markdown(f"[Open page {source['page']} in the official document]({source['url']}#page={source['page']})")

    st.markdown(f"**{result['disclaimer']}**")


def question_bubble(question: str) -> None:
    with st.chat_message("user", avatar=":material/person:"):
        st.text(question)  # plain text, so symbols in a question can't change how it looks


def answer_bubble():
    return st.chat_message("assistant", avatar=":material/stethoscope:")


def clear_chat() -> None:
    st.session_state["chat"] = []


@st.fragment
def chat_tab() -> None:
    st.header("Ask the diabetes guidelines", icon=":material/forum:", divider="violet")
    st.markdown("Answers come only from WHO and Indian (ICMR and NIN) guideline documents. "
                "If they don't cover your question, it says so.")
    st.caption("Each question is answered on its own, so write it in full. This website doesn't save it, but it is "
               "sent to an AI service (Groq) to write the answer. Don't include names or private details.")
    st.caption("Guidelines © WHO, ICMR / Department of Health Research, and ICMR-National Institute of Nutrition. "
               "This is a free, non-commercial college project. It is not linked to or approved by them.")
    show_examples(CHAT_EXAMPLES, key="question")
    with st.form("chat_form"):
        question = st.text_input("Your question", max_chars=300, key="question",
                                 placeholder="What are the symptoms of diabetes?")
        pressed = st.form_submit_button("Ask", type="primary", icon=":material/send:")

    earlier = list(st.session_state.setdefault("chat", []))  # (question, result) pairs, oldest first
    if pressed and not question.strip():
        st.warning("Please type a question first.")
    elif pressed:
        question_bubble(question)
        with answer_bubble():
            try:
                with st.spinner("Searching the guidelines... The first question can take a minute."):
                    result = answer_question(question)
                st.session_state["chat"].append((question, result))
                show_answer(result, typing=True)
            except CustomException as error:
                logging.error(str(error))
                st.error("Something went wrong, so there is no answer. Please try again. In an emergency, call 108.")

    for old_question, old_result in reversed(earlier):  # newest first, right under the question box
        question_bubble(old_question)
        with answer_bubble():
            show_answer(old_result)
    if st.session_state["chat"]:
        st.button("Clear chat", icon=":material/delete:", on_click=clear_chat)


st.set_page_config(page_title="Diabetes Care Assistant", page_icon=":material/health_and_safety:")
on_home = st.session_state.get("page", PAGES["home"]) == PAGES["home"]
st.html(PAGE_STYLE)

# on_change="rerun" lets the Home buttons open a tab through st.session_state["page"].
home, risk, eyes, food, chat, about = st.tabs(list(PAGES.values()), key="page", on_change="rerun")
with home:
    if on_home:  # on the other pages the 3D is switched off, so it uses no battery
        home_tab()
with risk:
    show_app_name()
    risk_tab()
with eyes:
    show_app_name()
    eye_tab()
with food:
    show_app_name()
    food_tab()
with chat:
    show_app_name()
    chat_tab()
with about:
    show_app_name()
    st.header("About this project", icon=":material/info:", divider="blue")
    st.markdown(ABOUT_PATH.read_text(encoding="utf-8"))
