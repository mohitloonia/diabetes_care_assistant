# Diabetes Care Assistant

A placement-portfolio project: a web app that helps people check their diabetes risk, screen retina photos for diabetic retinopathy, log Indian meals for carb estimates, and ask questions answered from trusted diabetes guidelines. It is decision support, never a diagnosis.

The full build plan is in `docs/PLAN.md`. Read it before starting any task, and tick off its checkboxes (`- [x]`) when a task is done.

## About me
- Student in Bengaluru, comfortable with Python, finished a data science / ML / DL / NLP bootcamp.
- I must be able to explain every line in interviews: keep code simple and readable, and explain your choices when I ask.

## Modules
| Module | Skill | Folder | Data |
|---|---|---|---|
| Risk check | ML (XGBoost + SHAP) | `src/diabetes_care/risk/` | CDC Diabetes Health Indicators (~250K rows) |
| Eye screening | DL (EfficientNet + Grad-CAM) | `src/diabetes_care/retina/` | APTOS 2019 retina images (trained on Kaggle) |
| Food log | NLP (spaCy + RapidFuzz) | `src/diabetes_care/nutrition/` | Indian food nutrition data |
| Guideline chatbot | NLP (RAG: sentence-transformers + FAISS + LLM) | `src/diabetes_care/chatbot/` | Diabetes guideline PDFs in `docs/guidelines/` |
| Insights | DS (EDA, statistics) | `notebooks/01_eda.ipynb` + app tab | CDC data |

App: Streamlit in `app/streamlit_app.py` (6 tabs). Deploy: Streamlit Community Cloud (free; Docker Spaces on Hugging Face need a paid plan).

## Where things run
- Laptop (no GPU): all coding, EDA, risk model, NLP, the app.
- Kaggle notebook (free GPU): retina model training only. The notebook clones this repo from GitHub and imports from `src/`. So training code must work both locally and on Kaggle: read data paths from `src/diabetes_care/config.py`, never hard-code them.
- Trained models go to Hugging Face Hub; the app downloads them from there.

## Coding rules
- Work on one module at a time. Plan first and wait for my OK before writing large amounts of code.
- Notebooks are for exploration; reusable code goes in `src/` as small functions.
- Use the project's `logger.py` and `exception.py` (custom exception), not print statements.
- Pin package versions in `requirements.txt` when adding a package.
- Add a simple test in `tests/` for each module's main function.
- After a step works, suggest a short commit message.

## Never do
- Never commit `data/`, `models/`, `*.pth`, `.env`, `kaggle.json` or `venv/` (they are in `.gitignore`).
- Never put tokens or passwords in code; read them from `.env`.
- Never download the full APTOS dataset to the laptop; use the ~50 images in `data/samples/`.

## Safety rules (healthcare)
- Every result shown to a user says: "This is not a diagnosis. Please consult a doctor."
- Tune classifiers for recall; report recall, precision and the confusion matrix, not only accuracy.
- Low-confidence predictions return "Uncertain, needs expert review" instead of a guess.
- Every prediction comes with an explanation (SHAP for the risk model, Grad-CAM for retina images).
- The chatbot answers only from the guideline documents, names its source, and says it doesn't know when the documents don't cover the question.
