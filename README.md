# Diabetes Care Assistant

A web app that supports people living with, or at risk of, diabetes:

| Module | What it does | Techniques |
|---|---|---|
| Risk check | Estimates diabetes risk from health indicators and explains why | XGBoost, SHAP |
| Eye screening | Screens retina photos for diabetic retinopathy | EfficientNet, Grad-CAM |
| Food log | Estimates carbs in Indian meals from free text | spaCy, RapidFuzz |
| Guideline chatbot | Answers questions from trusted diabetes guidelines, with sources | RAG: sentence-transformers, FAISS, LLM |
| Insights | Explores the CDC diabetes data | EDA, statistics |

> **This is not a diagnosis. Please consult a doctor.**
> The app is a decision-support and learning project, not a medical device.

## Status
Work in progress. See [docs/PLAN.md](docs/PLAN.md).

## Setup (Windows)
```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
pytest
```

## Project layout
```
src/diabetes_care/   reusable code (config, logger, one folder per module)
notebooks/           exploration
api/                 FastAPI backend
app/                 Streamlit frontend
tests/               tests
docs/                plan and guideline PDFs
```
