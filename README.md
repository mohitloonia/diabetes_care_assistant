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

## Data sources
- **CDC Diabetes Health Indicators** (BRFSS 2015), via the UCI Machine Learning Repository (dataset 891).
- **Indian Nutrient Databank (INDB)**: Vijayakumar et al., *Current Developments in Nutrition*, 2024.
  Data and code: [github.com/lindsayjaacks/Indian-Nutrient-Databank-INDB-](https://github.com/lindsayjaacks/Indian-Nutrient-Databank-INDB-).
  Built mainly from the ICMR-NIN Indian Food Composition Tables.
- **Guideline documents** (chatbot), downloaded from the publishers' official websites:
  - WHO, *HEARTS-D: Diagnosis and management of type 2 diabetes* (2020), CC BY-NC-SA 3.0 IGO.
  - ICMR / Dept. of Health Research, *Standard Treatment Workflow: Diabetes Mellitus Type 2*.
  - ICMR-National Institute of Nutrition, *Dietary Guidelines for Indians* (2024).

Datasets and documents are downloaded by the code and are not stored in this repository.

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

### Guideline chatbot
```powershell
python -m diabetes_care.chatbot.index   # downloads the PDFs and builds the search index (~2 min)
```
Without an API key the chatbot runs in free **sources-only** mode: it shows the guideline passages
closest to the question. For written answers, copy `.env.example` to `.env` and add a free Groq key
from [console.groq.com/keys](https://console.groq.com/keys). Set `LLM_PROVIDER=claude` and
`ANTHROPIC_API_KEY` to use Claude Haiku instead (paid).

## Project layout
```
src/diabetes_care/   reusable code (config, logger, one folder per module)
notebooks/           exploration
api/                 FastAPI backend
app/                 Streamlit frontend
tests/               tests
docs/                plan and guideline PDFs
```
