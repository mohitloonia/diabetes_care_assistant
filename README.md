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
- **APTOS 2019 Blindness Detection** (Kaggle, Aravind Eye Hospital): retina photos, non-commercial use only.
  The photos are never published here; training runs on Kaggle.

Datasets and documents are downloaded by the code and are not stored in this repository.

## Eye screening results
EfficientNet-B0, tested on 523 APTOS photos. "Sick" means moderate retinopathy or worse (202 eyes).

| | Test set |
|---|---|
| Recall (sick eyes caught) | 96.5% (195 of 202) |
| Precision | 85.9% (32 false alarms among 321 other eyes) |
| ROC-AUC | 0.983 |
| Sick eyes told "no doctor needed" | 5 of 202, all moderate (2 more were "uncertain") |

- **The test numbers are slightly optimistic.** The threshold comes from the validation set only, but we raised
  its recall target from 90% to 95% after seeing 89.1% recall on this same test set.
- **One data source.** Photos from other hospitals and cameras were not tested and may do worse.
- **It only knows retina photos.** The app rejects pictures without a dark background and a reddish centre, but
  this simple check can't catch every wrong photo.
- **Photo quality matters.** Heavily compressed or processed copies can change the score.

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

### Website
```powershell
python -m diabetes_care.risk.train   # trains the risk model (needs the CDC data, see notebooks/01_eda.ipynb)
streamlit run app/streamlit_app.py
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
