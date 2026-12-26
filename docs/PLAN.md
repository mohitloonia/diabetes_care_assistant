# Build plan

Work top to bottom, one module at a time. Tick a box (`- [x]`) when it is done.

## 1. Setup
- [x] Install Python 3.11
- [x] Folder structure, CLAUDE.md, README, .gitignore, .env.example
- [x] `config.py`, `logger.py`, `exception.py`
- [x] Virtual environment, basic packages, `requirements.txt`
- [x] First test passes
- [x] `git init`
- [x] First commit
- [x] Create GitHub repo and push

## 2. Insights (EDA on CDC data)
- [x] Download CDC Diabetes Health Indicators into `data/` (`risk/data.py` + test)
- [x] `notebooks/01_eda.ipynb`: class balance, distributions, correlations
- [x] Statistical tests (chi-square, Mann-Whitney U, effect sizes) on key features
- [x] Write down 4-5 key findings for the app tab

## 3. Risk check (ML)
- [x] Data loading and preprocessing functions in `src/diabetes_care/risk/`
- [x] Baseline model (logistic regression)
- [x] XGBoost, handle class imbalance, tune for recall
- [x] Report recall, precision, confusion matrix (`notebooks/02_risk_model.ipynb`)
- [x] "Uncertain, needs expert review" for low-confidence results
- [x] SHAP explanation for each prediction
- [x] `predict_risk()` + test
- [x] Upload trained model to Hugging Face Hub (private repo `mohitloonia/diabetes-risk`; download tested, same results)

## 4. Food log (NLP)
- [x] Find and clean an Indian food nutrition dataset (INDB; validated, fried-food weights flagged)
- [x] Parse meal text into food + quantity (spaCy)
- [x] Fuzzy match food names (RapidFuzz), measured on a 50-name test set
- [x] Carb estimate per meal + test (`estimate_carbs()`)

## 5. Guideline chatbot (RAG)
- [x] Collect guideline PDFs into `docs/guidelines/` (WHO HEARTS-D, ICMR STW, NIN Dietary Guidelines; download script, git-ignored)
- [x] Split into chunks, embed (sentence-transformers), index (FAISS)
- [x] Retrieve + answer with an LLM, citing the source (Groq default, Claude optional, sources-only fallback)
- [x] Check real Groq answers by hand against the PDFs (6 rounds; found wrong conclusions, so every answer now gets a second fact-check call)
- [x] Say "I don't know" when the documents don't cover it + test
- [x] Decide which documents go online: all three, with credit and links (free, non-commercial college project)
- [x] Email NIN for written permission (sent by 26 Dec 2026)
- [ ] NIN's reply: note the answer here; take NIN offline if they object
- [x] Store the search data in a private Hugging Face repo (`mohitloonia/diabetes-guidelines`; download tested, same results)

## 6. Eye screening (DL, on Kaggle)
- [x] Kaggle account, notebook that clones this repo
- [x] Data pipeline and EfficientNet training on APTOS 2019
- [x] Evaluate recall, precision, confusion matrix
- [x] Grad-CAM heatmaps
- [x] Upload model to Hugging Face Hub (private repo `mohitloonia/diabetes-retina`; download tested, same results)
- [x] `predict_retina()` on laptop + test (10 original photos: scores match Kaggle within 0.0005)
- [x] Read the APTOS 2019 competition rules: non-commercial use only; photos must not be published
      (keep samples local, no APTOS photos in the public app or committed notebook outputs)

## 7. App
Streamlit only, no separate API: the app calls the functions in `src/` directly.
- [x] Eye model: reject pictures that aren't retina photos (it told a blank page to see a doctor)
- [x] Risk model: retrain with 13 questions (dropped 8 that were US-specific or misleading)
- [x] Keep people's questions and answers out of the log files
- [x] Streamlit app with 4 tabs in `app/streamlit_app.py`
  - [x] Risk check + Insights
  - [x] Eye screening
  - [x] Food log
  - [x] Ask the guidelines
- [x] New look, one part at a time
  - [x] Part 1: Home page with cards, ring chart on Food
  - [x] Part 2: risk questions in 3 steps
  - [x] Part 3: chat bubbles on Ask, Photo / Heatmap switch on Eyes
  - [x] Full-page 3D Home with the 4 cards inside: dots build a shape for each tool (Three.js; the normal banner shows if 3D can't run)
- [x] Disclaimer on every result

## Optional extra (after step 7)
- [ ] Let the chatbot call the food log as a tool, for questions like "Is my lunch of 2 chapati and dal okay?"

## 8. Deploy
Streamlit Community Cloud, because Hugging Face now needs a paid plan for Docker Spaces.
- [x] Shorter package list for the online app (`app/requirements.txt`, Python 3.11, CPU-only PyTorch)
- [x] The app downloads its models, search data and food data by itself (tested in a clean copy)
- [ ] Put it online: keys in Streamlit Cloud's settings, then test every page and the memory use
- [ ] Final README with screenshots and live link
