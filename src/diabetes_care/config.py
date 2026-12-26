"""All file paths for the project, in one place.

The same code runs on the laptop and in a Kaggle notebook, so no other file
should hard-code a path: import it from here instead.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Kaggle sets this environment variable inside its notebooks.
ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ

# This file is src/diabetes_care/config.py, so the project root is 3 levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Read secrets and settings from .env (if it exists) into environment variables.
load_dotenv(PROJECT_ROOT / ".env")

if ON_KAGGLE:
    # Kaggle datasets are read-only under /kaggle/input;
    # anything we write must go to /kaggle/working.
    DATA_DIR = Path("/kaggle/input")
    OUTPUT_DIR = Path("/kaggle/working")
else:
    DATA_DIR = PROJECT_ROOT / "data"
    OUTPUT_DIR = PROJECT_ROOT

MODELS_DIR = OUTPUT_DIR / "models"
LOGS_DIR = OUTPUT_DIR / "logs"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
GUIDELINES_DIR = PROJECT_ROOT / "docs" / "guidelines"
CHATBOT_INDEX_DIR = MODELS_DIR / "chatbot"

# Shown with every result in the app (healthcare safety rule).
DISCLAIMER = "This is not a diagnosis. Please consult a doctor."

# Chatbot LLM. "groq" (free tier), "claude" (paid, Claude Haiku) or "none" (sources only).
# Can be changed in .env without touching code. Keys are read from .env, never written here.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
GROQ_MODEL = "openai/gpt-oss-120b"
CLAUDE_MODEL = "claude-haiku-5-5"

# Trained models on Hugging Face Hub: "username/repo-name", set in .env after uploading.
HF_RISK_REPO = os.getenv("HF_RISK_REPO", "")
HF_RETINA_REPO = os.getenv("HF_RETINA_REPO", "")
# The chatbot's search data (guideline text): keep this repo private, the text isn't ours to publish.
HF_CHATBOT_REPO = os.getenv("HF_CHATBOT_REPO", "")
