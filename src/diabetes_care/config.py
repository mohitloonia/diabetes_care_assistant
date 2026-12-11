"""All file paths for the project, in one place.

The same code runs on the laptop and in a Kaggle notebook, so no other file
should hard-code a path: import it from here instead.
"""

import os
from pathlib import Path

# Kaggle sets this environment variable inside its notebooks.
ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ

# This file is src/diabetes_care/config.py, so the project root is 3 levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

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

# Shown with every result in the app (healthcare safety rule).
DISCLAIMER = "This is not a diagnosis. Please consult a doctor."
