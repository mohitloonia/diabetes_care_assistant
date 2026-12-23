"""Download and load the CDC Diabetes Health Indicators dataset.

Source: UCI Machine Learning Repository, dataset id 891
(CDC BRFSS 2015 survey, ~253K people, 21 features).
Target column: Diabetes_binary (0 = no diabetes, 1 = prediabetes or diabetes).
"""

import sys

import pandas as pd

from diabetes_care.config import DATA_DIR
from diabetes_care.exception import CustomException
from diabetes_care.logger import logging

UCI_DATASET_ID = 891
CDC_CSV_PATH = DATA_DIR / "cdc_diabetes.csv"
TARGET = "Diabetes_binary"
RANDOM_STATE = 42  # fixed seed so every run gives the same split

# The 13 input features, in the order the model expects them. The survey has 21; we leave out 8:
# - Income, Education, AnyHealthcare, NoDocbcCost: tied to US dollars, schools and health insurance
# - Smoker, HvyAlcoholConsump, CholCheck, MentHlth: their learned effects come from survey bias
#   (e.g. who gets diagnosed) and would read like "smoking lowers your risk"
# On validation this cost almost nothing (ROC-AUC 0.815 vs 0.820), and the form is much shorter.
FEATURES = [
    "HighBP", "HighChol", "BMI", "Stroke", "HeartDiseaseorAttack", "PhysActivity",
    "Fruits", "Veggies", "GenHlth", "PhysHlth", "DiffWalk", "Sex", "Age",
]


def download_cdc_data(path=CDC_CSV_PATH) -> None:
    """Download the dataset once and save it as a CSV. Skips if it exists."""
    if path.exists():
        logging.info(f"Data already at {path}, skipping download")
        return

    try:
        # Imported here so the rest of the project doesn't need ucimlrepo.
        from ucimlrepo import fetch_ucirepo

        logging.info("Downloading CDC dataset from UCI...")
        dataset = fetch_ucirepo(id=UCI_DATASET_ID)

        # The package returns features and target separately; join them.
        df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)

        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        logging.info(f"Saved {len(df):,} rows to {path}")
    except Exception as e:
        raise CustomException(e, sys) from e


def load_cdc_data(path=CDC_CSV_PATH) -> pd.DataFrame:
    """Read the saved CSV into a DataFrame."""
    try:
        df = pd.read_csv(path)
        logging.info(f"Loaded {len(df):,} rows and {df.shape[1]} columns")
        return df
    except Exception as e:
        raise CustomException(e, sys) from e


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows so the same row can't be in train and test."""
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    logging.info(f"Removed {before - len(df):,} duplicate rows, {len(df):,} left")
    return df


def split_data(df: pd.DataFrame):
    """Split into 70% train, 15% validation, 15% test.

    Stratified: every part keeps the same % of diabetic people.
    Returns X_train, X_val, X_test, y_train, y_val, y_test.
    """
    # Imported here so loading data doesn't require scikit-learn.
    from sklearn.model_selection import train_test_split

    X, y = df[FEATURES], df[TARGET]

    # First cut off 30%, then split that 30% in half: 15% val, 15% test.
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=RANDOM_STATE
    )
    logging.info(f"Split sizes: train {len(X_train):,}, val {len(X_val):,}, test {len(X_test):,}")
    return X_train, X_val, X_test, y_train, y_val, y_test
