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
