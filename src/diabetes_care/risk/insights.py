"""The numbers behind the app's Insights charts.

The app doesn't have the 250K-row survey, so we save the few percentages it needs in
app/insights.json. Run again only if the data changes:
    python -m diabetes_care.risk.insights
"""

import json

import pandas as pd

from diabetes_care.config import PROJECT_ROOT
from diabetes_care.logger import logging
from diabetes_care.risk.data import TARGET, load_cdc_data
from diabetes_care.risk.predict import AGE_GROUPS, GENERAL_HEALTH

INSIGHTS_PATH = PROJECT_ROOT / "app" / "insights.json"


def diabetes_rate(df: pd.DataFrame, feature: str, names: dict) -> dict:
    """% of people with diabetes in each group of `feature`, e.g. {"excellent": 2.5, ...}."""
    rates = 100 * df.groupby(feature)[TARGET].mean()
    return {names[code]: round(float(rate), 1) for code, rate in rates.items()}


def build_insights(df: pd.DataFrame) -> dict:
    return {
        "General health": diabetes_rate(df, "GenHlth", GENERAL_HEALTH),
        "Age": diabetes_rate(df, "Age", AGE_GROUPS),
        "High blood pressure": diabetes_rate(df, "HighBP", {0: "no", 1: "yes"}),
    }


if __name__ == "__main__":
    INSIGHTS_PATH.write_text(json.dumps(build_insights(load_cdc_data()), indent=2))
    logging.info(f"Saved {INSIGHTS_PATH}")
