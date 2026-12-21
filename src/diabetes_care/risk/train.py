"""Train the diabetes risk model.

Run from the project folder:
    python -m diabetes_care.risk.train

Steps: load data -> remove duplicates -> split -> baseline (logistic regression)
-> XGBoost (small tuning on validation) -> choose threshold for recall
-> final scores on the test set -> save model to models/.
"""

import json
import sys

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from diabetes_care.config import MODELS_DIR
from diabetes_care.exception import CustomException
from diabetes_care.logger import logging
from diabetes_care.risk.data import (
    FEATURES,
    RANDOM_STATE,
    load_cdc_data,
    remove_duplicates,
    split_data,
)

MODEL_PATH = MODELS_DIR / "risk_model.joblib"
METRICS_PATH = MODELS_DIR / "risk_metrics.json"

TARGET_RECALL = 0.80  # catch at least 80% of diabetic people
UNCERTAIN_MARGIN = 0.05  # scores this close to the threshold -> "Uncertain"


def train_baseline(X_train, y_train):
    """Logistic regression: a simple model that XGBoost has to beat."""
    model = make_pipeline(
        StandardScaler(),  # logistic regression needs features on the same scale
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train, X_val, y_val, max_depth):
    """XGBoost with imbalance handling and early stopping."""
    # Weight each diabetic row by (#non-diabetic / #diabetic), about 5.5,
    # so a missed diabetic person costs as much as all the healthy ones together.
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = XGBClassifier(
        n_estimators=1000,  # upper limit; early stopping picks the real number
        learning_rate=0.05,
        max_depth=max_depth,
        subsample=0.8,  # each tree sees 80% of rows: reduces overfitting
        colsample_bytree=0.8,  # ... and 80% of features
        scale_pos_weight=pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=50,  # stop when val PR-AUC hasn't improved for 50 trees
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model


def tune_xgboost(X_train, y_train, X_val, y_val, depths=(3, 4, 5, 6)):
    """Try a few tree depths and keep the one with the best validation PR-AUC."""
    best_model, best_score = None, -1.0
    for depth in depths:
        model = train_xgboost(X_train, y_train, X_val, y_val, max_depth=depth)
        score = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
        logging.info(f"max_depth={depth}: val PR-AUC {score:.4f}, trees {model.best_iteration + 1}")
        if score > best_score:
            best_model, best_score = model, score
    return best_model


def choose_threshold(y_true, scores, target_recall=TARGET_RECALL) -> float:
    """Highest threshold that still catches at least `target_recall` of positives.

    Higher threshold = fewer false alarms, so we take the highest one that
    keeps recall at the target.
    """
    _, recall, thresholds = precision_recall_curve(y_true, scores)
    # recall has one more value than thresholds; drop the last to line them up.
    ok = recall[:-1] >= target_recall
    return float(thresholds[ok].max())


def evaluate(model, X, y, threshold) -> dict:
    """Scores we report: recall, precision, confusion matrix, ROC-AUC, PR-AUC."""
    scores = model.predict_proba(X)[:, 1]
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted).ravel()
    uncertain = (abs(scores - threshold) < UNCERTAIN_MARGIN).mean()
    return {
        "threshold": round(threshold, 4),
        "recall": round(recall_score(y, predicted), 4),
        "precision": round(precision_score(y, predicted), 4),
        "roc_auc": round(roc_auc_score(y, scores), 4),
        "pr_auc": round(average_precision_score(y, scores), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "share_uncertain": round(float(uncertain), 4),
    }


def main():
    try:
        df = remove_duplicates(load_cdc_data())
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

        baseline = train_baseline(X_train, y_train)
        baseline_threshold = choose_threshold(y_val, baseline.predict_proba(X_val)[:, 1])

        xgb = tune_xgboost(X_train, y_train, X_val, y_val)
        xgb_threshold = choose_threshold(y_val, xgb.predict_proba(X_val)[:, 1])

        # The test set is used only here, once, for the final honest scores.
        metrics = {
            "baseline_logistic_regression": evaluate(baseline, X_test, y_test, baseline_threshold),
            "xgboost": evaluate(xgb, X_test, y_test, xgb_threshold),
            "xgboost_max_depth": int(xgb.get_params()["max_depth"]),
            "test_rows": int(len(y_test)),
        }
        for name in ("baseline_logistic_regression", "xgboost"):
            logging.info(f"{name} test scores: {metrics[name]}")

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": xgb,
                "threshold": xgb_threshold,
                "uncertain_margin": UNCERTAIN_MARGIN,
                "features": FEATURES,
            },
            MODEL_PATH,
        )
        METRICS_PATH.write_text(json.dumps(metrics, indent=2))
        logging.info(f"Saved model to {MODEL_PATH} and metrics to {METRICS_PATH}")
        return metrics
    except Exception as e:
        raise CustomException(e, sys) from e


if __name__ == "__main__":
    main()
