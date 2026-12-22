"""Train the retina model (on a Kaggle GPU), choose the referral threshold, report results.

Run on Kaggle (see notebooks/05_retina_training.ipynb):
    from diabetes_care.retina.train import main
    main()

Safety rules (CLAUDE.md) built in:
- the referral threshold is chosen on the validation set for high recall
  (we'd rather send someone to an eye doctor unnecessarily than miss them);
- scores close to the threshold become "Uncertain, needs expert review";
- the test set is used once, at the end, to report recall, precision and
  confusion matrices.
"""

import json
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score, confusion_matrix, precision_recall_curve, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from diabetes_care.config import MODELS_DIR, OUTPUT_DIR
from diabetes_care.exception import CustomException
from diabetes_care.logger import logging
from diabetes_care.retina.data import (
    RANDOM_STATE, REFER_FROM_GRADE, RetinaDataset, eval_transform, find_aptos_dir, handle_duplicates, load_labels,
    prepare_all, split_data, train_transform,
)
from diabetes_care.retina.model import NUM_GRADES, build_model, referral_probability

MODEL_PATH = MODELS_DIR / "retina_model.pt"
METRICS_PATH = MODELS_DIR / "retina_metrics.json"
SCORES_PATH = MODELS_DIR / "retina_scores.csv"  # contains APTOS ids and grades: never publish

# Catch at least 95% of the validation eyes that need an eye doctor. It was 90% at first, but
# that left no safety margin: recall on the test set came out at 89%.
TARGET_RECALL = 0.95
UNCERTAIN_MARGIN = 0.05  # referral scores this close to the threshold -> "Uncertain"


def set_seed(seed: int = RANDOM_STATE) -> torch.Generator:
    """Fix every random choice (starting weights, shuffling, flips and rotations),
    so running the notebook again gives (nearly) the same model and the same results.

    GPUs still add tiny differences in their maths, so numbers may differ in the
    last decimals. Returns a generator for the DataLoader's shuffling.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the GPU
    return torch.Generator().manual_seed(seed)


def class_weights(grades: pd.Series) -> torch.Tensor:
    """Rarer grades count more in the loss: weight = 1 / sqrt(count), scaled to average 1.

    Square root is a middle way: full 1/count would make the few severe images dominate.
    """
    counts = grades.value_counts().reindex(range(NUM_GRADES), fill_value=1).to_numpy()
    weights = 1 / np.sqrt(counts)
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def predict_loader(model: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Grade probabilities (N x 5) and true grades for every image in the loader."""
    model.eval()
    all_probs, all_grades = [], []
    with torch.no_grad():
        for images, grades in loader:
            logits = model(images.to(device))
            all_probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            all_grades.append(grades.numpy())
    return np.concatenate(all_probs), np.concatenate(all_grades)


def referral_auc(probs: np.ndarray, grades: np.ndarray) -> float:
    """How well the referral score separates refer / don't refer (1 = perfect, 0.5 = guessing)."""
    refer = grades >= REFER_FROM_GRADE
    if refer.all() or (~refer).all():  # only one class present (tiny test data)
        return 0.5
    return float(roc_auc_score(refer, probs[:, REFER_FROM_GRADE:].sum(axis=1)))


def train_model(train_df: pd.DataFrame, val_df: pd.DataFrame, epochs: int = 15, batch_size: int = 32,
                lr: float = 3e-4, patience: int = 4, pretrained: bool = True, num_workers: int = 2,
                device: str | None = None) -> tuple[nn.Module, list[dict]]:
    """Fine-tune EfficientNet-B0; keep the epoch with the best validation referral AUC.

    Early stopping: if validation AUC hasn't improved for `patience` epochs, stop,
    because the model has started memorising the training images.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    generator = set_seed()
    model = build_model(pretrained).to(device)
    train_loader = DataLoader(RetinaDataset(train_df, train_transform()), batch_size=batch_size,
                              shuffle=True, num_workers=num_workers, drop_last=len(train_df) > batch_size,
                              generator=generator)
    val_loader = DataLoader(RetinaDataset(val_df, eval_transform()), batch_size=batch_size,
                            num_workers=num_workers)

    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_df["diagnosis"]).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # Learning rate falls smoothly from lr to ~0 over the epochs (cosine schedule).
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = device == "cuda"  # half-precision maths on the GPU: about 2x faster
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc, best_state, history, bad_epochs = -1.0, None, [], 0
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        total_loss = 0.0
        for images, grades in train_loader:
            images, grades = images.to(device), grades.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(images), grades)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(images)
        scheduler.step()

        val_probs, val_grades = predict_loader(model, val_loader, device)
        val_auc = referral_auc(val_probs, val_grades)
        history.append({"epoch": epoch, "train_loss": total_loss / len(train_df),
                        "val_referral_auc": val_auc, "seconds": round(time.time() - start)})
        logging.info(f"Epoch {epoch}: train loss {history[-1]['train_loss']:.3f}, val AUC {val_auc:.4f}")

        if val_auc > best_auc:
            best_auc, bad_epochs = val_auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                logging.info(f"Early stopping after epoch {epoch}")
                break

    model.load_state_dict(best_state)
    return model, history


def choose_threshold(refer: np.ndarray, scores: np.ndarray, target_recall: float = TARGET_RECALL) -> float:
    """Highest threshold that still catches at least `target_recall` of eyes needing referral."""
    _, recall, thresholds = precision_recall_curve(refer, scores)
    ok = recall[:-1] >= target_recall  # recall has one more value than thresholds
    return float(thresholds[ok].max())


def evaluate(probs: np.ndarray, grades: np.ndarray, threshold: float, margin: float = UNCERTAIN_MARGIN) -> dict:
    """Everything we report: referral recall/precision/confusion matrix, and the grade details."""
    scores = probs[:, REFER_FROM_GRADE:].sum(axis=1)
    refer = (grades >= REFER_FROM_GRADE).astype(int)
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(refer, predicted, labels=[0, 1]).ravel()
    uncertain = np.abs(scores - threshold) < margin
    sure = ~uncertain

    # Which grades did the model miss? A missed grade 4 is far worse than a missed grade 2.
    missed_by_grade = {int(g): int(((grades == g) & (predicted == 0)).sum()) for g in range(REFER_FROM_GRADE, NUM_GRADES)}
    count_by_grade = {int(g): int((grades == g).sum()) for g in range(NUM_GRADES)}
    return {
        "threshold": round(threshold, 4),
        "recall": round(tp / max(tp + fn, 1), 4),
        "precision": round(tp / max(tp + fp, 1), 4),
        "referral_auc": round(referral_auc(probs, grades), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "missed_by_grade": missed_by_grade,
        "count_by_grade": count_by_grade,
        "uncertain_share": round(float(uncertain.mean()), 4),
        "accuracy_when_sure": round(float((predicted[sure] == refer[sure]).mean()), 4) if sure.any() else None,
        "accuracy_when_uncertain": round(float((predicted[uncertain] == refer[uncertain]).mean()), 4)
        if uncertain.any() else None,
        # For the report only (patients never see a grade):
        "grade_confusion_matrix": confusion_matrix(grades, probs.argmax(axis=1), labels=range(NUM_GRADES)).tolist(),
        "grade_quadratic_kappa": round(float(cohen_kappa_score(grades, probs.argmax(axis=1), weights="quadratic")), 4),
    }


def save_model(model: nn.Module, metrics: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)  # weights only (~16 MB), loaded into build_model()
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    logging.info(f"Saved {MODEL_PATH} and {METRICS_PATH}")


def scores_table(df: pd.DataFrame, probs: np.ndarray, split: str) -> pd.DataFrame:
    """One row per photo: id, set, true grade and the 5 grade probabilities.

    With these saved, thresholds can be studied on the laptop without a GPU or the photos.
    """
    table = pd.DataFrame(probs, columns=[f"p{g}" for g in range(NUM_GRADES)])
    table.insert(0, "id_code", df["id_code"].to_numpy())
    table.insert(1, "split", split)
    table.insert(2, "diagnosis", df["diagnosis"].to_numpy())
    return table


def main(epochs: int = 15) -> dict:
    """The full pipeline, as run on Kaggle. Returns the test metrics."""
    try:
        df = load_labels(find_aptos_dir())
        df = prepare_all(df, OUTPUT_DIR / "aptos_prepared")
        df = handle_duplicates(df)
        train_df, val_df, test_df = split_data(df)
        logging.info(f"Train {len(train_df)}, validation {len(val_df)}, test {len(test_df)} images")

        model, history = train_model(train_df, val_df, epochs=epochs)
        device = next(model.parameters()).device.type

        val_probs, val_grades = predict_loader(model, DataLoader(RetinaDataset(val_df, eval_transform()), 32), device)
        threshold = choose_threshold((val_grades >= REFER_FROM_GRADE).astype(int), val_probs[:, REFER_FROM_GRADE:].sum(1))

        test_probs, test_grades = predict_loader(model, DataLoader(RetinaDataset(test_df, eval_transform()), 32), device)
        metrics = {"test": evaluate(test_probs, test_grades, threshold),
                   "validation": evaluate(val_probs, val_grades, threshold),
                   "history": history, "sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)}}
        save_model(model, metrics)
        pd.concat([scores_table(val_df, val_probs, "validation"),
                   scores_table(test_df, test_probs, "test")]).to_csv(SCORES_PATH, index=False)
        return metrics
    except Exception as e:
        raise CustomException(e, sys) from e
