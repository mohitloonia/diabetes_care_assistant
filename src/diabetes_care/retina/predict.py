"""predict_retina(): the eye-screening result the app shows.

Main result: does this eye need an eye doctor (grade 2 "moderate" or worse)?
The grade itself is shown only when the model is confident about it, because
neighbouring grades (mild vs moderate, moderate vs severe) are easy to confuse.
"""

import json
import sys
from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image

from diabetes_care.config import DISCLAIMER, HF_RETINA_REPO
from diabetes_care.exception import CustomException
from diabetes_care.logger import logging
from diabetes_care.retina.data import GRADES, REFER_FROM_GRADE, eval_transform, prepare_image
from diabetes_care.retina.gradcam import gradcam, overlay
from diabetes_care.retina.model import build_model
from diabetes_care.retina.train import METRICS_PATH, MODEL_PATH, UNCERTAIN_MARGIN

GRADE_CONFIDENCE = 0.70  # show the grade only if the model gives it at least 70%
URGENT_GRADE = 4         # proliferative: "see an eye doctor soon"

MESSAGES = {
    "no_refer": "No signs needing an eye doctor were found. Keep up regular eye checks.",
    "refer": "Signs of diabetic retinopathy. Please see an eye doctor.",
    "refer_urgent": "Signs of advanced retinopathy. Please see an eye doctor soon.",
    "uncertain": "Uncertain, needs expert review.",
}

EXPLANATIONS = {
    "heatmap": "Red areas raised the referral score the most.",
    "no_heatmap": "No area raised enough concern for a referral.",
}


def model_files() -> tuple[Path, Path]:
    """Local model files if they exist (after training), else download them from Hugging Face Hub."""
    if MODEL_PATH.exists() and METRICS_PATH.exists():
        return MODEL_PATH, METRICS_PATH
    if not HF_RETINA_REPO:
        raise FileNotFoundError("No retina model: train it on Kaggle, or set HF_RETINA_REPO in .env")
    from huggingface_hub import hf_hub_download  # only needed when downloading
    return (Path(hf_hub_download(HF_RETINA_REPO, MODEL_PATH.name)),
            Path(hf_hub_download(HF_RETINA_REPO, METRICS_PATH.name)))


@lru_cache(maxsize=1)
def load_model() -> tuple[torch.nn.Module, float]:
    """The trained model and its referral threshold (loaded once, then reused)."""
    try:
        weights_path, metrics_path = model_files()
        model = build_model(pretrained=False)
        model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        model.eval()
        threshold = json.loads(metrics_path.read_text())["test"]["threshold"]
        logging.info(f"Loaded retina model, referral threshold {threshold}")
        return model, threshold
    except Exception as e:
        raise CustomException(e, sys) from e


def decide(probs: list[float], threshold: float, margin: float = UNCERTAIN_MARGIN) -> dict:
    """Turn the 5 grade probabilities into the result (no image work: easy to test)."""
    score = sum(probs[REFER_FROM_GRADE:])
    top_grade = max(range(len(probs)), key=lambda g: probs[g])

    if abs(score - threshold) < margin:
        mode = "uncertain"
    else:
        mode = "refer" if score >= threshold else "no_refer"

    # Show the grade only if confident AND it agrees with the referral decision
    # (never "refer" next to "grade 1", which would confuse the person).
    grade_agrees = (top_grade >= REFER_FROM_GRADE) == (mode == "refer")
    show_grade = mode != "uncertain" and probs[top_grade] >= GRADE_CONFIDENCE and grade_agrees
    if mode == "refer" and show_grade and top_grade == URGENT_GRADE:
        message = MESSAGES["refer_urgent"]
    else:
        message = MESSAGES[mode]

    return {
        "mode": mode,
        "message": message,
        "referral_probability": round(score, 3),
        "grade": top_grade if show_grade else None,
        "grade_name": GRADES[top_grade] if show_grade else "Grade unclear",
        "grade_probabilities": {GRADES[g]: round(p, 3) for g, p in enumerate(probs)},
        "disclaimer": DISCLAIMER,
    }


def predict_retina(image: Image.Image, model: torch.nn.Module | None = None,
                   threshold: float | None = None) -> dict:
    """Screen one retina photo. Returns the result dict from `decide` plus an explanation:
    a sentence, and a Grad-CAM heatmap when the result is "refer" or "uncertain" (else None).

    `model` and `threshold` can be passed in (tests); otherwise the trained model is loaded.
    """
    try:
        if model is None or threshold is None:
            model, threshold = load_model()
        prepared = prepare_image(image)  # same steps as in training
        tensor = eval_transform()(prepared).unsqueeze(0)
        heatmap, logits = gradcam(model, tensor)
        probs = torch.softmax(logits, dim=1)[0].tolist()
        result = decide(probs, threshold)
        # Grad-CAM scales every heatmap so its strongest area is red, even when the score is
        # near 0. On a healthy eye that is only noise and could scare someone, so leave it out.
        if result["mode"] == "no_refer":
            result["heatmap"] = None
            result["explanation"] = EXPLANATIONS["no_heatmap"]
        else:
            result["heatmap"] = overlay(prepared, heatmap)
            result["explanation"] = EXPLANATIONS["heatmap"]
        logging.info(f"Retina screening: {result['mode']}, referral probability {result['referral_probability']}")
        return result
    except Exception as e:
        raise CustomException(e, sys) from e
