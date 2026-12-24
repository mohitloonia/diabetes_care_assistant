"""Tests for the eye-screening module. They run on the laptop (CPU) with made-up
images and an untrained model, so they check the code works, not the model's accuracy
(that is measured on Kaggle with the real test set)."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image, ImageDraw

from diabetes_care.config import DISCLAIMER, SAMPLES_DIR
from diabetes_care.retina.data import (
    RetinaDataset, crop_black_border, eval_transform, copy_groups, handle_duplicates, image_fingerprint, prepare_all,
    looks_like_retina, prepare_for_model, prepare_image, split_data,
)
from diabetes_care.retina.gradcam import gradcam
from diabetes_care.retina.model import build_model, referral_probability
from diabetes_care.retina.predict import GRADE_CONFIDENCE, MESSAGES, decide, predict_retina
from diabetes_care.retina.train import choose_threshold, class_weights, evaluate, scores_table, train_model


def fake_retina(size=(300, 240), seed=0) -> Image.Image:
    """An orange disc with a few dark spots on a black background, like a retina photo."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", size)
    draw = ImageDraw.Draw(img)
    draw.ellipse((40, 10, 260, 230), fill=(200, 90, 40))
    for _ in range(8):  # dark and bright patches in different places for each seed
        x, y, r = rng.integers(70, 200), rng.integers(40, 170), rng.integers(8, 25)
        shade = int(rng.integers(30, 255))
        draw.ellipse((x, y, x + r, y + r), fill=(shade, shade // 2, 20))
    return img


@pytest.fixture(scope="module")
def untrained_model():
    torch.manual_seed(0)
    return build_model(pretrained=False)


# ---------- data ----------

def test_different_eyes_get_different_fingerprints(tmp_path):
    prints = []
    for seed in range(20):
        path = tmp_path / f"{seed}.png"
        fake_retina(seed=seed).save(path)
        prints.append(image_fingerprint(str(path)))
    assert len(set(copy_groups(np.stack(prints)))) == 20  # 20 different groups: no false copies


def test_crop_black_border_keeps_only_the_eye():
    assert crop_black_border(fake_retina()).size == (221, 221)


def test_prepare_image_gives_a_square_of_the_chosen_size():
    assert prepare_image(fake_retina(), size=128).size == (128, 128)


def test_app_prepares_photos_exactly_like_training(tmp_path):
    fake_retina().save(tmp_path / "a.png")
    df = pd.DataFrame({"id_code": ["a"], "path": [str(tmp_path / "a.png")]})
    trained_on = Image.open(prepare_all(df, tmp_path / "prepared").path[0]).convert("RGB")
    assert np.array_equal(np.asarray(trained_on), np.asarray(prepare_for_model(fake_retina())))


def test_split_keeps_every_image_once_and_the_grade_mix():
    df = pd.DataFrame({"id_code": range(200), "diagnosis": [0] * 100 + [1] * 20 + [2] * 50 + [3] * 10 + [4] * 20})
    train, val, test = split_data(df)
    assert (len(train), len(val), len(test)) == (140, 30, 30)
    assert set(train.id_code) | set(val.id_code) | set(test.id_code) == set(range(200))
    assert (test.diagnosis == 2).sum() == 8  # 50 * 15% = 7.5, rounded


def test_duplicates_are_removed(tmp_path):
    paths = []
    for name, seed in [("a", 1), ("b", 1), ("c", 2), ("d", 3), ("e", 3)]:  # a=b and d=e are copies
        path = tmp_path / f"{name}.png"
        img = fake_retina(seed=seed)
        if name == "b":  # a resized copy is still a copy
            img = img.resize((450, 360))
        img.save(path)
        paths.append(str(path))
    df = pd.DataFrame({"id_code": list("abcde"), "path": paths, "diagnosis": [2, 2, 0, 0, 4]})
    kept = handle_duplicates(df)
    # a/b agree -> one kept; d/e disagree (grade 0 vs 4) -> both dropped
    assert sorted(kept.id_code) == ["a", "c"]


# ---------- model and training ----------

def test_model_gives_five_grades_and_a_referral_probability(untrained_model):
    logits = untrained_model.eval()(torch.randn(2, 3, 128, 128))
    assert logits.shape == (2, 5)
    p = referral_probability(logits)
    expected = torch.softmax(logits, 1)[:, 2:].sum(1)
    assert torch.allclose(p, expected)


def test_class_weights_favour_rare_grades():
    w = class_weights(pd.Series([0] * 100 + [1] * 25 + [2] * 25 + [3] * 4 + [4] * 4))
    assert w[3] > w[1] > w[0]


def test_choose_threshold_reaches_target_recall():
    refer = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.5, 0.7, 0.8, 0.9, 0.95])
    t = choose_threshold(refer, scores, target_recall=0.9)
    assert ((scores >= t) & (refer == 1)).sum() / refer.sum() >= 0.9
    assert t == 0.4  # 5 of 6 is only 83%, so all 6 must be caught: the 0.4 eye too


def test_scores_table_keeps_each_photo_with_its_own_scores():
    df = pd.DataFrame({"id_code": ["a", "b"], "diagnosis": [0, 4]}, index=[7, 3])  # index must not matter
    table = scores_table(df, np.array([[0.9, 0.1, 0, 0, 0], [0, 0, 0.1, 0.2, 0.7]]), "test")
    assert list(table.columns) == ["id_code", "split", "diagnosis", "p0", "p1", "p2", "p3", "p4"]
    assert table.loc[1, "id_code"] == "b" and table.loc[1, "diagnosis"] == 4 and table.loc[1, "p4"] == 0.7


def test_evaluate_reports_recall_precision_and_confusion_matrix():
    probs = np.array([[0.9, 0.05, 0.05, 0, 0], [0.1, 0.1, 0.8, 0, 0], [0.7, 0.2, 0.1, 0, 0], [0, 0, 0.1, 0.1, 0.8]])
    grades = np.array([0, 2, 3, 4])
    m = evaluate(probs, grades, threshold=0.5)
    assert m["confusion_matrix"] == {"tn": 1, "fp": 0, "fn": 1, "tp": 2}
    assert m["recall"] == round(2 / 3, 4) and m["precision"] == 1.0
    assert m["missed_by_grade"] == {2: 0, 3: 1, 4: 0}  # the grade-3 eye was missed


def test_training_runs_on_cpu(tmp_path):
    """One quick epoch on 10 tiny images: checks the training loop (not accuracy),
    and that the fixed seed makes a second run give the same result."""
    rows = []
    for i in range(10):
        path = tmp_path / f"{i}.jpg"
        prepare_image(fake_retina(seed=i), size=64).save(path)
        rows.append({"path": str(path), "diagnosis": i % 5})
    df = pd.DataFrame(rows)
    model, history = train_model(df, df, epochs=1, batch_size=4, pretrained=False, num_workers=0, device="cpu")
    assert len(history) == 1 and history[0]["train_loss"] > 0
    _, again = train_model(df, df, epochs=1, batch_size=4, pretrained=False, num_workers=0, device="cpu")
    assert again[0]["train_loss"] == history[0]["train_loss"]
    image, grade = RetinaDataset(df, eval_transform())[0]
    assert image.shape == (3, 64, 64) and grade == 0


# ---------- Grad-CAM and prediction ----------

def test_gradcam_gives_a_heatmap_between_0_and_1(untrained_model):
    tensor = eval_transform()(prepare_image(fake_retina(), size=128)).unsqueeze(0)
    heatmap, logits = gradcam(untrained_model, tensor)
    assert heatmap.shape == (4, 4)  # 128 pixels / 32 = 4
    assert heatmap.min() >= 0 and heatmap.max() <= 1
    assert logits.shape == (1, 5)


@pytest.mark.parametrize("probs, mode, grade", [
    ([0.85, 0.10, 0.03, 0.01, 0.01], "no_refer", 0),       # confident: no retinopathy
    ([0.40, 0.45, 0.10, 0.03, 0.02], "no_refer", None),    # no referral, but grade 0 vs 1 unclear
    ([0.02, 0.03, 0.80, 0.10, 0.05], "refer", None),       # confident moderate, but never shown
    ([0.05, 0.05, 0.30, 0.30, 0.30], "refer", None),       # refer, but which grade is unclear
    ([0.20, 0.30, 0.30, 0.10, 0.10], "uncertain", None),   # referral score 0.5, right at the threshold
])
def test_decide(probs, mode, grade):
    result = decide(probs, threshold=0.5)
    assert result["mode"] == mode
    assert result["grade"] == grade
    assert result["disclaimer"] == DISCLAIMER
    if grade is None:
        assert result["grade_name"] == ("An eye doctor will check this" if mode == "refer" else "Grade unclear")


def test_decide_says_soon_for_likely_proliferative():
    result = decide([0.01, 0.01, 0.03, 0.05, 0.90], threshold=0.5)
    assert result["message"] == MESSAGES["refer_urgent"]
    assert result["grade"] is None  # "soon" is enough: the grade itself stays hidden


def test_decide_never_shows_a_sick_grade_next_to_no_doctor_needed():
    # Grade 2 is the top grade with 0.72, but the score is still below a high threshold.
    result = decide([0.20, 0.08, 0.72, 0.0, 0.0], threshold=0.8)
    assert result["mode"] == "no_refer" and result["grade"] is None
    assert 0.72 >= GRADE_CONFIDENCE  # confident, but it would contradict the result


@pytest.mark.parametrize("threshold, mode, has_heatmap", [
    (0.0, "refer", True),       # every score is above 0 -> refer
    (None, "uncertain", True),  # threshold set to the photo's own score -> uncertain
    (1.0, "no_refer", False),   # a healthy result: no heatmap, only the sentence
])
def test_predict_retina_shows_heatmap_only_when_there_is_concern(untrained_model, threshold, mode, has_heatmap):
    if threshold is None:
        threshold = predict_retina(fake_retina(), model=untrained_model, threshold=0.0)["referral_probability"]
    result = predict_retina(fake_retina(), model=untrained_model, threshold=threshold)
    assert result["mode"] == mode
    assert 0 <= result["referral_probability"] <= 1
    assert result["explanation"]  # every result is explained
    assert result["disclaimer"] == DISCLAIMER
    if has_heatmap:
        assert result["heatmap"].size == (384, 384)
    else:
        assert result["heatmap"] is None


@pytest.mark.parametrize("picture", [
    Image.new("RGB", (300, 300), "white"),
    Image.new("RGB", (300, 300), "black"),
    Image.new("RGB", (300, 300), (205, 150, 120)),  # skin colour, but no dark corners
    fake_retina().convert("L"),                      # no colour
])
def test_pictures_that_are_not_retina_photos_get_no_result(picture):
    result = predict_retina(picture)  # rejected before the model is even loaded
    assert result["mode"] == "not_retina"
    assert "referral_probability" not in result
    assert result["disclaimer"] == DISCLAIMER


def test_retina_photos_pass_the_photo_check():
    assert looks_like_retina(fake_retina())
    for path in (SAMPLES_DIR / "originals").glob("*.png"):  # real photos, only on the laptop
        assert looks_like_retina(Image.open(path)), path.name


def test_photos_checked_at_the_same_time_keep_their_own_heatmap(untrained_model):
    tensors = [eval_transform()(prepare_image(fake_retina(seed=s))).unsqueeze(0) for s in range(3)]
    alone = [gradcam(untrained_model, t)[0] for t in tensors]
    with ThreadPoolExecutor(4) as people:
        together = list(people.map(lambda i: gradcam(untrained_model, tensors[i % 3])[0], range(12)))
    for i, heatmap in enumerate(together):
        np.testing.assert_allclose(heatmap, alone[i % 3], atol=0.01)
