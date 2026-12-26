"""APTOS 2019 retina images: find them, check them, split them, prepare them.

APTOS 2019 Blindness Detection (Kaggle): about 3,600 retina photos from Indian
eye hospitals (Aravind), each graded by doctors on the international scale:
    0 no retinopathy, 1 mild, 2 moderate, 3 severe, 4 proliferative.

The images are only used on Kaggle; the laptop only has a few samples
(CLAUDE.md: never download the full dataset to the laptop).
"""

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision.transforms import v2

from diabetes_care.config import DATA_DIR
from diabetes_care.exception import CustomException
from diabetes_care.logger import logging

GRADES = {0: "No retinopathy", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferative"}
REFER_FROM_GRADE = 2       # moderate or worse -> "please see an eye doctor"
IMAGE_SIZE = 384           # small lesions (microaneurysms) vanish at lower sizes
RANDOM_STATE = 42

# ImageNet statistics: the pre-trained EfficientNet expects inputs scaled this way.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def find_aptos_dir(root: Path = DATA_DIR) -> Path:
    """The folder with train.csv and train_images/ (Kaggle mounts it under /kaggle/input)."""
    for csv in sorted(Path(root).rglob("train.csv")):
        if (csv.parent / "train_images").is_dir():
            return csv.parent
    raise FileNotFoundError(f"No APTOS train.csv with train_images/ under {root}")


def load_labels(aptos_dir: Path) -> pd.DataFrame:
    """id_code, diagnosis (0-4), path to the image, and the yes/no referral label."""
    df = pd.read_csv(aptos_dir / "train.csv")
    df["path"] = [str(aptos_dir / "train_images" / f"{i}.png") for i in df["id_code"]]
    df["refer"] = (df["diagnosis"] >= REFER_FROM_GRADE).astype(int)
    return df


# ---------- image preparation ----------

def looks_like_retina(img: Image.Image) -> bool:
    """A simple check that a picture could be a retina photo, before the model sees it.

    The model grades any picture, even a blank page, so we first look for what retina photos
    share: a round eye on black (dark corners) with a red-to-brown centre (red > green > blue).
    It stops obvious mistakes, not everything: a face in a dark room could still pass.
    """
    small = np.asarray(img.convert("RGB").resize((128, 128)), dtype=np.float32)
    brightness = small.mean(axis=2)
    corners = [brightness[:8, :8], brightness[:8, -8:], brightness[-8:, :8], brightness[-8:, -8:]]
    dark_corners = sum(corner.mean() < 30 for corner in corners)

    centre = small[40:88, 40:88].reshape(-1, 3)
    red, green, blue = centre.T
    warm_share = ((red > green) & (green > blue)).mean()
    return bool(dark_corners >= 2 and warm_share >= 0.8 and centre.mean() > 20)


def crop_black_border(img: Image.Image, threshold: int = 10) -> Image.Image:
    """Cut away the black background around the round eye picture."""
    gray = np.asarray(img.convert("L"))
    rows = np.where(gray.max(axis=1) > threshold)[0]
    cols = np.where(gray.max(axis=0) > threshold)[0]
    if len(rows) == 0 or len(cols) == 0:  # an all-black image: nothing to crop
        return img
    return img.crop((cols[0], rows[0], cols[-1] + 1, rows[-1] + 1))


def even_out_lighting(img: Image.Image, blur_radius: float = 10) -> Image.Image:
    """Subtract a blurred copy so only local detail (vessels, spots) remains.

    Photos from different cameras are brighter or darker overall; this
    ("Ben Graham's preprocessing", from the 2015 Kaggle retinopathy contest)
    removes that difference: 4 x image - 4 x blurred + 128, clipped to 0-255.
    """
    arr = np.asarray(img, dtype=np.float32)
    blurred = np.asarray(img.filter(ImageFilter.GaussianBlur(blur_radius)), dtype=np.float32)
    return Image.fromarray(np.clip(4 * arr - 4 * blurred + 128, 0, 255).astype(np.uint8))


def crop_to_square(img: Image.Image) -> Image.Image:
    """Cut away the black border, then pad to a square so resizing doesn't stretch the round eye."""
    img = crop_black_border(img.convert("RGB"))
    side = max(img.size)
    square = Image.new("RGB", (side, side))
    square.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return square


def prepare_image(img: Image.Image, size: int = IMAGE_SIZE) -> Image.Image:
    """Crop, square, resize and even out lighting: shared by training and prediction."""
    return even_out_lighting(crop_to_square(img).resize((size, size), Image.Resampling.LANCZOS))


def save_prepared(img: Image.Image, target) -> None:
    """Save a prepared photo as the JPEG the model is trained on (target: a path or a buffer)."""
    img.save(target, format="JPEG", quality=95)


def prepare_for_model(img: Image.Image) -> Image.Image:
    """Prepare an uploaded photo exactly like a training photo, including the JPEG step.

    Saving as JPEG changes fine detail slightly. Skipping it here moved some referral scores by
    up to 0.14 compared with the tested ones, so the reported recall would not apply to the app.
    """
    buffer = io.BytesIO()  # a "file" in memory: the photo is never written to disk
    save_prepared(prepare_image(img), buffer)
    return Image.open(buffer).convert("RGB")


def prepare_all(df: pd.DataFrame, out_dir: Path, size: int = IMAGE_SIZE) -> pd.DataFrame:
    """Prepare every image once and save it, so training doesn't redo it every epoch."""
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        new_paths = []
        for n, (code, path) in enumerate(zip(df["id_code"], df["path"])):
            out = out_dir / f"{code}.jpg"
            if not out.exists():
                with Image.open(path) as img:
                    save_prepared(prepare_image(img, size), out)
            new_paths.append(str(out))
            if n % 500 == 0:
                logging.info(f"Prepared {n} of {len(df)} images")
        return df.assign(path=new_paths)
    except Exception as e:
        raise CustomException(e, sys) from e


# ---------- duplicates and splitting ----------

MAX_DIFFERENT_BITS = 12  # fingerprints differing in at most 12 of 256 places = the same photo


def image_fingerprint(path: str, size: int = 16) -> np.ndarray:
    """A tiny fingerprint of a photo: 256 yes/no values ("difference hash").

    We use the middle of the eye (the black border and round outline look the same
    in every photo), shrink it to 17 x 16 grey pixels, and for each pixel note whether
    it is brighter than its right-hand neighbour. A resized copy gives almost the same
    answers, so copies are fingerprints that differ in only a few places.
    """
    with Image.open(path) as img:
        eye = crop_black_border(img)
        w, h = eye.size
        middle = eye.crop((int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)))
        small = np.asarray(middle.convert("L").resize((size + 1, size)), dtype=np.float32)
    return (small[:, :-1] > small[:, 1:]).flatten()


def copy_groups(fingerprints: np.ndarray, max_different: int = MAX_DIFFERENT_BITS) -> np.ndarray:
    """Give copies of the same photo the same group number.

    fingerprints: one row of 256 values (0/1) per image. The number of places where
    two rows differ (Hamming distance) is computed for all pairs at once with two
    matrix products; pairs within `max_different` are linked, and linked images
    (even through a chain a~b~c) form one group.
    """
    bits = fingerprints.astype(np.float32)
    different = bits @ (1 - bits).T + (1 - bits) @ bits.T   # (N, N) Hamming distances
    _, groups = connected_components(csr_matrix(different <= max_different), directed=False)
    return groups


def handle_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Find copies of the same eye photo.

    - Copies with different grades: the doctors' label is unclear, so drop them all.
    - Copies with the same grade: keep one, so the same photo can't be in both
      the training and the test set (that would make the test score too good).
    """
    groups = copy_groups(np.stack([image_fingerprint(p) for p in df["path"]]))
    df = df.assign(group=groups)
    grades_per_group = df.groupby("group")["diagnosis"].nunique()
    conflicting = grades_per_group[grades_per_group > 1].index
    copies = df["group"].duplicated(keep=False)
    logging.info(f"{copies.sum()} images are copies; {df['group'].isin(conflicting).sum()} "
                 f"of them have conflicting grades and are dropped")
    df = df[~df["group"].isin(conflicting)]
    return df.drop_duplicates("group").reset_index(drop=True)


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """70 / 15 / 15 train / validation / test, keeping the grade mix the same in each."""
    train, rest = train_test_split(df, test_size=0.30, stratify=df["diagnosis"], random_state=RANDOM_STATE)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["diagnosis"], random_state=RANDOM_STATE)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# ---------- PyTorch dataset ----------

def train_transform() -> v2.Compose:
    """Random changes so the model sees each eye slightly differently every epoch.

    Flips and rotations are safe: an eye photo has no "up". Lighting is already evened out.
    """
    return v2.Compose([
        v2.ToImage(),
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
        v2.RandomRotation(180),
        v2.ColorJitter(brightness=0.1, contrast=0.1),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform() -> v2.Compose:
    """No random changes: validation, test and the app see the image as it is."""
    return v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class RetinaDataset(Dataset):
    """Returns (image tensor, grade 0-4) for already-prepared images."""

    def __init__(self, df: pd.DataFrame, transform: v2.Compose):
        self.paths = df["path"].tolist()
        self.grades = df["diagnosis"].tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.paths[i]) as img:
            return self.transform(img.convert("RGB")), self.grades[i]
