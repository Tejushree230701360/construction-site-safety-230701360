# dataset_prep.py
# ─────────────────────────────────────────────────
# Prepare Hard Hat Workers + SH17 datasets
# ─────────────────────────────────────────────────
#
# HOW TO GET THE DATASETS:
# ─────────────────────────
# 1. Hard Hat Workers (Roboflow 5k):
#    → Go to: https://universe.roboflow.com/joseph-nelson/hard-hat-workers
#    → Sign in → Download Dataset → Format: "YOLO v5 PyTorch" or "folder"
#    → Extract into:  data/hard_hat_workers/
#
# 2. SH17 Dataset (free):
#    → Go to: https://github.com/dncuug/SH17
#    → Download ZIP → Extract into: data/SH17/
#
# Both datasets contain images + annotation labels.
# This script crops ROI patches from bounding-box annotations
# and organises them into train/test splits for SVM training.
# ─────────────────────────────────────────────────

import os
import cv2
import shutil
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm
from config import DATASET_ROOT, HARDHAT_DIR, SH17_DIR, OUTPUT_DIR


CLASSES = {
    0: "helmet",
    1: "no_helmet",
    2: "vest",
    3: "person",
}

CROP_SIZE  = (32, 32)     # ROI crop fed to SVM
TRAIN_SPLIT = 0.8


def yolo_label_to_bbox(line: str, img_w: int, img_h: int) -> tuple:
    """Convert YOLO normalised label to pixel bbox (x,y,w,h)."""
    parts = line.strip().split()
    cls_id = int(parts[0])
    cx, cy, bw, bh = map(float, parts[1:5])

    x = int((cx - bw/2) * img_w)
    y = int((cy - bh/2) * img_h)
    w = int(bw * img_w)
    h = int(bh * img_h)
    return cls_id, max(0,x), max(0,y), max(4,w), max(4,h)


def crop_patches_from_dataset(img_dir: str, lbl_dir: str, out_dir: str):
    """
    Walk image dir, read YOLO labels, crop ROI patches,
    save to out_dir/<class_name>/<filename>.jpg
    """
    img_paths = list(Path(img_dir).glob("*.jpg")) + list(Path(img_dir).glob("*.png"))
    print(f"[INFO] Processing {len(img_paths)} images from {img_dir}")

    for img_path in tqdm(img_paths):
        lbl_path = Path(lbl_dir) / (img_path.stem + ".txt")
        if not lbl_path.exists():
            continue

        image = cv2.imread(str(img_path))
        if image is None:
            continue
        h, w = image.shape[:2]

        with open(lbl_path) as f:
            lines = f.readlines()

        for i, line in enumerate(lines):
            try:
                cls_id, bx, by, bw, bh = yolo_label_to_bbox(line, w, h)
            except Exception:
                continue

            cls_name = CLASSES.get(cls_id, "unknown")
            if cls_name == "unknown":
                continue

            roi = image[by:by+bh, bx:bx+bw]
            if roi.size == 0:
                continue

            roi_resized = cv2.resize(roi, CROP_SIZE)
            save_dir    = Path(out_dir) / cls_name
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path   = save_dir / f"{img_path.stem}_{i}.jpg"
            cv2.imwrite(str(save_path), roi_resized)


def make_train_test_split(patches_dir: str, split_out: str, ratio: float = TRAIN_SPLIT):
    """Split patches into train/ and test/ directories."""
    for cls_dir in Path(patches_dir).iterdir():
        if not cls_dir.is_dir():
            continue
        patches = list(cls_dir.glob("*.jpg"))
        random.shuffle(patches)
        n_train = int(len(patches) * ratio)

        for phase, files in [("train", patches[:n_train]), ("test", patches[n_train:])]:
            dst = Path(split_out) / phase / cls_dir.name
            dst.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy(f, dst / f.name)

    print(f"[INFO] Train/Test split saved to {split_out}")


def load_dataset(split_dir: str) -> tuple[np.ndarray, np.ndarray, list]:
    """
    Load cropped patches from split_dir/train or split_dir/test.
    Returns (features, labels, class_names).
    """
    X, y, class_names = [], [], []
    for idx, cls_dir in enumerate(sorted(Path(split_dir).iterdir())):
        if not cls_dir.is_dir():
            continue
        class_names.append(cls_dir.name)
        for img_path in cls_dir.glob("*.jpg"):
            img  = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            hist = cv2.calcHist([img], [0], None, [64], [0,256])
            hist = cv2.normalize(hist, hist).flatten()
            X.append(hist)
            y.append(idx)

    return np.array(X), np.array(y), class_names


# ── Run as script ──────────────────────────────────
if __name__ == "__main__":
    PATCHES_DIR = os.path.join(OUTPUT_DIR, "patches")
    SPLIT_DIR   = os.path.join(OUTPUT_DIR, "split")

    print("=== Step 1: Cropping patches from Hard Hat Workers dataset ===")
    hh_img = os.path.join(HARDHAT_DIR, "images", "train")
    hh_lbl = os.path.join(HARDHAT_DIR, "labels", "train")
    if os.path.exists(hh_img):
        crop_patches_from_dataset(hh_img, hh_lbl, PATCHES_DIR)
    else:
        print(f"[WARN] Hard Hat dataset not found at {hh_img}")

    print("\n=== Step 2: Cropping patches from SH17 dataset ===")
    sh_img = os.path.join(SH17_DIR, "images")
    sh_lbl = os.path.join(SH17_DIR, "labels")
    if os.path.exists(sh_img):
        crop_patches_from_dataset(sh_img, sh_lbl, PATCHES_DIR)
    else:
        print(f"[WARN] SH17 dataset not found at {sh_img}")

    print("\n=== Step 3: Creating train/test split ===")
    make_train_test_split(PATCHES_DIR, SPLIT_DIR)
    print("\n[DONE] Dataset preparation complete.")
    print(f"       Patches saved to: {PATCHES_DIR}")
    print(f"       Split saved to:   {SPLIT_DIR}")