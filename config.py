# config.py
# ─────────────────────────────────────────────────
# HSV color ranges for PPE detection
# Hue: 0-179, Saturation: 0-255, Value: 0-255
# ─────────────────────────────────────────────────

import numpy as np

# ── Hard Hat / Helmet Colors ──────────────────────
HSV_RANGES = {
    "yellow_helmet": {
        "lower": np.array([20, 100, 100]),
        "upper": np.array([35, 255, 255]),
        "label": "Yellow Helmet",
        "color_bgr": (0, 255, 255),   # for drawing
    },
    "white_helmet": {
        "lower": np.array([0, 0, 180]),
        "upper": np.array([179, 40, 255]),
        "label": "White Helmet",
        "color_bgr": (255, 255, 255),
    },
    "orange_helmet": {
        "lower": np.array([10, 120, 120]),
        "upper": np.array([20, 255, 255]),
        "label": "Orange Helmet",
        "color_bgr": (0, 165, 255),
    },
    "blue_helmet": {
        "lower": np.array([100, 100, 100]),
        "upper": np.array([130, 255, 255]),
        "label": "Blue Helmet",
        "color_bgr": (255, 100, 0),
    },
    "red_helmet": {
        "lower1": np.array([0, 100, 100]),
        "upper1": np.array([10, 255, 255]),
        "lower2": np.array([160, 100, 100]),
        "upper2": np.array([179, 255, 255]),
        "label": "Red Helmet",
        "color_bgr": (0, 0, 255),
        "dual_range": True,
    },

    # ── Safety Vest ───────────────────────────────
    "yellow_vest": {
        "lower": np.array([22, 80, 100]),
        "upper": np.array([40, 255, 255]),
        "label": "Safety Vest (Yellow)",
        "color_bgr": (0, 200, 200),
    },
    "orange_vest": {
        "lower": np.array([8, 100, 100]),
        "upper": np.array([18, 255, 255]),
        "label": "Safety Vest (Orange)",
        "color_bgr": (0, 128, 255),
    },
}

# ── Contour Validation Thresholds ─────────────────
CONTOUR_CONFIG = {
    "helmet": {
        "min_area": 800,          # px² — ignore tiny noise blobs
        "max_area": 50000,        # px² — ignore full-frame artifacts
        "min_aspect": 0.5,        # width/height — avoid thin lines
        "max_aspect": 2.5,
        "min_solidity": 0.55,     # area / convex-hull area
        "circularity_min": 0.3,   # 4π·area/perimeter² — round-ish
    },
    "vest": {
        "min_area": 3000,
        "max_area": 120000,
        "min_aspect": 0.3,
        "max_aspect": 3.5,
        "min_solidity": 0.4,
        "circularity_min": 0.1,
    },
}

# ── General ────────────────────────────────────────
IMAGE_SIZE   = (640, 480)   # resize all input frames to this
BLUR_KERNEL  = (5, 5)       # Gaussian blur before HSV conversion
MORPH_KERNEL = (7, 7)       # morphological open/close kernel size

# Dataset paths (edit these to match your local folder)
DATASET_ROOT      = "data/"
HARDHAT_DIR       = "data/hard_hat_workers/"   # Roboflow export
SH17_DIR          = "data/SH17/"               # SH17 dataset
OUTPUT_DIR        = "output/"
MODEL_PATH        = "output/ppe_svm_model.pkl"