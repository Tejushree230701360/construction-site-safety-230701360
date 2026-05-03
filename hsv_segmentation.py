# hsv_segmentation.py
# ─────────────────────────────────────────────────
# Core HSV-based PPE colour segmentation
# ─────────────────────────────────────────────────

import cv2
import numpy as np
from config import HSV_RANGES, BLUR_KERNEL, MORPH_KERNEL, IMAGE_SIZE


def preprocess(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Resize → Gaussian blur → convert to HSV.
    Returns (blurred_bgr, hsv).
    """
    img   = cv2.resize(image, IMAGE_SIZE)
    blur  = cv2.GaussianBlur(img, BLUR_KERNEL, 0)
    hsv   = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    return blur, hsv


def build_mask(hsv: np.ndarray, ppe_key: str) -> np.ndarray:
    """
    Create a binary mask for a single PPE colour entry.
    Handles dual-range colours (red wraps around hue wheel).
    """
    cfg = HSV_RANGES[ppe_key]

    if cfg.get("dual_range"):
        m1 = cv2.inRange(hsv, cfg["lower1"], cfg["upper1"])
        m2 = cv2.inRange(hsv, cfg["lower2"], cfg["upper2"])
        mask = cv2.bitwise_or(m1, m2)
    else:
        mask = cv2.inRange(hsv, cfg["lower"], cfg["upper"])

    # ── Morphological clean-up ─────────────────────
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_KERNEL)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=2)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def segment_all_ppe(hsv: np.ndarray) -> dict[str, np.ndarray]:
    """
    Run HSV segmentation for every PPE colour in config.
    Returns {ppe_key: binary_mask}.
    """
    return {key: build_mask(hsv, key) for key in HSV_RANGES}


def combined_helmet_mask(hsv: np.ndarray) -> np.ndarray:
    """Merge all helmet colour masks into one."""
    helmet_keys = [k for k in HSV_RANGES if "helmet" in k]
    combined    = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for key in helmet_keys:
        combined = cv2.bitwise_or(combined, build_mask(hsv, key))
    return combined


def combined_vest_mask(hsv: np.ndarray) -> np.ndarray:
    """Merge all vest colour masks into one."""
    vest_keys = [k for k in HSV_RANGES if "vest" in k]
    combined  = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for key in vest_keys:
        combined = cv2.bitwise_or(combined, build_mask(hsv, key))
    return combined


# ── Quick visual debug ─────────────────────────────
if __name__ == "__main__":
    import sys

    path  = sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"
    image = cv2.imread(path)
    if image is None:
        print(f"[ERROR] Cannot read image: {path}")
        sys.exit(1)

    blur, hsv = preprocess(image)
    h_mask    = combined_helmet_mask(hsv)
    v_mask    = combined_vest_mask(hsv)

    cv2.imshow("Original",     blur)
    cv2.imshow("Helmet Mask",  h_mask)
    cv2.imshow("Vest Mask",    v_mask)
    cv2.waitKey(0)
    cv2.destroyAllWindows()