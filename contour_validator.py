# contour_validator.py
# ─────────────────────────────────────────────────
# Filters raw HSV blobs using geometric contour rules
# ─────────────────────────────────────────────────

import cv2
import numpy as np
from config import CONTOUR_CONFIG


def get_contour_features(cnt: np.ndarray) -> dict:
    """
    Compute shape descriptors for one contour.
    Returns a dict of area, aspect_ratio, solidity, circularity.
    """
    area      = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)
    x, y, w, h = cv2.boundingRect(cnt)
    hull      = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)

    aspect      = w / h if h > 0 else 0
    solidity    = area / hull_area if hull_area > 0 else 0
    circularity = (4 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0

    return {
        "area":        area,
        "perimeter":   perimeter,
        "bbox":        (x, y, w, h),
        "aspect":      aspect,
        "solidity":    solidity,
        "circularity": circularity,
    }


def validate_contour(cnt: np.ndarray, ppe_type: str = "helmet") -> tuple[bool, dict]:
    """
    Validate whether a contour geometrically matches the PPE type.
    Returns (is_valid, features_dict).
    """
    cfg      = CONTOUR_CONFIG.get(ppe_type, CONTOUR_CONFIG["helmet"])
    features = get_contour_features(cnt)

    checks = [
        cfg["min_area"]       <= features["area"]        <= cfg["max_area"],
        cfg["min_aspect"]     <= features["aspect"]      <= cfg["max_aspect"],
        features["solidity"]  >= cfg["min_solidity"],
        features["circularity"] >= cfg["circularity_min"],
    ]

    features["valid"]  = all(checks)
    features["checks"] = checks
    return all(checks), features


def find_valid_contours(
    mask: np.ndarray,
    ppe_type: str = "helmet",
    min_area: int = 500
) -> list[dict]:
    """
    Find all contours in a binary mask and return only valid ones.

    Returns list of dicts:
        {contour, features, bbox:(x,y,w,h)}
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        is_valid, feats = validate_contour(cnt, ppe_type)
        if is_valid:
            valid.append({"contour": cnt, "features": feats, "bbox": feats["bbox"]})

    return valid


def draw_detections(
    image: np.ndarray,
    detections: list[dict],
    label: str,
    color: tuple = (0, 255, 0),
    thickness: int = 2
) -> np.ndarray:
    """
    Draw bounding boxes and labels on image for a list of valid detections.
    """
    out = image.copy()
    for det in detections:
        x, y, w, h = det["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)

        # Label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (x, y - th - 6), (x + tw + 4, y), color, -1)
        cv2.putText(out, label, (x + 2, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

        # Draw filled contour (semi-transparent)
        cv2.drawContours(out, [det["contour"]], -1, color, -1)

    # Blend with original for transparency effect
    return cv2.addWeighted(out, 0.6, image, 0.4, 0)


# ── Quick test ─────────────────────────────────────
if __name__ == "__main__":
    import sys
    from hsv_segmentation import preprocess, combined_helmet_mask

    path  = sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"
    image = cv2.imread(path)
    if image is None:
        print("[ERROR] Cannot load image"); sys.exit(1)

    blur, hsv = preprocess(image)
    h_mask    = combined_helmet_mask(hsv)
    detections = find_valid_contours(h_mask, ppe_type="helmet")

    print(f"Found {len(detections)} valid helmet contour(s)")
    result = draw_detections(blur, detections, "Helmet", color=(0, 255, 255))
    cv2.imshow("Contour Validation", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()