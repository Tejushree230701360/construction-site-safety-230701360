# ppe_detector.py
# ─────────────────────────────────────────────────
# Full PPE detection pipeline:
#   HSV Segmentation → Contour Validation → SVM Classification
# ─────────────────────────────────────────────────

import cv2
import numpy as np
import pickle
import os
from dataclasses import dataclass, field
from typing import Optional

from config import HSV_RANGES, OUTPUT_DIR, MODEL_PATH
from hsv_segmentation import preprocess, build_mask, combined_helmet_mask, combined_vest_mask
from contour_validator import find_valid_contours, draw_detections


@dataclass
class Detection:
    label:       str
    ppe_type:    str          # "helmet" | "vest" | "no_ppe"
    bbox:        tuple        # (x, y, w, h)
    contour:     np.ndarray
    confidence:  float = 1.0
    color:       tuple = field(default_factory=lambda: (0, 255, 0))


class PPEDetector:
    """
    End-to-end PPE detector using HSV + contour validation + optional SVM.
    """

    def __init__(self, model_path: Optional[str] = None):
        self.svm_model = None
        if model_path and os.path.exists(model_path):
            with open(model_path, "rb") as f:
                self.svm_model = pickle.load(f)
            print(f"[INFO] SVM model loaded from {model_path}")

    # ── Feature extraction for SVM ─────────────────
    @staticmethod
    def extract_roi_features(image_bgr: np.ndarray, bbox: tuple) -> np.ndarray:
        """
        Extract a fixed-length HOG-like feature vector from a bounding-box ROI.
        Used as input to the sklearn SVM classifier.
        """
        x, y, w, h = bbox
        roi = image_bgr[y:y+h, x:x+w]
        if roi.size == 0:
            return np.zeros(64)

        roi_resized = cv2.resize(roi, (32, 32))
        gray        = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2GRAY)

        # Histogram of pixel intensities (simple but effective)
        hist = cv2.calcHist([gray], [0], None, [64], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        return hist

    # ── Core detect function ───────────────────────
    def detect(self, image: np.ndarray) -> tuple[np.ndarray, list[Detection], dict]:
        """
        Run full detection on one BGR frame.
        Returns (annotated_frame, detections_list, stats_dict).
        """
        blur, hsv = preprocess(image)
        detections: list[Detection] = []

        # ── 1. Helmet detection ────────────────────
        h_mask      = combined_helmet_mask(hsv)
        h_contours  = find_valid_contours(h_mask, ppe_type="helmet")

        for det in h_contours:
            bbox  = det["bbox"]
            label = self._classify_roi(blur, bbox, default_label="Helmet")
            color = (0, 255, 255)   # yellow-ish cyan
            detections.append(Detection(
                label=label, ppe_type="helmet",
                bbox=bbox, contour=det["contour"],
                color=color
            ))

        # ── 2. Vest detection ──────────────────────
        v_mask     = combined_vest_mask(hsv)
        v_contours = find_valid_contours(v_mask, ppe_type="vest")

        for det in v_contours:
            bbox  = det["bbox"]
            label = self._classify_roi(blur, bbox, default_label="Safety Vest")
            color = (0, 165, 255)   # orange
            detections.append(Detection(
                label=label, ppe_type="vest",
                bbox=bbox, contour=det["contour"],
                color=color
            ))

        # ── 3. Violation detection (no PPE) ────────
        violations = self._detect_violations(blur, hsv, detections)
        detections.extend(violations)

        # ── 4. Annotate frame ──────────────────────
        annotated = self._draw_all(blur, detections)
        stats     = self._compute_stats(detections)

        return annotated, detections, stats

    def _classify_roi(self, image, bbox, default_label="PPE"):
        """Use SVM if available, else return default label."""
        if self.svm_model is None:
            return default_label
        features = self.extract_roi_features(image, bbox)
        pred     = self.svm_model.predict([features])[0]
        return pred

    def _detect_violations(self, image, hsv, existing: list[Detection]) -> list[Detection]:
        """
        Heuristic: find large skin-tone regions (person present)
        where no helmet contour overlaps → flag as violation.
        """
        violations = []
        # Skin tone HSV range
        skin_lower = np.array([0, 20, 70])
        skin_upper = np.array([25, 255, 255])
        skin_mask  = cv2.inRange(hsv, skin_lower, skin_upper)

        kernel     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        skin_mask  = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel, iterations=3)

        contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        helmet_bboxes = [d.bbox for d in existing if d.ppe_type == "helmet"]

        for cnt in contours:
            if cv2.contourArea(cnt) < 4000:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            # Check if a helmet box is near/above this skin region
            has_helmet = any(
                self._boxes_overlap((x, y, w, h), hb, iou_thresh=0.05)
                for hb in helmet_bboxes
            )
            if not has_helmet:
                violations.append(Detection(
                    label="NO HELMET ⚠",
                    ppe_type="no_ppe",
                    bbox=(x, y, w, h),
                    contour=cnt,
                    color=(0, 0, 255),
                ))
        return violations

    @staticmethod
    def _boxes_overlap(b1, b2, iou_thresh=0.05) -> bool:
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        ix = max(0, min(x1+w1, x2+w2) - max(x1, x2))
        iy = max(0, min(y1+h1, y2+h2) - max(y1, y2))
        inter  = ix * iy
        union  = w1*h1 + w2*h2 - inter
        return (inter / union) > iou_thresh if union > 0 else False

    def _draw_all(self, image: np.ndarray, detections: list[Detection]) -> np.ndarray:
        out = image.copy()
        for det in detections:
            x, y, w, h = det.bbox
            color = det.color

            # Bounding box
            cv2.rectangle(out, (x, y), (x+w, y+h), color, 2)

            # Label pill
            label = det.label
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(out, (x, y-th-8), (x+tw+6, y), color, -1)
            cv2.putText(out, label, (x+3, y-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

        # HUD overlay
        self._draw_hud(out, detections)
        return out

    @staticmethod
    def _draw_hud(out: np.ndarray, detections: list[Detection]):
        helmets    = sum(1 for d in detections if d.ppe_type == "helmet")
        vests      = sum(1 for d in detections if d.ppe_type == "vest")
        violations = sum(1 for d in detections if d.ppe_type == "no_ppe")

        status_color = (0, 200, 0) if violations == 0 else (0, 0, 255)
        status_text  = "SITE SAFE" if violations == 0 else f"VIOLATION x{violations}"

        cv2.rectangle(out, (0, 0), (260, 80), (30, 30, 30), -1)
        cv2.putText(out, f"Helmets : {helmets}",    (8, 22),  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
        cv2.putText(out, f"Vests   : {vests}",      (8, 45),  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
        cv2.putText(out, status_text,               (8, 70),  cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

    @staticmethod
    def _compute_stats(detections: list[Detection]) -> dict:
        return {
            "total_detections": len(detections),
            "helmets":          sum(1 for d in detections if d.ppe_type == "helmet"),
            "vests":            sum(1 for d in detections if d.ppe_type == "vest"),
            "violations":       sum(1 for d in detections if d.ppe_type == "no_ppe"),
        }