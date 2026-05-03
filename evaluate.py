# evaluate.py
# ─────────────────────────────────────────────────
# Evaluate detector on a folder of test images
# Saves annotated images + metrics report
# ─────────────────────────────────────────────────

import os
import cv2
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

from config import OUTPUT_DIR, MODEL_PATH
from ppe_detector import PPEDetector


def evaluate_on_folder(image_dir: str, model_path: str = MODEL_PATH, max_images: int = 50):
    """Run detector on all images in image_dir, collect stats."""

    detector    = PPEDetector(model_path=model_path)
    img_paths   = list(Path(image_dir).glob("*.jpg")) + list(Path(image_dir).glob("*.png"))
    img_paths   = img_paths[:max_images]

    if not img_paths:
        print(f"[ERROR] No images found in {image_dir}")
        return

    print(f"[INFO] Evaluating on {len(img_paths)} images ...")

    results_dir = os.path.join(OUTPUT_DIR, "evaluated")
    os.makedirs(results_dir, exist_ok=True)

    all_stats = []
    for img_path in tqdm(img_paths):
        image = cv2.imread(str(img_path))
        if image is None:
            continue

        annotated, detections, stats = detector.detect(image)
        all_stats.append(stats)

        # Save annotated image
        out_name = "det_" + img_path.name
        cv2.imwrite(os.path.join(results_dir, out_name), annotated)

    # ── Aggregate stats ────────────────────────────
    total_imgs    = len(all_stats)
    total_helmets = sum(s["helmets"]    for s in all_stats)
    total_vests   = sum(s["vests"]      for s in all_stats)
    total_viols   = sum(s["violations"] for s in all_stats)

    report = {
        "images_evaluated": total_imgs,
        "total_helmets_detected": total_helmets,
        "total_vests_detected":   total_vests,
        "total_violations":       total_viols,
        "avg_helmets_per_image":  round(total_helmets / total_imgs, 2),
        "violation_rate_%":       round(100 * total_viols / max(total_imgs, 1), 1),
    }

    print("\n── Evaluation Report ──────────────────────────")
    for k, v in report.items():
        print(f"  {k:<35}: {v}")
    print("───────────────────────────────────────────────")

    # Save JSON report
    report_path = os.path.join(OUTPUT_DIR, "eval_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[INFO] Report saved to {report_path}")

    # ── Bar chart ──────────────────────────────────
    plt.figure(figsize=(8, 4))
    cats = ["Helmets", "Vests", "Violations"]
    vals = [total_helmets, total_vests, total_viols]
    colors = ["#27ae60", "#2980b9", "#e74c3c"]
    bars = plt.bar(cats, vals, color=colors, edgecolor="black", linewidth=0.8)
    for bar, val in zip(bars, vals):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 str(val), ha="center", fontsize=12, fontweight="bold")
    plt.title("PPE Detection Summary")
    plt.ylabel("Count")
    plt.tight_layout()
    chart_path = os.path.join(OUTPUT_DIR, "eval_chart.png")
    plt.savefig(chart_path, dpi=150)
    print(f"[INFO] Chart saved to {chart_path}")
    plt.show()

    return report


if __name__ == "__main__":
    import sys
    img_dir = sys.argv[1] if len(sys.argv) > 1 else "data/test_images/"
    evaluate_on_folder(img_dir)