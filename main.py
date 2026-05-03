# main.py
# ─────────────────────────────────────────────────
# Construction Site Safety Monitor
# Usage:
#   python main.py --mode image  --input path/to/image.jpg
#   python main.py --mode video  --input path/to/video.mp4
#   python main.py --mode webcam
#   python main.py --mode demo           ← generates synthetic test image
# ─────────────────────────────────────────────────

import argparse
import os
import cv2
import numpy as np

from config import MODEL_PATH, OUTPUT_DIR
from ppe_detector import PPEDetector


def parse_args():
    p = argparse.ArgumentParser(description="Construction Site PPE Safety Monitor")
    p.add_argument("--mode",  choices=["image","video","webcam","demo"],
                   default="demo", help="Input mode")
    p.add_argument("--input", type=str, default=None,
                   help="Path to image or video file")
    p.add_argument("--save",  action="store_true",
                   help="Save output to output/ directory")
    p.add_argument("--no-model", action="store_true",
                   help="Skip SVM model (HSV + contour only)")
    return p.parse_args()


def make_demo_image() -> np.ndarray:
    """
    Generate a synthetic construction-site-like BGR image
    for testing when no real image is available.
    Contains coloured blobs representing helmets/vest.
    """
    canvas = np.full((480, 640, 3), (80, 90, 70), dtype=np.uint8)

    # Background texture
    for _ in range(200):
        x, y = np.random.randint(0, 640), np.random.randint(0, 480)
        cv2.circle(canvas, (x, y), np.random.randint(2, 8),
                   (60+np.random.randint(0,30),)*3, -1)

    # ── Person 1 — wearing yellow helmet ──────────
    # Body (skin)
    cv2.ellipse(canvas, (160, 320), (40, 80), 0, 0, 360, (80, 120, 180), -1)
    # Yellow helmet  (HSV ~28°, high S/V → BGR approx 0,200,255)
    cv2.ellipse(canvas, (160, 210), (45, 35), 0, 180, 360, (0, 200, 255), -1)

    # ── Person 2 — wearing orange safety vest ──────
    cv2.ellipse(canvas, (400, 310), (45, 85), 0, 0, 360, (90, 130, 190), -1)
    # Orange vest  (BGR 0, 128, 255)
    cv2.ellipse(canvas, (400, 330), (40, 55), 0, 0, 360, (0, 128, 255), -1)
    # White helmet
    cv2.ellipse(canvas, (400, 210), (45, 35), 0, 180, 360, (230, 230, 230), -1)

    # ── Person 3 — NO HELMET (violation) ──────────
    # Skin-tone head
    cv2.ellipse(canvas, (560, 200), (30, 35), 0, 0, 360, (90, 140, 200), -1)
    cv2.ellipse(canvas, (560, 310), (38, 75), 0, 0, 360, (90, 130, 185), -1)

    # Add construction site text overlay
    cv2.putText(canvas, "CONSTRUCTION SITE — DEMO", (10, 460),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
    return canvas


def process_image(detector: PPEDetector, path: str, save: bool):
    image = cv2.imread(path)
    if image is None:
        print(f"[ERROR] Cannot read image: {path}")
        return
    annotated, _, stats = detector.detect(image)
    print("[STATS]", stats)

    if save:
        out = os.path.join(OUTPUT_DIR, "result_" + os.path.basename(path))
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        cv2.imwrite(out, annotated)
        print(f"[INFO] Saved → {out}")

    cv2.imshow("PPE Safety Monitor", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def process_video(detector: PPEDetector, path: str, save: bool):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {path}")
        return

    writer = None
    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps    = cap.get(cv2.CAP_PROP_FPS) or 25
        w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out    = os.path.join(OUTPUT_DIR, "result_video.mp4")
        writer = cv2.VideoWriter(out, fourcc, fps, (640, 480))
        print(f"[INFO] Saving output to {out}")

    print("[INFO] Press Q to quit")
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        if frame_count % 2 != 0:   # process every 2nd frame for speed
            continue

        annotated, _, stats = detector.detect(frame)
        if writer:
            writer.write(annotated)
        cv2.imshow("PPE Safety Monitor", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


def process_webcam(detector: PPEDetector):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] No webcam found")
        return
    print("[INFO] Webcam active — Press Q to quit")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        annotated, _, _ = detector.detect(frame)
        cv2.imshow("PPE Safety Monitor — Live", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def run_demo(detector: PPEDetector, save: bool):
    print("[INFO] Running DEMO mode with synthetic image ...")
    demo_img  = make_demo_image()
    annotated, _, stats = detector.detect(demo_img)

    print("\n── Detection Stats ────────────────")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print("────────────────────────────────────")

    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(OUTPUT_DIR, "demo_result.jpg"), annotated)
        print(f"[INFO] Demo result saved to {OUTPUT_DIR}/demo_result.jpg")

    cv2.imshow("PPE Safety Monitor — Demo", annotated)
    print("\n[INFO] Press any key to exit ...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ── Entry point ────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()

    model_path = None if args.no_model else MODEL_PATH
    detector   = PPEDetector(model_path=model_path)

    print(f"\n{'='*50}")
    print("  Construction Site Safety Monitor")
    print(f"  Mode : {args.mode.upper()}")
    print(f"{'='*50}\n")

    if args.mode == "image":
        if not args.input:
            print("[ERROR] --input required for image mode")
        else:
            process_image(detector, args.input, args.save)

    elif args.mode == "video":
        if not args.input:
            print("[ERROR] --input required for video mode")
        else:
            process_video(detector, args.input, args.save)

    elif args.mode == "webcam":
        process_webcam(detector)

    elif args.mode == "demo":
        run_demo(detector, args.save)