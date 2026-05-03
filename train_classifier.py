# train_classifier.py
# ─────────────────────────────────────────────────
# Train an sklearn SVM on cropped PPE ROI patches
# ─────────────────────────────────────────────────

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)

from config import OUTPUT_DIR, MODEL_PATH
from dataset_prep import load_dataset


def train(split_dir: str = None):
    if split_dir is None:
        split_dir = os.path.join(OUTPUT_DIR, "split")

    train_dir = os.path.join(split_dir, "train")
    test_dir  = os.path.join(split_dir, "test")

    if not os.path.exists(train_dir):
        print(f"[ERROR] Training data not found at {train_dir}")
        print("        Run dataset_prep.py first!")
        return

    # ── Load data ──────────────────────────────────
    print("[INFO] Loading training data ...")
    X_train, y_train, class_names = load_dataset(train_dir)
    X_test,  y_test,  _           = load_dataset(test_dir)

    print(f"       Classes   : {class_names}")
    print(f"       Train size: {len(X_train)}")
    print(f"       Test size : {len(X_test)}")

    # ── Pipeline: Scaler + SVM ─────────────────────
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm",    SVC(probability=True, random_state=42)),
    ])

    # ── Hyperparameter grid search ─────────────────
    param_grid = {
        "svm__C":      [0.1, 1, 10, 100],
        "svm__kernel": ["rbf", "linear"],
        "svm__gamma":  ["scale", "auto"],
    }

    print("\n[INFO] Running GridSearchCV (5-fold) ...")
    cv  = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gs  = GridSearchCV(pipeline, param_grid, cv=cv, scoring="accuracy",
                       n_jobs=-1, verbose=1)
    gs.fit(X_train, y_train)

    best_model = gs.best_estimator_
    print(f"\n[INFO] Best params : {gs.best_params_}")
    print(f"       CV accuracy : {gs.best_score_:.4f}")

    # ── Evaluate on test set ───────────────────────
    y_pred = best_model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"\n[RESULT] Test Accuracy: {acc:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=class_names))

    # ── Confusion matrix ───────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title("SVM Confusion Matrix — PPE Classification")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.savefig(cm_path, dpi=150)
    print(f"[INFO] Confusion matrix saved to {cm_path}")
    plt.show()

    # ── Save model ─────────────────────────────────
    model_data = {
        "model":        best_model,
        "class_names":  class_names,
        "best_params":  gs.best_params_,
        "test_accuracy": acc,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model_data, f)
    print(f"[INFO] Model saved to {MODEL_PATH}")
    return best_model, class_names


if __name__ == "__main__":
    train()