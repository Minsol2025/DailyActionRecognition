
from pathlib import Path
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)


ROOT = Path(__file__).resolve().parent.parent

RESULT_DIR = ROOT / "results"

PREDICTION_PATH = RESULT_DIR / "predictions.csv"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# 1. Save confusion matrix
def save_confusion_matrix(y_true, y_pred, class_names):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names)))
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title("Baseline MLP - Confusion Matrix")
    ax.set_xlabel("Predicted Action")
    ax.set_ylabel("True Action")

    plt.tight_layout()

    output_path = RESULT_DIR / "confusion_matrix.png"

    plt.savefig(
        output_path,
        dpi=200
    )

    plt.close()

    print(f"Confusion matrix saved: {output_path}")

    return cm


# 2. Save test accuracy graph
def save_accuracy(y_true, y_pred, class_names):

    overall_accuracy = accuracy_score(
        y_true,
        y_pred
    )

    class_accuracies = []

    for class_id in range(len(class_names)):

        mask = y_true == class_id

        if np.any(mask):

            acc = accuracy_score(
                y_true[mask],
                y_pred[mask]
            )

            class_accuracies.append(acc * 100)

        else:
            raise ValueError(
                f"No test data for {class_names[class_id]}"
            )

    names = ["Overall"] + class_names

    values = [
        overall_accuracy * 100
    ] + class_accuracies

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        names,
        values,
        color=["#245B91"] + ["#79A9D1"] * len(class_names)
    )

    for bar, value in zip(bars, values):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 2,
            f"{value:.1f}%",
            ha="center"
        )

    plt.title("Baseline MLP - Test Accuracy")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 110)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    output_path = RESULT_DIR / "test_accuracy.png"

    plt.savefig(
        output_path,
        dpi=200
    )

    plt.close()

    print(f"Accuracy graph saved: {output_path}")

    return overall_accuracy


# 3. Save classification report
def save_classification_report(
    y_true,
    y_pred,
    class_names
):

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    df = pd.DataFrame(report).transpose()

    output_path = (
        RESULT_DIR / "classification_report.csv"
    )

    df.to_csv(
        output_path,
        encoding="utf-8-sig"
    )

    print("\n===== Classification Report =====")
    print(df.round(4))

    print(f"\nReport saved: {output_path}")


# 4. Main evaluation
def main():

    if not PREDICTION_PATH.exists():

        raise FileNotFoundError(
            "predictions.csv not found. "
            "Run p4_predict.py first."
        )

    with open(
        LABEL_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        labels = json.load(f)

    class_names = [
        name for name, class_id
        in sorted(
            labels.items(),
            key=lambda item: item[1]
        )
    ]

    df = pd.read_csv(PREDICTION_PATH)

    if df.empty:
        raise ValueError("Prediction results are empty.")

    y_true = df["true_id"].to_numpy(
        dtype=np.int64
    )

    y_pred = df["predicted_id"].to_numpy(
        dtype=np.int64
    )

    print("\n===== Model Evaluation =====")

    print(f"Classes: {class_names}")
    print(f"Total test videos: {len(df)}")

    # Confusion matrix
    cm = save_confusion_matrix(
        y_true,
        y_pred,
        class_names
    )

    # Test accuracy
    accuracy = save_accuracy(
        y_true,
        y_pred,
        class_names
    )

    # Precision, recall, F1-score
    save_classification_report(
        y_true,
        y_pred,
        class_names
    )

    print("\n===== Final Test Results =====")

    print("Confusion Matrix:")
    print(cm)

    print(
        f"\nCorrect predictions: "
        f"{np.sum(y_true == y_pred)}"
    )

    print(
        f"Incorrect predictions: "
        f"{np.sum(y_true != y_pred)}"
    )

    print(
        f"Test Accuracy: "
        f"{accuracy * 100:.2f}%"
    )

    print("\n===== Evaluation Complete =====")
    print(f"Results directory: {RESULT_DIR}")


if __name__ == "__main__":
    main()
