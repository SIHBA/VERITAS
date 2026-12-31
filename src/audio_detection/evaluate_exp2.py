
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

from scipy.optimize import brentq
from scipy.interpolate import interp1d

from src.audio_detection.dataset_exp2 import ASVspoofDatasetExp2
from src.audio_detection.model import create_model


MANIFEST_PATH = "datasets/processed/audio_manifest.csv"
CHECKPOINT_PATH = "models/audio/best_audio_cnn_exp2.pth"

METRICS_DIR = Path("results/metrics/audio")
PLOTS_DIR = Path("results/plots/audio")

METRICS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def calculate_eer(labels, scores):

    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr

    eer = brentq(
        lambda x: 1. - x - interp1d(fpr, tpr)(x),
        0.,
        1.
    )

    return float(eer)


def evaluate():

    device = torch.device("cpu")

    dataset = ASVspoofDatasetExp2(
        MANIFEST_PATH,
        split="eval"
    )

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    model = create_model().to(device)

    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    predictions = []
    actual_labels = []
    spoof_scores = []

    print("Starting Experiment 2 evaluation...")
    print("Evaluation recordings:", len(dataset))

    with torch.inference_mode():

        for inputs, labels in loader:

            inputs = inputs.to(device)

            outputs = model(inputs)

            probabilities = torch.softmax(outputs, dim=1)

            predicted = outputs.argmax(dim=1)

            predictions.extend(predicted.cpu().numpy())
            actual_labels.extend(labels.numpy())

            spoof_scores.extend(
                probabilities[:, 1].cpu().numpy()
            )

    predictions = np.array(predictions)
    actual_labels = np.array(actual_labels)
    spoof_scores = np.array(spoof_scores)

    accuracy = accuracy_score(actual_labels, predictions)

    precision = precision_score(
        actual_labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        actual_labels,
        predictions,
        zero_division=0
    )

    macro_f1 = f1_score(
        actual_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    auc = roc_auc_score(actual_labels, spoof_scores)
    eer = calculate_eer(actual_labels, spoof_scores)

    cm = confusion_matrix(actual_labels, predictions)

    report = classification_report(
        actual_labels,
        predictions,
        target_names=["Bonafide", "Spoof"],
        zero_division=0
    )

    metrics = {
        "experiment": "six_second_audio",
        "threshold": 0.5,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "macro_f1": float(macro_f1),
        "roc_auc": float(auc),
        "eer": float(eer),
        "confusion_matrix": cm.tolist(),
        "evaluation_samples": len(dataset)
    }

    print("\nAUDIO EXPERIMENT 2 EVALUATION RESULTS")
    print("------------------------------------")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Macro F1:  {macro_f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")
    print(f"EER:       {eer:.4f}")

    print("\nClassification Report:")
    print(report)

    print("Confusion Matrix:")
    print(cm)

    with open(
        METRICS_DIR / "audio_test_metrics_exp2.json",
        "w"
    ) as file:
        json.dump(metrics, file, indent=4)

    # Confusion matrix
    plt.figure(figsize=(7, 5))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Audio Detection Confusion Matrix - Experiment 2")
    plt.colorbar()

    plt.xticks([0, 1], ["Bonafide", "Spoof"])
    plt.yticks([0, 1], ["Bonafide", "Spoof"])

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    for i in range(2):
        for j in range(2):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center"
            )

    plt.tight_layout()
    plt.savefig(
        PLOTS_DIR / "audio_confusion_matrix_exp2.png",
        dpi=300
    )
    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(actual_labels, spoof_scores)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Audio Detection ROC Curve - Experiment 2")
    plt.legend()

    plt.tight_layout()
    plt.savefig(
        PLOTS_DIR / "audio_roc_curve_exp2.png",
        dpi=300
    )
    plt.close()

    print("\nExperiment 2 evaluation completed!")
    print("Metrics saved:", METRICS_DIR)
    print("Plots saved:", PLOTS_DIR)


if __name__ == "__main__":
    evaluate()
