
import json
import torch
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from src.image_detection.dataset import DeepfakeImageDataset
from src.image_detection.model import create_model


def evaluate_model(batch_size=16):

    device = torch.device("cpu")

    # Load test dataset (no augmentation)
    test_dataset = DeepfakeImageDataset(
        csv_file="datasets/splits/test.csv",
        augment=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    # Load trained model
    model = create_model(pretrained=False, num_classes=2)

    checkpoint = torch.load(
        "models/image/best_resnet18.pth",
        map_location=device
    )

    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():
        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)

            predictions = torch.argmax(probabilities, dim=1)

            all_labels.extend(labels.numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities[:, 1].cpu().numpy())

    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_predictions)
    precision = precision_score(
        all_labels, all_predictions, zero_division=0
    )
    recall = recall_score(
        all_labels, all_predictions, zero_division=0
    )
    f1 = f1_score(
        all_labels, all_predictions, zero_division=0
    )
    auc = roc_auc_score(all_labels, all_probabilities)

    print("\n========== IMAGE MODEL TEST RESULTS ==========")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            all_labels,
            all_predictions,
            target_names=["Real", "Fake"],
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)

    Path("results/plots").mkdir(parents=True, exist_ok=True)
    Path("results/metrics").mkdir(parents=True, exist_ok=True)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Real", "Fake"]
    )

    display.plot(cmap="Blues")
    plt.title("Image Deepfake Detection - Confusion Matrix")
    plt.tight_layout()
    plt.savefig("results/plots/image_confusion_matrix.png")
    plt.close()

    # Save metrics
    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(auc),
        "confusion_matrix": cm.tolist()
    }

    with open(
        "results/metrics/image_test_metrics.json",
        "w"
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\nResults saved:")
    print("results/metrics/image_test_metrics.json")
    print("results/plots/image_confusion_matrix.png")


if __name__ == "__main__":
    evaluate_model()
