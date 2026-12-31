
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    roc_curve,
)

from src.audio_detection.dataset_exp2 import ASVspoofDatasetExp2
from src.audio_detection.model import create_model


DEVICE = torch.device("cpu")
BATCH_SIZE = 64


def main():

    dataset = ASVspoofDatasetExp2(
        "datasets/processed/audio_manifest.csv",
        split="dev",
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = create_model().to(DEVICE)

    state = torch.load(
        "models/audio/best_audio_cnn_exp2.pth",
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state)
    model.eval()

    all_labels = []
    all_scores = []

    print(
        f"Analyzing Experiment 2 development recordings: "
        f"{len(dataset)}"
    )

    with torch.inference_mode():

        for features, labels in loader:

            features = features.to(DEVICE)

            outputs = model(features)
            probabilities = torch.softmax(outputs, dim=1)

            all_scores.extend(
                probabilities[:, 1].cpu().numpy()
            )

            all_labels.extend(labels.numpy())

    y_true = np.array(all_labels)
    y_scores = np.array(all_scores)

    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_scores
    )

    results = []

    for threshold in thresholds:

        if not np.isfinite(threshold):
            continue

        predictions = (
            y_scores >= threshold
        ).astype(int)

        results.append({
            "threshold": float(threshold),

            "accuracy": float(
                accuracy_score(y_true, predictions)
            ),

            "macro_f1": float(
                f1_score(
                    y_true,
                    predictions,
                    average="macro",
                    zero_division=0
                )
            ),

            "balanced_accuracy": float(
                balanced_accuracy_score(
                    y_true,
                    predictions
                )
            ),

            "spoof_precision": float(
                precision_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),

            "spoof_recall": float(
                recall_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),
        })

    best_f1 = max(
        results,
        key=lambda x: x["macro_f1"]
    )

    best_balanced = max(
        results,
        key=lambda x: x["balanced_accuracy"]
    )

    default = min(
        results,
        key=lambda x: abs(x["threshold"] - 0.5)
    )

    report = {
        "experiment": "six_second_audio",
        "dataset": "ASVspoof 2019 LA development split",
        "samples": len(dataset),
        "default_threshold": default,
        "best_macro_f1": best_f1,
        "best_balanced_accuracy": best_balanced,
    }

    output_path = Path(
        "results/metrics/audio/threshold_analysis_exp2.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_text(
        json.dumps(report, indent=4)
    )

    print("\nEXPERIMENT 2 THRESHOLD ANALYSIS")
    print("--------------------------------")

    for name, result in [
        ("Default (0.50)", default),
        ("Best Macro F1", best_f1),
        ("Best Balanced Accuracy", best_balanced),
    ]:

        print(f"\n{name}")

        for key, value in result.items():
            print(f"{key}: {value:.4f}")

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
