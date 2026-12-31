
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from src.audio_detection.dataset import ASVspoofDataset
from src.audio_detection.model import create_model

DEVICE = torch.device("cpu")
BATCH_SIZE = 64

def main():
    manifest = pd.read_csv("datasets/processed/audio_manifest.csv")

    eval_df = manifest[
        (manifest["split"] == "eval") &
        (manifest["label"] == "spoof")
    ].reset_index(drop=True)

    dataset = ASVspoofDataset(
        "datasets/processed/audio_manifest.csv",
        split="eval",
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = create_model().to(DEVICE)

    checkpoint = torch.load(
        "models/audio/best_audio_cnn.pth",
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(checkpoint)
    model.eval()

    all_scores = []

    print("Generating evaluation predictions...")

    with torch.no_grad():
        for features, _ in loader:
            outputs = model(features.to(DEVICE))
            probabilities = torch.softmax(outputs, dim=1)
            all_scores.extend(probabilities[:, 1].cpu().numpy())

    all_scores = np.array(all_scores)

    # Dataset order matches the evaluation manifest order.
    full_eval = manifest[
        manifest["split"] == "eval"
    ].reset_index(drop=True)

    if len(full_eval) != len(all_scores):
        raise ValueError("Prediction and manifest lengths do not match.")

    full_eval["spoof_score"] = all_scores

    # Keep only spoof recordings.
    spoof_df = full_eval[
        full_eval["label"] == "spoof"
    ].copy()

    reports = []

    for attack_id, group in spoof_df.groupby("attack_id"):
        y_true = np.ones(len(group), dtype=int)
        scores = group["spoof_score"].to_numpy()

        for threshold in [0.50, 0.091]:
            predictions = (scores >= threshold).astype(int)

            reports.append({
                "attack_id": attack_id,
                "threshold": threshold,
                "samples": len(group),
                "mean_spoof_score": scores.mean(),
                "median_spoof_score": np.median(scores),
                "spoof_recall": recall_score(
                    y_true, predictions, zero_division=0
                ),
                "spoof_precision": precision_score(
                    y_true, predictions, zero_division=0
                ),
                "spoof_f1": f1_score(
                    y_true, predictions, zero_division=0
                ),
            })

    report = pd.DataFrame(reports)

    output_path = "results/metrics/audio/attack_wise_evaluation.csv"
    report.to_csv(output_path, index=False)

    print("\nATTACK-WISE EVALUATION")
    print("----------------------")

    for threshold in [0.50, 0.091]:
        print(f"\nThreshold: {threshold}")
        print(
            report[report["threshold"] == threshold]
            .round(4)
            .to_string(index=False)
        )

    print(f"\nSaved report: {output_path}")


if __name__ == "__main__":
    main()
