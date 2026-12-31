
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import recall_score, f1_score

from src.audio_detection.dataset_exp2 import ASVspoofDatasetExp2
from src.audio_detection.model import create_model


DEVICE = torch.device("cpu")
BATCH_SIZE = 64

MANIFEST_PATH = "datasets/processed/audio_manifest.csv"
CHECKPOINT_PATH = "models/audio/best_audio_cnn_exp2.pth"
OUTPUT_PATH = "results/metrics/audio/attack_wise_evaluation_exp2.csv"

THRESHOLDS = [0.50, 0.091]


def main():

    manifest = pd.read_csv(MANIFEST_PATH)

    eval_df = manifest[
        manifest["split"] == "eval"
    ].reset_index(drop=True)

    spoof_df = eval_df[
        eval_df["label"] == "spoof"
    ].copy()

    dataset = ASVspoofDatasetExp2(
        MANIFEST_PATH,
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
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(checkpoint)
    model.eval()

    all_scores = []

    print("Generating six-second evaluation predictions...")

    with torch.inference_mode():

        for features, _ in loader:

            outputs = model(features.to(DEVICE))
            probabilities = torch.softmax(outputs, dim=1)

            all_scores.extend(
                probabilities[:, 1].cpu().numpy()
            )

    all_scores = np.array(all_scores)

    if len(eval_df) != len(all_scores):
        raise ValueError(
            "Prediction and manifest lengths do not match."
        )

    eval_df["spoof_score"] = all_scores

    spoof_df = eval_df[
        eval_df["label"] == "spoof"
    ].copy()

    reports = []

    for attack_id, group in spoof_df.groupby("attack_id"):

        y_true = np.ones(len(group), dtype=int)
        scores = group["spoof_score"].to_numpy()

        for threshold in THRESHOLDS:

            predictions = (scores >= threshold).astype(int)

            reports.append({
                "experiment": "six_second",
                "attack_id": attack_id,
                "threshold": threshold,
                "samples": len(group),
                "mean_spoof_score": float(scores.mean()),
                "median_spoof_score": float(np.median(scores)),
                "spoof_recall": recall_score(
                    y_true,
                    predictions,
                    zero_division=0
                ),
                "spoof_f1": f1_score(
                    y_true,
                    predictions,
                    zero_division=0
                ),
                "missed_spoof": int(
                    np.sum(predictions == 0)
                ),
            })

    report = pd.DataFrame(reports)

    report.to_csv(OUTPUT_PATH, index=False)

    print("\nEXPERIMENT 2 ATTACK-WISE EVALUATION")
    print("----------------------------------")

    for threshold in THRESHOLDS:

        print(f"\nThreshold: {threshold}")

        print(
            report[report["threshold"] == threshold]
            .round(4)
            .to_string(index=False)
        )

    print(f"\nSaved report: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
