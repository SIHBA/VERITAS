
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from src.audio_detection.dataset import ASVspoofDataset
from src.audio_detection.model import create_model

DEVICE = torch.device("cpu")
BATCH_SIZE = 64

def collect_scores(split, model):
    dataset = ASVspoofDataset(
        "datasets/processed/audio_manifest.csv",
        split=split,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    labels_all = []
    scores_all = []

    with torch.no_grad():
        for features, labels in loader:
            outputs = model(features.to(DEVICE))
            probabilities = torch.softmax(outputs, dim=1)

            scores_all.extend(
                probabilities[:, 1].cpu().numpy()
            )
            labels_all.extend(labels.numpy())

    return np.array(labels_all), np.array(scores_all)


def main():
    model = create_model().to(DEVICE)

    checkpoint = torch.load(
        "models/audio/best_audio_cnn.pth",
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(checkpoint)
    model.eval()

    results = {}

    for split in ["dev", "eval"]:
        print(f"\nCollecting {split} scores...")
        labels, scores = collect_scores(split, model)

        results[split] = (labels, scores)

        for label, name in [(0, "Bonafide"), (1, "Spoof")]:
            class_scores = scores[labels == label]

            print(
                f"{split} {name}: "
                f"count={len(class_scores)}, "
                f"mean={class_scores.mean():.4f}, "
                f"median={np.median(class_scores):.4f}, "
                f"std={class_scores.std():.4f}"
            )

    # Plot score distributions.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for row, split in enumerate(["dev", "eval"]):
        labels, scores = results[split]

        axes[row, 0].hist(
            scores[labels == 0],
            bins=50,
            range=(0, 1),
            alpha=0.8,
        )
        axes[row, 0].set_title(f"{split.upper()} - Bonafide")
        axes[row, 0].set_xlabel("Predicted spoof probability")
        axes[row, 0].set_ylabel("Recordings")

        axes[row, 1].hist(
            scores[labels == 1],
            bins=50,
            range=(0, 1),
            alpha=0.8,
        )
        axes[row, 1].set_title(f"{split.upper()} - Spoof")
        axes[row, 1].set_xlabel("Predicted spoof probability")
        axes[row, 1].set_ylabel("Recordings")

    plt.tight_layout()

    output_dir = Path("results/plots/audio")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "score_distribution_comparison.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"\nPlot saved: {output_path}")


if __name__ == "__main__":
    main()
