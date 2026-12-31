
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from src.audio_detection.model import create_model

SAMPLES = [
    ("Bonafide", "LA_E_5849185", "bonafide"),
    ("A07 - TTS", "LA_E_8844552", "spoof"),
    ("A13 - TTS + VC", "LA_E_5932896", "spoof"),
    ("A17 - VC", "LA_E_1837629", "spoof"),
]

def main():
    model = create_model()
    checkpoint = torch.load(
        "models/audio/best_audio_cnn.pth",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(checkpoint)
    model.eval()

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    axes = axes.flatten()

    for ax, (name, utterance_id, label) in zip(axes, SAMPLES):
        feature_path = (
            Path("datasets/processed/audio_features")
            / "eval"
            / label
            / f"{utterance_id}.npy"
        )

        if not feature_path.exists():
            raise FileNotFoundError(feature_path)

        mel = np.load(feature_path).astype(np.float32)

        with torch.no_grad():
            tensor = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0)
            probabilities = torch.softmax(model(tensor), dim=1)
            spoof_score = probabilities[0, 1].item()

        image = ax.imshow(
            mel,
            origin="lower",
            aspect="auto",
            cmap="magma",
            vmin=-80,
            vmax=0,
        )

        ax.set_title(
            f"{name}\nSpoof probability: {spoof_score:.4f}"
        )
        ax.set_xlabel("Time frames")
        ax.set_ylabel("Mel frequency bins")

    fig.colorbar(
        image,
        ax=axes.tolist(),
        label="Normalized Mel power (dB)",
        shrink=0.85,
    )

    fig.suptitle(
        "ASVspoof 2019 LA - Representative Audio Comparison",
        fontsize=14,
    )

    plt.tight_layout()

    output_dir = Path("results/plots/audio")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "representative_mel_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Spectrogram comparison saved: {output_path}")

if __name__ == "__main__":
    main()
