
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.audio_detection.audio_preprocessor import (
    preprocess_audio,
    generate_mel_spectrogram
)


MANIFEST_PATH = "datasets/processed/audio_manifest.csv"
OUTPUT_DIR = Path("datasets/processed/audio_features")


def cache_features():

    df = pd.read_csv(MANIFEST_PATH)

    # Cache only training and development data for now
    df = df[df["split"].isin(["train", "dev"])].reset_index(drop=True)

    print("Recordings to process:", len(df))

    successful = 0
    failed = 0

    for _, row in tqdm(df.iterrows(), total=len(df)):

        audio_path = Path(row["audio_path"])

        output_folder = OUTPUT_DIR / row["split"] / row["label"]
        output_folder.mkdir(parents=True, exist_ok=True)

        output_path = output_folder / f"{row['utterance_id']}.npy"

        # Skip features that have already been cached
        if output_path.exists():
            successful += 1
            continue

        try:
            audio = preprocess_audio(str(audio_path))
            mel = generate_mel_spectrogram(audio)

            np.save(output_path, mel)
            successful += 1

        except Exception as error:
            failed += 1
            print(f"\nFailed: {audio_path}")
            print("Reason:", error)

    print("\nFeature caching completed!")
    print("Successful:", successful)
    print("Failed:", failed)
    print("Cache directory:", OUTPUT_DIR)


if __name__ == "__main__":
    cache_features()
