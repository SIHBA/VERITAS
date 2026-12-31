
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.audio_detection.audio_preprocessor import (
    preprocess_audio,
    generate_mel_spectrogram,
)

MANIFEST_PATH = "datasets/processed/audio_manifest.csv"
OUTPUT_DIR = Path("datasets/processed/audio_features")

def main():
    df = pd.read_csv(MANIFEST_PATH)
    df = df[df["split"] == "eval"].reset_index(drop=True)

    print(f"Evaluation recordings: {len(df)}")

    successful = 0
    failed = 0

    for row in tqdm(df.itertuples(index=False), total=len(df)):
        try:
            output_path = (
                OUTPUT_DIR
                / "eval"
                / row.label
                / f"{row.utterance_id}.npy"
            )

            if output_path.exists():
                successful += 1
                continue

            output_path.parent.mkdir(parents=True, exist_ok=True)

            audio = preprocess_audio(row.audio_path)
            mel = generate_mel_spectrogram(audio)

            np.save(output_path, mel.astype(np.float32))
            successful += 1

        except Exception as error:
            failed += 1
            print(f"\nFailed: {row.audio_path} | {error}")

    print("\nEvaluation feature caching completed!")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

if __name__ == "__main__":
    main()
