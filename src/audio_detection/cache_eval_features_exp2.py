
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm

from src.audio_detection.audio_preprocessor_exp2 import (
    preprocess_audio,
    generate_mel_spectrogram
)

MANIFEST_PATH = "datasets/processed/audio_manifest.csv"
CACHE_DIR = Path("datasets/processed/audio_features_exp2")
SPLIT = "eval"


def main():
    df = pd.read_csv(MANIFEST_PATH)
    df = df[df["split"] == SPLIT].reset_index(drop=True)

    print(f"Evaluation recordings: {len(df)}")

    successful = 0
    failed = []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        audio_path = Path(row["audio_path"])
        label = row["label"]
        utterance_id = row["utterance_id"]

        output_dir = CACHE_DIR / SPLIT / label
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / f"{utterance_id}.npy"

        if output_path.exists():
            successful += 1
            continue

        try:
            audio = preprocess_audio(str(audio_path))
            mel = generate_mel_spectrogram(audio)

            if mel.shape != (80, 601):
                raise ValueError(f"Unexpected Mel shape: {mel.shape}")

            np.save(output_path, mel.astype(np.float32))
            successful += 1

        except Exception as error:
            failed.append({
                "utterance_id": utterance_id,
                "error": str(error)
            })

    print("\nSix-second evaluation feature caching completed.")
    print(f"Successful: {successful}")
    print(f"Failed: {len(failed)}")

    if failed:
        print("\nFirst 10 failures:")
        for item in failed[:10]:
            print(item)


if __name__ == "__main__":
    main()
