import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from audio_preprocessor_exp2 import (
    preprocess_audio,
    generate_mel_spectrogram
)

MANIFEST = "datasets/processed/audio_manifest.csv"
OUTPUT_DIR = Path("datasets/processed/audio_features_exp2")

df = pd.read_csv(MANIFEST)
df = df[df["split"].isin(["train", "dev"])]

successful = 0
failed = 0

for row in tqdm(df.itertuples(), total=len(df)):

    try:
        audio = preprocess_audio(row.audio_path)
        mel = generate_mel_spectrogram(audio)

        output_path = (
            OUTPUT_DIR
            / row.split
            / row.label
            / f"{row.utterance_id}.npy"
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        np.save(output_path, mel)
        successful += 1

    except Exception as error:
        failed += 1
        print(f"\nFailed: {row.utterance_id}: {error}")

print("\nExperiment 2 feature caching completed!")
print("Successful:", successful)
print("Failed:", failed)
print("Output:", OUTPUT_DIR)
