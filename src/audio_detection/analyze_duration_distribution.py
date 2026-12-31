import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

manifest = pd.read_csv("datasets/processed/audio_manifest.csv")

durations = []

for row in tqdm(manifest.itertuples(), total=len(manifest)):
    try:
        info = sf.info(row.audio_path)
        duration = info.frames / info.samplerate

        durations.append({
            "utterance_id": row.utterance_id,
            "label": row.label,
            "split": row.split,
            "duration": duration
        })
    except Exception as error:
        print(f"Failed: {row.audio_path} - {error}")

df = pd.DataFrame(durations)

print("\nOVERALL DURATION DISTRIBUTION")
print(df["duration"].describe(percentiles=[
    0.25, 0.50, 0.75, 0.90, 0.95, 0.99
]))

print("\nDURATION BY LABEL")
print(df.groupby("label")["duration"].describe())

print("\nDURATION BY SPLIT")
print(df.groupby("split")["duration"].describe())

print("\nRECORDINGS LONGER THAN 4 SECONDS")
print(f"{(df.duration > 4).sum()} ({(df.duration > 4).mean()*100:.2f}%)")

print("\nRECORDINGS LONGER THAN 5 SECONDS")
print(f"{(df.duration > 5).sum()} ({(df.duration > 5).mean()*100:.2f}%)")

print("\nRECORDINGS LONGER THAN 6 SECONDS")
print(f"{(df.duration > 6).sum()} ({(df.duration > 6).mean()*100:.2f}%)")

output = "results/metrics/audio/duration_distribution.csv"
df.to_csv(output, index=False)

print(f"\nSaved: {output}")
