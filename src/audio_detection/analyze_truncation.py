from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

manifest = pd.read_csv("datasets/processed/audio_manifest.csv")

samples = {
    "Bonafide": "LA_E_5849185",
    "A07 - TTS": "LA_E_8844552",
    "A13 - TTS + VC": "LA_E_5932896",
    "A17 - VC": "LA_E_1837629",
}

TARGET_DURATION = 4.0
FRAME_SIZE = 400  # 25 ms at 16 kHz

for name, utterance_id in samples.items():
    row = manifest.loc[manifest["utterance_id"] == utterance_id]

    if row.empty:
        raise ValueError(f"Missing sample: {utterance_id}")

    audio_path = Path(row.iloc[0]["audio_path"])
    audio, sr = sf.read(audio_path)

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    cutoff = min(int(TARGET_DURATION * sr), len(audio))

    retained = audio[:cutoff]
    discarded = audio[cutoff:]

    def frame_rms(signal):
        usable = len(signal) // FRAME_SIZE * FRAME_SIZE
        if usable == 0:
            return np.array([])

        frames = signal[:usable].reshape(-1, FRAME_SIZE)
        return np.sqrt(np.mean(frames ** 2, axis=1))

    retained_rms = frame_rms(retained)
    discarded_rms = frame_rms(discarded)

    print(f"\n{name} ({utterance_id})")
    print(f"Original duration: {len(audio) / sr:.3f}s")
    print(f"Retained duration: {len(retained) / sr:.3f}s")
    print(f"Discarded duration: {len(discarded) / sr:.3f}s")

    print(
        "Retained mean frame RMS:",
        f"{np.mean(retained_rms):.6f}" if len(retained_rms) else "N/A"
    )
    print(
        "Discarded mean frame RMS:",
        f"{np.mean(discarded_rms):.6f}" if len(discarded_rms) else "N/A"
    )

    if len(discarded_rms):
        print(
            "Discarded frames below RMS 0.01:",
            f"{np.mean(discarded_rms < 0.01) * 100:.2f}%"
        )

print("\nTruncation analysis completed.")
