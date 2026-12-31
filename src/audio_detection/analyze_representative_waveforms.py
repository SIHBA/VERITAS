from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

manifest = pd.read_csv("datasets/processed/audio_manifest.csv")

samples = {
    "Bonafide": "LA_E_5849185",
    "A07 - TTS": "LA_E_8844552",
    "A13 - TTS + VC": "LA_E_5932896",
    "A17 - VC": "LA_E_1837629",
}

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
axes = axes.flatten()

for ax, (name, utterance_id) in zip(axes, samples.items()):
    row = manifest.loc[manifest["utterance_id"] == utterance_id]

    if row.empty:
        raise ValueError(f"Sample not found: {utterance_id}")

    audio_path = Path(row.iloc[0]["audio_path"])
    audio, sr = sf.read(audio_path)

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    duration = len(audio) / sr
    peak = np.max(np.abs(audio))
    rms = np.sqrt(np.mean(audio ** 2))

    print(f"\n{name} ({utterance_id})")
    print(f"  Sample rate: {sr} Hz")
    print(f"  Duration:    {duration:.3f} seconds")
    print(f"  Peak:        {peak:.6f}")
    print(f"  RMS:         {rms:.6f}")
    print(f"  Samples:     {len(audio)}")

    time = np.arange(len(audio)) / sr
    ax.plot(time, audio, linewidth=0.35)
    ax.set_title(name)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.2)

fig.suptitle("ASVspoof 2019 LA - Representative Waveform Comparison")
fig.tight_layout()

output = Path("results/plots/audio/representative_waveform_comparison.png")
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output, dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"\nWaveform comparison saved: {output}")
