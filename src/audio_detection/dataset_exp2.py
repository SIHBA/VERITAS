import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import Dataset


class ASVspoofDatasetExp2(Dataset):

    def __init__(
        self,
        csv_file,
        split="train",
        cache_dir="datasets/processed/audio_features_exp2"
    ):

        self.df = pd.read_csv(csv_file)
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)

        self.cache_dir = Path(cache_dir)

        self.label_map = {
            "bonafide": 0,
            "spoof": 1
        }

        missing = []

        for row in self.df.itertuples():
            feature_path = (
                self.cache_dir
                / split
                / row.label
                / f"{row.utterance_id}.npy"
            )

            if not feature_path.exists():
                missing.append(str(feature_path))

        if missing:
            raise FileNotFoundError(
                f"{len(missing)} feature files missing. "
                f"First missing file: {missing[0]}"
            )

        print(f"Experiment 2 {split} dataset loaded")
        print(f"Total samples: {len(self.df)}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        feature_path = (
            self.cache_dir
            / row["split"]
            / row["label"]
            / f"{row['utterance_id']}.npy"
        )

        mel = np.load(feature_path).astype(np.float32)

        mel_tensor = torch.from_numpy(mel).unsqueeze(0)

        label = self.label_map[row["label"]]

        return mel_tensor, torch.tensor(label, dtype=torch.long)