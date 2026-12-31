
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path


class ASVspoofDataset(Dataset):

    def __init__(
        self,
        csv_file,
        split="train",
        cache_dir="datasets/processed/audio_features"
    ):

        self.data = pd.read_csv(csv_file)

        self.data = self.data[
            self.data["split"] == split
        ].reset_index(drop=True)

        self.cache_dir = Path(cache_dir)

        self.label_map = {
            "bonafide": 0,
            "spoof": 1
        }

        if self.data.empty:
            raise ValueError(f"No recordings found for split: {split}")

        self.data["feature_path"] = self.data.apply(
            lambda row: str(
                self.cache_dir
                / row["split"]
                / row["label"]
                / f"{row['utterance_id']}.npy"
            ),
            axis=1
        )

        missing = [
            path for path in self.data["feature_path"]
            if not Path(path).exists()
        ]

        if missing:
            raise FileNotFoundError(
                f"{len(missing)} cached features are missing."
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        mel = np.load(row["feature_path"])

        mel_tensor = torch.from_numpy(
            mel.astype(np.float32)
        ).unsqueeze(0)

        label = self.label_map[row["label"]]

        label_tensor = torch.tensor(
            label,
            dtype=torch.long
        )

        return mel_tensor, label_tensor


if __name__ == "__main__":

    manifest_path = "datasets/processed/audio_manifest.csv"

    dataset = ASVspoofDataset(
        manifest_path,
        split="train"
    )

    mel, label = dataset[0]

    print("Cached dataset loader successful!")
    print("Dataset size:", len(dataset))
    print("Mel tensor shape:", mel.shape)
    print("Label:", label.item())
    print("Tensor type:", mel.dtype)
