
import pandas as pd
import torch

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class DeepfakeImageDataset(Dataset):

    def __init__(
        self,
        csv_file,
        image_size=224,
        augment=False
    ):
        self.data = pd.read_csv(csv_file)

        self.image_size = image_size
        self.label_mapping = {
            "real": 0,
            "fake": 1
        }

        # Image transformations
        if augment:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.1,
                    contrast=0.1
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

        # Validate labels
        invalid_labels = set(self.data["label"]) - set(
            self.label_mapping
        )

        if invalid_labels:
            raise ValueError(
                f"Invalid labels found: {invalid_labels}"
            )

        # Validate image paths
        missing_files = [
            path for path in self.data["image_path"]
            if not Path(path).is_file()
        ]

        if missing_files:
            raise FileNotFoundError(
                f"{len(missing_files)} image files are missing. "
                f"First missing file: {missing_files[0]}"
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = row["image_path"]
        label = self.label_mapping[row["label"]]

        # Load image and ensure RGB format
        with Image.open(image_path) as image:
            image = image.convert("RGB")

        image = self.transform(image)

        label = torch.tensor(label, dtype=torch.long)

        return image, label
