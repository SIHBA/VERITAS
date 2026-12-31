
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from src.image_detection.dataset import DeepfakeImageDataset
from src.image_detection.model import create_model


def evaluate_checkpoint(checkpoint_path, loader):

    device = torch.device("cpu")

    model = create_model(
        pretrained=False,
        num_classes=2
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    actual = []
    predicted = []

    with torch.no_grad():
        for images, labels in loader:

            outputs = model(images.to(device))
            predictions = outputs.argmax(dim=1)

            actual.extend(labels.numpy())
            predicted.extend(predictions.cpu().numpy())

    return (
        accuracy_score(actual, predicted),
        f1_score(actual, predicted, zero_division=0)
    )


def main():

    dataset = DeepfakeImageDataset(
        "datasets/splits/validation.csv",
        augment=False
    )

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    experiments = {
        "Experiment 1": "models/image/best_resnet18.pth",
        "Experiment 2": "models/image/best_resnet18_exp2.pth"
    }

    print("\n========== EXPERIMENT COMPARISON ==========")

    for name, path in experiments.items():

        accuracy, f1 = evaluate_checkpoint(path, loader)

        print(f"\n{name}")
        print(f"Validation Accuracy: {accuracy:.4f}")
        print(f"Validation F1-score: {f1:.4f}")


if __name__ == "__main__":
    main()
