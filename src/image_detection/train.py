
import json
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader

from src.image_detection.dataset import DeepfakeImageDataset
from src.image_detection.model import create_model


def train_model(
    epochs=20,
    batch_size=16,
    backbone_lr=0.00001,
    head_lr=0.0001,
    patience=5
):

    device = torch.device("cpu")
    print(f"Training device: {device}")

    # Load datasets
    train_dataset = DeepfakeImageDataset(
        "datasets/splits/train.csv",
        augment=True
    )

    val_dataset = DeepfakeImageDataset(
        "datasets/splits/validation.csv",
        augment=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    # Load pretrained ResNet18
    model = create_model(
        pretrained=True,
        num_classes=2
    ).to(device)

    # Freeze all parameters initially
    for parameter in model.model.parameters():
        parameter.requires_grad = False

    # Unfreeze layer3, layer4 and classification head
    for parameter in model.model.layer3.parameters():
        parameter.requires_grad = True

    for parameter in model.model.layer4.parameters():
        parameter.requires_grad = True

    for parameter in model.model.fc.parameters():
        parameter.requires_grad = True

    # Separate learning rates
    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.model.layer3.parameters(),
                "lr": backbone_lr
            },
            {
                "params": model.model.layer4.parameters(),
                "lr": backbone_lr
            },
            {
                "params": model.model.fc.parameters(),
                "lr": head_lr
            }
        ],
        weight_decay=0.01
    )

    criterion = nn.CrossEntropyLoss()

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    best_val_loss = float("inf")
    best_epoch = 0
    early_stop_counter = 0

    history = []

    checkpoint_dir = Path("models/image")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Training loop
    for epoch in range(epochs):

        model.train()

        # Keep BatchNorm statistics frozen
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            train_correct += (
                predictions == labels
            ).sum().item()

            train_total += labels.size(0)

        train_loss /= train_total
        train_accuracy = train_correct / train_total

        # Validation
        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)

                predictions = outputs.argmax(dim=1)

                val_correct += (
                    predictions == labels
                ).sum().item()

                val_total += labels.size(0)

        val_loss /= val_total
        val_accuracy = val_correct / val_total

        scheduler.step(val_loss)

        epoch_result = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "train_accuracy": round(train_accuracy, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": round(val_accuracy, 4),
            "backbone_lr": optimizer.param_groups[0]["lr"],
            "head_lr": optimizer.param_groups[2]["lr"]
        }

        history.append(epoch_result)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_accuracy:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_accuracy:.4f}"
        )

        # Save best Experiment 2 checkpoint
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch + 1
            early_stop_counter = 0

            torch.save(
                model.state_dict(),
                checkpoint_dir / "best_resnet18_exp2.pth"
            )

            print("Experiment 2 checkpoint saved.")

        else:
            early_stop_counter += 1

        if early_stop_counter >= patience:
            print("Early stopping triggered.")
            break

    # Save separate Experiment 2 history
    history_path = Path(
        "results/metrics/image_training_history_exp2.json"
    )

    history_path.parent.mkdir(parents=True, exist_ok=True)

    with history_path.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    print("\n========== EXPERIMENT 2 COMPLETE ==========")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(
        "Checkpoint: "
        "models/image/best_resnet18_exp2.pth"
    )
    print(f"History: {history_path}")

    return history


if __name__ == "__main__":
    train_model()
