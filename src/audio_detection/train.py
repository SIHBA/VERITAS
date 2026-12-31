
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from src.audio_detection.dataset import ASVspoofDataset
from src.audio_detection.model import create_model


MANIFEST_PATH = "datasets/processed/audio_manifest.csv"

MODEL_DIR = Path("models/audio")
METRICS_DIR = Path("results/metrics/audio")

CHECKPOINT_PATH = MODEL_DIR / "audio_training_checkpoint.pth"
BEST_MODEL_PATH = MODEL_DIR / "best_audio_cnn.pth"
HISTORY_PATH = METRICS_DIR / "audio_training_history.json"

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.0005
PATIENCE = 3

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model(model, loader, criterion, device):

    model.eval()

    total_loss = 0
    predictions = []
    actual_labels = []

    with torch.no_grad():

        for inputs, labels in loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predicted = outputs.argmax(dim=1)

            predictions.extend(predicted.cpu().numpy())
            actual_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(actual_labels, predictions)

    macro_f1 = f1_score(
        actual_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    return avg_loss, accuracy, macro_f1


def train_model():

    device = torch.device("cpu")
    print("Using device:", device)

    train_dataset = ASVspoofDataset(
        MANIFEST_PATH,
        split="train"
    )

    val_dataset = ASVspoofDataset(
        MANIFEST_PATH,
        split="dev"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    train_labels = train_dataset.data["label"].map(
        train_dataset.label_map
    ).values

    class_counts = np.bincount(train_labels, minlength=2)

    class_weights = len(train_labels) / (
        2.0 * class_counts
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device
    )

    print("Training class counts:", class_counts.tolist())
    print("Class weights:", class_weights.tolist())

    model = create_model().to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=1
    )

    history = []
    start_epoch = 0
    best_val_loss = float("inf")
    early_stop_counter = 0

    # Resume interrupted training if a checkpoint exists
    if CHECKPOINT_PATH.exists():

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=device,
            weights_only=True
        )

        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])

        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint["best_val_loss"]
        early_stop_counter = checkpoint["early_stop_counter"]
        history = checkpoint["history"]

        print("Resuming training from epoch:", start_epoch + 1)

    else:
        print("Starting fresh training.")

    for epoch in range(start_epoch, EPOCHS):

        epoch_start = time.time()

        model.train()

        running_loss = 0
        predictions = []
        actual_labels = []

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS}"
        )

        for inputs, labels in progress:

            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)

            predicted = outputs.argmax(dim=1)

            predictions.extend(predicted.detach().cpu().numpy())
            actual_labels.extend(labels.cpu().numpy())

            progress.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / len(train_dataset)

        train_accuracy = accuracy_score(
            actual_labels,
            predictions
        )

        train_f1 = f1_score(
            actual_labels,
            predictions,
            average="macro",
            zero_division=0
        )

        val_loss, val_accuracy, val_f1 = evaluate_model(
            model,
            val_loader,
            criterion,
            device
        )

        scheduler.step(val_loss)

        epoch_duration = time.time() - epoch_start

        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_accuracy:.4f}")
        print(f"Train Macro F1: {train_f1:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.4f}")
        print(f"Validation Macro F1: {val_f1:.4f}")
        print(f"Epoch duration: {epoch_duration / 60:.2f} minutes")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_f1,
            "duration_seconds": epoch_duration
        })

        improved = val_loss < best_val_loss

        if improved:

            best_val_loss = val_loss
            early_stop_counter = 0

            torch.save(
                model.state_dict(),
                BEST_MODEL_PATH
            )

            print("Best model saved.")

        else:

            early_stop_counter += 1

            print(
                f"Early stopping counter: "
                f"{early_stop_counter}/{PATIENCE}"
            )

        # Save resumable checkpoint after every epoch
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "early_stop_counter": early_stop_counter,
            "history": history
        }, CHECKPOINT_PATH)

        with open(HISTORY_PATH, "w") as file:
            json.dump(history, file, indent=4)

        if early_stop_counter >= PATIENCE:
            print("Early stopping triggered.")
            break

    print("\nAudio training completed!")
    print("Best validation loss:", round(best_val_loss, 4))
    print("Best model:", BEST_MODEL_PATH)
    print("Training history:", HISTORY_PATH)
    print("Recovery checkpoint:", CHECKPOINT_PATH)


if __name__ == "__main__":
    train_model()
