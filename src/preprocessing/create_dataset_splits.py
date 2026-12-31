
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def create_dataset_splits(
    manifest_path="datasets/processed/image_dataset_manifest.csv",
    output_dir="datasets/splits",
    random_state=42
):
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path)

    required_columns = {
        "image_path", "label", "video_id", "source_group"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df[list(required_columns)].isnull().any().any():
        raise ValueError("Missing values found in required columns.")

    if not set(df["label"].unique()).issubset({"real", "fake"}):
        raise ValueError("Unexpected labels found.")

    # First split: 70% train, 30% temporary holdout.
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=random_state
    )

    train_idx, holdout_idx = next(
        first_split.split(df, groups=df["source_group"])
    )

    train_df = df.iloc[train_idx].copy()
    holdout_df = df.iloc[holdout_idx].copy()

    # Second split: divide holdout into validation and test.
    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=random_state
    )

    val_idx, test_idx = next(
        second_split.split(
            holdout_df,
            groups=holdout_df["source_group"]
        )
    )

    val_df = holdout_df.iloc[val_idx].copy()
    test_df = holdout_df.iloc[test_idx].copy()

    splits = {
        "train": train_df,
        "validation": val_df,
        "test": test_df
    }

    # Verify source-group isolation.
    group_sets = {
        name: set(split["source_group"])
        for name, split in splits.items()
    }

    assert group_sets["train"].isdisjoint(group_sets["validation"])
    assert group_sets["train"].isdisjoint(group_sets["test"])
    assert group_sets["validation"].isdisjoint(group_sets["test"])

    # Save split CSV files.
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "random_state": random_state,
        "total_samples": len(df),
        "total_source_groups": int(df["source_group"].nunique()),
        "group_leakage": False,
        "splits": {}
    }

    for name, split in splits.items():

        split_path = output_dir / f"{name}.csv"
        split.to_csv(split_path, index=False)

        summary["splits"][name] = {
            "samples": len(split),
            "source_groups": int(split["source_group"].nunique()),
            "real": int((split["label"] == "real").sum()),
            "fake": int((split["label"] == "fake").sum()),
            "percentage": round(len(split) / len(df) * 100, 2)
        }

    # Save summary.
    summary_path = output_dir / "split_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n========== DATASET SPLIT SUMMARY ==========")
    print(json.dumps(summary, indent=4))
    print("\nSource-group leakage check: PASSED")
    print(f"Files saved in: {output_dir}")

    return summary
