
import pandas as pd

from pathlib import Path
from collections import Counter


DATASET_ROOT = Path(
    "datasets/raw/audio/ASVspoof2019/LA/LA"
)

PROTOCOL_DIR = (
    DATASET_ROOT / "ASVspoof2019_LA_cm_protocols"
)

SPLITS = {
    "train": {
        "protocol": "ASVspoof2019.LA.cm.train.trn.txt",
        "folder": "ASVspoof2019_LA_train"
    },
    "dev": {
        "protocol": "ASVspoof2019.LA.cm.dev.trl.txt",
        "folder": "ASVspoof2019_LA_dev"
    },
    "eval": {
        "protocol": "ASVspoof2019.LA.cm.eval.trl.txt",
        "folder": "ASVspoof2019_LA_eval"
    }
}


def build_audio_manifest():

    records = []
    missing_files = []

    for split, config in SPLITS.items():

        print(f"\nProcessing {split.upper()} partition...")

        protocol_path = PROTOCOL_DIR / config["protocol"]

        audio_dir = (
            DATASET_ROOT /
            config["folder"] /
            "flac"
        )

        if not protocol_path.exists():
            raise FileNotFoundError(
                f"Protocol not found: {protocol_path}"
            )

        if not audio_dir.exists():
            raise FileNotFoundError(
                f"Audio directory not found: {audio_dir}"
            )

        with protocol_path.open("r") as file:

            for line_number, line in enumerate(file, start=1):

                fields = line.strip().split()

                if len(fields) != 5:
                    print(
                        f"Skipping invalid line {line_number}: {line}"
                    )
                    continue

                speaker_id = fields[0]
                utterance_id = fields[1]
                attack_id = fields[3]
                label = fields[4]

                if label not in ["bonafide", "spoof"]:
                    print(f"Unknown label: {label}")
                    continue

                audio_path = audio_dir / f"{utterance_id}.flac"

                if not audio_path.exists():
                    missing_files.append(str(audio_path))
                    continue

                records.append({
                    "audio_path": str(audio_path),
                    "speaker_id": speaker_id,
                    "utterance_id": utterance_id,
                    "attack_id": attack_id,
                    "label": label,
                    "split": split
                })

        print(f"Processed protocol: {protocol_path.name}")

    # Create dataframe
    df = pd.DataFrame(records)

    if df.empty:
        raise RuntimeError("No audio files were matched.")

    # Save manifest
    output_path = Path(
        "datasets/processed/audio_manifest.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(output_path, index=False)

    print("\n========== AUDIO MANIFEST COMPLETE ==========")

    print(f"Total matched files: {len(df)}")
    print(f"Missing audio files: {len(missing_files)}")

    print("\nPartition distribution:")
    print(df["split"].value_counts())

    print("\nLabel distribution:")
    print(
        pd.crosstab(
            df["split"],
            df["label"]
        )
    )

    print("\nAttack distribution:")
    print(df["attack_id"].value_counts())

    print(f"\nManifest saved: {output_path}")

    if missing_files:
        print("\nFirst missing files:")
        for path in missing_files[:10]:
            print(path)

    return df


if __name__ == "__main__":
    build_audio_manifest()
