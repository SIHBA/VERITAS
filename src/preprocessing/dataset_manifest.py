
import csv
import re
from pathlib import Path
from collections import defaultdict

import cv2


def build_dataset_manifest(
    faces_dir="datasets/processed/faces",
    output_path="datasets/processed/image_dataset_manifest.csv"
):
    faces_dir = Path(faces_dir)
    output_path = Path(output_path)

    # Map related original video IDs into source groups.
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a, b):
        root_a = find(a)
        root_b = find(b)

        if root_a != root_b:
            parent[root_b] = root_a

    # Read manipulated video names, e.g. 033_097.
    fake_dir = faces_dir / "fake"

    if fake_dir.exists():
        for folder in fake_dir.iterdir():
            if not folder.is_dir():
                continue

            match = re.fullmatch(r"(\d+)_(\d+)", folder.name)

            if match:
                union(match.group(1), match.group(2))

    # Collect all face crops.
    records = []

    for label in ("real", "fake"):
        label_dir = faces_dir / label

        if not label_dir.exists():
            print(f"Warning: Missing directory: {label_dir}")
            continue

        for video_dir in sorted(label_dir.iterdir()):
            if not video_dir.is_dir():
                continue

            video_id = video_dir.name

            for image_path in sorted(video_dir.glob("*.png")):

                # Expected filename:
                # frame_00000_face_001.png
                match = re.fullmatch(
                    r"frame_(\d+)_face_(\d+)",
                    image_path.stem
                )

                if not match:
                    print(f"Skipping unexpected filename: {image_path}")
                    continue

                frame_id = int(match.group(1))
                face_id = int(match.group(2))

                image = cv2.imread(str(image_path))

                if image is None:
                    print(f"Skipping unreadable image: {image_path}")
                    continue

                height, width = image.shape[:2]

                # Original video IDs and manipulated video IDs
                # are grouped using connected source-video pairs.
                if label == "real":
                    source_group = find(video_id)
                else:
                    pair = re.fullmatch(r"(\d+)_(\d+)", video_id)

                    if pair:
                        source_group = find(pair.group(1))
                    else:
                        source_group = find(video_id)

                records.append({
                    "image_path": str(image_path),
                    "label": label,
                    "video_id": video_id,
                    "frame_id": frame_id,
                    "face_id": face_id,
                    "source_group": source_group,
                    "image_width": width,
                    "image_height": height
                })

    # Save manifest.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "image_path",
        "label",
        "video_id",
        "frame_id",
        "face_id",
        "source_group",
        "image_width",
        "image_height"
    ]

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    counts = defaultdict(int)

    for record in records:
        counts[record["label"]] += 1

    print("\n========== DATASET MANIFEST ==========")
    print(f"Total face crops: {len(records)}")
    print(f"Real face crops: {counts['real']}")
    print(f"Fake face crops: {counts['fake']}")
    print(f"Unique source groups: {len(set(r['source_group'] for r in records))}")
    print(f"Manifest saved: {output_path}")

    return records
