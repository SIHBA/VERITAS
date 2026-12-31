import json
import csv
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from src.video_detection.inference import VideoDeepfakeDetector


PROJECT_ROOT = Path(".")
TEST_SPLIT = PROJECT_ROOT / "datasets/splits/test.csv"

ORIGINAL_DIR = (
    PROJECT_ROOT
    / "datasets/raw/faceforensics/original_sequences/youtube/c23/videos"
)

FAKE_DIR = (
    PROJECT_ROOT
    / "datasets/raw/faceforensics/manipulated_sequences/Deepfakes/c23/videos"
)

REPORT_DIR = PROJECT_ROOT / "results/reports"
METRICS_DIR = PROJECT_ROOT / "results/metrics"
PLOTS_DIR = PROJECT_ROOT / "results/plots"

for directory in (REPORT_DIR, METRICS_DIR, PLOTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def main():
    test_df = pd.read_csv(TEST_SPLIT)

    video_labels = (
        test_df.groupby("video_id")
        .agg(
            label=("label", "first"),
            label_count=("label", "nunique"),
            source_group=("source_group", "first"),
        )
        .reset_index()
    )

    if (video_labels["label_count"] != 1).any():
        raise ValueError("Conflicting labels found for a video.")

    detector = VideoDeepfakeDetector()

    results = []

    print(f"Starting video evaluation: {len(video_labels)} videos")
    print("Frame interval: 1 second")
    print("-" * 60)

    for index, row in video_labels.iterrows():
        video_id = str(row["video_id"])
        actual = str(row["label"])
        folder = ORIGINAL_DIR if actual == "real" else FAKE_DIR
        video_path = folder / f"{video_id}.mp4"

        print(
            f"\n[{index + 1}/{len(video_labels)}] "
            f"Processing {video_id}.mp4 ({actual})",
            flush=True,
        )

        record = {
            "video_id": video_id,
            "source_group": str(row["source_group"]),
            "actual": actual,
            "predicted": None,
            "average_fake_probability": None,
            "frames_analysed": 0,
            "faces_analysed": 0,
            "status": "pending",
            "error": None,
        }

        try:
            if not video_path.is_file():
                raise FileNotFoundError(str(video_path))

            prediction = detector.predict(
                video_path,
                frame_interval=1,
            )

            if prediction.get("status") != "success":
                raise RuntimeError("Video inference returned an unsuccessful status.")

            stats = prediction["video_statistics"]

            record.update({
                "predicted": prediction["video_prediction"],
                "average_fake_probability": stats.get(
                    "average_fake_probability"
                ),
                "frames_analysed": stats["frames_analysed"],
                "faces_analysed": stats["total_faces_analysed"],
                "status": "success",
            })

            print(
                f"Actual: {actual} | "
                f"Predicted: {record['predicted']} | "
                f"Fake probability: {record['average_fake_probability']}",
                flush=True,
            )

        except Exception as error:
            record["status"] = "error"
            record["error"] = str(error)
            print(f"ERROR: {error}", flush=True)

        results.append(record)

        # Preserve progress in case a later video fails.
        progress_path = REPORT_DIR / "video_evaluation_progress.json"
        progress_path.write_text(
            json.dumps(results, indent=4),
            encoding="utf-8",
        )

    successful = [
        item for item in results
        if item["status"] == "success"
        and item["predicted"] in ("real", "fake")
    ]

    if not successful:
        raise RuntimeError("No videos were successfully evaluated.")

    y_true = [item["actual"] for item in successful]
    y_pred = [item["predicted"] for item in successful]

    metrics = {
        "evaluation": "FaceForensics++ held-out video-level test",
        "model": "DeepfakeResNet18",
        "method": "Face-crop inference with frame-level majority voting",
        "frame_interval_seconds": 1,
        "total_videos": len(results),
        "successful_videos": len(successful),
        "failed_videos": len(results) - len(successful),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_fake": precision_score(
            y_true, y_pred, pos_label="fake", zero_division=0
        ),
        "recall_fake": recall_score(
            y_true, y_pred, pos_label="fake", zero_division=0
        ),
        "f1_fake": f1_score(
            y_true, y_pred, pos_label="fake", zero_division=0
        ),
        "macro_f1": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "confusion_matrix_labels": ["real", "fake"],
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=["real", "fake"]
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=["real", "fake"],
            output_dict=True,
            zero_division=0,
        ),
        "roc_auc": None,
        "roc_auc_note": (
            "Computed from average face-level fake probabilities, "
            "not majority-vote predictions."
        ),
        "limitations": [
            "Evaluation uses the existing held-out image test source groups.",
            "Video predictions use sampled frames and majority voting.",
            "Temporal statistics are not produced by a learned temporal model.",
            "The evaluation set contains only 16 videos from four source groups.",
            "Two videos were previously used for smoke testing.",
            "Results should not be interpreted as universal deepfake detection accuracy.",
        ],
    }

    # ROC-AUC requires both classes and valid continuous scores.
    scored = [
        item for item in successful
        if isinstance(item["average_fake_probability"], (int, float))
    ]

    if (
        len({item["actual"] for item in scored}) == 2
        and len(scored) == len(successful)
    ):
        metrics["roc_auc"] = roc_auc_score(
            [1 if item["actual"] == "fake" else 0 for item in scored],
            [item["average_fake_probability"] for item in scored],
        )

    metrics_path = METRICS_DIR / "video_test_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8",
    )

    csv_path = REPORT_DIR / "video_test_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    matrix = confusion_matrix(
        y_true, y_pred, labels=["real", "fake"]
    )

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Real", "Fake"],
        yticklabels=["Real", "Fake"],
        xlabel="Predicted label",
        ylabel="Actual label",
        title="Video Detection Confusion Matrix",
    )

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center")

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "video_confusion_matrix.png", dpi=200)
    plt.close(fig)

    print("\n" + "=" * 60)
    print("VIDEO EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Successful: {len(successful)}/{len(results)}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision (fake): {metrics['precision_fake']:.4f}")
    print(f"Recall (fake): {metrics['recall_fake']:.4f}")
    print(f"F1 (fake): {metrics['f1_fake']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"ROC-AUC: {metrics['roc_auc']}")
    print(f"Metrics: {metrics_path}")
    print(f"Predictions: {csv_path}")
    print(f"Confusion matrix: {PLOTS_DIR / 'video_confusion_matrix.png'}")


if __name__ == "__main__":
    main()
