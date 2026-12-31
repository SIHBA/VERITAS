
import json
from pathlib import Path

import cv2

from src.preprocessing.face_extractor import extract_faces


def batch_extract_faces(
    input_dir: str = "datasets/processed/video_frames",
    output_dir: str = "datasets/processed/faces"
) -> dict:

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    labels = ["real", "fake"]

    report = {
        "total_frames": 0,
        "processed_frames": 0,
        "frames_with_faces": 0,
        "frames_without_faces": 0,
        "failed_frames": 0,
        "total_faces_extracted": 0,
        "results": []
    }

    for label in labels:

        label_dir = input_dir / label

        if not label_dir.is_dir():
            print(f"Directory not found: {label_dir}")
            continue

        video_folders = sorted(
            folder for folder in label_dir.iterdir()
            if folder.is_dir()
        )

        print(f"\nProcessing {label}: {len(video_folders)} videos")

        for video_folder in video_folders:

            video_output_dir = output_dir / label / video_folder.name

            frame_paths = sorted(
                list(video_folder.glob("*.jpg"))
                + list(video_folder.glob("*.jpeg"))
                + list(video_folder.glob("*.png"))
            )

            for frame_path in frame_paths:

                report["total_frames"] += 1

                try:
                    result = extract_faces(
                        image_path=str(frame_path),
                        output_dir=str(video_output_dir)
                    )

                    face_count = result["faces_detected"]

                    report["processed_frames"] += 1
                    report["total_faces_extracted"] += face_count

                    if face_count > 0:
                        report["frames_with_faces"] += 1
                    else:
                        report["frames_without_faces"] += 1

                    report["results"].append({
                        "label": label,
                        "video_id": video_folder.name,
                        "frame_name": frame_path.name,
                        "faces_detected": face_count,
                        "status": result["status"]
                    })

                except Exception as error:

                    report["failed_frames"] += 1

                    report["results"].append({
                        "label": label,
                        "video_id": video_folder.name,
                        "frame_name": frame_path.name,
                        "status": "Failed",
                        "error": str(error)
                    })

            print(f"Completed video: {video_folder.name}")

    # Save processing report
    report_path = Path(
        "results/reports/face_extraction_report.json"
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== FACE EXTRACTION SUMMARY ==========")
    print(f"Total frames: {report['total_frames']}")
    print(f"Processed: {report['processed_frames']}")
    print(f"Frames with faces: {report['frames_with_faces']}")
    print(f"Frames without faces: {report['frames_without_faces']}")
    print(f"Total faces extracted: {report['total_faces_extracted']}")
    print(f"Failed frames: {report['failed_frames']}")
    print(f"Report saved: {report_path}")

    return report
