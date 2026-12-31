
import json
from pathlib import Path

from src.preprocessing.video_frame_extractor import extract_video_frames


def batch_extract_frames(
    dataset_root: str = "datasets/raw/faceforensics",
    output_dir: str = "datasets/processed/video_frames",
    frame_interval: int = 1
) -> dict:

    dataset_root = Path(dataset_root)
    output_dir = Path(output_dir)

    original_dir = (
        dataset_root
        / "original_sequences"
        / "youtube"
        / "c23"
        / "videos"
    )

    manipulated_dir = (
        dataset_root
        / "manipulated_sequences"
        / "Deepfakes"
        / "c23"
        / "videos"
    )

    video_groups = {
        "real": original_dir,
        "fake": manipulated_dir
    }

    results = []
    successful = 0
    failed = 0

    for label, folder in video_groups.items():

        if not folder.is_dir():
            print(f"Directory not found: {folder}")
            continue

        videos = sorted(folder.glob("*.mp4"))

        print(f"\nProcessing {label}: {len(videos)} videos")

        for index, video_path in enumerate(videos, start=1):

            print(f"[{index}/{len(videos)}] {video_path.name}")

            try:
                result = extract_video_frames(
                    video_path=str(video_path),
                    output_dir=str(output_dir / label),
                    frame_interval=frame_interval
                )

                result["label"] = label
                result["source_video"] = video_path.name

                results.append(result)
                successful += 1

            except Exception as error:

                results.append({
                    "video_name": video_path.name,
                    "label": label,
                    "status": "Failed",
                    "error": str(error)
                })

                failed += 1

    # Save extraction report
    report = {
        "total_videos": len(results),
        "successful": successful,
        "failed": failed,
        "frame_interval_seconds": frame_interval,
        "results": results
    }

    report_path = Path("results/reports/frame_extraction_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== EXTRACTION SUMMARY ==========")
    print(f"Total videos: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Report saved: {report_path}")

    return report
