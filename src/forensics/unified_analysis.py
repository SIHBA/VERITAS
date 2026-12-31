import json
from datetime import datetime, timezone
from pathlib import Path

from src.forensics.evidence_manager import (
    create_evidence_record,
    save_evidence_record,
)
from src.forensics.ela_analyzer import analyze_ela


def _normalise_prediction(category, result):
    """Add a common interpretation while preserving native labels."""

    if result.get("status") != "success":
        return {
            "native_prediction": None,
            "interpretation": "inconclusive",
        }

    if category == "audio":
        native = result.get("prediction")
        mapping = {
            "bonafide": "authentic",
            "spoof": "manipulated",
        }
    else:
        native = (
            result.get("video_prediction")
            if category == "video"
            else result.get("prediction")
        )
        mapping = {
            "real": "authentic",
            "fake": "manipulated",
        }

    return {
        "native_prediction": native,
        "interpretation": mapping.get(native, "inconclusive"),
    }


def analyze_media(file_path, output_dir="results/reports"):
    """
    Run unified forensic evidence acquisition and modality-specific
    deepfake inference for one supported media file.
    """

    path = Path(file_path)

    # Evidence acquisition happens before model inference.
    evidence = create_evidence_record(str(path))
    evidence_path = save_evidence_record(evidence)

    category = evidence["file_category"]

    report = {
        "report_version": "1.0",
        "analysis_timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "in_progress",
        "filename": path.name,
        "modality": category,
        "evidence": {
            "evidence_id": evidence["evidence_id"],
            "sha256": evidence["sha256"],
            "file_size_bytes": evidence["file_size_bytes"],
            "acquisition_timestamp": evidence["acquisition_timestamp"],
            "integrity_status": evidence["integrity_status"],
            "validation": evidence["validation"],
            "metadata": evidence["metadata"],
            "record_path": str(evidence_path),
        },
        "detection": None,
        "interpretation": None,
        "additional_forensics": {},
        "limitations": [
            "Model predictions are limited to their evaluated training domains.",
            "Unseen manipulation techniques may be misclassified.",
            "A model prediction or forensic indicator alone does not establish authenticity.",
            "SHA-256 supports file identity and later integrity comparison; it does not prove origin or authenticity.",
        ],
    }

    try:
        if category == "image":
            from src.image_detection.inference import ImageDeepfakeDetector

            detector = ImageDeepfakeDetector()
            detection = detector.predict(path)

            try:
                report["additional_forensics"]["ela_analysis"] = (
                    analyze_ela(path)
                )
            except Exception as error:
                report["additional_forensics"]["ela_analysis"] = {
                    "status": "error",
                    "error": str(error),
                }

        elif category == "audio":
            from src.audio_detection.inference import AudioDeepfakeDetector

            detector = AudioDeepfakeDetector()
            detection = detector.predict(path)

        elif category == "video":
            from src.video_detection.inference import VideoDeepfakeDetector

            detector = VideoDeepfakeDetector()
            detection = detector.predict(path)

        else:
            raise ValueError(f"Unsupported media category: {category}")

        report["detection"] = detection
        report["interpretation"] = _normalise_prediction(
            category, detection
        )

        report["status"] = (
            "success"
            if detection.get("status") == "success"
            else "inference_error"
        )

    except Exception as error:
        report["status"] = "analysis_error"
        report["error"] = str(error)

    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)

    report_path = output_directory / (
        f"unified_{evidence['evidence_id']}.json"
    )

    report["report_path"] = str(report_path)

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Unified Multimodal Deepfake Forensic Analysis"
    )
    parser.add_argument("file", help="Path to an image, audio, or video file")
    args = parser.parse_args()

    result = analyze_media(args.file)
    print(json.dumps(result, indent=4, ensure_ascii=False))
