import json
import argparse
from pathlib import Path

from src.preprocessing.video_frame_extractor import extract_video_frames
from src.preprocessing.face_extractor import extract_faces
from src.image_detection.inference import ImageDeepfakeDetector
from src.video_detection.temporal_analysis import analyze_temporal_consistency


SUPPORTED_VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"
}


class VideoInferenceError(Exception):
    """Raised when video inference cannot be completed."""


class VideoDeepfakeDetector:

    def __init__(self, image_detector=None):
        self.image_detector = image_detector or ImageDeepfakeDetector()

    def predict(self, video_path, frame_interval=1):

        video_path = Path(video_path)

        if not video_path.is_file():
            raise VideoInferenceError("Video file does not exist.")

        if video_path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
            raise VideoInferenceError("Unsupported video format.")

        if frame_interval <= 0:
            raise ValueError("Frame interval must be greater than zero.")

        extraction = extract_video_frames(
            str(video_path),
            output_dir="datasets/processed/inference_frames",
            frame_interval=frame_interval
        )

        if extraction["frames_extracted"] == 0:
            raise VideoInferenceError("No frames could be extracted.")

        frame_directory = Path(extraction["output_directory"])
        frame_paths = sorted(frame_directory.glob("frame_*.jpg"))

        frame_results = []
        all_face_probabilities = []

        for frame_path in frame_paths:

            face_output_dir = (
                Path("datasets/processed/inference_faces")
                / video_path.stem
                / frame_path.stem
            )

            face_result = extract_faces(
                str(frame_path),
                output_dir=str(face_output_dir)
            )

            face_results = []

            for face in face_result["extracted_faces"]:

                prediction = self.image_detector.predict(
                    face["face_path"]
                )

                if prediction.get("status") != "success":
                    continue

                fake_probability = prediction["probabilities"]["fake"]
                real_probability = prediction["probabilities"]["real"]

                face_results.append({
                    "face_id": face["face_id"],
                    "bounding_box": face["bounding_box"],
                    "prediction": prediction["prediction"],
                    "real_probability": real_probability,
                    "fake_probability": fake_probability
                })

                all_face_probabilities.append(fake_probability)

            if face_results:
                average_fake = sum(
                    item["fake_probability"] for item in face_results
                ) / len(face_results)

                frame_prediction = (
                    "fake" if average_fake >= 0.5 else "real"
                )

                frame_results.append({
                    "frame": frame_path.name,
                    "status": "analysed",
                    "faces_detected": len(face_results),
                    "prediction": frame_prediction,
                    "average_fake_probability": round(average_fake, 6),
                    "face_results": face_results
                })
            else:
                frame_results.append({
                    "frame": frame_path.name,
                    "status": "no_face_detected",
                    "faces_detected": 0,
                    "prediction": "inconclusive",
                    "face_results": []
                })

        analysed_frames = [
            item for item in frame_results
            if item["status"] == "analysed"
        ]

        if not all_face_probabilities:
            raise VideoInferenceError(
                "No faces were detected in the sampled video frames."
            )

        fake_frames = sum(
            item["prediction"] == "fake" for item in analysed_frames
        )
        real_frames = sum(
            item["prediction"] == "real" for item in analysed_frames
        )

        average_fake_probability = (
            sum(all_face_probabilities) / len(all_face_probabilities)
        )

        video_prediction = (
            "fake" if fake_frames > real_frames else "real"
        )

        return {
            "status": "success",
            "filename": video_path.name,
            "model": "DeepfakeResNet18",
            "detection_method": (
                "Face-crop image inference with frame-level majority voting"
            ),
            "video_prediction": video_prediction,
            "video_prediction_label": video_prediction.capitalize(),
            "video_statistics": {
                "fps": extraction["fps"],
                "duration_seconds": extraction["duration_seconds"],
                "total_source_frames": extraction["total_frames"],
                "frames_extracted": extraction["frames_extracted"],
                "frames_analysed": len(analysed_frames),
                "frames_without_detected_faces": (
                    len(frame_results) - len(analysed_frames)
                ),
                "real_frame_predictions": real_frames,
                "fake_frame_predictions": fake_frames,
                "total_faces_analysed": len(all_face_probabilities),
                "average_fake_probability": round(
                    average_fake_probability, 6
                ),
                "fake_frame_percentage": round(
                    fake_frames / len(analysed_frames) * 100, 2
                ) if analysed_frames else None
            },
            "temporal_analysis": analyze_temporal_consistency(frame_results),
            "frame_results": frame_results,
            "frame_extraction": extraction,
            "limitations": [
                "Detection uses sampled face crops and a frame-level image model.",
                "This is not a separately trained temporal video model.",
                "Frames without detected faces are excluded from voting.",
                "Face detection may fail under pose, occlusion, or low-quality conditions.",
                "Short manipulation segments may be missed by frame sampling.",
                "The result alone does not establish video authenticity."
            ]
        }


def main():

    parser = argparse.ArgumentParser(
        description="Face-based video deepfake inference"
    )
    parser.add_argument("video_path", help="Path to the video file")
    parser.add_argument(
        "--frame-interval",
        type=int,
        default=1,
        help="Seconds between sampled frames"
    )
    parser.add_argument("--output", help="Optional JSON output path")

    args = parser.parse_args()

    detector = VideoDeepfakeDetector()
    result = detector.predict(
        args.video_path,
        frame_interval=args.frame_interval
    )

    print(json.dumps(result, indent=4))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, indent=4),
            encoding="utf-8"
        )
        print(f"Result saved to: {output_path}")


if __name__ == "__main__":
    main()
