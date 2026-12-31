
import cv2
from pathlib import Path


def extract_video_frames(
    video_path: str,
    output_dir: str = "datasets/processed/video_frames",
    frame_interval: int = 1
) -> dict:

    video_path = Path(video_path)
    output_dir = Path(output_dir)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if frame_interval <= 0:
        raise ValueError("Frame interval must be greater than zero.")

    # Open video
    video = cv2.VideoCapture(str(video_path))

    if not video.isOpened():
        raise ValueError(f"Unable to open video: {video_path}")

    # Read video properties
    fps = video.get(cv2.CAP_PROP_FPS)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or total_frames <= 0:
        video.release()
        raise ValueError("Invalid video properties.")

    duration = total_frames / fps

    # Create a separate folder for this video's frames
    video_output_dir = output_dir / video_path.stem
    video_output_dir.mkdir(parents=True, exist_ok=True)

    extracted_frames = []
    frame_index = 0
    saved_count = 0

    # Extract one frame at each specified interval
    while True:

        success, frame = video.read()

        if not success:
            break

        timestamp = frame_index / fps

        if frame_index % max(1, round(fps * frame_interval)) == 0:

            filename = f"frame_{saved_count:05d}.jpg"
            frame_path = video_output_dir / filename

            saved = cv2.imwrite(str(frame_path), frame)

            if saved:
                extracted_frames.append({
                    "frame_number": frame_index,
                    "timestamp_seconds": round(timestamp, 3),
                    "frame_path": str(frame_path)
                })
                saved_count += 1

        frame_index += 1

    video.release()

    return {
        "video_name": video_path.name,
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "duration_seconds": round(duration, 2),
        "frames_extracted": saved_count,
        "output_directory": str(video_output_dir),
        "status": (
            "Frame extraction successful"
            if saved_count > 0
            else "No frames extracted"
        )
    }
