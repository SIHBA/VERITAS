
import cv2
from pathlib import Path


def extract_faces(
    image_path: str,
    output_dir: str = "datasets/processed/faces",
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size: tuple = (40, 40)
) -> dict:

    image_path = Path(image_path)
    output_dir = Path(output_dir)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Load image
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Unable to read the image.")

    # Convert to grayscale for face detection
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Load OpenCV's pre-trained Haar Cascade model
    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    face_detector = cv2.CascadeClassifier(cascade_path)

    if face_detector.empty():
        raise RuntimeError("Unable to load Haar Cascade model.")

    # Detect faces
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size
    )

    extracted_faces = []

    # Create output directory only if faces are detected
    if len(faces) > 0:
        output_dir.mkdir(parents=True, exist_ok=True)

    # Extract and save each detected face
    for index, (x, y, width, height) in enumerate(faces, start=1):

        face_crop = image[y:y + height, x:x + width]

        face_filename = f"{image_path.stem}_face_{index:03d}.png"
        face_path = output_dir / face_filename

        cv2.imwrite(str(face_path), face_crop)

        extracted_faces.append({
            "face_id": index,
            "bounding_box": {
                "x": int(x),
                "y": int(y),
                "width": int(width),
                "height": int(height)
            },
            "face_path": str(face_path)
        })

    return {
        "source_image": str(image_path),
        "faces_detected": len(extracted_faces),
        "extracted_faces": extracted_faces,
        "status": (
            "Faces extracted successfully"
            if extracted_faces
            else "No faces detected"
        )
    }
