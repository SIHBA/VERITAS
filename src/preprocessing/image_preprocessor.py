
import cv2
import numpy as np
from pathlib import Path


def preprocess_image(
    image_path: str,
    target_size: tuple = (224, 224)
) -> dict:
    """
    Load and preprocess an image for deepfake detection.

    - Reads the original image.
    - Converts BGR to RGB.
    - Resizes while preserving aspect ratio.
    - Pads the image to the target dimensions.
    - Normalizes pixel values to [0, 1].
    """

    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Unable to decode image.")

    original_height, original_width = image.shape[:2]

    if original_height == 0 or original_width == 0:
        raise ValueError("Invalid image dimensions.")

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    target_width, target_height = target_size

    # Calculate aspect-ratio-preserving resize
    scale = min(
        target_width / original_width,
        target_height / original_height
    )

    new_width = max(1, int(original_width * scale))
    new_height = max(1, int(original_height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    # Create a neutral padded canvas
    processed = np.full(
        (target_height, target_width, 3),
        0,
        dtype=np.uint8
    )

    x_offset = (target_width - new_width) // 2
    y_offset = (target_height - new_height) // 2

    processed[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    # Normalize pixel values
    normalized = processed.astype(np.float32) / 255.0

    return {
        "image": normalized,
        "original_dimensions": (original_width, original_height),
        "processed_dimensions": target_size,
        "status": "Preprocessing successful"
    }


if __name__ == "__main__":
    print("Image Preprocessing Module")
