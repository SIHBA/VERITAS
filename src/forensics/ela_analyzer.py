from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageEnhance


class ELAAnalysisError(Exception):
    """Raised when Error Level Analysis cannot be completed."""


def analyze_ela(image_path, output_dir="results/evidence/ela", quality=90):
    image_path = Path(image_path)

    if not image_path.is_file():
        raise ELAAnalysisError(f"Image does not exist: {image_path}")

    if image_path.suffix.lower() not in {".jpg", ".jpeg"}:
        return {
            "status": "not_applicable",
            "reason": "ELA recompression analysis is supported only for JPEG images.",
            "interpretation": "No ELA conclusion can be drawn for this file."
        }

    if not 1 <= quality <= 100:
        raise ValueError("JPEG quality must be between 1 and 100.")

    try:
        with Image.open(image_path) as source:
            source.load()
            original = source.convert("RGB")

        buffer = BytesIO()
        original.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)

        with Image.open(buffer) as recompressed:
            recompressed.load()
            difference = ImageChops.difference(
                original,
                recompressed.convert("RGB")
            )

        difference_array = np.asarray(difference, dtype=np.uint8)
        mean_difference = float(difference_array.mean())
        max_difference = int(difference_array.max())
        nonzero_percentage = float(
            np.count_nonzero(difference_array) /
            difference_array.size * 100
        )

        scale = 255.0 / max(max_difference, 1)
        ela_image = ImageEnhance.Brightness(difference).enhance(scale)

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / f"{image_path.stem}_ela.png"
        ela_image.save(output_path, format="PNG")

        return {
            "status": "success",
            "method": "JPEG recompression Error Level Analysis",
            "jpeg_quality": quality,
            "statistics": {
                "mean_pixel_difference": round(mean_difference, 4),
                "maximum_pixel_difference": max_difference,
                "nonzero_difference_percentage": round(
                    nonzero_percentage, 2
                )
            },
            "visualization_path": str(output_path),
            "limitations": [
                "ELA highlights differences after JPEG recompression.",
                "Different compression histories can produce uneven error levels.",
                "Uniform error levels do not establish that an image is authentic.",
                "ELA results depend on image history and selected JPEG quality.",
                "ELA alone cannot establish image manipulation."
            ]
        }

    except (OSError, ValueError) as error:
        raise ELAAnalysisError(
            f"Unable to perform ELA: {error}"
        ) from error
