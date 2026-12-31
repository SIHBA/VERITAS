import json
import argparse

from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from .model import create_model


MODEL_PATH = Path("models/image/best_resnet18.pth")
IMAGE_SIZE = 224
SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".gif", ".webp", ".tif", ".tiff"
}

CLASS_NAMES = {
    0: "real",
    1: "fake"
}


class ImageInferenceError(Exception):
    """Raised when an image cannot be processed for inference."""


class ImageDeepfakeDetector:

    def __init__(self, model_path=MODEL_PATH, device=None):

        self.model_path = Path(model_path)

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found: {self.model_path}"
            )

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.model = create_model(
            pretrained=False,
            num_classes=2
        )

        checkpoint = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(checkpoint)
        self.model.to(self.device)
        self.model.eval()

        print(f"Image model loaded successfully on {self.device}")

    def predict(self, image_path):

        image_path = Path(image_path)

        try:
            if not image_path.is_file():
                raise ImageInferenceError("Image file does not exist.")

            if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise ImageInferenceError(
                    "Unsupported image file extension."
                )

            if image_path.stat().st_size == 0:
                raise ImageInferenceError("Image file is empty.")

            with Image.open(image_path) as image:
                image.verify()

            with Image.open(image_path) as image:
                original_width, original_height = image.size
                image = image.convert("RGB")
                image_tensor = self.transform(image).unsqueeze(0)

            image_tensor = image_tensor.to(self.device)

            with torch.inference_mode():
                outputs = self.model(image_tensor)
                probabilities = torch.softmax(outputs, dim=1)[0]

            predicted_index = int(torch.argmax(probabilities).item())
            prediction = CLASS_NAMES[predicted_index]

            real_probability = float(probabilities[0].item())
            fake_probability = float(probabilities[1].item())

            return {
                "status": "success",
                "filename": image_path.name,
                "model": "DeepfakeResNet18",
                "experiment": "experiment_1",
                "prediction": prediction,
                "prediction_label": prediction.capitalize(),
                "confidence": round(
                    float(probabilities[predicted_index].item()) * 100, 2
                ),
                "probabilities": {
                    "real": round(real_probability, 6),
                    "fake": round(fake_probability, 6)
                },
                "image_information": {
                    "original_width": original_width,
                    "original_height": original_height,
                    "model_input_width": IMAGE_SIZE,
                    "model_input_height": IMAGE_SIZE,
                    "color_mode": "RGB"
                },
                "limitations": [
                    "Prediction is limited to the model's training domain.",
                    "Unseen manipulation techniques may be misclassified.",
                    "A model prediction alone does not establish authenticity."
                ]
            }

        except ImageInferenceError as error:
            return {
                "status": "error",
                "filename": image_path.name,
                "error": str(error)
            }

        except (UnidentifiedImageError, OSError, ValueError) as error:
            return {
                "status": "error",
                "filename": image_path.name,
                "error": f"Unable to process image: {error}"
            }


def main():

    parser = argparse.ArgumentParser(
        description="Image deepfake inference"
    )

    parser.add_argument(
        "image_path",
        help="Path to the image file"
    )

    parser.add_argument(
        "--output",
        help="Optional JSON output path"
    )

    args = parser.parse_args()

    detector = ImageDeepfakeDetector()
    result = detector.predict(args.image_path)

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
