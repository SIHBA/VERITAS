
import torch
import pandas as pd
import numpy as np
import cv2

from pathlib import Path
from PIL import Image
from torchvision import transforms

from src.image_detection.model import create_model
from src.explainability.gradcam import GradCAM


def main():

    device = torch.device("cpu")

    model = create_model(
        pretrained=False,
        num_classes=2
    )

    checkpoint = torch.load(
        "models/image/best_resnet18.pth",
        map_location=device
    )

    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    gradcam = GradCAM(
        model,
        model.model.layer4[-1]
    )

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    df = pd.read_csv("datasets/splits/test.csv")

    output_dir = Path("results/plots/gradcam_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)

    max_per_category = 3

    category_counts = {
        "true_real": 0,
        "true_fake": 0,
        "false_real": 0,
        "false_fake": 0
    }

    for _, sample in df.iterrows():

        actual_label = (
            0 if sample["label"] == "real" else 1
        )

        original = Image.open(
            sample["image_path"]
        ).convert("RGB")

        image_tensor = transform(original).unsqueeze(0)

        # Prediction
        with torch.inference_mode():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_label = outputs.argmax(dim=1).item()

        confidence = probabilities[0, predicted_label].item()

        # Categorize prediction
        if actual_label == 0 and predicted_label == 0:
            category = "true_real"

        elif actual_label == 1 and predicted_label == 1:
            category = "true_fake"

        elif actual_label == 0 and predicted_label == 1:
            category = "false_fake"

        else:
            category = "false_real"

        if category_counts[category] >= max_per_category:
            continue

        # Generate Grad-CAM outside inference mode
        cam, _ = gradcam.generate(
            image_tensor,
            target_class=predicted_label
        )

        original_np = np.array(
            original.resize((224, 224))
        )

        heatmap = np.uint8(255 * cam)

        heatmap = cv2.applyColorMap(
            heatmap,
            cv2.COLORMAP_JET
        )

        heatmap = cv2.cvtColor(
            heatmap,
            cv2.COLOR_BGR2RGB
        )

        overlay = cv2.addWeighted(
            original_np,
            0.55,
            heatmap,
            0.45,
            0
        )

        category_counts[category] += 1

        output_path = (
            output_dir /
            f"{category}_{category_counts[category]}.png"
        )

        Image.fromarray(overlay).save(output_path)

        print(
            f"{category}: "
            f"actual={sample['label']}, "
            f"predicted={'fake' if predicted_label == 1 else 'real'}, "
            f"confidence={confidence:.4f}, "
            f"saved={output_path}"
        )

    print("\n========== GRAD-CAM ANALYSIS COMPLETE ==========")

    for category, count in category_counts.items():
        print(f"{category}: {count} images")

    print(f"\nOutput directory: {output_dir}")


if __name__ == "__main__":
    main()
