
import torch
import torch.nn as nn


class AudioDeepfakeCNN(nn.Module):

    def __init__(self, num_classes=2):
        super(AudioDeepfakeCNN, self).__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def create_model():
    return AudioDeepfakeCNN(num_classes=2)


if __name__ == "__main__":

    model = create_model()

    # Simulate one Mel spectrogram
    dummy_input = torch.randn(1, 1, 80, 401)

    output = model(dummy_input)

    print("Audio detection model created successfully!")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Predicted class:", torch.argmax(output, dim=1).item())
    print("Total parameters:", sum(p.numel() for p in model.parameters()))
