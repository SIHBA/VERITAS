
import torch
import torch.nn as nn

from torchvision import models
from torchvision.models import ResNet18_Weights


class DeepfakeResNet18(nn.Module):

    def __init__(self, pretrained=True, num_classes=2):
        super().__init__()

        # Load ResNet18
        weights = ResNet18_Weights.DEFAULT if pretrained else None

        self.model = models.resnet18(weights=weights)

        # Replace the original classification layer
        input_features = self.model.fc.in_features

        self.model.fc = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(input_features, num_classes)
        )

    def forward(self, x):
        return self.model(x)


def create_model(pretrained=True, num_classes=2):
    model = DeepfakeResNet18(
        pretrained=pretrained,
        num_classes=num_classes
    )

    return model
