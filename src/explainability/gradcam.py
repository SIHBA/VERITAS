
import torch
import cv2


class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.activations = None
        self.gradients = None

        target_layer.register_forward_hook(
            self.save_activation
        )

        target_layer.register_full_backward_hook(
            self.save_gradient
        )

    def save_activation(self, module, inputs, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, image_tensor, target_class=None):

        self.model.zero_grad(set_to_none=True)

        # Gradients must be enabled for Grad-CAM
        with torch.enable_grad():

            image_tensor = image_tensor.detach().requires_grad_(True)

            output = self.model(image_tensor)

            if target_class is None:
                target_class = output.argmax(dim=1).item()

            score = output[:, target_class]
            score.backward()

        weights = self.gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (weights * self.activations).sum(dim=1)
        cam = torch.relu(cam)

        cam = cam[0].cpu().numpy()

        cam = cv2.resize(cam, (224, 224))

        cam = cam - cam.min()

        if cam.max() > 0:
            cam = cam / cam.max()

        return cam, target_class
