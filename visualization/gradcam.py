import torch
import torch.nn.functional as F
import cv2
import numpy as np

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor):
        self.model.zero_grad()

        logits, _ = self.model(input_tensor)
        score = logits.squeeze()

        score.backward()

        # Handle different activation shapes
        if self.activations is None or self.gradients is None:
            raise ValueError("No activations or gradients captured. Check target layer.")
        
        # If activations have spatial dimensions (conv layer)
        if len(self.activations.shape) == 4:  # (B, C, H, W)
            weights = self.gradients.mean(dim=(2, 3), keepdim=True)
            cam = (weights * self.activations).sum(dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = F.interpolate(cam, size=(380, 380), mode='bilinear', align_corners=False)
            cam = cam.squeeze().cpu().detach().numpy()
        else:
            # For non-spatial layers, create a dummy heatmap
            # This is a fallback for layers without spatial dimensions
            cam = np.ones((380, 380)) * 0.5
        
        cam = (cam - cam.min()) / (cam.max() + 1e-6)
        return cam


def overlay_heatmap(image_np, cam):
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = heatmap * 0.4 + image_np * 0.6
    return overlay.astype(np.uint8)
