import torch
import torch.nn as nn
import timm
from config import DEVICE, EMBED_DIM

class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b4",
            pretrained=True,
            num_classes=0
        )
        self.proj = nn.Linear(self.backbone.num_features, EMBED_DIM)

    def forward(self, x):
        x = self.backbone(x)
        x = self.proj(x)
        return x