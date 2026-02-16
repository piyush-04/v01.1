import torch
import torch.nn as nn
from encoders.image_encoder import ImageEncoder
from config import DEVICE

class ImageDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ImageEncoder()
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        embed = self.encoder(x)
        logits = self.classifier(embed)
        return logits, embed