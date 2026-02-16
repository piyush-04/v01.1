import torch
import torch.nn as nn
from encoders.video_encoder import VideoEncoder

class VideoDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = VideoEncoder()
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, frames):
        embed = self.encoder(frames)
        logits = self.classifier(embed)
        return logits, embed