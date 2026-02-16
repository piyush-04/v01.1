import torch
import torch.nn as nn
from encoders.text_encoder import TextEncoder

class TextDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = TextEncoder()
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, input_ids, attention_mask):
        embed = self.encoder(input_ids, attention_mask)
        logits = self.classifier(embed)
        return logits, embed