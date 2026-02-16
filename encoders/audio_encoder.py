import torch
import torch.nn as nn
from transformers import Wav2Vec2Model
from config import EMBED_DIM

class AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        self.proj = nn.Linear(768, EMBED_DIM)

    def forward(self, x):
        # x should be 1D or 2D audio waveform
        # If 2D, it's (batch, length), if 1D it's (length,)
        if x.dim() == 1:
            x = x.unsqueeze(0)  # Add batch dimension
        elif x.dim() == 3:
            # If it's (batch, 1, length), squeeze middle dimension
            x = x.squeeze(1)
        
        # Wav2Vec2 expects normalized audio
        # Normalize if not already normalized
        if x.abs().max() > 1.0:
            x = x / (x.abs().max() + 1e-8)
        
        out = self.backbone(x).last_hidden_state
        pooled = out.mean(dim=1)
        return self.proj(pooled)