import torch
import torch.nn as nn
from encoders.image_encoder import ImageEncoder
from config import EMBED_DIM

class VideoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame_encoder = ImageEncoder()
        self.temporal_attn = nn.MultiheadAttention(
            embed_dim=EMBED_DIM,
            num_heads=4,
            batch_first=True
        )

    def forward(self, frames):
        B, T, C, H, W = frames.shape
        frames = frames.view(B*T, C, H, W)
        
        # Process frames in chunks to save memory
        chunk_size = 8  # Process 8 frames at a time
        feats_list = []
        for i in range(0, B*T, chunk_size):
            chunk = frames[i:i+chunk_size]
            chunk_feats = self.frame_encoder(chunk)
            feats_list.append(chunk_feats)
        
        feats = torch.cat(feats_list, dim=0)
        feats = feats.view(B, T, -1)

        attn_out, _ = self.temporal_attn(feats, feats, feats)
        pooled = attn_out.mean(dim=1)
        return pooled