import torch
import torch.nn.functional as F

def compute_av_sync(video_embed, audio_embed):
    video_norm = F.normalize(video_embed, dim=-1)
    audio_norm = F.normalize(audio_embed, dim=-1)
    similarity = (video_norm * audio_norm).sum(dim=-1, keepdim=True)
    return 1 - similarity