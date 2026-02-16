import torch
import torch.nn as nn

class FusionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_dim = 128 * 4 + 1  # 4 modalities + AV sync scalar

        self.net = nn.Sequential(
            nn.Linear(self.input_dim, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )

    def forward(self, image=None, video=None, audio=None, text=None, av_sync=None):
        # Determine batch size from first available embedding
        batch_size = 1
        available_embs = []
        for emb in [image, video, audio, text]:
            if emb is not None:
                available_embs.append(emb)
                batch_size = emb.shape[0]
                break
        
        # If no embeddings available, return None (caller should skip this batch)
        if len(available_embs) == 0:
            return None
        
        embeddings = []

        device = next(self.parameters()).device
        
        for emb in [image, video, audio, text]:
            if emb is None:
                # Create zero tensor on the same device (gradients will flow through network parameters)
                zero_emb = torch.zeros(batch_size, 128, device=device)
                embeddings.append(zero_emb)
            else:
                # Ensure all embeddings have the same batch size
                if emb.shape[0] != batch_size:
                    # Truncate or pad to match batch_size
                    if emb.shape[0] > batch_size:
                        emb = emb[:batch_size]
                    else:
                        # Pad with zeros if smaller (shouldn't happen, but handle it)
                        padding = torch.zeros(batch_size - emb.shape[0], emb.shape[1], device=emb.device)
                        emb = torch.cat([emb, padding], dim=0)
                embeddings.append(emb)

        if av_sync is None:
            av_sync = torch.zeros(batch_size, 1, device=device)

        x = torch.cat(embeddings + [av_sync], dim=1)
        return self.net(x)