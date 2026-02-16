import torch
import torch.nn as nn
from transformers import AutoModel
from config import EMBED_DIM

class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = AutoModel.from_pretrained("microsoft/deberta-v3-base")
        self.proj = nn.Linear(768, EMBED_DIM)

    def forward(self, input_ids, attention_mask):
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask
        ).last_hidden_state
        pooled = out[:, 0]
        return self.proj(pooled)