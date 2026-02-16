import torch
from torch.utils.data import Dataset
import pandas as pd
import os

class MultiModalDataset(Dataset):
    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sample = {
            "image_path": row.get("image_path"),
            "video_path": row.get("video_path"),
            "audio_path": row.get("audio_path"),
            "text": row.get("text"),
            "label": torch.tensor(row["label"], dtype=torch.float32)
        }
        return sample