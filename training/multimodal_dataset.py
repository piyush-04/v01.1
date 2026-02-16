import torch
from torch.utils.data import Dataset
import pandas as pd
import os

from preprocessing.image_preprocessor import preprocess_image
from preprocessing.video_preprocessor import extract_frames, extract_audio
from preprocessing.audio_preprocessor import preprocess_audio
from preprocessing.text_preprocessor import preprocess_text

class MultiModalDataset(Dataset):

    def __init__(self, csv_path, labeled=True):
        self.df = pd.read_csv(csv_path)
        self.labeled = labeled

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sample = {}

        # ----- IMAGE -----
        if not pd.isna(row.get("image_path")):
            with open(row["image_path"], "rb") as f:
                img_bytes = f.read()
            img = preprocess_image(img_bytes)
            sample["image"] = torch.tensor(img, dtype=torch.float32)

        # ----- VIDEO -----
        if not pd.isna(row.get("video_path")):
            with open(row["video_path"], "rb") as f:
                video_bytes = f.read()
            frames = extract_frames(video_bytes)
            sample["video"] = torch.tensor(frames, dtype=torch.float32)

            # Extract audio from video
            audio_bytes = extract_audio(video_bytes)
            audio = preprocess_audio(audio_bytes)
            sample["audio"] = torch.tensor(audio, dtype=torch.float32)

        # ----- AUDIO -----
        elif not pd.isna(row.get("audio_path")):
            with open(row["audio_path"], "rb") as f:
                audio_bytes = f.read()
            audio = preprocess_audio(audio_bytes)
            sample["audio"] = torch.tensor(audio, dtype=torch.float32)

        # ----- TEXT -----
        if not pd.isna(row.get("text")):
            tokens = preprocess_text(row["text"])
            sample["text"] = tokens

        # ----- LABEL -----
        if self.labeled:
            sample["label"] = torch.tensor(row["label"], dtype=torch.float32)

        return sample