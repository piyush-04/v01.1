import os
import torch
from torch.utils.data import Dataset
from glob import glob

from preprocessing.image_preprocessor import preprocess_image
from preprocessing.video_preprocessor import extract_frames, extract_audio
from preprocessing.audio_preprocessor import preprocess_audio
from preprocessing.text_preprocessor import preprocess_text


VALID_IMAGE = [".jpg", ".jpeg", ".png"]
VALID_VIDEO = [".mp4", ".avi", ".mov"]
VALID_AUDIO = [".wav", ".mp3"]
VALID_TEXT = [".txt"]


class FolderMultiModalDataset(Dataset):

    def __init__(self, root_dir, labeled=True):

        self.root_dir = root_dir
        self.labeled = labeled
        self.samples = []

        self._scan_dataset()

    def _scan_dataset(self):

        for modality in ["image", "video", "audio", "text"]:

            modality_path = os.path.join(self.root_dir, modality)
            if not os.path.exists(modality_path):
                continue

            if self.labeled:
                for label_name in ["real", "fake"]:

                    label_dir = os.path.join(modality_path, label_name)
                    if not os.path.exists(label_dir):
                        continue

                    for file in os.listdir(label_dir):
                        full_path = os.path.join(label_dir, file)
                        self.samples.append({
                            "modality": modality,
                            "path": full_path,
                            "label": 1 if label_name == "fake" else 0
                        })

            else:
                for file in os.listdir(modality_path):
                    full_path = os.path.join(modality_path, file)
                    self.samples.append({
                        "modality": modality,
                        "path": full_path,
                        "label": None
                    })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        item = self.samples[idx]
        modality = item["modality"]
        path = item["path"]

        sample = {
            "image": None,
            "video": None,
            "audio": None,
            "text": None
        }

        if modality == "image":
            with open(path, "rb") as f:
                img_bytes = f.read()
            img = preprocess_image(img_bytes)
            sample["image"] = torch.tensor(img, dtype=torch.float32)

        elif modality == "video":
            with open(path, "rb") as f:
                video_bytes = f.read()

            frames = extract_frames(video_bytes)
            sample["video"] = torch.tensor(frames, dtype=torch.float32)

            # Try to extract audio from video, but don't fail if it doesn't work
            try:
                audio_bytes = extract_audio(video_bytes)
                if audio_bytes and len(audio_bytes) > 0:
                    audio = preprocess_audio(audio_bytes)
                    sample["audio"] = torch.tensor(audio, dtype=torch.float32)
            except Exception as e:
                # If audio extraction fails, just skip it
                print(f"Warning: Could not extract audio from {path}: {e}")
                pass

        elif modality == "audio":
            with open(path, "rb") as f:
                audio_bytes = f.read()

            audio = preprocess_audio(audio_bytes)
            sample["audio"] = torch.tensor(audio, dtype=torch.float32)

        elif modality == "text":
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()

            tokens = preprocess_text(text)
            sample["text"] = tokens

        if self.labeled:
            sample["label"] = torch.tensor(item["label"], dtype=torch.float32)

        return sample