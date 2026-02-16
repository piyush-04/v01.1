import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from training.dataset import MultiModalDataset
from detectors.image_detector import ImageDetector
from detectors.video_detector import VideoDetector
from detectors.audio_detector import AudioDetector
from detectors.text_detector import TextDetector
from fusion.fusion_model import FusionModel
from config import DEVICE

def train(csv_path, epochs=10):

    dataset = MultiModalDataset(csv_path)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    image_model = ImageDetector().to(DEVICE)
    video_model = VideoDetector().to(DEVICE)
    audio_model = AudioDetector().to(DEVICE)
    text_model = TextDetector().to(DEVICE)
    fusion_model = FusionModel().to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(
        list(image_model.parameters()) +
        list(video_model.parameters()) +
        list(audio_model.parameters()) +
        list(text_model.parameters()) +
        list(fusion_model.parameters()),
        lr=1e-4
    )

    for epoch in range(epochs):
        total_loss = 0
        num_batches = 0
        
        for batch in loader:
            label = batch["label"].unsqueeze(1).to(DEVICE)

            optimizer.zero_grad()

            # Extract modalities from batch
            image = batch.get("image")
            video = batch.get("video")
            audio = batch.get("audio")
            text = batch.get("text")

            if image is not None:
                image = image.to(DEVICE)
            if video is not None:
                video = video.to(DEVICE)
            if audio is not None:
                audio = audio.to(DEVICE)
            if text is not None:
                text = {k: v.to(DEVICE) for k, v in text.items()}

            # Get embeddings from individual detectors
            image_embed = video_embed = audio_embed = text_embed = None
            av_sync_score = None

            if image is not None:
                _, image_embed = image_model(image)
            if video is not None:
                _, video_embed = video_model(video)
            if audio is not None:
                _, audio_embed = audio_model(audio)
            if text is not None:
                _, text_embed = text_model(**text)

            if video_embed is not None and audio_embed is not None:
                from sync.av_sync import compute_av_sync
                av_sync_score = compute_av_sync(video_embed, audio_embed)

            fusion_logits = fusion_model(
                image=image_embed,
                video=video_embed,
                audio=audio_embed,
                text=text_embed,
                av_sync=av_sync_score
            )

            loss = criterion(fusion_logits, label)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")

    torch.save(fusion_model.state_dict(), "fusion_model.pt")