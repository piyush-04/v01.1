import torch
from detectors.image_detector import ImageDetector
from detectors.video_detector import VideoDetector
from detectors.audio_detector import AudioDetector
from detectors.text_detector import TextDetector
from fusion.fusion_model import FusionModel
from sync.av_sync import compute_av_sync
from config import DEVICE

class InferenceEngine:
    def __init__(self):
        self.image_model = ImageDetector().to(DEVICE)
        self.video_model = VideoDetector().to(DEVICE)
        self.audio_model = AudioDetector().to(DEVICE)
        self.text_model = TextDetector().to(DEVICE)
        self.fusion_model = FusionModel().to(DEVICE)

        # Load best models if available
        try:
            self.image_model.load_state_dict(torch.load("best_image.pt", map_location=DEVICE))
            print("Loaded best image model")
        except FileNotFoundError:
            print("Warning: best_image.pt not found. Using untrained model.")
        
        try:
            self.video_model.load_state_dict(torch.load("best_video.pt", map_location=DEVICE))
            print("Loaded best video model")
        except FileNotFoundError:
            print("Warning: best_video.pt not found. Using untrained model.")
        
        try:
            self.audio_model.load_state_dict(torch.load("best_audio.pt", map_location=DEVICE))
            print("Loaded best audio model")
        except FileNotFoundError:
            print("Warning: best_audio.pt not found. Using untrained model.")
        
        try:
            self.text_model.load_state_dict(torch.load("best_text.pt", map_location=DEVICE))
            print("Loaded best text model")
        except FileNotFoundError:
            print("Warning: best_text.pt not found. Using untrained model.")
        
        try:
            self.fusion_model.load_state_dict(torch.load("best_fusion.pt", map_location=DEVICE))
            print("Loaded best fusion model")
        except FileNotFoundError:
            try:
                # Fallback to fusion_model.pt if best_fusion.pt doesn't exist
                self.fusion_model.load_state_dict(torch.load("fusion_model.pt", map_location=DEVICE))
                print("Loaded fusion_model.pt")
            except FileNotFoundError:
                print("Warning: No fusion model found. Using untrained model.")

        self.image_model.eval()
        self.video_model.eval()
        self.audio_model.eval()
        self.text_model.eval()
        self.fusion_model.eval()

    def predict(self, image=None, video=None, audio=None, text=None):

        image_embed = video_embed = audio_embed = text_embed = None
        av_sync_score = None

        if image is not None:
            _, image_embed = self.image_model(image)

        if video is not None:
            _, video_embed = self.video_model(video)

        if audio is not None:
            _, audio_embed = self.audio_model(audio)

        if text is not None:
            _, text_embed = self.text_model(**text)

        if video_embed is not None and audio_embed is not None:
            av_sync_score = compute_av_sync(video_embed, audio_embed)

        logits = self.fusion_model(
            image=image_embed,
            video=video_embed,
            audio=audio_embed,
            text=text_embed,
            av_sync=av_sync_score
        )

        prob = torch.sigmoid(logits)
        return prob.item()