import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 380
VIDEO_FRAMES = 16
AUDIO_SAMPLE_RATE = 16000
MAX_TEXT_LENGTH = 1024

EMBED_DIM = 128