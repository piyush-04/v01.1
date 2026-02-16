import librosa
import numpy as np
import tempfile
import os
from config import AUDIO_SAMPLE_RATE

def preprocess_audio(audio_bytes):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp.write(audio_bytes)
    tmp.close()

    audio, sr = librosa.load(tmp.name, sr=AUDIO_SAMPLE_RATE)
    os.remove(tmp.name)
    
    # Return raw audio waveform as tensor for Wav2Vec2
    # Wav2Vec2 expects 1D audio array
    return audio