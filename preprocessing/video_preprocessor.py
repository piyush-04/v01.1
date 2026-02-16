import cv2
import numpy as np
import tempfile
import os
import ffmpeg
import subprocess
from config import VIDEO_FRAMES, IMAGE_SIZE

# Try to set ffmpeg path if not found
try:
    # Check if ffmpeg is in PATH
    result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True)
    if result.returncode != 0:
        # Try common Windows installation paths
        common_paths = [
            r'C:\ffmpeg\bin\ffmpeg.exe',
            r'C:\ffmpeg\ffmpeg-8.0-essentials_build\bin\ffmpeg.exe',
            r'C:\Program Files\ffmpeg\bin\ffmpeg.exe',
        ]
        for path in common_paths:
            if os.path.exists(path):
                os.environ['PATH'] = os.path.dirname(path) + os.pathsep + os.environ.get('PATH', '')
                break
except:
    pass

def extract_frames(video_bytes):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp.write(video_bytes)
    tmp.close()

    cap = cv2.VideoCapture(tmp.name)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    indices = np.linspace(0, total - 1, VIDEO_FRAMES).astype(int)
    frames = []
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE))
        frame = frame.astype(np.float32) / 255.0
        frame = np.transpose(frame, (2, 0, 1))
        frames.append(frame)

    cap.release()
    os.remove(tmp.name)
    return np.stack(frames)

def extract_audio(video_bytes):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp.write(video_bytes)
    tmp.close()

    wav_path = tmp.name.replace(".mp4", ".wav")

    try:
        # Try to find ffmpeg executable
        ffmpeg_exe = None
        try:
            result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True, timeout=2)
            if result.returncode == 0:
                ffmpeg_exe = 'ffmpeg'
        except:
            pass
        
        # If not in PATH, try common locations
        if ffmpeg_exe is None:
            common_paths = [
                r'C:\ffmpeg\bin\ffmpeg.exe',
                r'C:\ffmpeg\ffmpeg-8.0-essentials_build\bin\ffmpeg.exe',
                r'C:\Program Files\ffmpeg\bin\ffmpeg.exe',
            ]
            for path in common_paths:
                if os.path.exists(path):
                    ffmpeg_exe = path
                    break
        
        # Use subprocess directly if ffmpeg-python fails
        if ffmpeg_exe:
            cmd = [
                ffmpeg_exe,
                '-i', tmp.name,
                '-ac', '1',
                '-ar', '16000',
                '-y',  # overwrite output
                wav_path
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode == 0 and os.path.exists(wav_path):
                with open(wav_path, "rb") as f:
                    audio_bytes = f.read()
                os.remove(tmp.name)
                os.remove(wav_path)
                return audio_bytes
        
        # Fallback to ffmpeg-python library
        (
            ffmpeg
            .input(tmp.name)
            .output(wav_path, ac=1, ar=16000)
            .run(quiet=True, overwrite_output=True)
        )

        with open(wav_path, "rb") as f:
            audio_bytes = f.read()

        os.remove(tmp.name)
        if os.path.exists(wav_path):
            os.remove(wav_path)

        return audio_bytes
    except Exception as e:
        # If ffmpeg fails, return empty audio bytes or None
        # This allows training to continue with video-only samples
        # Only print warning occasionally to avoid spam
        import random
        if random.random() < 0.01:  # Print only 1% of warnings
            print(f"Warning: Failed to extract audio from video: {e}")
        os.remove(tmp.name)
        if os.path.exists(wav_path):
            os.remove(wav_path)
        # Return empty audio bytes (will be handled as None in dataset)
        return b""