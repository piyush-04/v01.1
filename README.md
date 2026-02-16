## Multimodal Deepfake Detection (v01.0)

This project is a **multimodal deepfake detection system** that uses **image, video, audio, and text** to detect deepfakes.  
It includes:
- **Training pipeline** (semi‑supervised, modality dropout, AV-sync)
- **Inference engine**
- **Streamlit web app** for interactive uploads and GradCAM visualization.

This version corresponds to git tag **`v01.0`**.

---

## 1. Features

- **Modalities**
  - **Image**: EfficientNet backbone (via `timm`)
  - **Video**: Frame encoder + temporal attention
  - **Audio**: Wav2Vec2 (`facebook/wav2vec2-base`)
  - **Text**: DeBERTa-like transformer via Hugging Face
- **Fusion**
  - `FusionModel` combines all embeddings + **audio–video sync score**
  - Handles **missing modalities** in a batch
- **Training**
  - `FolderMultiModalDataset` for folder-based labeled data under `raw/`
  - Semi-supervised training with:
    - Modality dropout
    - MC dropout pseudo-labeling
    - Consistency loss
  - Mixed precision via `torch.amp.autocast('cuda')` + `GradScaler('cuda')`
- **App**
  - `app.py` Streamlit UI
  - Upload: `jpg/png/mp4/wav/txt`
  - Shows deepfake probability, GradCAM heatmap for images

---

## 2. Project Structure

- `app.py` – Streamlit web app
- `inference.py` – `InferenceEngine` that loads **best\_*.pt** models and runs prediction
- `config.py` – global config (device, image size, embed dims, etc.)
- `detectors/` – per‑modality detectors (image, video, audio, text)
- `encoders/` – backbone encoders (EfficientNet, Wav2Vec2, text transformer, video encoder)
- `fusion/fusion_model.py` – multimodal fusion network
- `preprocessing/` – preprocessing for image, video (ffmpeg), audio, text
- `sync/av_sync.py` – audio–video sync score
- `training/`
  - `folder_dataset.py` – folder-based dataset
  - `collate_fn.py` – custom collate function for mixed/missing modalities
  - `full_trainer.py` – main semi‑supervised trainer + checkpointing
  - `train_script.py` – entrypoint for training from folder data
- `visualization/gradcam.py` – GradCAM and heatmap overlay

---

## 3. Setup

From project root:

```bash
python -m venv venv
.\venv\Scripts\activate        # on Windows PowerShell
pip install -r requirements.txt
```

Ensure **ffmpeg** is installed and on PATH (or in a known Windows path).  
The code already tries several common Windows locations and falls back to `ffmpeg-python`.

---

## 4. Data Layout (`raw/` folder)

Training expects a folder layout like:

```text
raw/
  real/
    img_1.jpg
    vid_1.mp4
    audio_1.wav
    text_1.txt
    ...
  fake/
    img_2.jpg
    vid_2.mp4
    audio_2.wav
    text_2.txt
    ...
```

- Folder names = **class labels** (`real`, `fake`, etc.).
- Files can be **image, video, audio, or text**; each file is treated as one sample of that modality.

---

## 5. Training

Main training entrypoint:

```bash
.\venv\Scripts\activate
.\venv\Scripts\python.exe train_script.py
```

What `train_script.py` does:
- Uses `FolderMultiModalDataset` over `raw/`
- Splits into train/val (`VAL_SPLIT = 0.2`)
- Uses `BATCH_SIZE = 1` (safer on 6GB GPUs)
- Trains with `FullTrainer` for `EPOCHS = 10`
- Saves:
  - **Best models**: `best_image.pt`, `best_video.pt`, `best_audio.pt`, `best_text.pt`, `best_fusion.pt`
  - **Checkpoint**: `checkpoint.pt` (all models + optimizer + epoch + best AUC)

Resume training from checkpoint:
- `train_script.py` already calls:

```python
checkpoint_path = "checkpoint.pt"
trainer.train(..., epochs=EPOCHS, resume_from_checkpoint=checkpoint_path)
```

To **start fresh**, delete `checkpoint.pt` before running.

---

## 6. Running the Streamlit App

After models are trained and `best_*.pt` files exist in the project root:

```bash
.\venv\Scripts\activate
.\venv\Scripts\python.exe -m streamlit run app.py
```

Then open in your browser:
- `http://localhost:8501`

The app:
- Instantiates `InferenceEngine` from `inference.py`
- Loads `best_image.pt`, `best_video.pt`, `best_audio.pt`, `best_text.pt`, `best_fusion.pt`
- For images, shows GradCAM heatmap overlay.

---

## 7. Inference Programmatically

Example usage:

```python
import torch
from inference import InferenceEngine
from preprocessing.image_preprocessor import preprocess_image
from config import DEVICE

engine = InferenceEngine()

with open("example.jpg", "rb") as f:
    img_bytes = f.read()

img_np = preprocess_image(img_bytes)
img_tensor = torch.tensor(img_np, dtype=torch.float32).unsqueeze(0).to(DEVICE)

prob = engine.predict(image=img_tensor)
print("Deepfake probability:", prob)
```

You can similarly pass `video`, `audio`, and `text` (tokenized dict) to `predict`.

---

## 8. Versioning

- Current saved version: **`v01.0`** (local git tag)
- Remote repo: `https://github.com/piyush-04/v01.1`

To see versions:

```bash
git log --oneline
git tag
```

