import streamlit as st
import torch
import numpy as np
import mimetypes
from inference import InferenceEngine
from preprocessing.image_preprocessor import preprocess_image
from visualization.gradcam import GradCAM, overlay_heatmap
from detectors.image_detector import ImageDetector
from config import DEVICE

st.set_page_config(layout="wide")

engine = InferenceEngine()

st.title("Multimodal Deepfake Detection")

uploaded = st.file_uploader("Upload file", type=["jpg", "png", "mp4", "wav", "txt"])

if uploaded:

    mime = mimetypes.guess_type(uploaded.name)[0]
    file_bytes = uploaded.read()

    image_tensor = None
    video_tensor = None
    audio_tensor = None
    text_tensor = None

    if mime and "image" in mime:
        img_np = preprocess_image(file_bytes)
        image_tensor = torch.tensor(img_np).unsqueeze(0).to(DEVICE)

    elif mime and "video" in mime:
        from preprocessing.video_preprocessor import extract_frames
        frames = extract_frames(file_bytes)
        video_tensor = torch.tensor(frames).unsqueeze(0).to(DEVICE)

    elif mime and "audio" in mime:
        from preprocessing.audio_preprocessor import preprocess_audio
        audio_np = preprocess_audio(file_bytes)
        # Audio is now 1D array, need to add batch dimension
        audio_tensor = torch.tensor(audio_np, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    elif uploaded.name.endswith(".txt"):
        from preprocessing.text_preprocessor import preprocess_text
        text = file_bytes.decode()
        text_tensor = preprocess_text(text)
        text_tensor = {k: v.to(DEVICE) for k, v in text_tensor.items()}

    prob = engine.predict(
        image=image_tensor,
        video=video_tensor,
        audio=audio_tensor,
        text=text_tensor
    )

    st.metric("Deepfake Probability", f"{prob:.4f}")

    # GradCAM for image
    if image_tensor is not None:
        model = ImageDetector().to(DEVICE)
        model.eval()
        # Use the last convolutional layer in EfficientNet
        # EfficientNet-B4 typically has 'bn2' or 'conv_head' in the last block
        # Access the last block's conv layer
        try:
            target_layer = list(model.encoder.backbone.children())[-1]
            if hasattr(target_layer, 'conv_head'):
                target_layer = target_layer.conv_head
            elif hasattr(target_layer, 'bn2'):
                target_layer = target_layer.bn2
            else:
                # Fallback to the last layer
                target_layer = list(model.encoder.backbone.named_modules())[-1][1]
        except:
            # Fallback: use the projection layer
            target_layer = model.encoder.proj
        
        cam = GradCAM(model, target_layer)
        heatmap = cam.generate(image_tensor)

        img_display = np.transpose(image_tensor.squeeze().cpu().numpy(), (1, 2, 0))
        img_display = (img_display * 255).astype(np.uint8)
        overlay = overlay_heatmap(img_display, heatmap)

        st.image(overlay, caption="Grad-CAM Visualization")