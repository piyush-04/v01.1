import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score
from training.multimodal_dataset import MultiModalDataset
from inference import InferenceEngine
from config import DEVICE

def run_cross_dataset_eval(model_weights, test_csv):

    engine = InferenceEngine()

    dataset = MultiModalDataset(test_csv, labeled=True)
    loader = DataLoader(dataset, batch_size=1)

    all_preds = []
    all_labels = []

    for batch in loader:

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

        prob = engine.predict(image=image, video=video, audio=audio, text=text)

        all_preds.append(prob)
        all_labels.append(batch["label"].item())

    auc = roc_auc_score(all_labels, all_preds)
    acc = accuracy_score(all_labels, [p > 0.5 for p in all_preds])

    print("Cross Dataset AUC:", auc)
    print("Cross Dataset Accuracy:", acc)