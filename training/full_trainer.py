import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import random

from config import DEVICE
from detectors.image_detector import ImageDetector
from detectors.video_detector import VideoDetector
from detectors.audio_detector import AudioDetector
from detectors.text_detector import TextDetector
from fusion.fusion_model import FusionModel
from sync.av_sync import compute_av_sync
import os

MC_PASSES = 5
MODALITY_DROPOUT_PROB = 0.3


class FullTrainer:

    def __init__(self):

        self.image_model = ImageDetector().to(DEVICE)
        self.video_model = VideoDetector().to(DEVICE)
        self.audio_model = AudioDetector().to(DEVICE)
        self.text_model = TextDetector().to(DEVICE)
        self.fusion_model = FusionModel().to(DEVICE)

        self.scaler = GradScaler('cuda')

        self.optimizer = optim.AdamW(
            list(self.image_model.parameters()) +
            list(self.video_model.parameters()) +
            list(self.audio_model.parameters()) +
            list(self.text_model.parameters()) +
            list(self.fusion_model.parameters()),
            lr=1e-4,
            weight_decay=1e-4
        )

        self.criterion = nn.BCEWithLogitsLoss()

    # -----------------------------------------
    # MC DROPOUT
    # -----------------------------------------
    def mc_dropout(self, image, video, audio, text):

        preds = []

        for _ in range(MC_PASSES):
            logits = self.forward_modalities(image, video, audio, text, train_mode=True)
            if logits is None:
                # If no modalities, return None
                return None, None
            preds.append(torch.sigmoid(logits))

        preds = torch.stack(preds)
        mean = preds.mean(dim=0)
        var = preds.var(dim=0)
        return mean, var

    # -----------------------------------------
    # FORWARD PASS
    # -----------------------------------------
    def forward_modalities(self, image, video, audio, text, train_mode=True):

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
        
        # If fusion model returns None (no modalities), return None
        if logits is None:
            return None

        return logits

    # -----------------------------------------
    # MODALITY DROPOUT
    # -----------------------------------------
    def apply_modality_dropout(self, image, video, audio, text):

        if random.random() < MODALITY_DROPOUT_PROB:
            image = None
        if random.random() < MODALITY_DROPOUT_PROB:
            video = None
        if random.random() < MODALITY_DROPOUT_PROB:
            audio = None
        if random.random() < MODALITY_DROPOUT_PROB:
            text = None

        return image, video, audio, text

    # -----------------------------------------
    # TRAIN
    # -----------------------------------------
    def train(self, labeled_loader, unlabeled_loader, val_loader, epochs=15, resume_from_checkpoint=None):

        best_auc = 0.0
        start_epoch = 0
        
        # Load checkpoint if resuming
        if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
            print(f"Loading checkpoint from {resume_from_checkpoint}...")
            checkpoint = torch.load(resume_from_checkpoint, map_location=DEVICE)
            self.image_model.load_state_dict(checkpoint['image_model'])
            self.video_model.load_state_dict(checkpoint['video_model'])
            self.audio_model.load_state_dict(checkpoint['audio_model'])
            self.text_model.load_state_dict(checkpoint['text_model'])
            self.fusion_model.load_state_dict(checkpoint['fusion_model'])
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            start_epoch = checkpoint['epoch'] + 1
            best_auc = checkpoint.get('best_auc', 0.0)
            print(f"Resuming from epoch {start_epoch}, best AUC: {best_auc:.4f}")

        for epoch in range(start_epoch, epochs):

            threshold = max(0.99 - epoch * 0.03, 0.95)

            self.image_model.train()
            self.video_model.train()
            self.audio_model.train()
            self.text_model.train()
            self.fusion_model.train()

            loop = tqdm(zip(labeled_loader, unlabeled_loader),
                        total=min(len(labeled_loader), len(unlabeled_loader)))
            
            # Clear cache periodically
            if epoch % 2 == 0 and hasattr(torch.cuda, 'empty_cache'):
                torch.cuda.empty_cache()

            for labeled_batch, unlabeled_batch in loop:

                image_l = labeled_batch.get("image")
                video_l = labeled_batch.get("video")
                audio_l = labeled_batch.get("audio")
                text_l = labeled_batch.get("text")
                y_l = labeled_batch["label"].unsqueeze(1).to(DEVICE)
                
                # Skip batch if no modalities are present
                if image_l is None and video_l is None and audio_l is None and text_l is None:
                    continue

                image_u = unlabeled_batch.get("image")
                video_u = unlabeled_batch.get("video")
                audio_u = unlabeled_batch.get("audio")
                text_u = unlabeled_batch.get("text")

                if image_l is not None:
                    image_l = image_l.to(DEVICE)
                if video_l is not None:
                    video_l = video_l.to(DEVICE)
                if audio_l is not None:
                    audio_l = audio_l.to(DEVICE)
                if text_l is not None:
                    text_l = {k: v.to(DEVICE) for k, v in text_l.items()}

                if image_u is not None:
                    image_u = image_u.to(DEVICE)
                if video_u is not None:
                    video_u = video_u.to(DEVICE)
                if audio_u is not None:
                    audio_u = audio_u.to(DEVICE)
                if text_u is not None:
                    text_u = {k: v.to(DEVICE) for k, v in text_u.items()}

                # ---- Modality dropout
                image_l, video_l, audio_l, text_l = \
                    self.apply_modality_dropout(image_l, video_l, audio_l, text_l)

                with autocast('cuda'):

                    # ----- Supervised
                    logits_l = self.forward_modalities(
                        image_l, video_l, audio_l, text_l
                    )
                    
                    # Skip if no valid logits (all modalities None)
                    if logits_l is None or logits_l.numel() == 0:
                        continue
                    
                    # Ensure batch sizes match
                    batch_size = logits_l.shape[0]
                    if y_l.shape[0] != batch_size:
                        y_l = y_l[:batch_size]
                    
                    # Ensure logits require gradients
                    if not logits_l.requires_grad:
                        # This shouldn't happen, but if it does, skip this batch
                        continue
                    
                    loss_sup = self.criterion(logits_l, y_l)

                    # ----- Pseudo-labeling
                    mean_pred, var_pred = self.mc_dropout(
                        image_u, video_u, audio_u, text_u
                    )
                    
                    # Handle case where mc_dropout returns None (no modalities)
                    if mean_pred is None or var_pred is None:
                        loss_pseudo = torch.tensor(0.0, device=DEVICE)
                        loss_consistency = torch.tensor(0.0, device=DEVICE)
                        loss = loss_sup
                    else:
                        confident_mask = (
                            (mean_pred > threshold) |
                            (mean_pred < 1 - threshold)
                        ) & (var_pred < 0.01)

                        if confident_mask.sum() > 0:
                            pseudo_labels = (mean_pred > 0.5).float()
                            logits_u = self.forward_modalities(
                                image_u, video_u, audio_u, text_u
                            )
                            
                            if logits_u is None:
                                loss_pseudo = torch.tensor(0.0, device=DEVICE)
                            else:
                                # Ensure batch sizes match
                                batch_size_u = logits_u.shape[0]
                                if mean_pred.shape[0] != batch_size_u:
                                    mean_pred = mean_pred[:batch_size_u]
                                    var_pred = var_pred[:batch_size_u]
                                    confident_mask = (
                                        (mean_pred > threshold) |
                                        (mean_pred < 1 - threshold)
                                    ) & (var_pred < 0.01)
                                    pseudo_labels = (mean_pred > 0.5).float()
                                
                                if confident_mask.sum() > 0:
                                    loss_pseudo = self.criterion(
                                        logits_u[confident_mask.squeeze()],
                                        pseudo_labels[confident_mask.squeeze()]
                                    )
                                else:
                                    loss_pseudo = torch.tensor(0.0, device=DEVICE)
                        else:
                            loss_pseudo = torch.tensor(0.0, device=DEVICE)

                        # ----- Consistency
                        logits_u2 = self.forward_modalities(
                            image_u, video_u, audio_u, text_u
                        )
                        
                        if logits_u2 is None:
                            loss_consistency = torch.tensor(0.0, device=DEVICE)
                        else:
                            # Ensure batch sizes match
                            batch_size_u2 = logits_u2.shape[0]
                            if mean_pred.shape[0] != batch_size_u2:
                                mean_pred = mean_pred[:batch_size_u2]
                            
                            loss_consistency = nn.functional.mse_loss(
                                torch.sigmoid(logits_u2),
                                mean_pred.detach()
                            )

                        loss = loss_sup + 0.5 * loss_pseudo + 0.2 * loss_consistency
                    
                    # Ensure loss requires grad
                    if not loss.requires_grad:
                        loss = loss.detach().requires_grad_(True)

                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                
                # Clear CUDA cache periodically to prevent OOM
                if hasattr(torch.cuda, 'empty_cache'):
                    torch.cuda.empty_cache()

                loop.set_description(f"Epoch {epoch+1}")
                loop.set_postfix(loss=loss.item())

            # ---- Validation
            val_auc = self.validate(val_loader)
            print(f"Epoch {epoch+1} | Val AUC: {val_auc:.4f}")

            if val_auc > best_auc:
                best_auc = val_auc
                torch.save(self.fusion_model.state_dict(), "best_fusion.pt")
                torch.save(self.image_model.state_dict(), "best_image.pt")
                torch.save(self.video_model.state_dict(), "best_video.pt")
                torch.save(self.audio_model.state_dict(), "best_audio.pt")
                torch.save(self.text_model.state_dict(), "best_text.pt")
                print("Best model saved.")
            
            # Save checkpoint after each epoch
            checkpoint = {
                'epoch': epoch,
                'image_model': self.image_model.state_dict(),
                'video_model': self.video_model.state_dict(),
                'audio_model': self.audio_model.state_dict(),
                'text_model': self.text_model.state_dict(),
                'fusion_model': self.fusion_model.state_dict(),
                'optimizer': self.optimizer.state_dict(),
                'best_auc': best_auc
            }
            torch.save(checkpoint, "checkpoint.pt")
            print(f"Checkpoint saved (epoch {epoch+1})")

    # -----------------------------------------
    # VALIDATION
    # -----------------------------------------
    def validate(self, loader):

        self.image_model.eval()
        self.video_model.eval()
        self.audio_model.eval()
        self.text_model.eval()
        self.fusion_model.eval()

        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in loader:

                image = batch.get("image")
                video = batch.get("video")
                audio = batch.get("audio")
                text = batch.get("text")
                label = batch["label"]

                if image is not None:
                    image = image.to(DEVICE)
                if video is not None:
                    video = video.to(DEVICE)
                if audio is not None:
                    audio = audio.to(DEVICE)
                if text is not None:
                    text = {k: v.to(DEVICE) for k, v in text.items()}

                logits = self.forward_modalities(image, video, audio, text)
                
                # Skip if logits is None (no modalities)
                if logits is None:
                    continue
                
                probs = torch.sigmoid(logits)

                all_preds.extend(probs.cpu().numpy())
                all_labels.extend(label.numpy())

        if len(all_preds) == 0 or len(all_labels) == 0:
            print("Warning: No valid predictions for validation. Returning 0.0 AUC.")
            return 0.0
        
        return roc_auc_score(all_labels, all_preds)