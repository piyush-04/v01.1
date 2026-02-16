import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from config import DEVICE
from detectors.image_detector import ImageDetector
from fusion.fusion_model import FusionModel

MC_PASSES = 5

def mc_dropout_predict(model, x):
    model.train()  # enable dropout
    preds = []
    with torch.no_grad():
        for _ in range(MC_PASSES):
            logits, _ = model(x)
            preds.append(torch.sigmoid(logits))
    preds = torch.stack(preds)
    mean = preds.mean(dim=0)
    var = preds.var(dim=0)
    return mean, var


def train_semi_supervised(labeled_loader, unlabeled_loader, epochs=10):

    model = ImageDetector().to(DEVICE)
    fusion_model = FusionModel().to(DEVICE)

    optimizer = optim.Adam(
        list(model.parameters()) + list(fusion_model.parameters()),
        lr=1e-4
    )

    criterion = nn.BCEWithLogitsLoss()
    consistency_loss_fn = nn.MSELoss()

    for epoch in range(epochs):

        threshold = 0.99 - (epoch * 0.04)
        threshold = max(threshold, 0.95)

        model.train()

        for (l_batch, u_batch) in zip(labeled_loader, unlabeled_loader):

            # ----- Supervised -----
            x_l = l_batch["image"].to(DEVICE)
            y_l = l_batch["label"].unsqueeze(1).to(DEVICE)

            logits_l, emb_l = model(x_l)
            loss_sup = criterion(logits_l, y_l)

            # ----- Unlabeled -----
            x_u = u_batch["image"].to(DEVICE)

            mean_pred, var_pred = mc_dropout_predict(model, x_u)

            confident_mask = (
                (mean_pred > threshold) | (mean_pred < (1 - threshold))
            ) & (var_pred < 0.01)

            if confident_mask.sum() > 0:
                pseudo_labels = (mean_pred > 0.5).float()
                logits_u, _ = model(x_u)
                loss_pseudo = criterion(
                    logits_u[confident_mask.squeeze()],
                    pseudo_labels[confident_mask.squeeze()]
                )
            else:
                loss_pseudo = torch.tensor(0.0).to(DEVICE)

            # ----- Consistency -----
            logits_u2, _ = model(x_u)
            loss_consistency = consistency_loss_fn(
                torch.sigmoid(logits_u2),
                mean_pred.detach()
            )

            loss = loss_sup + 0.5 * loss_pseudo + 0.2 * loss_consistency

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1} | Threshold {threshold:.3f} | Loss {loss.item():.4f}")

    torch.save(model.state_dict(), "semi_supervised_image.pt")