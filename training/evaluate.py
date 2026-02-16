import torch
from sklearn.metrics import roc_auc_score, accuracy_score

def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            logits = model(batch)
            probs = torch.sigmoid(logits)

            all_preds.extend(probs.cpu().numpy())
            all_labels.extend(batch["label"].cpu().numpy())

    auc = roc_auc_score(all_labels, all_preds)
    acc = accuracy_score(all_labels, (torch.tensor(all_preds) > 0.5).int())

    return {"AUC": auc, "Accuracy": acc}