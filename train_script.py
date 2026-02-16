import torch
from torch.utils.data import DataLoader
from training.folder_dataset import FolderMultiModalDataset
from training.full_trainer import FullTrainer
from training.collate_fn import custom_collate_fn
from sklearn.model_selection import train_test_split
import os

# Configuration
DATA_DIR = "raw"
BATCH_SIZE = 1
EPOCHS = 10
VAL_SPLIT = 0.2

print("Loading dataset...")
# Load full dataset
full_dataset = FolderMultiModalDataset(DATA_DIR, labeled=True)

# Split into train and validation
dataset_size = len(full_dataset)
indices = list(range(dataset_size))
train_indices, val_indices = train_test_split(indices, test_size=VAL_SPLIT, random_state=42)

# Create subset datasets
train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
val_dataset = torch.utils.data.Subset(full_dataset, val_indices)

# Create data loaders with custom collate function
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, collate_fn=custom_collate_fn)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=custom_collate_fn)

# For semi-supervised, use same train loader as unlabeled
unlabeled_loader = train_loader

print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

# Initialize trainer
print("Initializing trainer...")
trainer = FullTrainer()

# Train (resume from checkpoint if exists)
checkpoint_path = "checkpoint.pt"
print("Starting training...")
trainer.train(train_loader, unlabeled_loader, val_loader, epochs=EPOCHS, resume_from_checkpoint=checkpoint_path)

print("Training completed!")
