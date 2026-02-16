import torchvision.transforms as T
import random
import torch

# Weak augmentation
weak_transform = T.Compose([
    T.RandomHorizontalFlip(),
    T.ColorJitter(brightness=0.1, contrast=0.1),
])

# Strong augmentation
strong_transform = T.Compose([
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.4, 0.4, 0.4, 0.1),
    T.RandomRotation(15),
    T.GaussianBlur(kernel_size=3),
    T.RandomErasing(p=0.5)
])

def apply_weak(x):
    return weak_transform(x)

def apply_strong(x):
    return strong_transform(x)