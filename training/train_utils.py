import random
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_DIR = Path("../data/train_images")
WEIGHTS_DIR = Path("../trained")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(transform, batch_size, num_workers=4):
    """ImageFolder over data/train_images: free = 0, full = 1."""
    dataset = torchvision.datasets.ImageFolder(TRAIN_DIR, transform=transform)
    print(f"{len(dataset)} images, classes {dataset.class_to_idx}")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=DEVICE.type == "cuda",
        persistent_workers=num_workers > 0,
    )


def load_if_exists(model, weights_name):
    path = WEIGHTS_DIR / weights_name
    if path.exists():
        model.load(path)
        print(f"Continuing from {path}")
    else:
        print(f"{path} not found, training from scratch")
    return model


def train(model, loader, optimizer, epochs, weights_name):
    """Train with BCEWithLogitsLoss, save weights whenever the epoch loss improves.

    Returns per-epoch history: {"loss": [...], "accuracy": [...]}.
    """
    criterion = nn.BCEWithLogitsLoss()
    history = {"loss": [], "accuracy": []}
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        start = time.time()
        total_loss, correct, count = 0.0, 0, 0

        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.float().to(DEVICE, non_blocking=True).view(-1, 1)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)
            correct += ((outputs > 0).float() == labels).sum().item()
            count += len(labels)

        epoch_loss = total_loss / count
        epoch_accuracy = correct / count
        history["loss"].append(epoch_loss)
        history["accuracy"].append(epoch_accuracy)

        message = (
            f"Epoch {epoch}/{epochs}  loss {epoch_loss:.4f}  "
            f"accuracy {epoch_accuracy:.4f}  {time.time() - start:.0f}s"
        )
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), WEIGHTS_DIR / weights_name)
            message += "  saved"
        print(message)

    return history


def plot_history(history, title):
    epochs = range(1, len(history["loss"]) + 1)
    fig, (ax_loss, ax_accuracy) = plt.subplots(1, 2, figsize=(10, 4))
    ax_loss.plot(epochs, history["loss"], marker="o")
    ax_loss.set(title="Training loss", xlabel="Epoch", ylabel="BCE loss")
    ax_accuracy.plot(epochs, history["accuracy"], marker="o")
    ax_accuracy.set(title="Training accuracy", xlabel="Epoch", ylabel="Accuracy")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()
