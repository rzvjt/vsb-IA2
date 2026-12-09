import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_DIR = Path("../data/GAN_train")
OUTPUT_DIR = Path("../data/GAN_generated/full")
WEIGHTS_DIR = Path("../trained")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(img_size, batch_size, num_workers=4):
    """Images from data/GAN_train, resized to img_size x img_size and scaled to [-1, 1]."""
    transform = T.Compose([
        T.Resize(img_size),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    dataset = torchvision.datasets.ImageFolder(TRAIN_DIR, transform=transform)
    print(f"{len(dataset)} images")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=DEVICE.type == "cuda",
        persistent_workers=num_workers > 0,
        drop_last=True,
    )


def load_if_exists(model, weights_name):
    path = WEIGHTS_DIR / weights_name
    if path.exists():
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        print(f"Continuing from {path}")
    else:
        print(f"{path} not found, training from scratch")
    return model.to(DEVICE)


def train_gan(generator, discriminator, loader, epochs, latent_size, lr=2e-4, beta1=0.5, preview_count=16):
    """Standard DCGAN training. Returns per-iteration losses and a preview grid
    per epoch, generated from the same fixed noise so epochs can be compared."""
    criterion = nn.BCELoss()
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=lr, betas=(beta1, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(beta1, 0.999))
    fixed_noise = torch.randn(preview_count, latent_size, 1, 1, device=DEVICE)
    history = {"g_loss": [], "d_loss": [], "previews": []}

    for epoch in range(1, epochs + 1):
        generator.train()
        discriminator.train()
        start = time.time()

        for real, _ in loader:
            real = real.to(DEVICE, non_blocking=True)
            batch = real.size(0)
            ones = torch.ones(batch, device=DEVICE)
            zeros = torch.zeros(batch, device=DEVICE)

            # Discriminator: real -> 1, fake -> 0
            optimizer_d.zero_grad()
            fake = generator(torch.randn(batch, latent_size, 1, 1, device=DEVICE))
            loss_d = criterion(discriminator(real).view(-1), ones) + criterion(
                discriminator(fake.detach()).view(-1), zeros
            )
            loss_d.backward()
            optimizer_d.step()

            # Generator: make the discriminator say 1 for fakes
            optimizer_g.zero_grad()
            loss_g = criterion(discriminator(fake).view(-1), ones)
            loss_g.backward()
            optimizer_g.step()

            history["d_loss"].append(loss_d.item())
            history["g_loss"].append(loss_g.item())

        with torch.no_grad():
            generator.eval()
            history["previews"].append(generator(fixed_noise).cpu())

        n = len(loader)
        print(
            f"Epoch {epoch}/{epochs}  D loss {np.mean(history['d_loss'][-n:]):.3f}  "
            f"G loss {np.mean(history['g_loss'][-n:]):.3f}  {time.time() - start:.0f}s"
        )

    return history


def plot_losses(history, title):
    plt.figure(figsize=(10, 4))
    plt.plot(history["d_loss"], label="Discriminator", alpha=0.7)
    plt.plot(history["g_loss"], label="Generator", alpha=0.7)
    plt.xlabel("Iteration")
    plt.ylabel("BCE loss")
    plt.title(title)
    plt.legend()
    plt.show()


def show_images(images, title, nrow=8):
    """Show a batch of [-1, 1] images as a grid."""
    grid = torchvision.utils.make_grid(images, nrow=nrow, padding=2, normalize=True, value_range=(-1, 1))
    plt.figure(figsize=(8, 8))
    plt.axis("off")
    plt.title(title)
    plt.imshow(grid.permute(1, 2, 0))
    plt.show()


def show_progress(history, title, epochs_to_show=4):
    """Preview grids from evenly spaced epochs, one row per epoch."""
    count = len(history["previews"])
    picks = sorted({round(i * (count - 1) / max(epochs_to_show - 1, 1)) for i in range(epochs_to_show)})
    rows = torch.cat([history["previews"][i][:8] for i in picks])
    show_images(rows, f"{title}: epochs {', '.join(str(i + 1) for i in picks)}", nrow=8)


@torch.no_grad()
def generate(generator, count, latent_size):
    generator.eval()
    return generator(torch.randn(count, latent_size, 1, 1, device=DEVICE)).cpu()


def save_images(images, prefix):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pixels = ((images * 0.5 + 0.5).clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).numpy()
    for i, img in enumerate(pixels, start=1):
        Image.fromarray(img).save(OUTPUT_DIR / f"{prefix}_{i}.png")
    print(f"Saved {len(pixels)} images to {OUTPUT_DIR}")
