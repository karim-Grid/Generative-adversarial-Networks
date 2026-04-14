"""
Chargement du générateur et génération d'images (UI, scripts).
"""
import os
from typing import Tuple

import numpy as np
import torch
from torchvision.utils import make_grid

from models import GeneratorDCGAN, GeneratorDense


def build_generator(architecture: str, latent_dim: int, device: torch.device):
    channels = 1
    if architecture == "dcgan":
        img_size = 32
        gen = GeneratorDCGAN(latent_dim, img_size, channels=channels).to(device)
    else:
        img_size = 28
        gen = GeneratorDense(latent_dim, (channels, img_size, img_size)).to(device)
    return gen


def load_generator_state(
    architecture: str,
    latent_dim: int,
    checkpoint_path: str,
    device: torch.device,
) -> torch.nn.Module:
    gen = build_generator(architecture, latent_dim, device)
    loaded = torch.load(checkpoint_path, map_location=device)
    if isinstance(loaded, torch.nn.Module):
        gen = loaded.to(device)
    else:
        gen.load_state_dict(loaded)
    gen.eval()
    return gen


def generate_grid_tensor(
    generator: torch.nn.Module,
    latent_dim: int,
    n_samples: int,
    device: torch.device,
    nrow: int = 8,
) -> torch.Tensor:
    z = torch.randn(n_samples, latent_dim, device=device)
    with torch.no_grad():
        imgs = generator(z)
    grid = make_grid(imgs, nrow=nrow, normalize=True)
    return grid


def tensor_to_numpy_rgb(grid: torch.Tensor) -> np.ndarray:
    """Tensor CxHxW [0,1] -> uint8 HxWx3 pour affichage."""
    g = grid.cpu().numpy()
    if g.ndim == 3 and g.shape[0] == 1:
        g = np.repeat(g, 3, axis=0)
    g = np.transpose(g, (1, 2, 0))
    g = np.clip(g * 255.0, 0, 255).astype(np.uint8)
    return g


def default_checkpoint_path(architecture: str) -> str:
    return os.path.join("models", "generator_{}.pth".format(architecture))
