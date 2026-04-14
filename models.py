"""Neural network definitions for the GAN Survey project."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


ARCHITECTURE_IMAGE_SIZES = {
    "dense": 28,
    "dcgan": 32,
}


class DenseGenerator(nn.Module):
    """Simple fully-connected generator for MNIST-sized images."""

    def __init__(self, latent_dim: int, image_shape: Tuple[int, int, int]) -> None:
        super().__init__()
        self.image_shape = image_shape
        output_features = int(np.prod(image_shape))
        self.network = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 512),
            nn.LayerNorm(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 1024),
            nn.LayerNorm(1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, output_features),
            nn.Tanh(),
        )

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        generated = self.network(noise)
        return generated.view(noise.size(0), *self.image_shape)


class DenseDiscriminator(nn.Module):
    """Simple fully-connected discriminator returning logits."""

    def __init__(self, image_shape: Tuple[int, int, int]) -> None:
        super().__init__()
        input_features = int(np.prod(image_shape))
        self.network = nn.Sequential(
            nn.Linear(input_features, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        flattened = images.view(images.size(0), -1)
        return self.network(flattened)


class DCGANGenerator(nn.Module):
    """Convolutional generator producing 32x32 grayscale images."""

    def __init__(
        self,
        latent_dim: int,
        channels: int = 1,
        base_channels: int = 64,
    ) -> None:
        super().__init__()
        hidden_channels = base_channels * 8
        self.project = nn.Sequential(
            nn.Linear(latent_dim, hidden_channels * 4 * 4),
            nn.LayerNorm(hidden_channels * 4 * 4),
            nn.ReLU(inplace=True),
        )
        self.network = nn.Sequential(
            nn.ConvTranspose2d(hidden_channels, base_channels * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, channels, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        projected = self.project(noise)
        projected = projected.view(noise.size(0), -1, 4, 4)
        return self.network(projected)


class DCGANDiscriminator(nn.Module):
    """Convolutional discriminator returning logits for stability."""

    def __init__(self, channels: int = 1, base_channels: int = 64) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(channels, base_channels, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels * 8),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.classifier = nn.Linear(base_channels * 8 * 2 * 2, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images)
        return self.classifier(features.view(images.size(0), -1))


def initialize_weights(module: nn.Module) -> None:
    """Apply a standard GAN-friendly parameter initialization."""
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(module.weight.data, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias.data)
    elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)):
        nn.init.normal_(module.weight.data, mean=1.0, std=0.02)
        nn.init.zeros_(module.bias.data)


def build_models(
    architecture: str,
    latent_dim: int,
    channels: int = 1,
) -> Tuple[nn.Module, nn.Module, int]:
    """Instantiate the generator, discriminator and image size."""
    if architecture == "dense":
        image_size = ARCHITECTURE_IMAGE_SIZES[architecture]
        image_shape = (channels, image_size, image_size)
        generator = DenseGenerator(latent_dim=latent_dim, image_shape=image_shape)
        discriminator = DenseDiscriminator(image_shape=image_shape)
    elif architecture == "dcgan":
        image_size = ARCHITECTURE_IMAGE_SIZES[architecture]
        generator = DCGANGenerator(latent_dim=latent_dim, channels=channels)
        discriminator = DCGANDiscriminator(channels=channels)
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    generator.apply(initialize_weights)
    discriminator.apply(initialize_weights)
    return generator, discriminator, image_size
