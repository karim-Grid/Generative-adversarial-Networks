"""Training loop implementation for the GAN Survey project."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

from models import build_models
from utils import ensure_directory, resolve_device, save_history, save_loss_plot, set_seed


@dataclass(slots=True)
class TrainingConfig:
    """Container for all user-facing training options."""

    architecture: str = "dcgan"
    epochs: int = 50
    batch_size: int = 64
    lr: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    latent_dim: int = 100
    sample_interval: int = 400
    checkpoint_interval: int = 0
    num_workers: int = 2
    seed: int = 42
    device: str = "auto"
    data_dir: str = "data"
    output_dir: str = "outputs"
    run_name: str | None = None
    label_smoothing: float = 0.0
    channels: int = 1

    @classmethod
    def from_namespace(cls, namespace: Any) -> "TrainingConfig":
        """Create a validated config from argparse output."""
        config = cls(**vars(namespace))
        config.validate()
        return config

    def validate(self) -> None:
        """Check config values early with helpful errors."""
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.latent_dim < 1:
            raise ValueError("latent_dim must be >= 1")
        if self.sample_interval < 1:
            raise ValueError("sample_interval must be >= 1")
        if self.checkpoint_interval < 0:
            raise ValueError("checkpoint_interval must be >= 0")
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in the range [0, 1)")

    @property
    def resolved_run_name(self) -> str:
        """Return the name used on disk for this experiment."""
        return self.run_name or self.architecture

    @property
    def run_directory(self) -> Path:
        """Return the experiment output directory."""
        return Path(self.output_dir) / self.resolved_run_name


class MNISTGANTrainer:
    """Trainer responsible for data loading, optimization and artifact export."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        set_seed(config.seed)
        self.device = resolve_device(config.device)
        self.criterion = nn.BCEWithLogitsLoss()

        self.generator, self.discriminator, self.image_size = build_models(
            architecture=config.architecture,
            latent_dim=config.latent_dim,
            channels=config.channels,
        )
        self.generator.to(self.device)
        self.discriminator.to(self.device)

        self.optimizer_g = torch.optim.Adam(
            self.generator.parameters(),
            lr=config.lr,
            betas=(config.beta1, config.beta2),
        )
        self.optimizer_d = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=config.lr,
            betas=(config.beta1, config.beta2),
        )

        self.run_dir = ensure_directory(config.run_directory)
        self.checkpoints_dir = ensure_directory(self.run_dir / "checkpoints")
        self.samples_dir = ensure_directory(self.run_dir / "samples")
        self.metrics_dir = ensure_directory(self.run_dir / "metrics")

        self.history: dict[str, list[float]] = {
            "generator_loss": [],
            "discriminator_loss": [],
        }
        self.fixed_noise = torch.randn(25, config.latent_dim, device=self.device)

    def create_dataloader(self) -> DataLoader:
        """Build the MNIST dataloader."""
        dataset = datasets.MNIST(
            root=str(Path(self.config.data_dir) / "mnist"),
            train=True,
            download=True,
            transform=transforms.Compose(
                [
                    transforms.Resize(self.image_size),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,)),
                ]
            ),
        )
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == "cuda",
        )

    def real_labels(self, batch_size: int) -> torch.Tensor:
        """Build the target tensor for real samples."""
        value = 1.0 - self.config.label_smoothing
        return torch.full((batch_size, 1), value, device=self.device)

    def fake_labels(self, batch_size: int) -> torch.Tensor:
        """Build the target tensor for fake samples."""
        return torch.zeros((batch_size, 1), device=self.device)

    def generator_labels(self, batch_size: int) -> torch.Tensor:
        """Build the target tensor used to train the generator."""
        return torch.ones((batch_size, 1), device=self.device)

    def noise(self, batch_size: int) -> torch.Tensor:
        """Sample latent vectors from a standard normal distribution."""
        return torch.randn(batch_size, self.config.latent_dim, device=self.device)

    def save_samples(self, step: int, final: bool = False) -> None:
        """Render a fixed-noise image grid to disk."""
        self.generator.eval()
        with torch.no_grad():
            generated = self.generator(self.fixed_noise)
        filename = "final.png" if final else f"step_{step:06d}.png"
        save_image(
            generated,
            self.samples_dir / filename,
            nrow=5,
            normalize=True,
            value_range=(-1, 1),
        )
        self.generator.train()

    def save_checkpoint(self, step: int, final: bool = False) -> None:
        """Persist model and optimizer state."""
        filename = "final.pt" if final else f"step_{step:06d}.pt"
        checkpoint = {
            "step": step,
            "config": asdict(self.config),
            "generator_state_dict": self.generator.state_dict(),
            "discriminator_state_dict": self.discriminator.state_dict(),
            "optimizer_g_state_dict": self.optimizer_g.state_dict(),
            "optimizer_d_state_dict": self.optimizer_d.state_dict(),
            "history": self.history,
        }
        torch.save(checkpoint, self.checkpoints_dir / filename)

    def save_metrics(self) -> None:
        """Persist scalar metrics and a loss plot."""
        save_history(self.history, self.metrics_dir / "history.json")
        save_loss_plot(
            generator_losses=self.history["generator_loss"],
            discriminator_losses=self.history["discriminator_loss"],
            destination=self.metrics_dir / "losses.png",
            smooth_window=min(100, len(self.history["generator_loss"]) or 1),
        )

    def train(self) -> None:
        """Run the end-to-end training loop."""
        dataloader = self.create_dataloader()
        total_steps = 0

        print(f"Training {self.config.architecture} on {self.device.type}.")
        print(f"Artifacts will be written to: {self.run_dir}")

        for epoch in range(1, self.config.epochs + 1):
            for batch_index, (real_images, _) in enumerate(dataloader, start=1):
                real_images = real_images.to(self.device)
                batch_size = real_images.size(0)

                self.optimizer_d.zero_grad(set_to_none=True)
                real_logits = self.discriminator(real_images)
                real_loss = self.criterion(real_logits, self.real_labels(batch_size))

                generated_images = self.generator(self.noise(batch_size))
                fake_logits = self.discriminator(generated_images.detach())
                fake_loss = self.criterion(fake_logits, self.fake_labels(batch_size))

                discriminator_loss = 0.5 * (real_loss + fake_loss)
                discriminator_loss.backward()
                self.optimizer_d.step()

                self.optimizer_g.zero_grad(set_to_none=True)
                generated_images = self.generator(self.noise(batch_size))
                generator_logits = self.discriminator(generated_images)
                generator_loss = self.criterion(
                    generator_logits,
                    self.generator_labels(batch_size),
                )
                generator_loss.backward()
                self.optimizer_g.step()

                total_steps += 1
                self.history["generator_loss"].append(generator_loss.item())
                self.history["discriminator_loss"].append(discriminator_loss.item())

                if total_steps == 1 or total_steps % self.config.sample_interval == 0:
                    self.save_samples(step=total_steps)
                    print(
                        "epoch={epoch}/{epochs} batch={batch}/{batches} "
                        "step={step} d_loss={d_loss:.4f} g_loss={g_loss:.4f}".format(
                            epoch=epoch,
                            epochs=self.config.epochs,
                            batch=batch_index,
                            batches=len(dataloader),
                            step=total_steps,
                            d_loss=discriminator_loss.item(),
                            g_loss=generator_loss.item(),
                        )
                    )

                if (
                    self.config.checkpoint_interval
                    and total_steps % self.config.checkpoint_interval == 0
                ):
                    self.save_checkpoint(step=total_steps)

        self.save_samples(step=total_steps, final=True)
        self.save_checkpoint(step=total_steps, final=True)
        self.save_metrics()


def train(config: TrainingConfig) -> MNISTGANTrainer:
    """Train a GAN from a config and return the trainer instance."""
    trainer = MNISTGANTrainer(config)
    trainer.train()
    return trainer


def build_default_config(**overrides: Any) -> TrainingConfig:
    """Convenience helper for tests and notebooks."""
    namespace = SimpleNamespace(**{**asdict(TrainingConfig()), **overrides})
    return TrainingConfig.from_namespace(namespace)
