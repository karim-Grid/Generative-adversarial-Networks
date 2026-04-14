"""Command line entry point for training GANs on MNIST."""

from __future__ import annotations

import argparse

from trainer import TrainingConfig, train


def build_parser() -> argparse.ArgumentParser:
    """Create the command line interface."""
    parser = argparse.ArgumentParser(
        description="Train a dense GAN or a DCGAN on the MNIST dataset."
    )
    parser.add_argument(
        "--architecture",
        choices=("dense", "dcgan"),
        default="dcgan",
        help="Model family to train.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of full passes through MNIST.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Mini-batch size used by the dataloader.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-4,
        help="Learning rate used for both optimizers.",
    )
    parser.add_argument(
        "--beta1",
        type=float,
        default=0.5,
        help="Adam beta1 parameter.",
    )
    parser.add_argument(
        "--beta2",
        type=float,
        default=0.999,
        help="Adam beta2 parameter.",
    )
    parser.add_argument(
        "--latent-dim",
        type=int,
        default=100,
        help="Dimension of the latent noise vector.",
    )
    parser.add_argument(
        "--sample-interval",
        type=int,
        default=400,
        help="Save generated samples every N optimization steps.",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=0,
        help="Save intermediate checkpoints every N steps (0 disables it).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="Number of worker processes for the dataloader.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for reproducible runs.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution device. Use 'auto' to select CUDA when available.",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory used to cache the MNIST dataset.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory where checkpoints, plots and sample images are written.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional run name. Defaults to the architecture name.",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="Apply one-sided label smoothing to real labels in [0, 1).",
    )
    return parser


def main() -> None:
    """Parse CLI arguments and run training."""
    parser = build_parser()
    args = parser.parse_args()
    config = TrainingConfig.from_namespace(args)
    train(config)


if __name__ == "__main__":
    main()

