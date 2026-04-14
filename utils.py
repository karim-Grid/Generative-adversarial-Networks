"""Utility helpers shared across training and tests."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested_device: str) -> torch.device:
    """Resolve an execution device from a CLI value."""
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available on this machine.")
    return torch.device(requested_device)


def moving_average(values: Sequence[float] | np.ndarray, window: int) -> np.ndarray:
    """Return a simple moving average as a NumPy array."""
    if window < 1:
        raise ValueError("window must be >= 1")

    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return array

    effective_window = min(window, array.size)
    kernel = np.ones(effective_window, dtype=float) / effective_window
    return np.convolve(array, kernel, mode="valid")


def ensure_directory(path: str | Path) -> Path:
    """Create a directory if needed and return it as a Path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_history(history: dict[str, Iterable[float]], destination: str | Path) -> None:
    """Save training history as JSON."""
    serializable = {
        key: [float(value) for value in values]
        for key, values in history.items()
    }
    Path(destination).write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def save_loss_plot(
    generator_losses: Sequence[float],
    discriminator_losses: Sequence[float],
    destination: str | Path,
    smooth_window: int = 100,
) -> None:
    """Save a PNG plot of generator and discriminator losses."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    generator_curve = moving_average(generator_losses, smooth_window)
    discriminator_curve = moving_average(discriminator_losses, smooth_window)

    plt.figure(figsize=(10, 5))
    plt.plot(discriminator_curve, label="discriminator")
    plt.plot(generator_curve, label="generator")
    plt.xlabel("Training step")
    plt.ylabel("Loss")
    plt.title("GAN training losses")
    plt.legend()
    plt.tight_layout()
    plt.savefig(destination)
    plt.close()