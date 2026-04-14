# GAN Survey

Clean reimplementation of a small MNIST GAN training project. The repository now
contains a from-scratch training pipeline for two architectures:

- `dense`: a fully-connected GAN that works on `28x28` MNIST images
- `dcgan`: a convolutional GAN that upsamples MNIST to `32x32`

## Project structure

```text
.
├── main.py          # CLI entry point
├── models.py        # Dense and DCGAN architectures
├── trainer.py       # Training loop and artifact management
├── utils.py         # Reproducibility, plots and I/O helpers
├── tests/           # Small regression test suite
└── requirements.txt
```

## Requirements

- Python 3.10+
- PyTorch
- torchvision
- NumPy
- matplotlib

Install the dependencies with:

```bash
pip install -r requirements.txt
```

## Usage

Train the convolutional model:

```bash
python3 main.py --architecture dcgan
```

Train the dense model:

```bash
python3 main.py --architecture dense
```

Useful options:

```bash
python3 main.py \
  --architecture dcgan \
  --epochs 20 \
  --batch-size 128 \
  --latent-dim 128 \
  --sample-interval 200 \
  --checkpoint-interval 1000 \
  --run-name dcgan-exp-01
```

## Generated artifacts

Each run writes its outputs under `outputs/<run-name>/`:

- `samples/`: generated image grids saved at regular intervals
- `checkpoints/`: final and optional intermediate checkpoints
- `metrics/history.json`: scalar loss history
- `metrics/losses.png`: loss curves

## Key implementation details

- stable adversarial loss with `BCEWithLogitsLoss`
- deterministic seeding support
- configurable optimizer hyperparameters
- fixed-noise sampling to compare image quality across steps
- checkpoint export with `state_dict()` instead of raw model pickles
- lightweight unit tests for core behavior

## Run the tests

```bash
python3 -m unittest discover -s tests
```

## References

1. Ian Goodfellow et al., *Generative Adversarial Nets*, NeurIPS 2014.
2. Yann LeCun and Corinna Cortes, *MNIST handwritten digit database*, 2010.
