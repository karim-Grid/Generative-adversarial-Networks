"""
Génère des images MNIST à partir d'un générateur entraîné (poids .pth).
Usage:
  python generate.py --architecture dcgan
  python generate.py --architecture dense --output samples_dense.png
"""
import argparse
import os

import torch
from torchvision.utils import save_image

from gan_inference import build_generator, default_checkpoint_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", type=str, default="dcgan", choices=("dcgan", "dense"))
    parser.add_argument("--latent_dim", type=int, default=100)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Chemin vers generator_*.pth (défaut: models/generator_<arch>.pth)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Fichier PNG de sortie (défaut: generated_<arch>.png)",
    )
    parser.add_argument("--n_samples", type=int, default=64, help="Nombre d'images (grille)")
    parser.add_argument("--nrow", type=int, default=8, help="Colonnes dans la grille")
    args = parser.parse_args()

    ckpt = args.checkpoint or default_checkpoint_path(args.architecture)
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(
            "Poids introuvable: {}. Entraînez d'abord avec: python main.py --architecture {}".format(
                ckpt, args.architecture
            )
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = build_generator(args.architecture, args.latent_dim, device)
    loaded = torch.load(ckpt, map_location=device)
    if isinstance(loaded, torch.nn.Module):
        gen = loaded.to(device)
    else:
        gen.load_state_dict(loaded)
    gen.eval()

    z = torch.randn(args.n_samples, args.latent_dim, device=device)
    with torch.no_grad():
        imgs = gen(z)

    out = args.output or "generated_{}.png".format(args.architecture)
    save_image(imgs, out, nrow=args.nrow, normalize=True)
    print("Sauvegardé:", os.path.abspath(out))


if __name__ == "__main__":
    main()
