"""
Entraînement GAN MNIST — logique partagée entre CLI (main.py) et l'app Streamlit.
"""
import os
import random
from typing import Callable, Optional, Tuple

import numpy as np
import torch
from torchvision.utils import save_image
import torchvision.transforms as transforms
from torchvision import datasets
import matplotlib.pyplot as plt

from models import GeneratorDCGAN, GeneratorDense, DiscriminatorDCGAN, DiscriminatorDense
from utils import mov_avg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


BatchCallback = Optional[
    Callable[[int, int, int, int, float, float, torch.Tensor], None]
]


def train_gan(
    architecture: str = "dcgan",
    n_epochs: int = 200,
    batch_size: int = 64,
    lr: float = 2e-4,
    latent_dim: int = 100,
    seed: int = 42,
    sample_interval: int = 400,
    data_root: str = "data/mnist",
    on_batch: BatchCallback = None,
    on_batch_every: int = 1,
) -> Tuple[str, str, str, str]:
    """
    Entraîne G + D, sauvegarde poids, courbes et échantillons.
    Retourne (chemin_gen, chemin_disc, chemin_loss_png, chemin_log_dir).
    """
    set_seed(seed)
    os.makedirs("images/{}".format(architecture), exist_ok=True)
    os.makedirs(data_root, exist_ok=True)
    os.makedirs("log", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    channels = 1
    if architecture == "dcgan":
        img_size = 32
    elif architecture == "dense":
        img_size = 28
    else:
        raise ValueError('architecture doit être "dense" ou "dcgan"')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_shape = (channels, img_size, img_size)

    dataloader = torch.utils.data.DataLoader(
        datasets.MNIST(
            data_root,
            train=True,
            download=True,
            transform=transforms.Compose(
                [
                    transforms.Resize(img_size),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5], [0.5]),
                ]
            ),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    adversarial_loss = torch.nn.BCELoss()

    if architecture == "dcgan":
        generator = GeneratorDCGAN(latent_dim, img_size, channels=channels).to(device)
        discriminator = DiscriminatorDCGAN(img_size, channels=1).to(device)
    else:
        generator = GeneratorDense(latent_dim, img_shape).to(device)
        discriminator = DiscriminatorDense(img_shape).to(device)

    optimizer_G = torch.optim.Adam(generator.parameters(), lr=lr)
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=lr)

    d_loss_list = []
    g_loss_list = []
    total_batches = n_epochs * len(dataloader)

    for epoch in range(n_epochs):
        for i, (imgs, _) in enumerate(dataloader):
            valid = torch.Tensor(imgs.size(0), 1).fill_(1.0).to(device)
            fake = torch.Tensor(imgs.size(0), 1).fill_(0.0).to(device)
            real_imgs = imgs.to(device)

            optimizer_G.zero_grad()
            z = torch.randn(imgs.shape[0], latent_dim, device=device)
            gen_imgs = generator(z)
            g_loss = adversarial_loss(discriminator(gen_imgs), valid)
            g_loss.backward()
            optimizer_G.step()

            optimizer_D.zero_grad()
            real_loss = adversarial_loss(discriminator(real_imgs), valid)
            fake_loss = adversarial_loss(discriminator(gen_imgs.detach()), fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()

            d_loss_list.append(d_loss.item())
            g_loss_list.append(g_loss.item())

            batches_done = epoch * len(dataloader) + i
            if batches_done % sample_interval == 0:
                save_image(
                    gen_imgs.data[:25],
                    "images/{}/{}.png".format(architecture, batches_done),
                    nrow=5,
                    normalize=True,
                )

            if on_batch is not None:
                global_step = batches_done + 1
                if global_step == 1 or (global_step % max(1, on_batch_every)) == 0:
                    on_batch(
                        epoch,
                        i,
                        global_step,
                        total_batches,
                        d_loss.item(),
                        g_loss.item(),
                        gen_imgs.detach().cpu(),
                    )

    path_g = "models/generator_{}.pth".format(architecture)
    path_d = "models/discriminator_{}.pth".format(architecture)
    torch.save(generator.state_dict(), path_g)
    torch.save(discriminator.state_dict(), path_d)

    d_arr = np.array(d_loss_list)
    g_arr = np.array(g_loss_list)
    np.save("log/d_loss_{}.npy".format(architecture), d_arr)
    np.save("log/g_loss_{}.npy".format(architecture), g_arr)

    d_smooth = np.array(list(mov_avg(d_arr, 400)))
    g_smooth = np.array(list(mov_avg(g_arr, 400)))

    loss_png = "{}_loss.png".format(architecture)
    plt.figure(figsize=(8, 4))
    plt.plot(d_smooth, label="Discriminateur")
    plt.plot(g_smooth, label="Générateur")
    plt.legend()
    plt.xlabel("Itération (fenêtre lissée)")
    plt.ylabel("BCE")
    plt.tight_layout()
    plt.savefig(loss_png)
    plt.close()

    return path_g, path_d, loss_png, "log"
