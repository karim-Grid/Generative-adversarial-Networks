import argparse

from gan_training import train_gan


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_epochs", type=int, default=200, help="number of epochs of training")
    parser.add_argument("--batch_size", type=int, default=64, help="size of the batches")
    parser.add_argument("--lr", type=float, default=0.0002, help="adam: learning rate")
    parser.add_argument(
        "--architecture",
        type=str,
        default="dcgan",
        help='The architecture to use: "dense" or "dcgan"',
    )
    parser.add_argument("--latent_dim", type=int, default=100, help="dimension of the latent space")
    parser.add_argument("--seed", type=int, default=42, help="random seed for reproducibility")
    parser.add_argument(
        "--sample_interval",
        type=int,
        default=400,
        help="save sample grid every N batches",
    )
    args = parser.parse_args()

    print("Creating model and training...")
    path_g, path_d, loss_png, log_dir = train_gan(
        architecture=args.architecture,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        latent_dim=args.latent_dim,
        seed=args.seed,
        sample_interval=args.sample_interval,
    )
    print("Terminé.")
    print("  Générateur:", path_g)
    print("  Discriminateur:", path_d)
    print("  Courbe:", loss_png)
    print("  Logs:", log_dir)
