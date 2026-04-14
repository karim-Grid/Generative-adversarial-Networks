"""
Application web Streamlit — entraînement GAN MNIST, génération, visualisation.

Lancer :
  streamlit run app.py
"""
import glob
import os

import numpy as np
import streamlit as st
import torch

from gan_inference import (
    default_checkpoint_path,
    generate_grid_tensor,
    load_generator_state,
    tensor_to_numpy_rgb,
)
from gan_training import train_gan

st.set_page_config(page_title="GAN MNIST", layout="wide", initial_sidebar_state="expanded")

st.title("GAN sur MNIST")
st.caption("Dense ou DCGAN — entraînement, génération d’images et suivi des pertes.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
st.sidebar.markdown("### Appareil")
st.sidebar.write("**{}**".format("CUDA" if device.type == "cuda" else "CPU"))

tab_train, tab_gen, tab_viz = st.tabs(["Entraînement", "Génération", "Résultats"])

with tab_train:
    st.subheader("Paramètres d’entraînement")
    c1, c2, c3 = st.columns(3)
    with c1:
        arch = st.selectbox("Architecture", ("dcgan", "dense"), key="train_arch")
    with c2:
        n_epochs = st.number_input("Époques", 1, 500, 5, help="Pour un test rapide, 1–5 suffisent.")
    with c3:
        batch_size = st.number_input("Taille de batch", 8, 256, 64)

    c4, c5, c6 = st.columns(3)
    with c4:
        lr = st.number_input("Learning rate", 1e-5, 1e-1, 2e-4, format="%.5f")
    with c5:
        latent_dim = st.number_input("latent_dim", 10, 256, 100)
    with c6:
        seed = st.number_input("Graine", 0, 2**31 - 1, 42)

    sample_interval = st.slider(
        "Sauvegarder une grille d’images tous les N lots",
        min_value=10,
        max_value=2000,
        value=200,
        step=10,
    )

    if st.button("Lancer l’entraînement", type="primary", key="btn_train"):
        progress = st.progress(0.0)
        status = st.empty()
        chart_ph = st.empty()
        d_hist, g_hist = [], []
        max_points = 500

        def on_batch(epoch, batch_i, global_step, total_batches, d_loss, g_loss, _gen_cpu):
            frac = min(1.0, float(global_step) / float(max(total_batches, 1)))
            progress.progress(frac)
            status.markdown(
                "**Perte D:** {:.4f} **Perte G:** {:.4f} **Étape:** {}/{}".format(
                    d_loss, g_loss, global_step, total_batches
                )
            )
            d_hist.append(d_loss)
            g_hist.append(g_loss)
            if len(d_hist) > max_points:
                del d_hist[:-max_points]
                del g_hist[:-max_points]
            if len(d_hist) > 1:
                chart_data = {"D": np.array(d_hist), "G": np.array(g_hist)}
                chart_ph.line_chart(chart_data)

        with st.spinner("Entraînement en cours (peut prendre plusieurs minutes)…"):
            try:
                path_g, path_d, loss_png, _log = train_gan(
                    architecture=arch,
                    n_epochs=int(n_epochs),
                    batch_size=int(batch_size),
                    lr=float(lr),
                    latent_dim=int(latent_dim),
                    seed=int(seed),
                    sample_interval=int(sample_interval),
                    on_batch=on_batch,
                    on_batch_every=25,
                )
                progress.progress(1.0)
                st.success("Entraînement terminé.")
                st.markdown("- **Générateur:** `{}`".format(path_g))
                st.markdown("- **Discriminateur:** `{}`".format(path_d))
                st.markdown("- **Courbe:** `{}`".format(loss_png))
            except Exception as e:
                st.error(str(e))
                raise

with tab_gen:
    st.subheader("Générer des chiffres")
    g1, g2, g3 = st.columns(3)
    with g1:
        g_arch = st.selectbox("Architecture", ("dcgan", "dense"), key="gen_arch")
    with g2:
        g_latent = st.number_input("latent_dim", 10, 256, 100, key="gen_latent")
    with g3:
        n_samples = st.number_input("Nombre d’images", 4, 128, 64)

    ckpt_custom = st.text_input(
        "Fichier .pth (vide = models/generator_<arch>.pth)",
        "",
    )
    nrow = st.slider("Colonnes de la grille", 4, 16, 8)

    path = ckpt_custom.strip() or default_checkpoint_path(g_arch)
    if st.button("Générer", type="primary", key="btn_gen"):
        if not os.path.isfile(path):
            st.warning("Fichier introuvable : `{}`. Entraînez d’abord ou indiquez un chemin valide.".format(path))
        else:
            gen = load_generator_state(g_arch, int(g_latent), path, device)
            grid = generate_grid_tensor(gen, int(g_latent), int(n_samples), device, nrow=nrow)
            arr = tensor_to_numpy_rgb(grid)
            st.image(arr, caption="Échantillons générés", use_container_width=True)

with tab_viz:
    st.subheader("Fichiers produits")
    arch_v = st.selectbox("Architecture", ("dcgan", "dense"), key="viz_arch")

    loss_file = "{}_loss.png".format(arch_v)
    if os.path.isfile(loss_file):
        st.markdown("**Courbe de perte** (`{}`)".format(loss_file))
        st.image(loss_file, use_container_width=True)
    else:
        st.info("Aucune courbe `{}` — lancez un entraînement d’abord.".format(loss_file))

    img_dir = os.path.join("images", arch_v)
    if os.path.isdir(img_dir):
        pngs = sorted(glob.glob(os.path.join(img_dir, "*.png")))
        if pngs:
            st.markdown("**Aperçu des grilles sauvegardées** (dernières 12)")
            cols = st.columns(4)
            for idx, p in enumerate(pngs[-12:]):
                with cols[idx % 4]:
                    st.image(p, caption=os.path.basename(p))
        else:
            st.info("Aucune image dans `{}`.".format(img_dir))
    else:
        st.info("Dossier `{}` absent.".format(img_dir))

    np_d = os.path.join("log", "d_loss_{}.npy".format(arch_v))
    np_g = os.path.join("log", "g_loss_{}.npy".format(arch_v))
    if os.path.isfile(np_d) and os.path.isfile(np_g):
        d = np.load(np_d)
        g = np.load(np_g)
        st.markdown("**Statistiques (arrays bruts)** — D: μ={:.4f}, G: μ={:.4f}".format(np.mean(d), np.mean(g)))
