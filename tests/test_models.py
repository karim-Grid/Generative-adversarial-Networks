import unittest

import torch

from models import build_models


class ModelsTestCase(unittest.TestCase):
    def test_dense_models_have_expected_shapes(self) -> None:
        generator, discriminator, image_size = build_models("dense", latent_dim=16)
        noise = torch.randn(4, 16)
        generated = generator(noise)
        logits = discriminator(generated)

        self.assertEqual(image_size, 28)
        self.assertEqual(tuple(generated.shape), (4, 1, 28, 28))
        self.assertEqual(tuple(logits.shape), (4, 1))

    def test_dcgan_models_have_expected_shapes(self) -> None:
        generator, discriminator, image_size = build_models("dcgan", latent_dim=32)
        noise = torch.randn(4, 32)
        generated = generator(noise)
        logits = discriminator(generated)

        self.assertEqual(image_size, 32)
        self.assertEqual(tuple(generated.shape), (4, 1, 32, 32))
        self.assertEqual(tuple(logits.shape), (4, 1))

    def test_unknown_architecture_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_models("unknown", latent_dim=8)


if __name__ == "__main__":
    unittest.main()
