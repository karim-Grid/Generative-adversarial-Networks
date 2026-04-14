import unittest

import numpy as np
import torch

from utils import moving_average, resolve_device, set_seed


class UtilsTestCase(unittest.TestCase):
    def test_moving_average_matches_expected_values(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0]
        averaged = moving_average(values, window=2)
        np.testing.assert_allclose(averaged, np.array([1.5, 2.5, 3.5]))

    def test_moving_average_caps_window_to_series_length(self) -> None:
        values = [2.0, 4.0]
        averaged = moving_average(values, window=10)
        np.testing.assert_allclose(averaged, np.array([3.0]))

    def test_moving_average_rejects_invalid_window(self) -> None:
        with self.assertRaises(ValueError):
            moving_average([1.0, 2.0], window=0)

    def test_seed_reproducibility(self) -> None:
        set_seed(123)
        first = torch.randn(2, 3)
        set_seed(123)
        second = torch.randn(2, 3)
        self.assertTrue(torch.equal(first, second))

    def test_resolve_device_auto_returns_valid_device(self) -> None:
        device = resolve_device("auto")
        self.assertIn(device.type, {"cpu", "cuda"})


if __name__ == "__main__":
    unittest.main()
