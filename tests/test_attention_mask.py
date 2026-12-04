import unittest

import torch

from src.attention import MultiHeadAttention


class AttentionMaskTests(unittest.TestCase):
    def test_masked_value_does_not_change_the_output(self):
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype), torch.no_grad():
                layer = MultiHeadAttention(embed_dim=4, heads=2).to(dtype)
                x = torch.arange(8, dtype=dtype).reshape(1, 2, 4)
                mask = torch.tensor([True, False])
                actual = layer(x, x, x, mask)
                expected = layer(x[:, :1], x, x[:, :1])
                self.assertTrue(torch.isfinite(actual).all())
                torch.testing.assert_close(actual, expected)
