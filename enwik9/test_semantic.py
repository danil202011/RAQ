import random
import unittest

import torch

from .semantic import ByteModel, MODES
from .semantic_codec import archive


class TestArchive(unittest.TestCase):
    def test_roundtrip(self):
        torch.manual_seed(42)
        raw = random.Random(1).randbytes(256 * 130 + 5)
        for mode in MODES:
            with self.subTest(mode=mode):
                m = ByteModel(mode).eval()
                for sample in (b'', raw):
                    encoded = archive(sample, m)
                    self.assertEqual(archive(encoded), sample)
                with self.assertRaises(ValueError):
                    archive(encoded[:-20])

    def test_only_binary_codes_cross_bottleneck(self):
        model = ByteModel('adaptive').eval()
        y = torch.randint(0, 256, (8, 256))
        with torch.no_grad():
            logits, q = model(y)
            self.assertEqual(q.shape, (8, 16))
            self.assertTrue((q.abs() == 1).all())
            # The decoder may see all codes but no future literal bytes.
            x = model.embed(torch.full((8, 1), 256)) + model.condition(q)[:, :1]
            first = model.out(model.gru(x)[0])
            torch.testing.assert_close(first, logits[:, :1])
