import unittest

import torch

from .pointer import Pointer, replay
from .search import COUNT, DIM, NULL


class PointerTest(unittest.TestCase):
    def test_size_and_learning(self):
        p = Pointer()
        self.assertEqual(p.weights.nbytes, 1024)
        self.assertEqual(p.links.nbytes, 256)
        x = torch.ones(DIM)
        before = p.distribution(x)[12]
        p.update(3, x, 12)
        counts, linear, hybrid = p.lookup(3, x)
        self.assertGreater(linear[12], before)
        self.assertEqual(counts[12], 1)
        self.assertAlmostEqual(hybrid.sum().item(), 1., places=5)

    def test_current_block_is_not_used(self):
        torch.manual_seed(7)
        ids = torch.randint(COUNT, (96,))
        states = torch.randn(96, DIM)
        costs = torch.randn(96, NULL+1)
        original = replay(ids, states, costs)
        ids[60:] = 0
        states[60:] *= -5
        costs[60:] *= -100
        changed = replay(ids, states, costs)
        for a, b in zip(original, changed):
            torch.testing.assert_close(a[:61], b[:61])
