import unittest

import numpy as np
import torch

from .concept_fit import score
from .runs import pack_runs, unpack_runs
from .semantic import ByteModel
from .semantic_codec import archive


class RunTest(unittest.TestCase):
    def test_runs(self):
        cost = np.zeros((12, 17))
        cost[:8, 3] = -20
        cost[8:, 16] = -20
        self.assertEqual(unpack_runs(pack_runs(cost), 12), [3]*8 + [16]*4)
        majority = pack_runs(cost, np.full(12, 2))
        self.assertNotIn(3, unpack_runs(majority, 12))
        for bad in (b'', bytes([255]), bytes([14])):
            with self.assertRaises(ValueError):
                unpack_runs(bad, 12)

    def test_search_and_archive(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        model = ByteModel('base')
        quant = torch.randint(-127, 128, (4, 64), dtype=torch.int8)
        aux = dict(quant=quant, scale=.001)
        for raw in (b'', b'wiki' * 513):
            costs = score(model, raw, aux, 'cpu')
            runs = (.001, quant, pack_runs(costs.numpy()))
            packed = archive(raw, model, runs=runs)
            self.assertEqual(archive(packed), raw)
