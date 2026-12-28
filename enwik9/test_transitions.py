import unittest

import torch

from .pointer import replay
from .search import COUNT, DIM, NULL, RANK, fit_sheets, retrieve
from .transitions import Directions


class DirectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.x = torch.randn(320, DIM)
        self.costs = torch.randn(len(self.x), NULL+1)
        self.bank, self.tangents = fit_sheets(self.x[:192], with_tangents=True)

    def test_complement_preserves_geometry(self):
        normal = self.bank[3]
        tangent = self.tangents
        project = normal @ normal.mT + tangent @ tangent.mT
        torch.testing.assert_close(project, torch.eye(DIM).expand(COUNT, -1, -1))
        self.assertEqual(normal.nbytes, tangent.nbytes)
        directions = Directions(self.bank)
        self.assertEqual(directions.incoming.nbytes, 512)
        self.assertEqual(directions.outgoing.nbytes, 512)

    def test_updates_are_causal(self):
        ids, states = retrieve(self.x, self.bank, return_states=True)
        a = replay(ids['rerank'], states, self.costs, routes=Directions(self.bank))
        self.x[240:] *= -5
        self.costs[240:] *= -20
        ids, states = retrieve(self.x, self.bank, return_states=True)
        b = replay(ids['rerank'], states, self.costs, routes=Directions(self.bank))
        for first, second in zip(a, b):
            torch.testing.assert_close(first[:241], second[:241])

    def test_fast_transition_matches_reference(self):
        try:
            from .full_replay import route
        except ModuleNotFoundError as e:
            if e.name == 'numba':
                self.skipTest('requires numba')
            raise
        labels, states = retrieve(self.x, self.bank, return_states=True)
        ids = labels['rerank']
        tangent = self.tangents.contiguous()
        normalized = (states/states.square().mean(1, keepdim=True).sqrt().clamp_min(.01)).clamp(-3,3)
        for reduced in (False, True):
            router = Directions((*self.bank[:3], tangent)) if reduced else None
            expected, _ = replay(ids, states, self.costs, routes=router)
            actual = route(ids.numpy(), normalized.numpy(), tangent.numpy(),
                           self.costs.numpy(), reduced)
            torch.testing.assert_close(torch.from_numpy(actual).long(), expected[:, 0 if reduced else 2])


if __name__ == '__main__':
    unittest.main()
