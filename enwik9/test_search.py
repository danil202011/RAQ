import unittest

import torch

from .search import (NULL, fit_actions, fit_sheets, online, predict,
                     predictive_projection, retrieve)


class SearchTest(unittest.TestCase):
    def test_future_changes_do_not_change_prediction(self):
        torch.manual_seed(23)
        x = torch.randn(192, 32)
        costs = torch.randn(192, NULL+1)
        # Allow changes to the target block itself as well as everything later.
        target = 160
        inputs = [(x.clone(), costs.clone()) for _ in range(2)]
        inputs[1][0][target:] *= -5
        inputs[1][1][target:] *= -9
        output = []
        for state, loss in inputs:
            z = predictive_projection(state, loss, 128)
            bank = fit_sheets(z[:128])
            labels = retrieve(z, bank)
            output.append({})
            for name, ids in labels.items():
                table = fit_actions(ids[:128], loss[:128])
                actions = [predict(ids, table), *online(ids, loss)]
                output[-1][name] = torch.stack(actions)[:, :target+1]
        for name in output[0]:
            self.assertTrue(torch.equal(output[0][name], output[1][name]))

    def test_online_matches_serial_memory(self):
        torch.manual_seed(5)
        ids = torch.randint(0, 3, (256,))
        cost = torch.randn(len(ids), NULL+1).double()
        _, actions = online(ids, cost)
        records = [[] for _ in range(3)]
        for t in range(1, len(ids)):
            old = records[ids[t-1]]
            score = 8*cost[max(0, t-128):t].mean(0) + sum(old[-32:])
            self.assertEqual(actions[t], score.argmin())
            old.append(cost[t])
