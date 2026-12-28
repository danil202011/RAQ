import unittest

import torch

from enwik9.planes import Index, Predictor, causal_codec, encode, frequencies


class PlaneTest(unittest.TestCase):
    def setUp(self):
        self.ref = b"abcabcabxabcabcabc\xffabcabc\x00" * 4
        self.index = Index(torch.tensor(list(self.ref), dtype=torch.uint8))

    def test_longest_disjoint_counts(self):
        text = self.ref[-6:] + b"abc\xff"
        counts, _ = self.index.examples(torch.tensor(list(text), dtype=torch.uint8))
        expected = torch.zeros_like(counts)
        for i in range(6, len(text)):
            for j in range(6, len(self.ref)):
                k = 0
                while k < 6 and text[i-k-1] == self.ref[j-k-1]:
                    k += 1
                for shift in range(7, -1, -1):
                    bit = (self.ref[j] >> shift) & 1
                    expected[8*(i-6)+7-shift, k, bit] += 1
                    if bit != (text[i] >> shift) & 1:
                        break
        self.assertTrue(torch.equal(counts, expected))

    def test_decode_without_target(self):
        torch.manual_seed(7)
        target = b"xyz\xff\x00abc"
        history = self.ref[-6:]
        c, bits = self.index.examples(torch.tensor(list(history+target)))
        for mode in ('graph', 'plane', 'both'):
            model = Predictor(mode)
            args = model, self.index, history, len(target)
            packed = causal_codec(*args, source=target)
            self.assertEqual(causal_codec(*args, payload=packed), target)
            with self.assertRaises(ValueError):
                causal_codec(*args, payload=packed[:-1])
            # Compare coders using identical single-row floating point inference.
            freq = [frequencies(model, row).item() for row in c.split(1)]
            self.assertEqual(encode(freq, bits.int().tolist()), packed)
