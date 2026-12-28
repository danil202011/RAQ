"""Choose variable-duration plane codes by minimizing residual plus run bits."""
import numpy as np


def pack_runs(costs, direct=None):
    """Optional direct labels constrain a run to its majority signs or null."""
    if direct is not None:
        bits = (np.asarray(direct)[:, None] >> np.arange(4)) & 1
        votes = np.pad((2*bits-1).cumsum(axis=0), ((1, 0), (0, 0)))
    # A byte specifies either one of 16 sign vectors and a power-of-two
    # duration (0..239), or a run of the unconditioned predictor (240..254).
    n = len(costs)
    cumulative = np.zeros((n + 1, 17), dtype=np.float64)
    np.cumsum(costs, axis=0, out=cumulative[1:])
    best = np.zeros(n + 1)
    previous = np.zeros(n + 1, dtype=np.int64)
    powers = 1 << np.arange(15)
    for end in range(1, n+1):
        left = end - powers[:min(15, end.bit_length())]
        options = best[left, None] + cumulative[end] - cumulative[left]
        if direct is not None:
            signs = votes[end] - votes[left]
            labels = (signs > 0) @ (1 << np.arange(4))
            options[:, :16] = np.where(labels[:, None] == np.arange(16),
                                       options[:, :16], np.inf)
        power, code = divmod(int(options.argmin()), 17)
        best[end] = options[power, code] + 8
        previous[end] = 15*code + power
    out = bytearray()
    while n:
        token = int(previous[n])
        out.append(token)
        n -= 1 << (token % 15)
    return bytes(reversed(out))


def unpack_runs(stream, blocks):
    labels = []
    for value in stream:
        code, power = divmod(value, 15)
        if code > 16 or len(labels) + (1 << power) > blocks:
            raise ValueError('invalid run')
        labels.extend([code] * (1 << power))
    if len(labels) != blocks:
        raise ValueError('incomplete runs')
    return labels


def sign_cost(labels):
    """Choose raw nibbles or compressed XOR innovations, including a mode byte."""
    import zlib
    labels = np.asarray(labels, dtype=np.uint8)
    delta = labels ^ np.r_[np.uint8(0), labels[:-1]]
    delta = np.pad(delta, (0, len(delta) % 2))
    packed = (delta[::2]*16 + delta[1::2]).tobytes()
    return 1 + min(len(packed), len(zlib.compress(packed)))


if __name__ == '__main__':
    import sys
    import torch

    for path in sys.argv[1:]:
        data = torch.load(path, weights_only=True)
        print(path, 'savings in bytes: direct, majority, search before adapter')
        costs = data['costs'].numpy()
        ids = data['direct'].numpy()
        for start, n in [(i*4096, 4096) for i in range(4)] + [(0, len(ids))]:
            c = costs[start:start+n].astype(float)
            labels = ids[start:start+n]
            majority = pack_runs(c, labels)
            payload = pack_runs(c)
            codes = unpack_runs(payload, n)
            def delta(x):
                return (c[:, 16] - c[np.arange(n), x]).sum()/8
            print(round(delta(labels)-sign_cost(labels)),
                  round(delta(unpack_runs(majority, n))-len(majority)),
                  round(delta(codes)-len(payload)),
                  'runs', len(payload), 'skipped', codes.count(16))
