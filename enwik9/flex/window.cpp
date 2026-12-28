// SPDX-License-Identifier: GPL-3.0-only
#include "replay.cpp"

// Recompute the blend online from decoded bits, starting with the same
// open interval. The caller supplies only forced bits and predictor traces.
extern "C" int decode_window(State *initial, State *end, U n, const U *p,
                             const float *q, const Byte *forced, Byte *decoded,
                             const Byte *wire, size_t size) {
  State s = *initial;
  auto &r = s.trial;
  size_t cursor = 0;
  auto next = [&]() -> Byte {
    size_t i = cursor++;
    if (i < size)
      return wire[i];
    return i - size < 4 ? Byte(end->trial.lo >> (24 - 8 * (i - size))) : 0;
  };
  U x = 0;
  for (int j = 0; j < 4; j++)
    x = x * 256 + next();
  for (U i = 0; i < n; i++) {
    U value = 0;
    for (U d = 0; d < 8; d++) {
      U j = i * 8 + d, a = p[j], bit;
      if (!a)
        bit = (forced[i] >> (7 - d)) & 1;
      else {
        U conf = min(a, 0u - a);
        auto &cell = s.cells[4 * d + (conf < 1155086029u) +
                             (conf < 203692574u) + (conf < 10619804u)];
        // Blend.step returns the prior probability before applying the label.
        auto prior = cell;
        U b = prior.step(a, q[j], 0);
        U split = r.split(b);
        bit = x <= split;
        if (cell.step(a, q[j], bit) != b)
          return 1;
        if (bit)
          r.hi = split;
        else
          r.lo = split + 1;
        while ((r.lo ^ r.hi) < (1u << 24)) {
          x = x * 256 + next();
          r.lo <<= 8;
          r.hi = r.hi * 256 + 255;
        }
      }
      value = value * 2 + bit;
    }
    decoded[i] = value;
  }
  return cursor == size + 4 && x == end->trial.lo && r.lo == x &&
                 r.hi == end->trial.hi
             ? 0
             : 2;
}
