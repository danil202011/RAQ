// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace raq2 {
#include "tables.inc"

using Vector = std::array<double, 4>;
struct Router {
  Vector residual{}, energy{}, previous{}, cross{}, power{};
  std::array<unsigned, 4> bits{};
  unsigned count = 0;

  // Mirror convex_water_filling with one bit per dimension on average.
  void allocate() {
    bits.fill(0);
    for (unsigned k = 0; k < 4; ++k) {
      unsigned best = 0;
      for (unsigned j = 1; j < 4; ++j)
        if (std::max(energy[j], 1e-12) * gain[bits[j]] >
            std::max(energy[best], 1e-12) * gain[bits[best]])
          best = j;
      ++bits[best];
    }
  }

  unsigned finish() {
    // Freeze the layout after calibration so a cell keeps the same meaning.
    if (count < 4096) {
      for (unsigned j = 0; j < 4; ++j)
        energy[j] += residual[j] * residual[j] / 4096.;
      residual = {};
      if (++count == 4096) allocate();
      return 16;  // independent warmup cell
    }
    unsigned cell = 0;
    for (unsigned j = 0; j < 4; ++j) {
      unsigned b = bits[j];
      if (!b) continue;
      double prior = previous[j];
      double pred = prior * std::clamp(cross[j] / (power[j] + 1.), -.95, .95);
      double delta = residual[j] - pred;
      double scale = std::sqrt(std::max(energy[j], 1e-8));
      unsigned n = 1u << b;
      auto t = threshold + n - 1 - b;
      unsigned index = std::lower_bound(t, t + n - 1, delta / scale) - t;
      cell = (cell << b) | index;
      previous[j] = pred + scale * center[n - 1 + index];
      cross[j] = .999 * cross[j] + prior * residual[j];
      power[j] = .999 * power[j] + prior * prior;
      energy[j] += (delta * delta - energy[j]) / 1024.;
    }
    residual = {};
    return cell;
  }
};
} // namespace raq2
