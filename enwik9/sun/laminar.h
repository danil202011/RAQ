// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace laminar {
#include "laminar.inc"
using Vector = std::array<double, 4>;
inline double dot(const double *a, const Vector &b) {
  double sum = 0;
  for (unsigned j = 0; j < 4; ++j) sum += a[j] * b[j];
  return sum;
}

struct Router {
  Vector residual{}, previous{}, older{};
  double power = 0, cross = 0, lag = 0, rho = 0;
  unsigned count = 0;

  unsigned finish() {
    Vector x{};
    for (unsigned i = 0; i < 4; ++i)
      x[i] = dot(projection + 4*i, residual);
    residual = {};
    // Calibrate on a decoded prefix. No future statistics at either endpoint.
    unsigned t = count++;
    if (t < 4096) {
      power += dot(x.data(), x) / (4 * 4096.);
      cross += dot(x.data(), previous);
      lag += dot(previous.data(), previous);
      previous = x;
      if (count == 4096) {
        rho = std::clamp(cross / std::max(lag, 1e-8), 0., .998);
        previous = {};
        power = std::max(power, 1e-12);
      }
      return 31;
    }
    t -= 4096;
    Vector jump{}, pred{}, delta{};
    for (unsigned i = 0; i < 4; ++i) jump[i] = previous[i] - rho * older[i];
    double sig2 = 4 * 1.35 * 1.35 * power;
    double w = sig2 / (sig2 + dot(jump.data(), jump));
    for (unsigned i = 0; i < 4; ++i) {
      pred[i] = rho * previous[i] + (t >= 2 ? .15*w*w*jump[i] : 0.);
      delta[i] = x[i] - pred[i];
    }
    double rms = std::sqrt(dot(delta.data(), delta) / 4);
    double floor = std::sqrt(power * (1 - std::exp(-.08)));
    unsigned m = 4;
    if (t) {
      m = 0;
      while (m < 4 && rms > floor) {
        ++m;
        floor *= std::sqrt(std::sqrt(4.5));
      }
    }
    // Binary tree node IDs distinguish every prefix including zero slices.
    unsigned node = 1;
    const double *u = frames + 16 * (t % 8);
    double scale = std::max(rms, 1e-5);
    for (unsigned k = 0; k < m; ++k, u += 4) {
      unsigned bit = dot(u, delta) > scale * boundary[0];
      node = 2*node + bit;
      for (unsigned j = 0; j < 4; ++j) pred[j] += scale * levels[bit] * u[j];
    }
    older = previous;
    previous = pred;
    return node - 1;
  }
};
} // namespace laminar
