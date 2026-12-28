// SPDX-License-Identifier: GPL-3.0-only
// Extension for Eternal Sunshine's BucketReadout. No transmitted parameters.
#pragma once
#include "bucket.h"
#if LAMINAR
#include "laminar.h"
#elif RAQ2_ROUTER
#include "router.h"
#endif

struct PlaneReadout {
  BucketReadout<false> base;
  using Vector = std::array<double, 4>;
  // Global, depth, and context-specific affine corrections to the base logit.
#if LAMINAR
  laminar::Router router;
  static constexpr unsigned cells = 32;
#elif RAQ2_ROUTER
  raq2::Router router;
  static constexpr unsigned cells = 17;
#else
  static constexpr unsigned cells = 4;
#endif
  std::array<Vector, 1 + 8 + 16 * cells> weights{};
  Vector normal{};
  unsigned depth_id = 0, context_id = 0;
  double prediction = 0, evidence = 0, level = 0;
  unsigned region = cells > 4 ? cells - 1 : 0;
  bool quantized = true;

  uint32_t predict(uint32_t native, float giant, unsigned depth) {
    double p = base.predict(native, giant, depth) / 4294967296.;
    double a = native / 4294967296.;
    double q = std::clamp(double(giant), 1e-9, 1. - 1e-9);
    auto logit = [](double x) { return std::log(x / (1 - x)); };
    double l = logit(a), diff = logit(q) - l;
    depth_id = 1 + depth;
    context_id = 9 + cells * base.active + (quantized ? region : 0);
    normal = {1., std::clamp(l / 4., -2., 2.), std::clamp(diff / 4., -2., 2.),
              std::clamp(logit(q) / 4., -2., 2.) *
                  std::min(1., std::abs(l) / 4.)};
    double correction = 0;
    for (unsigned id : {0u, depth_id, context_id})
      for (unsigned j = 0; j < normal.size(); ++j)
        correction += weights[id][j] * normal[j];
    prediction =
        1 / (1 + std::exp(-logit(p) - std::clamp(correction, -2., 2.)));
    return uint32_t(
        std::clamp(std::floor(prediction * 4294967296.), 1., 4294967295.));
  }
  void observe(unsigned bit) {
    base.observe(bit);
    // The revealed bit constrains the score along the current normal.
    // The directional derivative measures which predictor was more useful.
    double error = double(bit) - prediction;
#if RAQ2_ROUTER
    for (unsigned j = 0; j < normal.size(); ++j)
      router.residual[j] += error * normal[j];
#else
    evidence += error * normal[2];
#endif
    for (unsigned id : {0u, depth_id, context_id})
      for (unsigned j = 0; j < normal.size(); ++j) {
        double &w = weights[id][j];
        w = std::clamp(w + .005 * (error * normal[j] - .001 * w), -1., 1.);
      }
  }
  void observe_byte(unsigned byte) {
    base.observe_byte(byte);
#if RAQ2_ROUTER
    region = router.finish();
#else
    // Closed-loop scalar innovation routing. Smooth the reconstructed
    // advantage instead of retaining an unquantized history.
    double prior = .75 * level;
    double delta = evidence - prior;
    region = (delta > -.15) + (delta > 0) + (delta > .15);
    constexpr double centers[] = {-.35, -.04, .04, .35};
    level = prior + centers[region];
    evidence = 0;
#endif
  }
};
