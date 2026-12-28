// SPDX-License-Identifier: GPL-3.0-only
#include "src/mixer_bank.h"
#include "src/semantic_cache.h"
#include "src/team.h"
#include <chrono>
#include <future>
#include <random>

#include "project.inc"
using Clock = std::chrono::steady_clock;
constexpr int count = 32768;
static float vectors[count][192];
static float keys[count][2][192];
static unsigned char history[count];
struct Index {
  uint32_t buckets[2][kL * kProbe];
  int8_t keys[2][kD];
};
static Index expected[count], actual[count];
void semantic(bool parallel) {
  auto a = Clock::now();
  auto lane = [&](int side) {
    auto s = std::make_unique<State>();
    init(*s, side);
    for (int i = 0; i < count; i++) {
      auto &v = (parallel ? actual : expected)[i];
      project(*s, side, keys[i][side], history[i], .4, v.buckets[side]);
      memcpy(v.keys[side], s->ck, kD);
    }
  };
  if (parallel) {
    auto job = std::async(std::launch::async, lane, 1);
    lane(0);
    job.get();
  } else {
    lane(0);
    lane(1);
  }
  if (parallel && memcmp(actual, expected, sizeof expected))
    abort();
  printf("semantic %d %.4f s\n", parallel,
         std::chrono::duration<double>(Clock::now() - a).count());
}
constexpr int width = 305;
static float weights[256][20][width], ref[256][20][width];
void mixer(bool parallel) {
  memset(weights, 0, sizeof weights);
  auto a = Clock::now();
  alignas(64) float x[width], y[20], updates[20];
  for (int i = 0; i < count * 4; i++) {
    memcpy(x, vectors[i % count], 192 * sizeof(float));
    memcpy(x + 192, vectors[(i + 1) % count], 113 * sizeof(float));
    float *w[20];
    for (int j = 0; j < 20; j++)
      w[j] = weights[(i * (j + 1)) % 256][j];
    auto dot = [&](int side) {
      for (int j = 10 * side; j < 10 * side + 10; j += 5)
        mixbank::DotRows<5>(x, w + j, width, y + j);
    };
    if (parallel)
      raq_cpu::team.both(dot);
    else {
      dot(0);
      dot(1);
    }
    for (int j = 0; j < 20; j++)
      updates[j] = (y[j] - (i & 1)) * 0.0001f;
    auto train = [&](int side) {
      for (int j = 10 * side; j < 10 * side + 10; j += 5)
        mixbank::TrainRows<5>(x, w + j, width, updates + j);
    };
    if (parallel)
      raq_cpu::team.both(train);
    else {
      train(0);
      train(1);
    }
  }
  if (!parallel)
    memcpy(ref, weights, sizeof ref);
  else if (memcmp(ref, weights, sizeof ref))
    abort();
  printf("mixer %d %.4f s\n", parallel,
         std::chrono::duration<double>(Clock::now() - a).count());
}
int main() {
  FILE *refrows = fopen("reference.rows", "rb");
  FILE *stream = fopen("../run/stock.cmix.temp","rb");
  if (!refrows || !stream || fseek(stream,100000000,SEEK_SET) ||
      fread(history,1,count,stream)!=count) return 1;
  for (int i=0;i<count;++i) {
    if (fseek(refrows,416*sizeof(float),SEEK_CUR) ||
        fread(keys[i],sizeof(keys[i]),1,refrows)!=1) return 2;
  }
  fclose(refrows);
  fclose(stream);
  std::mt19937 rng(456);
  for (auto &v : vectors)
    for (float &x : v)
      x = (int(rng() % 2049) - 1024) / 1024.f;
  setenv("RAQ_THREADS", "1", 1);
  raq_cpu::team.start();
  for (int i = 0; i < 3; i++) {
    semantic(false);
    semantic(true);
    mixer(false);
    mixer(true);
  }
}
