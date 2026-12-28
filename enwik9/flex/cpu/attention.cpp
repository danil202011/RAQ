// SPDX-License-Identifier: GPL-3.0-only
#include "src/team.h"
#include "src/tf1/opt/attn.h"
#include <chrono>
#include <random>
using namespace fx2::opt;
static AttnKV kv{};
int main() {
  g_attn_win = 8192;
  std::mt19937 rng(481);
  alignas(64) int8_t k[192], v[192], q[128][192];
  auto fill = [&](auto &a) {
    for (auto &x : a)
      x = int(rng() % 127) - 63;
  };
  for (auto &a : q)
    fill(a);
  for (int i = 0; i < 8192; i++) {
    fill(k);
    fill(v);
    attn_kv_insert(kv, i, k, v);
  }
  alignas(64) float c[] = {.00012f, .00017f, .00009f},
                    s[] = {.016f, .02f, .014f}, out[192];
  raq_cpu::team.start();
  for (int n : {2051, 4096, 8191, 8192}) {
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 4096; i++) {
      if (n % 16)
        attn_step_var(kv, q[i % 128], c, s, n, out, 0);
      else
        attn_step_fixed(kv, q[i % 128], c, s, out, 0, nullptr, n);
      if (i < 128)
        fwrite(out, sizeof out, 1, stdout);
    }
    fprintf(
        stderr, "%d %d %.2fus calls=%llu\n", raq_cpu::team.flags, n,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                .count() *
            1e6 / 4096,
        raq_cpu::team.calls);
  }
}
