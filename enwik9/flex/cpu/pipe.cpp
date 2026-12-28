// SPDX-License-Identifier: GPL-3.0-only
// Isolated Flex read-row benchmark. Each process owns consecutive layers.
#include "src/team.h"
#include "src/transformer.h"
#ifdef STOCK
#include "../cmix-max-flex-1.2/src/tf1/opt/model_opt.cpp"
#else
#include "src/tf1/opt/pipe_model.inc"
#endif
#include <chrono>
#include <new>
#include <sched.h>
#include <sys/wait.h>
#include <unistd.h>
using namespace fx2::opt;
namespace transformer {
int g_b2i[256];
}
using Clock = std::chrono::steady_clock;
constexpr int slots = 10, batch = 16;
struct Slot {
  int owner;
  ZRow row[batch];
};
struct Output {
  float main[208], fast[208], key[192], key12[192];
};
template <class T> T *shared(int count) {
  void *p = mmap(nullptr, count * sizeof(T), PROT_READ | PROT_WRITE,
                 MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED)
    abort();
  return new (p) T[count]();
}
void join(pid_t pid) {
  int status;
  if (waitpid(pid, &status, 0) != pid || status)
    exit(1);
}
int main(int argc, char **argv) {
  int n = argc > 1 ? atoi(argv[1]) : 9216;
  if (n <= 0 || n > 262144 || n % batch)
    return 2;
  memcpy(transformer::g_b2i, transformer::kByteToIndex,
         sizeof transformer::g_b2i);
  auto &m = *new TransformerOptImpl("weights.c11", AttnKind::KVI8);
  m.begin(0);
  auto ref = shared<Output>(n);
  auto ring = shared<Slot>(slots);
  struct Features {
    unsigned short p[208];
    unsigned char tok, hot, cls;
  };
  FILE *f = fopen("features.bin", "rb");
  auto rows = new Features[n];
  if (!f || fread(rows, sizeof(Features), n, f) != size_t(n))
    return 3;
  fclose(f);
  auto input = [&](ZRow &r, int i) {
    r.tok = rows[i].tok;
    r.pk = {i ? int(rows[i - 1].tok) : 216, i > 1 ? int(rows[i - 2].tok) : 216,
            rows[i].hot, rows[i].cls};
    prior_f16_to_f32(rows[i].p, r.prior_f32);
  };
#ifdef STOCK
  int configs[] = {1};
#else
  FILE *reference = fopen("reference.rows", "rb");
  if (!reference || fread(ref, sizeof(Output), n, reference) != size_t(n) ||
      fclose(reference))
    return 7;
  int configs[] = {1, 4, 8, 14, 24, 34, 24, 4, 24, 1};
#endif
  for (int config : configs) {
    int stages = config % 10;
    auto start = Clock::now();
    pid_t workers[8];
    for (int s = 0; s < stages; s++) {
      pid_t pid = fork();
      if (pid < 0)
        return 5;
      if (pid) {
        workers[s] = pid;
        continue;
      }
      int first = 16 * s / stages, last = 16 * (s + 1) / stages;
      // Fast weights start at layer 13. Keep these layers together.
      if (stages == 8) {
        constexpr int cut[] = {0, 2, 4, 6, 8, 10, 11, 12, 16};
        first = cut[s];
        last = cut[s + 1];
      }
      if (config >= 10) {
        cpu_set_t cpu;
        CPU_ZERO(&cpu);
        CPU_SET(2 * s, &cpu);
        if (sched_setaffinity(0, sizeof(cpu), &cpu))
          _exit(12);
        if (config >= 20) {
          setenv("RAQ_THREADS", config == 24 ? "3" : "1", 1);
          raq_cpu::team.start();
          CPU_ZERO(&cpu);
          CPU_SET(8 + s, &cpu);
          if (pthread_setaffinity_np(raq_cpu::team.helper, sizeof(cpu), &cpu))
            _exit(13);
        }
      }
      double busy = 0;
      for (int i = 0; i < n; i += batch) {
        Slot &slot = ring[i / batch % slots];
        while (__atomic_load_n(&slot.owner, __ATOMIC_ACQUIRE) != s)
          _mm_pause();
        auto t = Clock::now();
        if (s != stages - 1) {
          if (!s) {
            for (int j = 0; j < batch; j++)
              input(slot.row[j], i + j);
            m.zb_embed_n(slot.row, batch);
          }
          m.zb_layers(slot.row, batch, false, first, last, i);
        } else
          for (int j = 0; j < batch; j++) {
            int k = i + j;
            if (k)
              m.fw_update(rows[k].tok);
            if (!s)
              input(m, k);
            else
              memcpy(static_cast<ZRow *>(&m), &slot.row[j], sizeof(ZRow));
            m.prior_max_h16 = max_prior_h16(rows[k].p);
            Output out;
#ifdef STOCK
            m.step(m.tok, out.main);
#else
            m.step(m.tok, out.main, first);
#endif
            memcpy(out.fast, m.fw_probs208, sizeof out.fast);
            memcpy(out.key, m.sc_key, sizeof out.key);
            memcpy(out.key12, m.sc_key12, sizeof out.key12);
#ifdef STOCK
            ref[k] = out;
#else
            if (memcmp(&out, &ref[k], sizeof out)) {
              fprintf(stderr, "mismatch at %d stage %d\n", k, s);
              _exit(10);
            }
#endif
          }
        busy += std::chrono::duration<double>(Clock::now() - t).count();
        __atomic_store_n(&slot.owner, (s + 1) % stages, __ATOMIC_RELEASE);
      }
      fprintf(stderr, "stage %d busy %.3fs\n", s, busy);
      _exit(0);
    }
    for (int s = stages - 1; s >= 0; s--)
      join(workers[s]);
    double sec = std::chrono::duration<double>(Clock::now() - start).count();
    printf("config=%d rows=%d sec=%.4f rows/s=%.1f\n", config, n, sec, n / sec);
    fflush(stdout);
#ifdef STOCK
    FILE *target = fopen("reference.rows", "wb");
    if (!target || fwrite(ref, sizeof(Output), n, target) != size_t(n) ||
        fclose(target))
      return 9;
#endif
  }
}
