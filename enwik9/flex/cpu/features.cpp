// SPDX-License-Identifier: GPL-3.0-only
#include "src/contexts/context-hash.h"
#include "src/models/match.h"
#include "src/models/ppmd.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <future>
#include <immintrin.h>
#include <sys/wait.h>
#include <unistd.h>
using namespace std;
using Clock = chrono::steady_clock;
using Byte = unsigned char;
constexpr int N = 262144;
Byte input_bytes[N];
struct Features {
  unsigned short p[208];
  Byte tok, hot, cls;
};
Features serial[N], ahead[N];
void make_rows(Features *dst, bool ppm, bool match, bool bitwise) {
  unsigned int prefix = 1;
  unsigned long long longest = 0;
  vector<bool> vocab(256);
  vocab_frozen::FillVocab(&vocab);
  unique_ptr<PPMD::PPMD> model;
  if (ppm)
    model.reset(new PPMD::PPMD(25, 14000, prefix, vocab));
  vector<Byte> history(N + 1);
  vector<ContextHash> ctx;
  vector<Match> matches;
  if (match) {
    ctx.reserve(5);
    for (auto [order, bits] : {pair{0, 8}, {1, 8}, {7, 4}, {11, 3}, {13, 2}}) {
      auto &h = ctx.emplace_back(prefix, order, bits);
      matches.emplace_back(history, h.GetContext(), prefix, 200, 0.5,
                           min(2000000ull, h.Size()), &longest);
    }
  }
  auto start = Clock::now();
  for (int i = 0; i < N; i++) {
    Byte b = input_bytes[i];
    if (!transformer::InSet(b))
      abort();
    if (bitwise || match) {
      prefix = 1;
      for (int shift = 7; shift >= 0; --shift) {
        int bit = (b >> shift) & 1;
        if (bitwise) {
          model->Predict();
          model->Perceive(bit);
        }
        for (auto &m : matches)
          m.Perceive(bit);
        prefix = prefix * 2 + bit;
      }
    }
    prefix = b;
    if (match) {
      history[i] = b;
      longest = 0;
      for (auto &h : ctx)
        h.Update();
      Match *best = &matches[0];
      for (auto &m : matches) {
        m.ByteUpdate();
        if (m.MatchLength() > best->MatchLength())
          best = &m;
      }
      int hot = best->MatchByte();
      dst[i].hot =
          transformer::InSet(hot) ? transformer::kByteToIndex[hot] : 208;
      dst[i].cls = transformer::MatchLengthClass(best->MatchLength());
    }
    if (ppm) {
      model->ByteUpdate();
      auto &row = model->BytePredict();
      dst[i].tok = transformer::kByteToIndex[b];
      for (int j = 0; j < 256; j++)
        if (transformer::InSet(j))
          dst[i].p[transformer::kByteToIndex[j]] =
              _cvtss_sh(row[j], _MM_FROUND_TO_NEAREST_INT);
    }
  }
  fprintf(stderr, "ppm=%d match=%d bitwise=%d seconds=%.4f\n", ppm, match,
          bitwise, chrono::duration<double>(Clock::now() - start).count());
}
int main() {
  FILE *f = fopen("../../run/stock.cmix.temp", "rb");
  if (!f || fseek(f, 100000000, SEEK_SET) || fread(input_bytes, 1, N, f) != N)
    return 1;
  // Flex owns a process-global pager that is initialized only once.
  pid_t child = fork();
  if (child < 0)
    return 4;
  if (!child) {
    auto begin = Clock::now();
    make_rows(serial, true, true, true);
    fprintf(stderr, "serial incl init %.4f\n",
            chrono::duration<double>(Clock::now() - begin).count());
    FILE *fref = fopen("serial.bin", "wb");
    if (!fref || fwrite(serial, 1, sizeof serial, fref) != sizeof serial ||
        fclose(fref))
      _exit(5);
    _exit(0);
  }
  int status;
  if (waitpid(child, &status, 0) != child || status)
    return 6;
  FILE *fref = fopen("serial.bin", "rb");
  if (!fref || fread(serial, 1, sizeof serial, fref) != sizeof serial ||
      fclose(fref))
    return 7;
  auto start = Clock::now();
  auto job = async(launch::async, make_rows, ahead, false, true, false);
  make_rows(ahead, true, false, false);
  job.get();
  if (memcmp(serial, ahead, sizeof ahead))
    return 2;
  fprintf(stderr, "parallel incl init %.4f, verified\n",
          chrono::duration<double>(Clock::now() - start).count());
  FILE *out = fopen("../features.bin", "wb");
  if (!out || fwrite(ahead, sizeof(Features), N, out) != N || fclose(out))
    return 3;
}
