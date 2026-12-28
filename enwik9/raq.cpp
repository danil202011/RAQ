// Lossless context mixing with causal innovation quantization.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include <type_traits>
using namespace std;
using U = uint32_t;
using Byte = uint8_t;
constexpr int N = 21;
U hash32(U x) {
  x ^= x >> 16;
  x *= 0x7feb352d;
  x ^= x >> 15;
  x *= 0x846ca68b;
  return x ^ (x >> 16);
}

// Integer logistic table, odds ratio exp(1/256) per step.
struct Tables {
  int sigmoid[8193], stretch[256];
  Tables() {
    uint64_t odds = 1 << 20;
    for (int i = 0; i <= 4096; i++) {
      int p = max<uint64_t>(1, (65536ull << 20) / (odds + (1 << 20)));
      sigmoid[4096 - i] = p;
      sigmoid[4096 + i] = 65536 - p;
      odds += (odds * 4104) >> 20;
    }
    for (int i = 0; i < 256; i++) {
      U v = (5 * i + 1) * 65536;
      stretch[i] = lower_bound(sigmoid, sigmoid + 8193, int(v / (5 * i + 2))) -
                   sigmoid - 4096;
    }
  }
} const tables;
struct Counts {
  Byte c[2];
  void update(int b) {
    if (c[b] < 255)
      ++c[b];
    if (c[1 - b] > 5)
      c[1 - b] = 3 + c[1 - b] / 2;
  }
};
struct Tree {
  uint16_t tag;
  Counts nodes[15];
};
struct Mixer {
  int w[2 * N + 1] = {};
  int64_t score(const int *x) {
    int64_t s = 0;
    for (int i = 0; i <= 2 * N; i++)
      s += int64_t(w[i]) * x[i];
    return s;
  }
  void learn(const int *x, int err) {
    for (int i = 0; i <= 2 * N; i++)
      w[i] = clamp(w[i] + x[i] * err / 524288, -262144, 262144);
  }
};
// Fixed-point version of the 1D RAQ2 forward pass on decoded byte profiles.
// z and previous are in innovation standard deviations times 16.
struct Context {
  int z[256][4], a[4], weight[4], bits[4], centers[4][16];
  int previous[4]{};
  U history = 0;
  vector<Byte> parameters;
  void load(FILE *f) {
    auto read = [&]() {
      int v = fgetc(f);
      if (v == EOF)
        throw runtime_error("short model");
      parameters.push_back(v);
      return v;
    };
    for (auto &row : z)
      for (int &v : row)
        v = read() - 128;
    for (int &v : a)
      v = read() - 128;
    for (int &v : weight)
      v = read();
    int total = 0;
    for (int &v : bits) {
      v = read();
      total += v;
    }
    if (total != 4)
      throw runtime_error("invalid bit allocation");
    for (int j = 0; j < 4; j++)
      for (int k = 0; k < (1 << bits[j]); k++)
        centers[j][k] = read() - 128;
  }
  void observe(Byte b) {
    int pred[4], gain = 0;
    for (int j = 0; j < 4; j++) {
      pred[j] = a[j] * previous[j] / 128;
      gain += weight[j] * pred[j] * (2 * z[b][j] - pred[j]);
    }
    int energy = 0, delta[4];
    for (int j = 0; j < 4; j++) {
      if (gain <= 0)
        pred[j] = 0;
      delta[j] = z[b][j] - pred[j];
      energy += delta[j] * delta[j];
    }
    int low = 4, high = 129;
    while (high - low > 1) {
      int mid = (low + high) / 2;
      if (4 * mid * mid <= energy)
        low = mid;
      else
        high = mid;
    }
    for (int j = 0; j < 4; j++) {
      auto c = centers[j];
      int k = 0;
      while (k + 1 < (1 << bits[j]) && 64 * delta[j] > low * (c[k] + c[k + 1]))
        k++;
      previous[j] = clamp(pred[j] + low * c[k] / 32, -512, 512);
      history = (history << bits[j]) | k;
    }
  }
};
struct Model {
  vector<Tree> table = vector<Tree>(1 << 24);
  vector<U> last = vector<U>(1 << 23);
  Mixer mix[1024]{};
  Context state;
  U word = 0, prev = 0, classes = 0, line = 0, markup = 0, match = 0, len = 0;
  array<U, 17> h{};
  void advance(Byte b) {
    for (int i = 16; i; i--)
      h[i] = h[i - 1] * 317 + b + 1;
    U a = b | 32;
    bool letter = (a >= 'a' && a <= 'z') || b >= 128;
    bool digit = b >= '0' && b <= '9';
    if (letter || digit)
      word = word * 263 + a;
    else if (word) {
      prev = word;
      word = 0;
    }
    classes = classes * 8 + (letter      ? (b >= 128 ? 2 : 1)
                             : digit     ? 3
                             : b == ' '  ? 4
                             : b == '\n' ? 5
                             : b < 64    ? 6
                                         : 7);
    line = b == '\n' ? 0 : min(line + 1, 255u);
    if (b == '[' || b == '{' || b == '<' || b == '&')
      markup = b;
    if (b == ']' || b == '}' || b == '>' || b == ';' || b == '\n')
      markup = 0;
  }
  template <bool decode, typename Readout = std::nullptr_t>
  void run(vector<Byte> &data, vector<Byte> &stream, bool adaptive,
           Readout readout = nullptr, U warm = 0) {
    U lo = 0, hi = ~0u, code = 0;
    size_t pos = 0;
    auto read = [&]() {
      if (pos >= stream.size())
        throw runtime_error("truncated stream");
      return stream[pos++];
    };
    if (decode)
      for (int j = 0; j < 4; j++)
        code = code * 256 + read();
    for (U i = 0; i < data.size(); i++) {
      U &slot = last[hash32(h[6]) & (last.size() - 1)];
      if (!len && slot) {
        match = slot;
        len = 6;
      }
      slot = i;
      int candidate = len ? data[match] : 0;
      U keys[N] = {0,
                   h[1],
                   h[2],
                   h[3],
                   h[4],
                   h[6],
                   h[9],
                   h[16],
                   word,
                   prev * 997 + word,
                   classes & 0xffffff,
                   (classes & 0x3ffff) * 65537 + h[2],
                   markup * 65537 + h[3],
                   line * 65537 + h[1],
                   prev * 997 + h[2],
                   h[3] - h[2] + h[1] * 65537,
                   h[4] - h[3] + h[2] * 65537,
                   word * 317 + h[1],
                   classes,
                   (state.history & 0xffff) * 317 + h[1],
                   (state.history & 0xffffff)};
      for (int j = 0; j < N; j++)
        keys[j] = hash32(keys[j] + j * 0x9e3779b9u);
      int prefix = 1;
      for (int half = 0; half < 2; half++) {
        Tree *trees[N];
        for (int j = 0; j < N; j++) {
          U key = half ? hash32(keys[j] + prefix) : keys[j];
          Tree &t = table[key >> 8];
          uint16_t tag = key;
          if (t.tag != tag) {
            t = {};
            t.tag = tag;
          }
          trees[j] = &t;
        }
        int node = 1;
        for (int k = 0; k < 4; k++) {
          int x[2 * N + 1], order = 0;
          for (int j = 0; j < N; j++) {
            auto &c = trees[j]->nodes[node - 1].c;
            int a = c[0], b = c[1];
            x[2 * j] = tables.stretch[b] - tables.stretch[a];
            x[2 * j + 1] = a && b ? 0 : x[2 * j];
            if (j < 8 && (a | b))
              order = j;
          }
          int shift = 7 - half * 4 - k;
          x[2 * N] = len ? ((candidate >> shift & 1) ? 1 : -1) *
                               (len > 32 ? 2048 : 1024)
                         : 0;
          Mixer *m[] = {mix + prefix,
                        mix + 256 + (h[1] & 255),
                        mix + 512 + order * 16 + shift + (len ? 8 : 0),
                        mix + 640 + (classes & 255),
                        mix + 896,
                        mix + 897 + (state.history & 63)};
          int64_t sum = 0;
          for (auto p : m)
            sum += p->score(x);
          int prob =
              tables.sigmoid[4096 + clamp<int64_t>(sum / 65536, -4096, 4096)];
          U coding = U(prob) << 16;
          if constexpr (!std::is_same_v<Readout, std::nullptr_t>)
            coding = readout->predict(coding, i, prefix, 7-shift);
          U mid = lo + ((uint64_t(hi - lo) * coding) >> 32);
          int bit = decode && i >= warm ? code <= mid : (data[i] >> shift & 1);
          if constexpr (!std::is_same_v<Readout, std::nullptr_t>)
            readout->observe(bit);
          // Replay known history without consuming range-coded bits.
          if (i >= warm) {
            if (bit)
              hi = mid;
            else
              lo = mid + 1;
            while ((lo ^ hi) < 0x1000000) {
              if (decode)
                code = code * 256 + read();
              else
                stream.push_back(lo >> 24);
              lo <<= 8;
              hi = hi * 256 + 255;
            }
          }
          for (auto p : m)
            p->learn(x, bit * 65536 - prob);
          for (auto t : trees)
            t->nodes[node - 1].update(bit);

          prefix = 2 * prefix + bit;
          node = 2 * node + bit;
          if (bit != (candidate >> shift & 1))
            len = 0;
        }
      }
      if (adaptive)
        state.observe(Byte(prefix));
      data[i] = prefix;
      if (len) {
        match++;
        len++;
      }
      if constexpr (!std::is_same_v<Readout, std::nullptr_t>)
        readout->observe_byte(data[i]);
      advance(data[i]);
    }
    if (decode) {
      if (pos != stream.size() || code != lo)
        throw runtime_error("invalid end");
    } else
      for (int j = 0; j < 4; j++) {
        stream.push_back(lo >> 24);
        lo <<= 8;
      }
  }
};
#ifndef RAQ_MODEL_ONLY
U checksum(const vector<Byte> &data) {
  U s = 2166136261u;
  for (Byte b : data)
    s = (s ^ b) * 16777619;
  return s;
}
int main(int argc, char **argv) try {
  string mode = argc >= 2 ? argv[1] : "";
  if (!(mode == "c" && argc == 3) &&
      !(argc == 2 && (mode == "baseline" || mode == "d")))
    throw runtime_error("usage: raq c MODEL|baseline|d < input > output");
  bool decode = mode == "d", adaptive = mode == "c";
  vector<Byte> data, stream;
  auto integer = []() {
    U x = 0;
    for (int i = 0; i < 4; i++) {
      int b = getchar();
      if (b == EOF)
        throw runtime_error("short header");
      x = x * 256 + b;
    }
    return x;
  };
  auto writeInt = [](U x) {
    for (int j = 24; j >= 0; j -= 8)
      putchar((x >> j) & 255);
  };
  constexpr U limit = 1000000000;
  U check = 0;
  if (decode) {
    U magic = integer();
    if ((magic >> 1) != (0x52513200 >> 1))
      throw runtime_error("bad magic");
    adaptive = magic & 1;
    U size = integer();
    if (size > limit)
      throw runtime_error("too large");
    data.resize(size);
    check = integer();
  }
  Model model;
  if (adaptive) {
    FILE *f = decode ? stdin : fopen(argv[2], "rb");
    if (!f)
      throw runtime_error("cannot open model");
    model.state.load(f);
    if (!decode)
      fclose(f);
  }
  auto &input = decode ? stream : data;
  Byte buf[65536];
  while (size_t n = fread(buf, 1, sizeof buf, stdin)) {
    if (input.size() + n > (decode ? 2ull * limit + 4 : limit))
      throw runtime_error("input too large");
    input.insert(input.end(), buf, buf + n);
  }
  if (ferror(stdin))
    throw runtime_error("read failed");

  if (decode) {
    model.run<true>(data, stream, adaptive);
    if (checksum(data) != check)
      throw runtime_error("checksum mismatch");
  } else {
    model.run<false>(data, stream, adaptive);
    writeInt(0x52513200 + adaptive);
    writeInt(data.size());
    writeInt(checksum(data));
    for (Byte b : model.state.parameters)
      putchar(b);
  }
  auto &out = decode ? data : stream;
  if ((out.size() && fwrite(out.data(), 1, out.size(), stdout) != out.size()) ||
      fflush(stdout))
    throw runtime_error("write failed");
  return 0;
} catch (const exception &e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
#endif
