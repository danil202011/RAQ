// SPDX-License-Identifier: GPL-3.0-only
// Emit local predictor events for the upstream mix.cpp replay interface.
#define RAQ_MODEL_ONLY
#include "../raq.cpp"

struct Events {
  U pos, probability, ctx;
  U predict(U p, U i, U prefix, unsigned) {
    pos = 100000000 + i;
    probability = p;
    ctx = prefix;
    return p;
  }
  void observe(unsigned bit) {
    U row[] = {pos, probability, ctx | (bit << 8)};
    if (fwrite(row, sizeof(row), 1, stdout) != 1)
      throw runtime_error("event write failed");
  }
  void observe_byte(unsigned) {}
};

int main() {
  vector<Byte> data, wire;
  for (int c; (c = getchar()) != EOF;) data.push_back(c);
  Events events;
  Model().run<false>(data, wire, false, &events);
}
