// SPDX-License-Identifier: GPL-3.0-only
#include "../replay.cpp"
#include <chrono>
#include <fstream>
#include <future>
using Clock = chrono::steady_clock;
int main() {
  constexpr U n = 16 << 20;
  vector<Byte> data(n);
  vector<U> probs(n * 8);
  if (!ifstream("../run/stock.cmix.temp", ios::binary)
           .read((char *)data.data(), n))
    return 1;
  for (U i = 0; i < n; i += 65536) {
    char path[80];
    snprintf(path, sizeof path, "../run/trace-%09u.bin", i);
    if (!ifstream(path, ios::binary).read((char *)&probs[i * 8], 65536 * 32))
      return 2;
  }
  for (U workers : {1, 2, 4, 8}) {
    vector<vector<Byte>> streams(workers);
    auto start = Clock::now();
    vector<future<void>> tasks;
    for (U j = 0; j < workers; j++)
      tasks.push_back(async(launch::async, [&, j] {
        Range r;
        auto &out = streams[j];
        for (U i = n / workers * j * 8; i < n / workers * (j + 1) * 8; i++)
          if (probs[i])
            r.put(probs[i], (data[i / 8] >> (7 - i % 8)) & 1, out);
        out.push_back(r.hi >> 24);
      }));
    for (auto &t : tasks)
      t.get();
    double sec = chrono::duration<double>(Clock::now() - start).count();
    size_t total = 4 * (workers - 1);
    for (U j = 0; j < workers; j++) {
      auto &v = streams[j];
      total += v.size();
      if (workers == 1) {
        vector<Byte> ref(v.size() - 1);
        if (!ifstream("../archive9", ios::binary)
                 .seekg(3462393)
                 .read((char *)ref.data(), ref.size()) ||
            !equal(ref.begin(), ref.end(), v.begin()))
          return 3;
      }
      Range r;
      size_t pos = 0;
      auto next = [&]() { return pos < v.size() ? v[pos++] : 0; };
      U x = 0;
      for (int k = 0; k < 4; k++)
        x = x * 256 + next();
      for (U i = n / workers * j * 8; i < n / workers * (j + 1) * 8; i++) {
        if (!probs[i])
          continue;
        U m = r.split(probs[i]);
        bool b = x <= m;
        if (b != bool((data[i / 8] >> (7 - i % 8)) & 1))
          return 4;
        if (b)
          r.hi = m;
        else
          r.lo = m + 1;
        while ((r.lo ^ r.hi) < (1u << 24)) {
          x = x * 256 + next();
          r.lo <<= 8;
          r.hi = r.hi * 256 + 255;
        }
      }
    }
    printf("%u %zu %.4f verified\n", workers, total, sec);
  }
}
