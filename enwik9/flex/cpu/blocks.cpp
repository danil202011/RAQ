#define RAQ_MODEL_ONLY
#include "../../raq.cpp"
#include <chrono>
#include <fstream>
#include <future>
#include <sys/resource.h>
using Bytes = vector<Byte>;
using Clock = chrono::steady_clock;
// Positive history is overlap, negative is a common initial segment.
void bench(const Bytes &input, int count, int history) {
  U n = input.size(), common = max(-history, 0);
  vector<Bytes> payload(count + 1);
  Bytes restored(n);
  auto pass = [&](auto decode) {
    auto start = Clock::now();
    auto block = [&](int i) {
      U a = i ? common + uint64_t(n - common) * (i - 1) / count : 0;
      U b = i ? common + uint64_t(n - common) * i / count : common;
      U w = i ? min(a, U(abs(history))) : 0;
      U src = common ? 0 : a - w;
      const Bytes &known = decode ? restored : input;
      Bytes data(w + b - a);
      copy_n(known.begin() + src, w, data.begin());
      if (!decode)
        copy_n(input.begin() + a, b - a, data.begin() + w);
      Model model;
      model.run<decltype(decode)::value>(data, payload[i], false, nullptr, w);
      if (decode)
        copy(data.begin() + w, data.end(), restored.begin() + a);
    };
    if (common)
      block(0);
    vector<future<void>> tasks;
    for (int i = 1; i <= count; ++i) {
      if (decode && history > 0)
        block(i);
      else
        tasks.push_back(async(launch::async, block, i));
    }
    for (auto &t : tasks)
      t.get();
    return chrono::duration<double>(Clock::now() - start).count();
  };
  double enc = pass(false_type{}), dec = pass(true_type{});
  if (restored != input)
    throw runtime_error("roundtrip");
  size_t bytes =
      16 +
      4 * (count +
           bool(common)); // size, checksum, count, history and length table
  for (auto &v : payload)
    bytes += v.size();
  rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  printf("workers=%d history=%d bytes=%zu enc=%.3f dec=%.3f peakKiB=%ld "
         "verified\n",
         count, history, bytes, enc, dec, ru.ru_maxrss);
  fflush(stdout);
}
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  ifstream in(argv[1], ios::binary);
  in.seekg(stoll(argv[2]));
  size_t n = stoull(argv[3]);
  if (n < 4096 || n > 1000000000)
    return 2;
  Bytes data(n);
  if (!in.read((char *)data.data(), n))
    return 1;
  bench(data, 1, 0);
  for (int k : {2, 4}) {
    bench(data, k, 0);
    bench(data, k, n / 16);
    bench(data, k, -int(n / 16));
  }
}
