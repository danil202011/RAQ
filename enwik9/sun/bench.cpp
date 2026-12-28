// SPDX-License-Identifier: GPL-3.0-only
#define RAQ_MODEL_ONLY
#include "../raq.cpp"
#include <dlfcn.h>

struct Replay {
  void *lib;
  void (*reset)(double);
  U (*forecast)(U, float, unsigned);
  void (*observe)(unsigned);
  void (*observe_byte)(unsigned);
  FILE *file;
  U cdf[257]{};
  Replay(const string &path, FILE *file) : file(file) {
    lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib)
      throw runtime_error(dlerror());
    reset = reinterpret_cast<decltype(reset)>(dlsym(lib, "reset_readout"));
    forecast =
        reinterpret_cast<decltype(forecast)>(dlsym(lib, "predict_readout"));
    observe =
        reinterpret_cast<decltype(observe)>(dlsym(lib, "observe_readout"));
    observe_byte =
        reinterpret_cast<decltype(observe_byte)>(dlsym(lib, "observe_byte"));
    if (!reset || !forecast || !observe || !observe_byte)
      throw runtime_error("incomplete readout ABI");
  }
  ~Replay() { dlclose(lib); }
  U predict(U native, U index, U prefix, unsigned depth) {
    if (!depth) {
      if (!(index % 131072)) {
        reset(.1);
      }
      if (fread(cdf + 1, sizeof(U), 256, file) != 256)
        throw runtime_error("short frequency trace");
      for (int j = 1; j <= 256; ++j)
        cdf[j] += cdf[j - 1];
    }
    U width = 256 >> depth, hi = (prefix + 1) * width - 256;
    double q =
        double(cdf[hi] - cdf[hi - width / 2]) / (cdf[hi] - cdf[hi - width]);
    return forecast(native, float(q), depth);
  }
};

void test(const vector<Byte> &raw, FILE *file, const string &dir,
          const char *name, const char *output = nullptr) {
  rewind(file);
  vector<Byte> data = raw, stream;
  Replay reader(dir + "/" + name + ".so", file);
  Model().run<false>(data, stream, false, &reader);
  if (fgetc(file) != EOF)
    throw runtime_error("long frequency trace");
  rewind(file);
  data.assign(raw.size(), 0);
  Replay decoder(dir + "/" + name + ".so", file);
  Model().run<true>(data, stream, false, &decoder);
  if (data != raw)
    throw runtime_error("round trip failed");
  if (output) {
    FILE *f = fopen(output, "wb");
    if (!f || fwrite(stream.data(), 1, stream.size(), f) != stream.size() || fclose(f))
      throw runtime_error("payload write failed");
  }
  printf("%s %zu verified\n", name, stream.size());
  fflush(stdout);
}

int main(int argc, char **argv) {
  if (argc != 3 && argc != 4)
    return 1;
  FILE *file = fopen(argv[1], "rb");
  if (!file)
    return 1;
  vector<Byte> raw;
  for (int b; (b = getchar()) != EOF;)
    raw.push_back(b);
  if (argc == 4)
    test(raw, file, argv[2], "release", argv[3]);
  else for (auto name : {"release", "upstream", "plane", "raq2", "laminar"})
    test(raw, file, argv[2], name);
  fclose(file);
}
