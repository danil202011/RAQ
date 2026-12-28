// SPDX-License-Identifier: GPL-3.0-only
#include "readout.h"
namespace {
thread_local PlaneReadout state;
}
extern "C" void reset_readout(double) {
  state = {};
#ifdef RAQ_ROUTE
  state.quantized = RAQ_ROUTE;
#endif
}
extern "C" uint32_t predict_readout(uint32_t native, float giant,
                                    unsigned depth) {
  return state.predict(native, giant, depth);
}
extern "C" void observe_readout(unsigned bit) { state.observe(bit); }
extern "C" void observe_byte(unsigned byte) { state.observe_byte(byte); }
