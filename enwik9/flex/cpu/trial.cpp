// SPDX-License-Identifier: GPL-3.0-only
#include "../replay.cpp"
extern "C" void restart_ranges(State *state) {
  state->baseline = Range{};
  state->trial = Range{};
}
