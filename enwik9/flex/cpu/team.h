// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <atomic>
#include <pthread.h>
#include <cstdlib>
#include <cstdio>
#include <immintrin.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <linux/futex.h>

// One producer, one helper. Task captures remain alive until the release/acquire join.
namespace raq_cpu {
struct Team {
  alignas(64) std::atomic<int> state{0}; // 0 idle, 1 busy, 2 parked
  void (*invoke)(void*) = nullptr;
  void *job = nullptr;
  int flags=0;
  unsigned long long calls=0;
  static void *worker(void *arg) {
    auto &t=*static_cast<Team*>(arg);
    for (;;) {
      for (int i=0;i<10000 && !t.state.load(std::memory_order_relaxed);++i)
        _mm_pause();
      int idle=0;
      if(t.state.compare_exchange_strong(idle,2))
        syscall(SYS_futex,&t.state,FUTEX_WAIT_PRIVATE,2,nullptr,nullptr,0);
      if(t.state.load(std::memory_order_acquire)!=1) continue;
      t.invoke(t.job);
      t.state.store(0,std::memory_order_release);
    }
  }
  pthread_t helper{};
  void start() {
    const char* mode=std::getenv("RAQ_THREADS");
    flags=mode?std::atoi(mode):0;
    if(flags) {
      if(pthread_create(&helper,nullptr,worker,this)) std::abort();
      pthread_detach(helper);
    }
  }
  template<class F> void both(F f) {
    ++calls;
    job=&f;
    invoke=[](void *v){(*static_cast<F*>(v))(1);};
    if(state.exchange(1,std::memory_order_release)==2)
      syscall(SYS_futex,&state,FUTEX_WAKE_PRIVATE,1,nullptr,nullptr,0);
    f(0);
    while(state.load(std::memory_order_acquire)==1) _mm_pause();
  }
};
inline Team team;
}
