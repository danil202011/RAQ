// SPDX-License-Identifier: GPL-3.0-only
// Consume real transformer outputs as soon as the previous batch is published.
// Use the replay blend on the two heads. This is separate from the Flex mixer.
#include "replay.cpp"
struct Mailbox {
  struct alignas(64) Item {
    int full;
    Output rows[batch];
  } queue[8];
};
inline void wait_flag(int* p,int blocked) {
  bridge::await_change(p,blocked,true);
}
struct MixerCheck {
  Blend cells[8];
  Range range;
  std::vector<Byte> bytes;
  void push(const Output& o,int target) {
    int start=0;
    for(int depth=0;depth<8;depth++){
      int width=256>>depth,mid=start+width/2;
      if(mid<208){
        auto prob=[&](const float *v){
          double sum=0,upper=0;
          for(int i=start;i<std::min(208,start+width);i++){
            sum+=v[i];
            if(i>=mid)upper+=v[i];
          }
          return sum>0?upper/sum:0.5;
        };
        U a=U(std::clamp(prob(o.main)*4294967296.,1.,4294967295.));
        bool bit=target>=mid;
        range.put(cells[depth].step(a,float(prob(o.fast)),bit),bit,bytes);
      }
      if(target>=mid)start=mid;
    }
  }
};
