// SPDX-License-Identifier: GPL-3.0-only
// Pipe only causal bit queries and decoded symbols to the neural predictor.
#define RAQ_MODEL_ONLY
#include "../raq.cpp"
#include "bucket.h"
struct Bridge {
  BucketReadout<false> mixer;
  U predict(U p,U i,U prefix,unsigned depth) {
    if (!depth && i%131072==0) mixer={};
    U msg[]{p,i,prefix,depth};
    if (!fwrite(msg,sizeof msg,1,stdout) || fflush(stdout)) throw runtime_error("query");
    float q;
    if (!fread(&q,sizeof q,1,stdin)) throw runtime_error("forecast");
    return mixer.predict(p,q,depth);
  }
  void observe(unsigned b) {mixer.observe(b);}
  void observe_byte(unsigned b) {
    mixer.observe_byte(b);
    U msg[]{0,0,b,8};
    if (!fwrite(msg,sizeof msg,1,stdout) || fflush(stdout)) throw runtime_error("byte");
  }
};
int main(int argc,char **argv) try {
  if(argc!=4) return 1;
  bool decode=string(argv[1])=="d";
  vector<Byte> data(stoul(argv[2])), wire;
  auto &input=decode?wire:data;
  input.resize(stoul(argv[3]));
  if(fread(input.data(),1,input.size(),stdin)!=input.size()) return 2;
  Bridge b;
  if(decode) Model().run<true>(data,wire,false,&b);
  else Model().run<false>(data,wire,false,&b);
  auto &output=decode?data:wire;
  return fwrite(output.data(),1,output.size(),stdout)!=output.size();
} catch(const exception &e) {fprintf(stderr,"%s\n",e.what());return 3;}
