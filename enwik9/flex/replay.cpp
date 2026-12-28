// SPDX-License-Identifier: GPL-3.0-only
// Flex's 32-bit interval and one-byte termination. Carry state over trace chunks.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <stdexcept>
using namespace std;
using U=uint32_t;
using Byte=unsigned char;
struct Range {
  U lo=0, hi=~0u;
  U split(U p) const {return lo+((uint64_t(hi-lo)*p)>>32);}
  void put(U p,unsigned b,vector<Byte>& out){
    U m=split(p);
    if(b) hi=m; else lo=m+1;
    while ((lo^hi)<(1u<<24)) {
      out.push_back(hi>>24); lo<<=8; hi=hi*256+255;
    }
  }
};
struct Blend {
  // Retain a stock expert and learn trust in the transferred gate online.
  double mass[4]={.8,.1,.07,.03};
  U step(U stock,float q,unsigned bit){
    double p=stock/4294967296.;
    double z=clamp(double(q),1e-9,1.-1e-9);
    double a=log(p/(1-p)), b=log(z/(1-z));
    double f[4]={p,1/(1+exp(-(.975*a+.025*b))),1/(1+exp(-(.9*a+.1*b))),z};
    double mix=0;
    for(int k=0;k<4;k++) mix+=mass[k]*f[k];
    U result=U(clamp(floor(4294967296.*mix),1.,4294967295.));
    double total=0;
    for(int k=0;k<4;k++) total+=(mass[k]*=bit?f[k]:1-f[k]);
    for(auto &m:mass) m=.999999*m/total+.00000025;
    return result;
  }
};
struct State {Range baseline, trial; Blend cells[32];};
extern "C" int run(State *s,U n,const Byte *data,const U *p,const float *q,
                   Byte *ref,Byte *candidate,U *sizes,bool last){
  vector<Byte> r,t;
  Range check=s->trial;
  vector<U> probs;
  for(U i=0;i<n;++i) for(U d=0;d<8;++d) {
    U j=i*8+d, a=p[j];
    if(!a) continue; // Flex's forced bits do not consume range.
    unsigned bit=(data[i]>>(7-d))&1;
    U conf=min(a,0u-a);
    auto &cell=s->cells[4*d+(conf<1155086029u)+(conf<203692574u)+(conf<10619804u)];
    if(!isfinite(q[j])) return 1;
    U b=cell.step(a,q[j],bit);
    s->baseline.put(a,bit,r);
    s->trial.put(b,bit,t);
    probs.push_back(b);
  }
  // Check that the open interval admits a code that recovers all coded bits.
  auto tail=t;
  for(int j=3;j>=0;--j) tail.push_back(s->trial.lo>>(8*j));
  size_t cursor=0,k=0;
  U x=0;
  for(int j=0;j<4;++j) x=(x<<8)+tail[cursor++];
  for(U i=0;i<n;++i) for(U d=0;d<8;++d) {
    if(!p[i*8+d]) continue;
    U m=check.split(probs[k++]);
    bool bit=x<=m;
    if(bit!=bool((data[i]>>(7-d))&1)) return 2;
    if(bit) check.hi=m; else check.lo=m+1;
    while((check.lo^check.hi)<(1u<<24)){
      if(cursor>=tail.size()) return 3;
      x=x*256+tail[cursor++];check.lo<<=8;check.hi=check.hi*256+255;
    }
  }
  if(cursor!=tail.size()||check.lo!=s->trial.lo||check.hi!=s->trial.hi) return 4;
  if(last){r.push_back(s->baseline.hi>>24);t.push_back(s->trial.hi>>24);}
  sizes[0]=r.size();sizes[1]=t.size();sizes[2]=k;
  if(r.size()>32*n+4 || t.size()>32*n+4) return 5;
  copy(r.begin(),r.end(),ref);copy(t.begin(),t.end(),candidate);
  return 0;
}
extern "C" unsigned state_size(){return sizeof(State);}
extern "C" void init(State *s){*s=State{};}
