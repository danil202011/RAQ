// SPDX-License-Identifier: GPL-3.0-only
// Save the causal sufficient statistics of Eternal Sunshine's bit mixer.
#include "bucket.h"
#include <cstdio>
#include <stdexcept>
using namespace std;
struct Event { uint32_t pos, p, flags; };
using Weights = array<double,16>;
Weights normalize(Weights a) {
    double top=*max_element(a.begin(),a.end()), sum=0;
    for(auto &x:a) sum+=x=exp(x-top);
    for(auto &x:a) x/=sum;
    return a;
}
int main(int argc, char **argv) {
    if(argc!=3) return 1;
    FILE *events=fopen(argv[1],"rb"), *forecast=fopen(argv[2],"rb");
    if(!events||!forecast) return 2;
    BucketReadout<false> m;
    for(unsigned i=0;i<524288;++i) {
        if(i%131072==0) m={};
        unsigned byte=0;
        for(unsigned d=0;d<8;++d) {
            Event r;
            float q;
            if(!fread(&r,sizeof r,1,events)||!fread(&q,sizeof q,1,forecast)) return 3;
            if(r.pos!=100000000+i || (r.flags&255)!=((1u<<d)+byte)) return 4;
            auto p=m.predict(r.p,q,d);
            const auto &cell=m.cell[m.active];
            auto global=normalize(m.global.log_weight),local=normalize(cell.log_weight);
            double alpha=cell.observations/(64.+cell.observations)/(1+exp(-clamp(cell.local_log_odds,-700.,700.)));
            float state[19]{};
            for(int j=0;j<16;++j) state[j]=(1-alpha)*global[j]+alpha*local[j];
            const auto &a=m.global.adaptive;
            for(auto id:a.ids) {
                state[16]+=a.weights[id][0]+a.weights[id][1]*a.x[1];
                state[17]+=a.weights[id][2];
            }
            state[18]=p/4294967296.;
            if(!fwrite(state,sizeof state,1,stdout)) return 5;
            unsigned truth=(r.flags>>8)&1;
            byte=2*byte+truth;
            m.observe(truth);
        }
        m.observe_byte(byte);
    }
}
