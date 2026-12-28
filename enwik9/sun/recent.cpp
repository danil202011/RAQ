// SPDX-License-Identifier: GPL-3.0-only
// A causal, persistent extension to the seven-byte context index.
#include <array>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>
using namespace std;

struct Row { float probability, support, length; };
int main() {
  array<int,65536> last{};
  vector<int> link(1);
  vector<uint8_t> data(1);
  vector<uint64_t> keys(1);
  uint8_t address[256];
  if (fread(address,1,256,stdin)!=256) return 1;
  uint64_t key=0;
  for (int c; (c=getchar())!=EOF;) {
    unsigned bucket=key&65535;
    int hits[8][2]{}, best=0;
    uint8_t candidates[64];
    int n=0;
    // Traverse only occurrences whose continuation has already been decoded.
    if(data.size()>2) {
      int p=last[bucket];
      for(int j=0;p && j<64;++j,p=link[p]) {
        uint64_t delta=key^keys[p];
        int len=delta ? min(7,__builtin_ctzll(delta)/8) : 7;
        if(len>best) { best=len; n=0; }
        if(len==best) candidates[n++]=data[p];
      }
    }
    // A bit prediction depends only on the prefix revealed so far.
    for(int j=0;j<n;++j) {
      for(int d=0; d<8; ++d) {
        int b=candidates[j]>>(7-d)&1;
        ++hits[d][b];
        if(b!=(c>>(7-d)&1)) break;
      }
    }
    Row rows[8];
    for(int d=0;d<8;++d) {
      int count=hits[d][0]+hits[d][1];
      rows[d]={(hits[d][1]+.5f)/(count+1),float(count),float(best)};
    }
    if(fwrite(rows,sizeof(rows),1,stdout)!=1) return 2;
    link.push_back(last[bucket]); keys.push_back(key); data.push_back(c);
    if(data.size()>3) last[bucket]=data.size()-1;
    key=((key<<8)|address[c])&0xffffffffffffffULL;
  }
}
