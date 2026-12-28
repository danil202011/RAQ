// SPDX-License-Identifier: GPL-3.0-only
// Load once, fork independent trials so every run starts with identical state.
#define main short_benchmark
#include "device.cpp"
#undef main
#include <vector>
#include <algorithm>
struct Features { unsigned short p[208]; unsigned char tok,hot,cls; };
constexpr int total=8388608;
struct Block {
  int owner;
  bool end;
  ZRow r[batch];
  TransformerOptImpl::Saved save[batch];
};
struct Result {
  int full;
  bool end;
  Output o[batch];
};
struct Stats {
  double busy[5],head,attention[4];
  int done,measured;
};
void pin(int id){
  cpu_set_t cpu;
  CPU_ZERO(&cpu); CPU_SET(id,&cpu);
  if(sched_setaffinity(0,sizeof cpu,&cpu))_exit(55);
}
void wait_owner(int *p,int want,bool sleep){
  for(;;){
    int now=__atomic_load_n(p,__ATOMIC_ACQUIRE);
    if(now==want)return;
    if(sleep)bridge::await_change(p,now,true);
    else _mm_pause();
  }
}
double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
int main(){
  memcpy(transformer::g_b2i,transformer::kByteToIndex,sizeof transformer::g_b2i);
  auto &m=*new TransformerOptImpl("weights.c11",AttnKind::KVI8);
  m.begin(0);
  auto rows=new Features[total];
  FILE *in=fopen("long.rows","rb");
  if(!in||fread(rows,sizeof(Features),total,in)!=total)return 2;
  fclose(in);
  auto ref=new Output[32768];
  in=fopen("reference.rows","rb");
  if(!in||fread(ref,sizeof(Output),32768,in)!=32768)return 3;
  fclose(in);
  auto ring=shared<Block>(slots);
  auto queue=shared<Result>(slots);
  auto stats=shared<Stats>(1);
  while(true){
    FILE *control=fopen("long.commands","r");
    int mode,seconds;
    if(!control||fscanf(control,"%d%d",&mode,&seconds)!=2||mode<0)return 0;
    fclose(control);
    if(seconds<=0||seconds>360)return 4;
    *stats=Stats{};
    for(int j=0;j<slots;j++){ring[j].owner=0;queue[j].full=0;}
    bool split=mode&1,sleep=mode&2;
    int stages=split?5:4;
    gpu=batch_tail=true;
    bridge::mask=17;
    auto start=Clock::now();
    pid_t consumer=fork();
    if(consumer<0)return 5;
    if(!consumer){
      if(mode&4)pin(11);
      MixerCheck mix;
      std::vector<uint32_t> checks;
      for(int i=0;i<total;i+=batch){
        auto &q=queue[i/batch%slots];
        wait_flag(&q.full,0);
        if(q.end)break;
        unsigned crc=0;
        for(int j=0;j<batch;j++){
          int k=i+j;
          if(k<32768&&memcmp(ref+k,q.o+j,sizeof(Output)))_exit(31);
          const char *b=(const char*)(q.o+j);
          for(size_t t=0;t<sizeof(Output);t+=8){
            uint64_t word;memcpy(&word,b+t,8);crc=_mm_crc32_u64(crc,word);
          }
          if(k+1<total)mix.push(q.o[j],rows[k+1].tok);
        }
        checks.push_back(crc);
        if(elapsed(start)<=seconds)stats->measured=i+batch;
        stats->done=i+batch;
        bridge::notify(&q.full,0);
      }
      auto save=[&](const char *name,const auto &data){
        char path[80];snprintf(path,sizeof path,"long-%d.%s",mode,name);
        FILE *f=fopen(path,"wb");
        if(!f||fwrite(data.data(),sizeof(data[0]),data.size(),f)!=data.size()||fclose(f))_exit(32);
      };
      save("crc",checks);save("wire",mix.bytes);_exit(0);
    }
    pid_t ids[5];
    for(int s=0;s<stages;s++){
      ids[s]=fork();
      if(ids[s]<0)return 6;
      if(ids[s])continue;
      pin(s==4?8:2*s);
      bridge::channel=s;
      double busy=0,heads=0;
      for(int i=0;i<total;i+=batch){
        auto &block=ring[i/batch%slots];
        wait_owner(&block.owner,s,sleep);
        if(!s)block.end=elapsed(start)>=seconds;
        auto t=Clock::now();
        auto *r=block.r;
        if(!block.end&&s<4){
          if(!s){
            for(int j=0;j<batch;j++){
              int k=i+j;
              r[j].tok=rows[k].tok;
              r[j].pk={k?int(rows[k-1].tok):216,k>1?int(rows[k-2].tok):216,rows[k].hot,rows[k].cls};
              prior_f16_to_f32(rows[k].p,r[j].prior_f32);
            }
            m.zb_embed_n(r,batch);
          }
          if(s==3){
            m.fw_gel=false;
            for(int j=0;j<batch;j++)m.save[j].easy=max_prior_h16(rows[i+j].p)>=0x399a;
          }
          m.zb_layers(r,batch,false,4*s,4*s+4,i);
          if(split&&s==3)memcpy(block.save,m.save,sizeof m.save);
        }
        if(s==stages-1){
          auto h=Clock::now();
          auto &item=queue[i/batch%slots];
          wait_flag(&item.full,1);
          item.end=block.end;
          if(!block.end){
            if(split)memcpy(m.save,block.save,sizeof m.save);
            for(int j=0;j<batch;j++){
              m.replay_index=j;
              int k=i+j;
              if(k)m.fw_update(rows[k].tok);
              memcpy(static_cast<ZRow*>(&m),r+j,sizeof(ZRow));
              m.prior_max_h16=max_prior_h16(rows[k].p);
              Output &out=item.o[j];
              m.step(m.tok,out.short_benchmark,16);
              memcpy(out.fast,m.fw_probs208,sizeof out.fast);
              memcpy(out.key,m.sc_key,sizeof out.key);
              memcpy(out.key12,m.sc_key12,sizeof out.key12);
            }
          }
          bridge::notify(&item.full,1);
          heads+=elapsed(h);
        }
        bool end=block.end;
        busy+=elapsed(t);
        if(sleep)bridge::notify(&block.owner,(s+1)%stages);
        else __atomic_store_n(&block.owner,(s+1)%stages,__ATOMIC_RELEASE);
        if(end)break;
      }
      stats->busy[s]=busy;
      if(s<4)stats->attention[s]=bridge::gpu_seconds;
      if(s==stages-1)stats->head=heads;
      _exit(0);
    }
    join(consumer);
    for(int s=0;s<stages;s++)join(ids[s]);
    FILE *f=fopen("long.done","w");
    fprintf(f,"mode %d time %d counted %d drained %d wall %.3f rows/s %.1f head %.3f\n",mode,seconds,stats->measured,stats->done,elapsed(start),stats->measured/double(seconds),stats->head);
    for(int s=0;s<stages;s++)fprintf(f,"stage %d busy %.3f attention %.3f\n",s,stats->busy[s],s<4?stats->attention[s]:0);
    fclose(f);
  }
}
