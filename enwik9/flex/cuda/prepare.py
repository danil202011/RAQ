"""Generate two private Flex builds from the prepared CPU tree."""
from pathlib import Path
import shutil
here=Path(__file__).parent
root=Path('.experiments/flex')
cpu=root/'cpu'
dest=root/'cuda'
dest.mkdir(exist_ok=True)
for path in ('src','dictionary','pgo_data'):
    shutil.copytree(cpu/path,dest/path,dirs_exist_ok=True)
for path in ('weights.c11','makefile','encoder_split.lds','runtime_exports.map','features.bin','reference.rows','build-pipe.sh'):
    shutil.copyfile(cpu/path,dest/path)
for path in ('channel.h','service.cu','bench.sh','run.py','mix.h','native.py','verify.py'):
    shutil.copyfile(here/path,dest/path)
shutil.copyfile(here.parent/'replay.cpp',dest/'replay.cpp')
opt=dest/'src/tf1/opt'
shutil.copyfile(here/'channel.h',opt/'channel.h')
def edit(s,a,b):
    if s.count(a)!=1: raise ValueError(a)
    return s.replace(a,b)
kern=(here.parent/'cpu/attention.cu').read_text().split('void serve(')[0]
kern=kern.replace('packet.h','channel.h').replace('if(p->shortwin[i] && t+1>1536){','int win=p->shortwin[i]; if(win && t+1>win){').replace('1536','win')
(dest/'attention-kernels.cuh').write_text(kern)
kda=opt/'kda.cpp'
k='#include "channel.h"\n'+kda.read_text()
k=edit(k,'  for (int h = 0; h < 3; h++)\n    kda_sweep_rows','''  if(bridge::mask & 2){
    auto &b=bridge::get().sweep;
    static_assert(sizeof(st.S)==sizeof(b.state) && sizeof(KdaHeadRow)==1024);
    if(!(bridge::mask&8))memcpy(b.state,st.S,sizeof(st.S));
    for(int h=0;h<3;h++){
      memcpy(b.rows[h],hr[h],n*sizeof(KdaHeadRow));
      memcpy(b.beta[h],bet[h],n*sizeof(float));
    }
    bridge::request(bridge::KDA,bridge::kda_layer,n);
    if(!(bridge::mask&8))memcpy(st.S,b.state,sizeof(st.S));
    memcpy(o192,b.out,n*192*sizeof(float));
  } else for (int h = 0; h < 3; h++)
    kda_sweep_rows''')
k=edit(k,'n == 1 && !out && q, 1','n == 1 && !out && q && !(bridge::mask&2), 1')
kda.write_text(k)
def mlp(s):
    s=edit(s,'      kda_layer_steps(L.kw,','      bridge::kda_layer=ki;\n      kda_layer_steps(L.kw,')
    s=s.replace('    for (int i = 0; i < NKIMI; i++) kda_layer_reset(kst[i]);','    memset(bridge::initialized,0,sizeof bridge::initialized);\n    for (int i = 0; i < NKIMI; i++) kda_layer_reset(kst[i]);')
    s=edit(s,'    {\n      PSCOPE(PS_MM_MLP_UP);','''    if(bridge::mask&4){
      auto &d=bridge::get().dense;
      for(int j=0;j<n;j++)memcpy(d.input[j],r[j].q5,192);
      bridge::project(l,mm,n);
      for(int j=0;j<n;j++){
        auto &w=r[j];
        memcpy(w.q768,d.hidden[j],mm.down.d_in);
        w.nnz=0;
        for(int i=0;i<mm.down.d_in;i++)if(w.q768[i])w.idx768[w.nnz++]=i;
        memcpy(w.ar_f,d.output[j],192*sizeof(float));
      }
    } else {
      PSCOPE(PS_MM_MLP_UP);''')
    return edit(s,'    {\n      PSCOPE(PS_MM_MLP_DOWN);','    if(!(bridge::mask&4)){\n      PSCOPE(PS_MM_MLP_DOWN);')
h=mlp((opt/'hybrid.inc').read_text()).replace('packet.shortwin[j]=save[j].easy;', 'packet.shortwin[j]=save[j].easy?1536:0;')
(opt/'device.inc').write_text(h)
s=(cpu/'hybrid.cpp').read_text().replace('packet.h','channel.h').replace('hybrid.inc','device.inc')
s=edit(s,'gpu=mode>0; batch_tail=mode>=10;mode%=10;', '''int command=mode;
    bridge::mask=mode/10;gpu=bridge::mask&1;batch_tail=gpu;mode%=10;''')
s=s.replace('mode+10*batch_tail,sec','command,sec').replace('      double busy = 0;', '      bridge::channel=s;\n      double busy = 0;')
s=s.replace('fprintf(stderr,"GPU rows %d\\n",sent);','fprintf(stderr,"GPU rows %d KDA %lu MLP %lu\\n",sent,bridge::calls[2],bridge::calls[4]);')
s=s.replace('if (waitpid(pid, &status, 0) != pid || status)\n    exit(1);','if (waitpid(pid, &status, 0) != pid || status) exit(1);')
s=edit(s,'int main(int argc, char **argv) {','#include "mix.h"\nint main(int argc, char **argv) {')
s=edit(s,'  while(true){', """  auto *mail=shared<Mailbox>(1);
  MixerCheck expected;
  for(int i=0;i<n-1;i++)expected.push(ref[i],rows[i+1].tok);
  while(true){""")
s=edit(s,'    pid_t workers[8];',"""    pid_t mixer=-1;
    auto async_mix=bool(bridge::mask&64);
    if(async_mix){
      mixer=fork();
      if(mixer<0)return 9;
      if(!mixer){
        MixerCheck actual;
        for(int i=0;i<n;i+=batch){
          auto &item=mail->queue[(i/batch)%8];
          wait_flag(&item.full,0);
          for(int j=0;j<batch&&i+j+1<n;j++)actual.push(item.rows[j],rows[i+j+1].tok);
          bridge::notify(&item.full,0);
        }
        if(actual.bytes!=expected.bytes||actual.range.lo!=expected.range.lo||actual.range.hi!=expected.range.hi)_exit(22);
        fprintf(stderr,"mix verified %zu bytes\\n",actual.bytes.size());
        _exit(0);
      }
    }
    pid_t workers[8];""")
s=edit(s,'            Output out;',"""            auto &item=mail->queue[(i/batch)%8];
            if(async_mix&&j==0)wait_flag(&item.full,1);
            Output out;""")
s=edit(s,'            if (memcmp(&out, &ref[k], sizeof out)) {',"""            if(async_mix){
              item.rows[j]=out;
              if(j==batch-1)bridge::notify(&item.full,1);
            }
            if (memcmp(&out, &ref[k], sizeof out)) {""")
s=edit(s,'    double sec =','    if(async_mix)join(mixer);\n    double sec =')
(dest/'device.cpp').write_text(s)
# Native Flex uses its ordinary scheduler, including unread rows and prompts.
native=opt/'model_opt.cpp'
base=mlp(native.read_text())
i=h.index('    if (gpu && (vi < 3')
j=h.index('    for (int j = 0; j < n; j++)   // KV ring',i)
att=h[i:j].replace('gpu && (vi < 3 || batch_tail) && !kv_only','(bridge::mask&1)').replace('if(vi==3)for(int j=0;j<n;j++)packet.shortwin[j]=save[j].easy?1536:0;','for(int j=0;j<n;j++)packet.shortwin[j]=w_sub;')
att=att.replace('t0+j,false,0,true','t0+j,kv_only,0,true').replace('memcpy(packet.x[j].q','if(!kv_only)memcpy(packet.x[j].q').replace('for(int j=0;j<n;j++) quant192','if(!kv_only)for(int j=0;j<n;j++) quant192')
pos=base.index('    for (int j = 0; j < n; j++)   // KV ring')
base=base[:pos]+att+base[pos:]
base=edit(base,'int64_t tj, bool kv_only, int w_sub = 0) {','int64_t tj, bool kv_only, int w_sub = 0,bool prep=false) {')
base=edit(base,'    const int slot = static_cast<int>(tj % win_rt);','    if(prep)return;\n    const int slot = static_cast<int>(tj % win_rt);')
base=edit(base,'    M.load(path);','''    if(const char *v=getenv("FLEX_CUDA"))bridge::mask=atoi(v)&63;
    memset(bridge::loaded,0,sizeof bridge::loaded);
    M.load(path);''')
native.write_text('#include "channel.h"\n'+base)
runner=dest/'src/runner.cpp'
s=runner.read_text().replace('        e.Flush(); fclose(os); std::exit(0);','''        fprintf(stderr,"GPU attn=%lu kda=%lu mlp=%lu\\n",bridge::calls[1],bridge::calls[2],bridge::calls[4]);
        e.Flush(); fclose(os); std::exit(0);''')
s=edit(s,'  unsigned long long pos = 0;\n  int sem_pb', '''  unsigned long long pos = 0;
  timespec section=begin;
  const unsigned long long span=getenv("RAQ_ACTIVE")?strtoull(getenv("RAQ_ACTIVE"),nullptr,10):0;
  int sem_pb''')
s=edit(s,'      if (pos+1==limit) {','''      if(span && pos+1==limit-span)clock_gettime(CLOCK_MONOTONIC,&section);
      if (pos+1==limit) {''')
s=edit(s,'        rusage ru; getrusage(RUSAGE_SELF,&ru);','''        fprintf(stderr,"\\nactive=%llu seconds=%.6f mask=%u\\n",span,(end.tv_sec-section.tv_sec)+(end.tv_nsec-section.tv_nsec)*1e-9,bridge::mask);
        rusage ru; getrusage(RUSAGE_SELF,&ru);''')
runner.write_text('#include "tf1/opt/channel.h"\n'+s)
