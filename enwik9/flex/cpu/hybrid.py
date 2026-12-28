"""Generate an isolated read-row benchmark with CUDA attention over a local socket."""
from pathlib import Path
src=Path(__file__).parent
dest=Path('.experiments/flex/cpu')
opt=dest/'src/tf1/opt'
model=(opt/'pipe_model.inc').read_text()
assert 'if (!first) zb_embed' in model
a=model.index('    for (int j = 0; j < n; j++)   // KV ring')
b=model.index('    if (!kv_only) {',a)
model=model[:a]+'''    if (gpu && vi < 3 && !kv_only && !w_sub && L.win==8192) {
      Packet packet{};
      packet.start=t0;
      packet.layer=vi;
      packet.count=n;
      memcpy(packet.coef,L.coef,12);
      memcpy(packet.scale,L.sv,12);
      for(int j=0;j<n;++j){
        van_row(vi,r[j],t0+j,false,0,true);
        memcpy(packet.x[j].q,qq,192);
        memcpy(packet.x[j].k,kk,64);
        memcpy(packet.x[j].v,vv,64);
      }
      float result[64][192];
      exchange_rows(packet,result);
      for(int j=0;j<n;++j) quant192_u8(result[j],L.op.s_act,r[j].q5);
    } else
'''+model[a:]
model=model.replace('int64_t tj, bool kv_only, int w_sub = 0) {','int64_t tj, bool kv_only, int w_sub = 0,bool prep=false) {').replace('    const int slot = static_cast<int>(tj % win_rt);','    if(prep)return;\n    const int slot = static_cast<int>(tj % win_rt);')
(opt/'hybrid.inc').write_text(model)
s=(src/'pipe.cpp').read_text().replace('#include "src/tf1/opt/pipe_model.inc"','#include "packet.h"\n#include "src/tf1/opt/hybrid.inc"')
s=s.replace('slots = 10, batch = 16','slots = 8, batch = 64')
i=s.index('  int configs[] = {1, 4')
j=s.index('    auto start =',i)
s=s[:i]+'''  fprintf(stderr,"Ready, ring bytes %zu\\n",slots*sizeof(Slot));
#endif
  while(true){
    FILE *f=fopen("commands","r");
    int mode;
    if(!f || fscanf(f,"%d",&mode)!=1 || mode<0)return 0;
    fclose(f);
    int config=14, stages=4;
    gpu=mode>0;
    int depth=mode>1?mode:slots;
    if(depth>slots)return 8;
'''+s[j:]
s=s.replace('ring[i / batch % slots]', 'ring[i / batch % depth]')
s=s.replace('    fflush(stdout);','''    fflush(stdout);
    FILE *done=fopen("done","w");
    if(!done)return 8;
    fprintf(done,"%d %.6f\\n",mode,sec);
    fclose(done);''')
s=s.replace('      _exit(0);','      fprintf(stderr,"GPU rows %d\\n",sent);\n      _exit(0);')
(dest/'hybrid.cpp').write_text(s)

# The learned deltas modify the second head only. Buffer the codes, then
# replay fw_prep/fw_apply in row order before each individual head.
model=model.replace('gpu && vi < 3 && !kv_only && !w_sub','gpu && (vi < 3 || batch_tail) && !kv_only')
model=model.replace('packet.count=n;', '''packet.count=n;
      if(vi==3)for(int j=0;j<n;j++)packet.shortwin[j]=save[j].easy;''')
model=model.replace('  // the MLP of layer l for the rows', '''  struct Saved {
    float key[192],key12[192];
    bool easy;
    struct Code { int nnz; uint8_t q[DMLP]; uint16_t idx[DMLP+16]; } codes[3];
  };
  Saved save[64];
  int replay_index;
  // the MLP of layer l for the rows''')
model=model.replace('    const bool fw_blk = fw_gel', '''    if(batch_tail && l>=13)for(int j=0;j<n;j++){
      auto &d=save[j].codes[l-13];
      d.nnz=r[j].nnz;
      memcpy(d.idx,r[j].idx768,d.nnz*sizeof(uint16_t));
      memcpy(d.q,r[j].q768,sizeof d.q);
    }
    const bool fw_blk = fw_gel''')
model=model.replace('      if (l == 12 && !kv_last)', '''      if (batch_tail && l==12) for(int j=0;j<n;j++)memcpy(save[j].key12,r[j].x,D*sizeof(float));
      if (l == 12 && !kv_last)''')
model=model.replace('      mlp_block(l, r, n);','''      if (batch_tail && l==15) for(int j=0;j<n;j++)memcpy(save[j].key,r[j].x,D*sizeof(float));
      mlp_block(l, r, n);''')
model=model.replace('    zb_layers(this, 1, false, first, NL, t);','''    if(first==NL){
      auto &row=save[replay_index];
      memcpy(sc_l12_stage,row.key12,sizeof row.key12);
      memcpy(sc_l2_stage,row.key,sizeof row.key);
      if(fw_gel)for(int b=0;b<3;b++){
        auto &d=row.codes[b];
        memcpy(q768,d.q,sizeof d.q);
        memcpy(idx768,d.idx,d.nnz*sizeof(uint16_t));
        fw_prep(b,d.nnz,M.mlp[13+b].down_s_act);
        fw_apply(b);
      }
    } else zb_layers(this, 1, false, first, NL, t);''')
assert 'auto &row=save' in model and 'struct Saved' in model
(opt/'hybrid.inc').write_text(model)
s=s.replace('gpu=mode>0;', 'gpu=mode>0; batch_tail=mode>=10;mode%=10;')
s=s.replace('        } else\n          for (int j = 0; j < batch; j++) {','''        } else {
          if(batch_tail){
            m.fw_gel=false;
            for(int j=0;j<batch;j++)m.save[j].easy=max_prior_h16(rows[i+j].p)>=0x399a;
            m.zb_layers(slot.row,batch,false,12,16,i);
          }
          for (int j = 0; j < batch; j++) {
            m.replay_index=j;''')
s=s.replace('m.step(m.tok, out.main, first);','m.step(m.tok,out.main,batch_tail?16:first);').replace('        busy +=','        }\n        busy +=')
s=s.replace('fprintf(done,"%d %.6f\\n",mode,sec);','fprintf(done,"%d %.6f\\n",mode+10*batch_tail,sec);')
assert 'm.replay_index' in s
(dest/'hybrid.cpp').write_text(s)
