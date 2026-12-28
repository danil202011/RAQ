// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/stat.h>
#include <linux/futex.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <ctime>
struct Input {signed char q[192],k[64],v[64];};
struct Packet {int start,layer,count;float coef[3],scale[3];Input x[64];int shortwin[64];};
namespace bridge {
enum Op { IDLE,ATTN,KDA,LOAD,MLP,STOP };
struct Params {
 int width,cap;
 float act,upscale[1024],downscale[192];
 signed char up[48][1024][4],down[256][192][4];
 int correction[192];
};
struct Sweep {
 float state[3][4096],rows[3][64][4][64],beta[3][64],out[64][192];
};
struct Dense {
 unsigned char input[64][192],hidden[64][1024];
 float output[64][192];
};
struct alignas(4096) Queue {
 alignas(64) int op,layer,count; unsigned flags; bool reset;
 Packet packet;
 float answer[64][192];
 Sweep sweep;
 Dense dense;
 Params params;
};
inline Queue *q=nullptr;
inline unsigned mask=0;
inline int kda_layer=0;
inline bool initialized[12]{};
inline int channel=0;
inline bool loaded[16]{};
inline unsigned long calls[5]{};
inline void fail(const char *msg){perror(msg);_exit(72);}
inline Queue* mapping(bool create){
 int fd=open("flex.queue",O_RDWR|(create?O_CREAT|O_EXCL:0),0600);
 if(fd<0)fail("open flex.queue");
 size_t n=4*sizeof(Queue);
 if(create&&ftruncate(fd,n))fail("size queue");
 struct stat st{};
 if(fstat(fd,&st)||st.st_size!=off_t(n))fail("queue layout");
 auto p=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
 close(fd);
 if(p==MAP_FAILED)fail("map queue");
 return static_cast<Queue*>(p);
}
inline void notify(int *p,int value){
 __atomic_store_n(p,value,__ATOMIC_RELEASE);
 syscall(SYS_futex,p,FUTEX_WAKE,1,nullptr,nullptr,0);
}
inline int await_change(int *p,int prior,bool timed){
 timespec timeout{30,0};
 for(;;){
   int v=__atomic_load_n(p,__ATOMIC_ACQUIRE);
   if(v!=prior)return v;
   if(syscall(SYS_futex,p,FUTEX_WAIT,prior,timed?&timeout:nullptr,nullptr,0)<0&&errno!=EAGAIN&&errno!=EINTR)fail("CUDA queue");
 }
}
inline Queue &get(){
 if(!q)q=mapping(false)+channel;
 return *q;
}
inline void request(int op,int layer,int n){
 auto &z=get();
 if(n<1||n>64||layer<0||layer>=16)abort();
 z.layer=layer;z.count=n;z.flags=mask;
 if(op==KDA){
   if(layer>=12)abort();
   z.reset=!initialized[layer];
   initialized[layer]=true;
 }
 notify(&z.op,op);
 if(await_change(&z.op,op,true)!=IDLE)abort();
 ++calls[op];
}
template<class T> void project(int l,const T &mm,int n){
 auto &z=get();
 if(!loaded[l]){
   auto &p=z.params;
   const auto &u=mm.up.m;
   p.width=mm.down.d_in;
   if(p.width>1024||u.d_in!=192||u.rows_padded!=p.width||u.group_rows!=8)abort();
   p.cap=mm.down.u8_act?254:127;
   p.act=mm.down_s_act;
   for(int r=0;r<p.width;r++){
     auto g=u.arena+(r/8)*(u.bytes/u.ngroups);
     memcpy(&p.upscale[r],g+32+4*(r%8),4);
     for(int c=0;c<192;c++){
       int v=u.i4?int((g[64+c/8*32+r%8*4+c%4]>>(c%8/4*4))&15)-8:
         (signed char)g[64+c/4*32+r%8*4+c%4];
       p.up[c/4][r][c%4]=v;
     }
   }
   for(int r=0;r<192;r++){
     p.downscale[r]=mm.down.fold[r];p.correction[r]=0;
     for(int c=0;c<p.width;c++){
       int v=((mm.down.cols[c*128+r%96]>>(r/96*4))&15)-7;
       p.down[c/4][r][c%4]=v;
       p.correction[r]+=128*v;
     }
   }
   request(LOAD,l,n);loaded[l]=true;
 }
 request(MLP,l,n);
}
}
inline bool gpu=false,batch_tail=false;
inline int sent=0;
inline void exchange_rows(Packet &packet,float (*result)[192]){
 auto &z=bridge::get();z.packet=packet;
 bridge::request(bridge::ATTN,packet.layer,packet.count);
 memcpy(result,z.answer,packet.count*768);sent+=packet.count;
}
