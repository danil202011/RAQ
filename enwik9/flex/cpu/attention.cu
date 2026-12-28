// SPDX-License-Identifier: GPL-3.0-only
// Flex's quantized exp and PV grouping, ported from the release attn.cpp.
#include "packet.h"
#include <cuda_runtime.h>
#include <thread>
#include <cerrno>
#define CHECK(x) do{auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(e));exit(2);}}while(0)
__device__ int quant(float x){
 x=fmaxf(-87.3365478515625f,x);
 float n=floorf(fmaf(1.44269504088896341f,x,.5f));
 x=fmaf(-n,.693359375f,x);
 x=fmaf(-n,-2.12194440e-4f,x);
 float z=x*x;
 float p=fmaf(1.9875691500E-4f,x,1.3981999507E-3f);
 float q=fmaf(8.3334519073E-3f,x,4.1665795894E-2f);
 float r=fmaf(1.6666665459E-1f,x,5.0000001201E-1f);
 float a=fmaf(p,z*z,fmaf(q,z,r));
 float y=(fmaf(a,z,x)+1.f)*8191.f;
 return __float2int_rn(__uint_as_float(__float_as_uint(y)+(unsigned(int(n))<<23)));
}
struct Bank {int k[16][16384];signed char v[16384][64];};
__global__ void store(Bank *b,const Packet *p){
 int i=blockIdx.x,t=threadIdx.x,j=(p->start+i)&16383;
 if(t<16)b->k[t][j]=reinterpret_cast<const int*>(p->x[i].k)[t];
 b->v[j][t]=p->x[i].v[t];
}
__device__ int spot(int t,int j){return ((t&~8191)+j-(j>(t&8191)?8192:0))&16383;}
__global__ void score(const Bank *b,const Packet *p,float *out){
 int i=blockIdx.x/3,h=blockIdx.x%3,t=p->start+i,n=min(t+1,8192),lane=threadIdx.x;
 // The release rounds the beginning to a 16-key block. When the ring
 // wraps, its two PV pieces are converted to floats independently.
 int offset=0,split=8192;
 if(p->shortwin[i] && t+1>1536){
   if(t+1<8192){
     offset=(n-1536)&~15;
     n-=offset;
   } else {
     n=1536;
     offset=(((t&8191)|15)+1-1536)&8191;
     split=8192-offset;
   }
 }
 __shared__ float sc[8192],tmp[256];
 float mx=-1e30f;
 const int *q=reinterpret_cast<const int*>(p->x[i].q)+16*h;
 for(int j=lane;j<n;j+=256){
 int a=0,pos=spot(t,(offset+j)&8191);
 #pragma unroll
 for(int k=0;k<16;k++)a=__dp4a(q[k],b->k[k][pos],a);
 float s=float(a)*p->coef[h]; sc[j]=s;mx=fmaxf(mx,s);
 }
 tmp[lane]=mx;__syncthreads();
 for(int d=128;d;d/=2){if(lane<d)tmp[lane]=fmaxf(tmp[lane],tmp[lane+d]);__syncthreads();}
 mx=tmp[0];__syncthreads();
 int sum=0;
 for(int j=lane;j<n;j+=256){int e=quant(sc[j]-mx);sc[j]=__int_as_float(e);sum+=e;}
 __shared__ int sums[256];
 sums[lane]=sum;__syncthreads();
 for(int d=128;d;d/=2){if(lane<d)sums[lane]+=sums[lane+d];__syncthreads();}
 float factor=__fdiv_rn(p->scale[h],float(sums[0]));
 int c=lane%64;
 __shared__ int part[256];
 float y=0;
 for(int base=0;base<n;){
 int end=min(n,base+2048);if(base<split)end=min(end,split);
 int acc=0;
 for(int j=base+lane/64;j<end;j+=4)
 acc+=__float_as_int(sc[j])*int(b->v[spot(t,(offset+j)&8191)][c]);
 part[lane]=acc;__syncthreads();
 if(lane<64){
 int total=part[c]+part[c+64]+part[c+128]+part[c+192];
 y=base?fmaf(float(total),factor,y):float(total)*factor;
 }
 __syncthreads();
 base=end;
 }
 if(lane<64)out[blockIdx.x*64+c]=y;
}
void serve(int fd){
 cudaStream_t s;CHECK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
 Bank *b;Packet *p,*host;float *out,*ret;
 CHECK(cudaMalloc(&b,sizeof(Bank)));CHECK(cudaMalloc(&p,sizeof(Packet)));
 CHECK(cudaMalloc(&out,64*768));CHECK(cudaMallocHost(&host,sizeof(Packet)));CHECK(cudaMallocHost(&ret,64*768));
 int next=0;
 while(transfer(fd,host,sizeof(Packet),false)){
 if(host->count<1||host->count>64||host->start!=next)abort();
 next+=host->count;
 CHECK(cudaMemcpyAsync(p,host,sizeof(Packet),cudaMemcpyHostToDevice,s));
 store<<<host->count,64,0,s>>>(b,p);
 score<<<host->count*3,256,0,s>>>(b,p,out);
 CHECK(cudaMemcpyAsync(ret,out,host->count*768,cudaMemcpyDeviceToHost,s));
 CHECK(cudaStreamSynchronize(s));
 if(!transfer(fd,ret,host->count*768,true))break;
 }
 close(fd);cudaFreeHost(host);cudaFreeHost(ret);cudaFree(out);cudaFree(p);cudaFree(b);cudaStreamDestroy(s);
}
int main(){
 CHECK(cudaFree(nullptr));
 int server=socket(AF_UNIX,SOCK_STREAM,0);
 auto addr=endpoint();
 if(bind(server,(sockaddr*)&addr,sizeof addr)||listen(server,8)){perror("bind");return 1;}
 puts("ready");fflush(stdout);
 for(;;){
 int fd=accept(server,nullptr,nullptr);if(fd<0)break;
 std::thread(serve,fd).detach();
 }
}
