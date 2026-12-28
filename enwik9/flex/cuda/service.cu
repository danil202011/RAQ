// SPDX-License-Identifier: GPL-3.0-only
#include "attention-kernels.cuh"
using namespace bridge;
__global__ void recurrence(Sweep *s,int n,float *memory){
 int h=blockIdx.x/2,c=(blockIdx.x%2)*32+threadIdx.x;
 float state[64];
 #pragma unroll
 for(int i=0;i<64;i++)state[i]=memory[4096*h+64*i+c];
 for(int j=0;j<n;j++){
   auto &r=s->rows[h][j];
   float dot=0;
   #pragma unroll
   for(int i=0;i<64;i++){
     state[i]=__fmul_rn(state[i],r[2][i]);
     dot=fmaf(r[0][i],state[i],dot);
   }
   float u=s->beta[h][j]*(r[3][c]-dot),y=0;
   #pragma unroll
   for(int i=0;i<64;i++){
     state[i]=fmaf(r[0][i],u,state[i]);
     y=fmaf(r[1][i],state[i],y);
   }
   s->out[j][64*h+c]=y;
 }
 #pragma unroll
 for(int i=0;i<64;i++)memory[4096*h+64*i+c]=state[i];
}
__device__ int word(const void *p){return *reinterpret_cast<const int*>(p);}
__global__ void up(const Params *p,Dense *d){
 int r=blockIdx.x*128+threadIdx.x,j=blockIdx.y;
 if(r>=p->width)return;
 int a=0;
 #pragma unroll
 for(int k=0;k<48;k++)a=__dp4a(word(p->up[k][r]),word(d->input[j]+4*k)^int(0x80808080u),a);
 float x=fmaxf(0.f,a*p->upscale[r]);
 d->hidden[j][r]=__float2int_rn(fminf(float(p->cap),__fdiv_rn(x*x,p->act)));
}
__global__ void down(const Params *p,Dense *d){
 int r=threadIdx.x,j=blockIdx.x;
 int a=p->correction[r];
 for(int k=0;k<p->width/4;k++)a=__dp4a(word(p->down[k][r]),word(d->hidden[j]+4*k)^int(0x80808080u),a);
 d->output[j][r]=__fadd_rn(0.f,a*p->downscale[r]);
}
// A block owns one token, sharing its activation vector between projections.
__global__ void fused(const Params *p,Dense *d){
 __shared__ int hidden[256];
 int j=blockIdx.x;
 auto *bytes=reinterpret_cast<unsigned char*>(hidden);
 for(int r=threadIdx.x;r<p->width;r+=blockDim.x){
   int a=0;
   #pragma unroll
   for(int k=0;k<48;k++)a=__dp4a(word(p->up[k][r]),word(d->input[j]+4*k)^int(0x80808080u),a);
   float x=fmaxf(0.f,a*p->upscale[r]);
   unsigned char q=__float2int_rn(fminf(float(p->cap),__fdiv_rn(x*x,p->act)));
   bytes[r]=q;
   d->hidden[j][r]=q;
 }
 __syncthreads();
 int r=threadIdx.x;
 if(r<192){
   int a=p->correction[r];
   for(int k=0;k<p->width/4;k++)a=__dp4a(word(p->down[k][r]),hidden[k]^int(0x80808080u),a);
   d->output[j][r]=__fadd_rn(0.f,a*p->downscale[r]);
 }
}
void worker(Queue *z){
 cudaStream_t s;cudaEvent_t ev;
 CHECK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
 CHECK(cudaEventCreateWithFlags(&ev,cudaEventDisableTiming|cudaEventBlockingSync));
 Queue *pinned;CHECK(cudaMallocHost(&pinned,sizeof(Queue)));
 Queue *d;Params *params;Bank *banks;
 CHECK(cudaMalloc(&d,sizeof(Queue)));
 CHECK(cudaMalloc(&params,16*sizeof(Params)));
 CHECK(cudaMalloc(&banks,4*sizeof(Bank)));
 float *memory;
 CHECK(cudaMalloc(&memory,12*sizeof(z->sweep.state)));
 cudaGraphExec_t graphs[5][16][2][2]{};
 for(;;){
 int op=await_change(&z->op,IDLE,false),l=z->layer,n=z->count;
 if(op==STOP)break;
 if(l<0||l>=16||n<1||n>64)abort();
 bool persistent=(z->flags&8)&&op==KDA;
 bool combine=(z->flags&32)&&op==MLP;
 bool capture=(z->flags&16)&&op!=LOAD&&(n==64||n==1);
 if(op<1||op>MLP||(op==KDA&&l>=12))abort();
 auto &graph=graphs[op][l][n==64][persistent||combine];
 float *state=persistent?memory+l*12288:&d->sweep.state[0][0];
 if(persistent&&z->reset)CHECK(cudaMemsetAsync(state,0,sizeof z->sweep.state,s));
 if(op==ATTN){
   if(l>=4||z->packet.count!=n)abort();
   pinned->packet=z->packet;
 }else if(op==KDA){
   if(!persistent)memcpy(pinned->sweep.state,z->sweep.state,sizeof z->sweep.state);
   for(int h=0;h<3;h++){
     memcpy(pinned->sweep.rows[h],z->sweep.rows[h],n*1024);
     memcpy(pinned->sweep.beta[h],z->sweep.beta[h],n*4);
   }
 }else if(op==LOAD){
   if(z->params.width<4||z->params.width>1024||z->params.width%4)abort();
   memcpy(&pinned->params,&z->params,sizeof(Params));
 }else memcpy(pinned->dense.input,z->dense.input,n*192);
 if(!capture||!graph){
   if(capture)CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
   #define UP(a,len) CHECK(cudaMemcpyAsync(&d->a,&pinned->a,len,cudaMemcpyHostToDevice,s))
   #define BACK(a,len) CHECK(cudaMemcpyAsync(&pinned->a,&d->a,len,cudaMemcpyDeviceToHost,s))
   if(op==ATTN){
     UP(packet,sizeof(Packet));
     store<<<n,64,0,s>>>(banks+l,&d->packet);
     score<<<n*3,256,0,s>>>(banks+l,&d->packet,&d->answer[0][0]);
     BACK(answer,n*768);
   }else if(op==KDA){
     if(!persistent)UP(sweep.state,sizeof z->sweep.state);
     if(n==64){
       UP(sweep.rows,sizeof z->sweep.rows+sizeof z->sweep.beta);
     }else{
       for(int h=0;h<3;h++){
         UP(sweep.rows[h],n*1024);
         UP(sweep.beta[h],n*4);
       }
     }
     recurrence<<<6,32,0,s>>>(&d->sweep,n,state);
     if(!persistent)BACK(sweep.state,sizeof z->sweep.state);
     BACK(sweep.out,n*768);
   }else if(op==LOAD){
     CHECK(cudaMemcpyAsync(params+l,&pinned->params,sizeof(Params),cudaMemcpyHostToDevice,s));
   }else{
     UP(dense.input,n*192);
     if(combine)fused<<<n,256,0,s>>>(params+l,&d->dense);
     else{
       up<<<dim3(8,n),128,0,s>>>(params+l,&d->dense);
       down<<<n,192,0,s>>>(params+l,&d->dense);
     }
     BACK(dense.hidden,n*1024);
     BACK(dense.output,n*768);
   }
   CHECK(cudaGetLastError());
   if(capture){
     cudaGraph_t g;
     CHECK(cudaStreamEndCapture(s,&g));
     CHECK(cudaGraphInstantiate(&graph,g,0));
     CHECK(cudaGraphDestroy(g));
   }
 }
 if(capture)CHECK(cudaGraphLaunch(graph,s));
 CHECK(cudaEventRecord(ev,s));CHECK(cudaEventSynchronize(ev));
 if(op==ATTN)memcpy(z->answer,pinned->answer,n*768);
 if(op==KDA){
   if(!persistent)memcpy(z->sweep.state,pinned->sweep.state,sizeof z->sweep.state);
   memcpy(z->sweep.out,pinned->sweep.out,n*768);
 }
 if(op==MLP){
   memcpy(z->dense.hidden,pinned->dense.hidden,n*1024);
   memcpy(z->dense.output,pinned->dense.output,n*768);
 }
 notify(&z->op,IDLE);
 }
 for(auto &op:graphs)for(auto &layer:op)for(auto &size:layer)for(auto graph:size)
   if(graph)CHECK(cudaGraphExecDestroy(graph));
 cudaFree(memory);
 cudaFreeHost(pinned);cudaFree(banks);cudaFree(params);cudaFree(d);cudaStreamDestroy(s);cudaEventDestroy(ev);
}
int main(){
 auto z=mapping(true);
 CHECK(cudaFree(nullptr));
 std::thread jobs[4];
 for(int i=0;i<4;i++)jobs[i]=std::thread(worker,z+i);
 puts("ready");fflush(stdout);
 getchar();
 for(int i=0;i<4;i++){notify(&z[i].op,STOP);jobs[i].join();}
 unlink("flex.queue");
}
