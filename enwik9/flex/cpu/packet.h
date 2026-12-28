#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/un.h>
struct Input {signed char q[192],k[64],v[64];};
struct Packet {int start,layer,count;float coef[3],scale[3];Input x[64];int shortwin[64];};
inline bool gpu=false,batch_tail=false;
inline int sent=0;
inline bool transfer(int fd,void *buf,size_t n,bool send){
 auto p=(char*)buf;
 while(n){
 auto z=send?write(fd,p,n):read(fd,p,n);
 if(z<=0)return false;
 p+=z;n-=z;
 }
 return true;
}
inline sockaddr_un endpoint(){
 sockaddr_un addr{};addr.sun_family=AF_UNIX;
 strcpy(addr.sun_path,"attention.sock");return addr;
}
inline void exchange_rows(Packet &packet,float (*result)[192]){
 static int fd=-1;
 if(fd<0){
 fd=socket(AF_UNIX,SOCK_STREAM,0);
 auto addr=endpoint();
 if(connect(fd,(sockaddr*)&addr,sizeof addr)) {perror("attention");_exit(41);}
 }
 if(!transfer(fd,&packet,sizeof packet,true)||!transfer(fd,result,packet.count*768,false))_exit(42);
 sent+=packet.count;
}
