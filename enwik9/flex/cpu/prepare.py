"""Generate an experimental Flex tree without touching the live encoder."""
from pathlib import Path
import shutil
import sys

root=Path('.experiments/flex')
build=root/('cpu' if '--full' not in sys.argv else 'cpu-full')
src=build/'src'
shutil.copytree(root/'cmix-max-flex-1.2',build,dirs_exist_ok=True)
shutil.copyfile(Path(__file__).with_name('team.h'),src/'team.h')
path=src/'tf1/opt/attn.cpp'
s='#include "../../team.h"\n'+path.read_text()
call='  m2a_qk3_u8_blocks(kh, &plan, &aux, g_sc3[0] + sc_off, nfull);'
assert s.count(call)==1
s=s.replace(call,'''  if ((raq_cpu::team.flags & 1) && nfull >= 128) {
    M2aQAux other = aux;
    const int split=(nfull/2)&~3;
    raq_cpu::team.both([&](int side) {
      const int first=side?split:0;
      m2a_qk3_u8_blocks(kh+first*1024,&plan,side?&other:&aux,
                         g_sc3[0]+sc_off+first*16,side?nfull-first:split);
    });
    for(int h=0;h<3;++h)
      _mm256_store_ps(aux.vm[h],_mm256_max_ps(_mm256_load_ps(aux.vm[h]),
                                              _mm256_load_ps(other.vm[h])));
  } else {
'''+call+'''
  }''')
i=s.index('#pragma clang loop unroll(disable)',s.index('void m2a_pv3('))
j=s.index('    const int np =',i)
k=s.index('\n}\n#undef M2A_PVT',j)
s=s[:i]+'''  auto calc = [&](int half) {
    for (int p0=0;p0<np_all;p0+=1024) {
'''+s[j:k]+'''
  };
  if ((raq_cpu::team.flags & 2) && np_all >= 1024) raq_cpu::team.both(calc);
  else { calc(0); calc(1); }'''+s[k:]
path.write_text(s)
path=src/'runner.cpp'
s='#include "team.h"\n#include <sys/resource.h>\n#include <time.h>\n'+path.read_text()
s=s.replace('  console_progress::Begin();','  console_progress::Begin();\n  raq_cpu::team.start();')
if '--full' not in sys.argv:
    i=s.index('  FILE* data_in = fopen',s.index('bool RunCompression('))
    j=s.index('  FILE* temp_in = fopen',i)
    s=s[:i]+'''  *input_bytes=1000000000;
  FILE* temp_in=fopen(input_path.c_str(),"rb");
'''+s[s.index('  if (!temp_in)',j):]
    i=s.index('  if (selfextract_comp()')
    j=s.index('  FILE* dictionary = fopen(".dict"',i)
    s=s[:i]+'''  isbn_check::after_at.an=true;
  census_block_active=true;
'''+s[j:]
    s=s.replace('  Encoder e(os, p);','''  Encoder e(os, p);
  const char* option=getenv("RAQ_LIMIT");
  const unsigned long long limit=option?strtoull(option,nullptr,10):input_bytes;
  timespec begin; clock_gettime(CLOCK_MONOTONIC,&begin);''')
    s=s.replace('      AfterStreamByte(p, c);   // the readers','''      if (pos+1==limit) {
        timespec end; clock_gettime(CLOCK_MONOTONIC,&end);
        rusage ru; getrusage(RUSAGE_SELF,&ru);
        fprintf(stderr,"\\nmode=%d n=%llu seconds=%.6f KiB=%ld calls=%llu emitted=%zu\\n",
          raq_cpu::team.flags,limit,(end.tv_sec-begin.tv_sec)+(end.tv_nsec-begin.tv_nsec)*1e-9,
          ru.ru_maxrss,raq_cpu::team.calls,e.OutputSize());
        e.Flush(); fclose(os); std::exit(0);
      }
      AfterStreamByte(p, c);   // the readers''')
path.write_text(s)
