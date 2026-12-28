"""Extract the release semantic projection without cache mutation or reranking."""
from pathlib import Path
src = Path('.experiments/flex/cpu')
p = (src/'src/predictor.cpp').read_text()
def section(start, end):
    i = p.index(start)
    return p[i:p.index(end, i)]
code = section('static inline uint32_t SemRng', '// first slot of a bucket')
code += section('namespace sem2_cfg {', '}  // namespace sem2_cfg') + '}\n'
code += 'using namespace semantic_cache;\nvoid init(State &s, bool is_sem2){\n'
code += section('  uint64_t r = is_sem2 ?', '  for (int c = 0; c < kUC4;') + '}\n'
code += 'void project(State &s,bool is_sem2,const float *x,int strom_pb,double p1,uint32_t *out){\n'
code += section('  float xc[192];', '  const int pf_local = 6;')
code += 'memcpy(out,bix,sizeof(uint32_t)*nprobe*(is_sem2?kL2:kL));}\n'
(src/'project.inc').write_text(code)
