"""Generate consecutive read rows, with the original fixture as a prefix check."""
from pathlib import Path
src=Path(__file__).parent
d=Path('.experiments/flex/cuda')
s=(src.parent/'cpu/features.cpp').read_text().replace('262144','8388608').replace('Features serial[N], ahead[N];','')
s=s[:s.index('  // Flex owns')]+'''  auto *ahead=new Features[N]();
  auto job=async(launch::async,make_rows,ahead,false,true,false);
  make_rows(ahead,true,false,false);
  job.get();
  FILE *out=fopen("../long.rows","wb");
  if(!out||fwrite(ahead,sizeof(Features),N,out)!=N||fclose(out))return 3;
}
'''
(d/'long-input.cpp').write_text(s)
sh=(src.parent/'cpu/features.sh').read_text().replace('features.cpp','long-input.cpp').replace('ppm-test','long-ppm').replace('./features\n','./features\ncmp -n 110100480 ../features.bin ../long.rows\n')
(d/'long-input.sh').write_text(sh)
