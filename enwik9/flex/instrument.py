"""Instrument a private copy of the GPL cmix-max-flex-1.2 native encoder."""
from pathlib import Path
import shutil

root = Path('.experiments/flex')
src = root/'cmix-max-flex-1.2'
build = root/'build'
run = root/'run'
run.mkdir(exist_ok=True)
shutil.copytree(src, build, dirs_exist_ok=True)
for path,name in [('weights.c11','weights.c11'),('dictionary/english.hints','.hints'),
                  ('src/readalike_prepr/data/new_article_order','.new_article_order')]:
    shutil.copyfile(src/path,run/name)

def edit(name,a,b,count=1):
    p=build/'src'/name
    s=p.read_text()
    assert s.count(a)==count,(name,a,s.count(a))
    p.write_text(s.replace(a,b))

edit('coder/encoder.h','void Encode(int bit);','void Encode(int bit,int shift);')
edit('coder/encoder.cpp','void Encoder::Encode(int bit) {','uint32_t raq_prob[8];\nvoid Encoder::Encode(int bit,int shift) {')
edit('coder/encoder.cpp','floor_stage::Mid(x1_, x2_, p_->SemCorrect','floor_stage::Mid(x1_, x2_, raq_prob[7-shift] = p_->SemCorrect')
r='runner.cpp'
edit(r,'e.Encode(bit);','e.Encode(bit,j);',2)
edit(r,'e.Encode((c>>j)&1);','e.Encode((c>>j)&1,j);')
edit(r,'if (selfextract_comp() != 0)', 'if (false)')
edit(r,'  // construct a selfextracting decompressor binary;', '  return true;\n  // construct a selfextracting decompressor binary;')
edit(r,'  Encoder e(os, p);','''  Encoder e(os, p);
  extern uint32_t raq_prob[8];
  FILE *tape=nullptr;
  char file[80];
  FILE *log=fopen("marks.tsv","w");
  if(!log) abort();
  fprintf(log,"%llu %ld\\n",input_bytes,ftell(os)); fflush(log);''')
edit(r,'      p->SemByteStart(sem_pb);\n      sem_pb = c;', '''      memset(raq_prob,0,sizeof(raq_prob));
      p->SemByteStart(sem_pb);
      sem_pb = c;''')
edit(r,'      AfterStreamByte(p, c);   // the readers', '''      if (!tape) {
        snprintf(file,sizeof(file),"trace-%09llu.part",pos);
        tape=fopen(file,"wb"); if(!tape) abort();
      }
      if(fwrite(raq_prob,sizeof(raq_prob),1,tape)!=1) abort();
      if((pos+1)%65536==0 || pos+1==input_bytes) {
        char done[80]; snprintf(done,sizeof(done),"trace-%09llu.bin",pos/65536*65536);
        if(fclose(tape) || rename(file,done)) abort();
        tape=nullptr;
        fprintf(log,"%llu %zu\\n",pos+1,e.OutputSize()); fflush(log);
      }
      AfterStreamByte(p, c);   // the readers''')
edit(r,'  fclose(data_out);\n  remove(temp_path.c_str());\n  return true;\n}\n\nbool RunDecompression','  fclose(data_out);\n  return true;\n}\n\nbool RunDecompression')
