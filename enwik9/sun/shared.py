"""One learned bijective address space for storage, ordering and retrieval."""
import json
import lzma
import os
import struct
import sys
import numpy as np
import torch
from torch import nn
from . import world as w
from .world import c
from .convergence import validate
from raq2.codebooks import get_lloyd_max

joint = os.environ.get('JOINT_ORDER') == '1'
folder = w.dest/('joint' if joint else 'shared')
archive = folder/'prefix.bin'
header = struct.Struct('<4sI256s')


class Branches(nn.Module):
    """Each internal node decides which child gets the positive sign."""
    def __init__(self):
        super().__init__()
        address = torch.arange(256)[:, None]
        depth = torch.arange(8)
        self.register_buffer('nodes', (1 << depth)-1 + (address >> (8-depth)))
        self.register_buffer('signs', (((address >> (7-depth)) & 1)*2-1).float())
        self.register_buffer('levels', get_lloyd_max(1, 'gaussian')[0])
        self.register_buffer('powers', 1 << (7-depth))
        self.flip = nn.Parameter(torch.full((255,), .01))

    def forward(self):
        value = self.flip[self.nodes]
        # Hard binary forward with a straight-through surrogate derivative.
        phase = self.levels[(value >= 0).long()] + (value-value.detach())
        return self.signs*phase

    def entropy(self, conditional, mass):
        # Minimize sum of marginal bit entropies given the last byte.
        # This is a differentiable proxy, not the range coder's exact length.
        bits = .5 + self() / (2*self.levels[1])
        p = (conditional @ bits).clamp(1e-6,1-1e-6)
        return mass @ (-(p*p.log() + (1-p)*torch.log1p(-p))).sum(1)

    def mapping(self):
        return ((self() > 0).long()*self.powers).sum(1)


class Shared(w.Search):
    def __init__(self, world, tree=None):
        super().__init__(world)
        self.use_metric = True
        self.tree = tree
        self.gain = nn.Parameter(torch.tensor(1.))
        # At inference the index itself already uses the trained coordinates.
        self.register_buffer('coords', Branches().signs, persistent=False)

    def geometry(self):
        codes = self.tree() if self.tree is not None else self.coords
        codes = nn.functional.normalize(codes, dim=-1)
        return self.gain*(codes @ codes.T).float()


def train():
    bank = w.World(w.fit_end)
    tree = Branches().cuda()
    models = []
    for seed in (1, 2):
        torch.manual_seed(seed)
        models.append(Shared(bank,tree).cuda())
    params = list(nn.ModuleList(models).parameters())
    opt = torch.optim.AdamW(params,lr=.0006,fused=True)
    data = torch.from_file(str(c.corpus),size=c.start,dtype=torch.uint8).cuda()
    offset = torch.arange(2048,device='cuda')
    if joint:
        order = bank.code.argsort()
        conditional = bank.conditional[order][:,order]
        mass = bank.global_prob[order]
        print('initial proxy nats',tree.entropy(conditional,mass).item(),flush=True)
    generators = [torch.Generator(device='cuda').manual_seed(i) for i in (1,2)]
    for step in range(4500):
        opt.zero_grad(set_to_none=True)
        for model,gen in zip(models,generators):
            index = torch.randint(w.fit_end,c.start-2048,(2,1),device='cuda',generator=gen)
            batch = data[index+offset].long()
            t = torch.randint(6,2047,(256,),device='cuda',generator=gen)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss = model(batch,t)
            loss.backward()
        if joint:
            # One mean order term per search model, all measured in nats.
            (len(models)*tree.entropy(conditional,mass)).backward()
        if step == 0:
            assert tree.flip.grad.norm().item()>0
        norm = torch.nn.utils.clip_grad_norm_(params,1.,foreach=True)
        if (step+1)%500 == 0 and not torch.isfinite(norm):
            raise FloatingPointError('nonfinite gradient norm')
        opt.step()
        if (step+1)%500 == 0:
            print(step+1,loss.item(),(tree.flip<0).sum().item(),flush=True)
    if joint:
        print('final proxy nats',tree.entropy(conditional,mass).item(),flush=True)
    for i,model in enumerate(models,1):
        torch.save({k:v for k,v in model.state_dict().items() if not k.startswith('tree.')},
                   folder/f'{i}.pt')
    torch.save(tree.state_dict(),folder/'tree.pt')


def decode(path):
    # No training data, model checkpoints or index required.
    with (path if hasattr(path, 'read') else path.open('rb')) as f:
        magic,n,table = header.unpack(f.read(header.size))
        if magic != b'RAQ1' or len(set(table)) != 256:
            raise ValueError('bad mapping')
        inverse = np.frombuffer(table,np.uint8)
        coefficients = np.frombuffer(lzma.decompress(f.read()),np.uint8)
        if len(coefficients)!=n:
            raise ValueError('wrong length')
        return inverse, coefficients


def pack():
    tree = Branches()
    tree.load_state_dict(torch.load(folder/'tree.pt',map_location='cpu',weights_only=True))
    old = torch.load(w.dest/'planes.pt',weights_only=True)['inverse'].argsort()
    code = tree.mapping()[old].numpy().astype(np.uint8)
    inverse = code.argsort().astype(np.uint8)
    if len(set(code)) != 256:
        raise ValueError('noninvertible')
    raw = np.fromfile(c.corpus,np.uint8,count=c.start)
    with archive.open('wb') as f:
        f.write(header.pack(b'RAQ1',len(raw),inverse.tobytes()))
        f.write(lzma.compress(code[raw].tobytes(),preset=3))
    table,coeff = decode(archive)
    if not np.array_equal(table[coeff],raw):
        raise ValueError('prefix mismatch')
    print('restored',len(raw),'stored',archive.stat().st_size,flush=True)
    # This is the same sorted suffix index as world.prepare, now rebuilt
    # exclusively from decoded coefficients.
    keys = np.zeros(len(coeff)-7,np.int64)
    for j in range(7):
        keys <<= 8
        keys |= coeff[6-j:len(coeff)-1-j]
    pos = np.argsort(keys,kind='stable').astype(np.int32)+7
    pos.tofile(folder/f'{c.start}.idx')


@torch.no_grad()
def evaluate(fresh=False):
    inverse, codes = decode(archive)
    bank = w.World(c.start, stored=(inverse,codes,folder))
    data = torch.from_file(str(c.corpus),size=110_200_000,dtype=torch.uint8).cuda()
    if not torch.equal(bank.values,data[:c.start]):
        raise ValueError('memory mismatch')
    target = folder
    rows = stream = None
    if fresh:
        # Rebase by a multiple of the stride. Preserve left context and start
        # both coders cold, using the original cutoff's interval for all arms.
        import subprocess
        target = folder/'fresh132'
        target.mkdir(exist_ok=True)
        rows, stream = target, target/'corpus'
        with c.corpus.open('rb') as f:
            f.seek(132_000_000-2048)
            buf = bytearray(f.read(c.size+6144))
        with stream.open('wb') as f:
            f.seek(c.start-2048)
            f.write(buf)
        with (rows/f'{c.start}.bin').open('wb') as f:
            subprocess.run([c.work/'events'],input=buf[2048:2048+c.size],stdout=f,check=True)
        data[c.start-2048:c.start+c.size+4096] = torch.frombuffer(buf,dtype=torch.uint8).cuda()
    models = []
    for seed in (1,2):
        m = Shared(bank).cuda().eval()
        m.load_state_dict(torch.load(folder/f'{seed}.pt',weights_only=True))
        models.append(m)
    results = {}
    for mode in ('search','no_metric','fixed'):
        for m in models:
            m.fixed = mode=='fixed'
            m.use_metric = mode=='search'
            x = data[c.start:c.start+4096].view(2,2048).long()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                a = m(x)
                altered = x.clone()
                altered[:,1024:] ^= 127
                torch.testing.assert_close(a[:,:1024],m(altered)[:,:1024],atol=2e-6,rtol=0)
                t = torch.arange(6,2047,17,device='cuda')
                torch.testing.assert_close(m(x,t),nn.functional.cross_entropy(
                    a[:,t].flatten(0,1),x[:,t+1].flatten()),atol=1e-5,rtol=1e-5)
        path = target/mode
        path.mkdir(exist_ok=True)
        result = c.measure(models,data,path,rows,stream)
        result['validation_bpb'] = validate(models,data[110_000_000-1024:110_000_000+128*1024+1])
        results[mode] = result
        (target/'results.json').write_text(json.dumps(results,indent=2))


if __name__ == '__main__':
    torch.set_num_threads(3)
    folder.mkdir(exist_ok=True,parents=True)
    if w.mode_name != 'original':
        raise ValueError('unset WORLD_MODE for shared training')
    {'train':train,'pack':pack,'test':evaluate,'fresh':lambda: evaluate(True)}[sys.argv[1]]()
