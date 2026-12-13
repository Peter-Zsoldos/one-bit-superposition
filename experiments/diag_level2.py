import os, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained('gpt2'); m = AutoModelForCausalLM.from_pretrained('gpt2').cuda().eval(); G = torch.Generator(device='cuda').manual_seed(0)
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00001-of-00002.parquet')))[0]
ids = tok('\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:30000] if t.strip())[:1_500_000])['input_ids']; seqs = torch.tensor(ids[:300 * 128]).view(300, 128)
dp = m.transformer.h[2].mlp.c_proj; W = 3072; cap = {}
h = dp.register_forward_pre_hook(lambda mod, a: cap.__setitem__('a', a[0].detach())); S = []
with torch.no_grad():
    for b in range(0, 200, 16): m(seqs[b:b + 16].cuda()); a = cap['a'][:, 7:].reshape(-1, W); S.append(a[torch.randperm(a.shape[0], device='cuda', generator=G)[:512]])
h.remove(); S = torch.cat(S); p = {q: torch.quantile(S.abs().float(), q / 100, 0) for q in (50, 90, 99)}
cuts = torch.stack([p[50], p[90], p[99]], -1)
def cell(v): return (v.abs()[..., None] >= cuts).sum(-1), v >= 0
bS, sS = cell(S); MEANS = torch.zeros(2, 4, W, device='cuda')
for sg in (0, 1):
    for bb in range(4):
        msk = (bS == bb) & (sS == bool(sg)); MEANS[sg, bb] = (S * msk).sum(0) / msk.sum(0).clamp_min(1)
ev = seqs[200:300]; stat = {}
def run(fn, name):
    tot_d, tot_n, losses = 0., 0., []
    def hk(mod, a):
        nonlocal tot_d, tot_n
        x = a[0]; xs = x[:, 8:]; v = xs.reshape(-1, W); nv = fn(v); x = x.clone(); x[:, 8:] = nv.reshape(xs.shape); tot_d += ((nv - v) ** 2).sum().item(); tot_n += (v ** 2).sum().item(); return (x,)
    hh = dp.register_forward_pre_hook(hk) if fn else None
    with torch.no_grad():
        for b in range(0, 100, 16):
            x = ev[b:b + 16].cuda(); lg = m(x).logits.float(); losses.append(torch.nn.functional.cross_entropy(lg[:, 7:-1].reshape(-1, lg.shape[-1]), x[:, 8:].reshape(-1)).item())
    if hh: hh.remove()
    stat[name] = (np.mean(losses), tot_d / max(tot_n, 1e-9)); print(name, 'loss %.4f' % stat[name][0], 'rel sq perturbation %.4f' % stat[name][1], flush=True)
run(None, 'clean')
print('-- perturbations restricted to positions >= 8 --')
def level(which):
    def f(v):
        b, sg = cell(v); q = MEANS[sg.long(), b, torch.arange(W, device='cuda')[None].expand_as(b)]; sel = torch.zeros_like(b, dtype=torch.bool)
        for w in which: sel |= b == w
        return torch.where(sel, q, v)
    return f
def shuffle(bandidx):
    def f(v):
        b, _ = cell(v); mask = b == bandidx
        key = torch.rand(v.shape, device='cuda', generator=G) + (~mask).float() * 2; idx = key.argsort(0); vals = torch.gather(v, 0, idx); cnt = mask.sum(0)
        pidx = ((~mask).float() * 2 + torch.arange(v.shape[0], device='cuda')[:, None].float() / v.shape[0]).argsort(0)
        take = torch.arange(v.shape[0], device='cuda')[:, None] < cnt[None]; nv = torch.where(take, vals, torch.gather(v, 0, pidx)); return torch.empty_like(v).scatter_(0, pidx, nv)
    return f
run(level((3,)), 'flatten TOP'); run(shuffle(3), 'shuffle TOP'); run(level((0, 1, 2, 3)), 'flatten ALL'); run(level((1,)), 'flatten WEAK'); run(shuffle(1), 'shuffle WEAK')

run(shuffle(0), 'shuffle LOW'); run(shuffle(2), 'shuffle MID')
