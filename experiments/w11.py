import os, sys, json, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore'); os.environ['HF_HUB_OFFLINE'] = '1'
from transformers import AutoModelForCausalLM, AutoTokenizer
NAME = sys.argv[1]; TAG = NAME.split('/')[-1]; H = os.path.dirname(os.path.abspath(__file__)); G = torch.Generator(device='cuda').manual_seed(0)
tok = AutoTokenizer.from_pretrained(NAME); m = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.bfloat16 if 'qwen' in NAME.lower() else torch.float32).cuda().eval()
f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00001-of-00002.parquet')))[0]
ids = tok('\n'.join(t for t in pd.read_parquet(f)['text'].tolist()[:30000] if t.strip())[:1_500_000])['input_ids']; seqs = torch.tensor(ids[:300 * 128]).view(300, 128)
nl = m.config.num_hidden_layers; LAYERS = sorted(set([nl // 6, nl // 2, (5 * nl) // 6])); BS = 8
def downproj(L):
    for p in ('transformer.h.{L}.mlp.c_proj', 'model.layers.{L}.mlp.down_proj', 'gpt_neox.layers.{L}.mlp.dense_4h_to_h'):
        try: return m.get_submodule(p.format(L=L))
        except AttributeError: pass
out = {}
for L in LAYERS:
    dp = downproj(L); W = dp.in_features if hasattr(dp, 'in_features') else dp.weight.shape[0]; cap = {}
    h = dp.register_forward_pre_hook(lambda mod, a: cap.__setitem__('a', a[0].detach())); S = []
    with torch.no_grad():
        for b in range(0, 200, BS): m(seqs[b:b + BS].cuda()); a = cap['a'][:, 8:].reshape(-1, W).float(); S.append(a[torch.randperm(a.shape[0], device='cuda', generator=G)[:256]])
    h.remove(); S = torch.cat(S); p75 = torch.quantile(S.abs(), .75, 0)
    weakS = S.abs() < p75
    mpos = torch.where(weakS & (S >= 0), S, torch.nan).nanmean(0).nan_to_num(0); mneg = torch.where(weakS & (S < 0), S, torch.nan).nanmean(0).nan_to_num(0)
    cw = torch.where(weakS, S, torch.zeros_like(S)).sum(0) / weakS.sum(0).clamp_min(1)    # unconditional weak mean
    def apply(fn):
        def hk(mod, a):
            x = a[0]; xs = x[:, 8:]; v = xs.reshape(-1, W).float(); weak = v.abs() < p75; nv = torch.where(weak, fn(v, weak), v)
            x = x.clone(); x[:, 8:] = nv.reshape(xs.shape).to(x.dtype); return (x,) + tuple(a[1:])
        return hk
    def evaluate(fn):
        hh = dp.register_forward_pre_hook(apply(fn)) if fn else None; Ls = []
        with torch.no_grad():
            for b in range(200, 300, BS):
                x = seqs[b:b + BS].cuda(); lg = m(x).logits.float()[:, 8:-1]
                Ls.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 9:].reshape(-1), reduction='none').cpu())
        if hh: hh.remove()
        return torch.cat(Ls)
    base = evaluate(None); r = {}
    def signmean(pos): return torch.where(pos, mpos.expand_as(pos), mneg.expand_as(pos))
    conds = {'MEAN': lambda v, w: signmean(v >= 0), 'CONST': lambda v, w: cw.expand_as(v), 'ZERO': lambda v, w: torch.zeros_like(v)}
    for p in (.1, .3, .5):
        conds[f'FLIP{p}'] = (lambda p: lambda v, w: signmean((v >= 0) ^ (torch.rand(v.shape, device='cuda', generator=G) < p)))(p)
    for q in (0., .25, .5, .75, 1.):
        conds[f'SUB{q}'] = (lambda q: (lambda keep: lambda v, w: torch.where(keep[None], signmean(v >= 0), cw.expand_as(v)))(torch.rand(W, device='cuda', generator=G) < q))(q)
    conds['TRANSPLANT'] = lambda v, w: signmean((v >= 0)[torch.randperm(v.shape[0], device='cuda', generator=G)])
    for cn, fn in conds.items():
        d = (evaluate(fn) - base).numpy(); r[cn] = float(d.mean())
    out[f'L{L}'] = r; print(TAG, 'L', L, json.dumps({k: round(v, 4) for k, v in r.items()}), flush=True)
    json.dump(out, open(os.path.join(H, f'w11_{TAG}.json'), 'w'), indent=1)
