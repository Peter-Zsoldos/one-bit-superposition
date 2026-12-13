import os, sys, json, numpy as np, torch
from sae_lens import SAE
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], 'gpt2']
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')]
exec(src)
torch.set_grad_enabled(False); torch.manual_seed(0); L, R = 6, 8; EV = seqs[100:130].cuda()
sae = SAE.from_pretrained('gpt2-small-resid-post-v5-32k', f'blocks.{R}.hook_resid_post'); sae = (sae[0] if isinstance(sae, tuple) else sae).cuda().eval()
s = st[L]; S = {}; FORCE = {'n': None, 'v': None}
def pre(mod, a):
    h = a[0]; S['h'] = h[:, 8:].detach()
    if FORCE['n'] is None: return None
    n = FORCE['n']; hn = h[..., n]; wk = hn.abs() < s['p90'][n]; h = h.clone(); h[..., n] = torch.where(wk, FORCE['v'], hn); return (h,) + tuple(a[1:])
def post(mod, a, o): S['r'] = (o[0] if isinstance(o, tuple) else o)[:, 8:].detach()
h1 = downs[L].register_forward_pre_hook(pre); h2 = blocks[R].register_forward_hook(post)
m(EV); Hh = S['h'].reshape(-1, 3072).float(); Acl = sae.encode(S['r'].reshape(-1, 768).float())
weak = Hh.abs() < s['p90']; bit = Hh > 0; frac = (bit & weak).sum(0).float() / weak.sum(0).clamp_min(1)
cand = torch.where((frac > .2) & (frac < .8) & (weak.sum(0) > 500))[0]; cand = cand[torch.randperm(len(cand))[:300]]
C, O, Dp = [], [], []
Wenc = sae.W_enc.float()
for n in cand.tolist():
    w = weak[:, n]; bp = w & bit[:, n]; bn = w & ~bit[:, n]
    O.append(Acl[bp].mean(0) - Acl[bn].mean(0))
    outs = []
    for v in (s['mp'][n], s['mn'][n]):
        FORCE['n'], FORCE['v'] = n, v; m(EV); outs.append(sae.encode(S['r'].reshape(-1, 768).float())[w].mean(0))
    FORCE['n'] = None; C.append(outs[0] - outs[1])
    Dp.append(torch.relu(((s['mp'][n] - s['mn'][n]) * downs[L].weight[n].float()) @ Wenc))    # crude direct-path proxy
C, O, Dp = torch.stack(C), torch.stack(O), torch.stack(Dp)
def cos(a, b): return torch.nn.functional.cosine_similarity(a, b, dim=1)
real = cos(C, O); null = cos(C, O[torch.randperm(len(O))]); dpc = cos(C, Dp)
res = dict(n_neurons=len(cand), cos_causal_vs_assoc_median=float(real.median()), null_median=float(null.median()), cos_causal_vs_directpath_median=float(dpc.median()),
           frac_neurons_cos_gt_03=float((real > .3).float().mean()), effect_norm_median=float(C.norm(dim=1).median()), assoc_norm_median=float(O.norm(dim=1).median()))
res['supported'] = bool(res['cos_causal_vs_assoc_median'] >= .3 and res['cos_causal_vs_assoc_median'] - res['null_median'] >= .2)
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, 'f1_gpt2.json'), 'w'), indent=1)
torch.save(dict(C=C.cpu(), O=O.cpu(), cand=cand.cpu()), os.path.join(H, 'f1_gpt2.pt'))
