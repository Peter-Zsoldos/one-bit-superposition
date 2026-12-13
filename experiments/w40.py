import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')]
exec(src)
nL = len(downs); EV = seqs[100:160]; GATED = hasattr(blocks[0], 'mlp') and hasattr(blocks[0].mlp, 'gate_proj')
G = {}
if GATED:
    for i, b in enumerate(blocks): b.mlp.gate_proj.register_forward_hook(lambda mod, a, o, i=i: G.__setitem__(i, o))
def side(i, v): return (G[i][:, 8:].float() < 0) if GATED else (v < 0)
NM = [None] * nL; PM = [None] * nL; acc = [[] for _ in range(nL)]; acs = [[] for _ in range(nL)]
hk = [d.register_forward_pre_hook(lambda mod, a, i=i: (acc[i].append(a[0][:, 8:].reshape(-1, a[0].shape[-1])[::8].half().cpu()), acs[i].append(side(i, a[0][:, 8:].float()).reshape(-1, a[0].shape[-1])[::8].cpu()), None)[-1]) for i, d in enumerate(downs)]
with torch.no_grad():
    for r in range(0, 100, 10): m(seqs[r:r + 10].cuda())
for h_ in hk: h_.remove()
for i in range(nL):
    A = torch.cat(acc[i]).float().cuda(); Sd = torch.cat(acs[i]).cuda(); acc[i] = acs[i] = None; w = A.abs() < st[i]['p90']
    n = w & Sd; p = w & ~Sd
    NM[i] = (A * n).sum(0) / n.sum(0).clamp_min(1); PM[i] = (A * p).sum(0) / p.sum(0).clamp_min(1)
def mk(i, kind):
    s = st[i]
    def hk(mod, a):
        x = a[0]; v = x[:, 8:].float(); weak = v.abs() < s['p90']; neg = side(i, v) & weak; pos = ~side(i, v) & weak
        nv = v
        if kind == 'N0': nv = torch.where(neg, torch.zeros_like(v), nv)
        if kind in ('NC', 'NCPC'): nv = torch.where(neg, NM[i].expand_as(v), nv)
        if kind in ('PC', 'NCPC'): nv = torch.where(pos, PM[i].expand_as(v), nv)
        if kind == 'Z': nv = torch.where(weak, torch.zeros_like(v), v)
        if kind == 'S': nv = torch.where(weak, torch.where(v >= 0, s['mp'], s['mn']), v)
        y = x.clone(); y[:, 8:] = nv.to(x.dtype); return (y,) + tuple(a[1:])
    return hk
def kl(kind):
    out = []
    with torch.no_grad():
        for r in range(0, EV.shape[0], 10):
            x = EV[r:r + 10].cuda(); lp0 = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
            hs = [d.register_forward_pre_hook(mk(i, kind)) for i, d in enumerate(downs)]
            lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
            for h_ in hs: h_.remove()
            out.append((lp0.exp() * (lp0 - lp)).sum(-1).mean().item())
    return float(np.mean(out))
res = dict(model=NAME, gated=GATED, **{k: kl(k) for k in ('Z', 'S', 'N0', 'NC', 'PC', 'NCPC')})
res['rec_NC_vs_N0'] = 1 - res['NC'] / res['N0']; res['rec_S_vs_Z'] = 1 - res['S'] / res['Z']; res['rec_NCPC_vs_Z'] = 1 - res['NCPC'] / res['Z']
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, f'w40_{TAG}.json'), 'w'), indent=1)
