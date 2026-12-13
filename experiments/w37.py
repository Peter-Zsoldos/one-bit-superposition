import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]
src = open(os.path.join(H, 'w36.py'), encoding='utf-8').read(); src = src[:src.index('def mk(i, kind)')]
exec(src)
# kappa over weak&closed only
KC = {}
hk = [d.register_forward_pre_hook(lambda mod, a, i=i: (HV.__setitem__(i, a[0]), None)[-1]) for i, d in enumerate(downs)]
ANAT = dict(closed_frac=[], closed_energy=[], sign_agree=[])
with torch.no_grad():
    for r in range(0, CAL.shape[0], 10):
        m(CAL[r:r + 10].cuda())
        for i in range(nL):
            h = HV[i][:, 8:].float(); g = G[i][:, 8:].float(); u = U[i][:, 8:].float(); w = h.abs() < st[i]['p90']; cl = w & (g < 0)
            KC[('s', i)] = KC.get(('s', i), 0) + (act(g) * cl).sum((0, 1)); KC[('n', i)] = KC.get(('n', i), 0) + cl.float().sum((0, 1))
            if r == 0:
                ANAT['closed_frac'].append(float(cl.float().sum() / w.float().sum())); ANAT['closed_energy'].append(float(((h * cl) ** 2).sum() / ((h * w) ** 2).sum()))
                ANAT['sign_agree'].append(float(((torch.sign(h) == -torch.sign(u)) & cl).float().sum() / cl.float().sum()))
for h_ in hk: h_.remove()
kc = {i: KC[('s', i)] / KC[('n', i)].clamp_min(1) for i in range(nL)}
def mk(i, kind):
    s = st[i]
    def hk(mod, a):
        x = a[0]; v = x[:, 8:].float(); weak = v.abs() < s['p90']; g = G[i][:, 8:].float(); u = U[i][:, 8:].float()
        cl = weak & (g < 0); op = weak & (g >= 0); S = torch.where(v >= 0, s['mp'], s['mn'])
        if kind == 'ZC': nv = torch.where(cl, torch.zeros_like(v), v)
        elif kind == 'ZO': nv = torch.where(op, torch.zeros_like(v), v)
        elif kind == 'ZW': nv = torch.where(weak, torch.zeros_like(v), v)
        elif kind == 'SC': nv = torch.where(cl, S, v)
        elif kind == 'LC': nv = torch.where(cl, kc[i] * u, v)
        y = x.clone(); y[:, 8:] = nv.to(x.dtype); return (y,) + tuple(a[1:])
    return hk
def run(kind, rows):
    out = []
    with torch.no_grad():
        for r in range(0, rows.shape[0], 10):
            x = rows[r:r + 10].cuda(); lp0 = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
            hs = [d.register_forward_pre_hook(mk(i, kind)) for i, d in enumerate(downs)]
            lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
            for h_ in hs: h_.remove()
            out.append((lp0.exp() * (lp0 - lp)).sum(-1).mean().item())
    return float(np.mean(out))
RG = torch.Generator().manual_seed(3)
SETS = dict(wiki=EV, randtok=torch.randint(0, min(tok.vocab_size, 50000), EV.shape, generator=RG), shuffled=torch.stack([r[torch.randperm(len(r), generator=RG)] for r in EV]))
res = dict(model=NAME, anatomy={k: float(np.mean(v)) for k, v in ANAT.items()})
print('anatomy', res['anatomy'], flush=True)
for sn, rows in SETS.items():
    res[sn] = {k: run(k, rows[:60]) for k in ('ZW', 'ZC', 'ZO', 'SC', 'LC')}; print(sn, res[sn], flush=True)
json.dump(res, open(os.path.join(H, f'w37_{TAG}.json'), 'w'), indent=1)
