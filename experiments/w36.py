import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')]
exec(src)
nL = len(blocks); G, U, XI = {}, {}, {}
hg = []
for i, b in enumerate(blocks):
    hg.append(b.mlp.gate_proj.register_forward_hook(lambda mod, inp, out, i=i: (G.__setitem__(i, out), XI.__setitem__(i, inp[0]), None)[-1]))
    hg.append(b.mlp.up_proj.register_forward_hook(lambda mod, inp, out, i=i: (U.__setitem__(i, out), None)[-1]))
act = blocks[0].mlp.act_fn; CAL = seqs[0:100]; EV = seqs[100:220]
K = {}; HV = {}
def acc(k, v): K[k] = K.get(k, 0) + v
hk = [d.register_forward_pre_hook(lambda mod, a, i=i: (HV.__setitem__(i, a[0]), None)[-1]) for i, d in enumerate(downs)]
with torch.no_grad():
    for r in range(0, CAL.shape[0], 10):
        m(CAL[r:r + 10].cuda())
        for i in range(nL):
            h = HV[i][:, 8:].float(); g = G[i][:, 8:].float(); u = U[i][:, 8:].float(); w = h.abs() < st[i]['p90']; sg = act(g)
            acc(('cnt', i), w.float().sum((0, 1))); acc(('h', i), (h * w).sum((0, 1))); acc(('sg', i), (sg * w).sum((0, 1))); acc(('au', i), (u.abs() * w).sum((0, 1))); acc(('u', i), (u * w).sum((0, 1)))
            pos = w & (g >= 0); neg = w & (g < 0)
            acc(('sgp', i), (sg * pos).sum((0, 1))); acc(('np', i), pos.float().sum((0, 1))); acc(('sgn', i), (sg * neg).sum((0, 1))); acc(('nn', i), neg.float().sum((0, 1)))
            xi = XI[i][:, 8:].float().reshape(-1, XI[i].shape[-1]); xi = torch.cat([xi, torch.ones(xi.shape[0], 1, device='cuda')], 1)
            acc(('xtx', i), xi.T @ xi); acc(('xty', i), xi.T @ (h * w).reshape(-1, h.shape[-1]))
for h_ in hk: h_.remove()
P = {}
for i in range(nL):
    c = K[('cnt', i)].clamp_min(1); P[i] = dict(C=K[('h', i)] / c, kap=K[('sg', i)] / c, au=K[('au', i)] / c, um=K[('u', i)] / c,
        kp=K[('sgp', i)] / K[('np', i)].clamp_min(1), kn=K[('sgn', i)] / K[('nn', i)].clamp_min(1))
    A = K[('xtx', i)]; P[i]['B'] = torch.linalg.solve(A + 1e-2 * A.diagonal().mean() * torch.eye(A.shape[0], device='cuda'), K[('xty', i)])
    del K[('xtx', i)], K[('xty', i)]
def mk(i, kind):
    s = st[i]; p = P[i]
    def hk(mod, a):
        x = a[0]; v = x[:, 8:].float(); weak = v.abs() < s['p90']; g = G[i][:, 8:].float(); u = U[i][:, 8:].float()
        if kind == 'Z': f = torch.zeros_like(v)
        elif kind == 'C': f = p['C'].expand_as(v)
        elif kind == 'S': f = torch.where(v >= 0, s['mp'], s['mn'])
        elif kind == 'LEAK': f = p['kap'] * u
        elif kind == 'LEAK2': f = torch.where(g >= 0, p['kp'], p['kn']) * u
        elif kind == 'USIGN': f = p['kap'] * torch.sign(u) * p['au']
        elif kind == 'GATEX': f = act(g) * p['um']
        elif kind == 'LIN': f = XI[i][:, 8:].float() @ p['B'][:-1] + p['B'][-1]
        nv = torch.where(weak, f, v); y = x.clone(); y[:, 8:] = nv.to(x.dtype); return (y,) + tuple(a[1:])
    return hk
CLEAN = []
def run(kind):
    hs = [d.register_forward_pre_hook(mk(i, kind)) for i, d in enumerate(downs)] if kind else []; ce, kl = [], []
    with torch.no_grad():
        for r in range(0, EV.shape[0], 10):
            x = EV[r:r + 10].cuda(); lg = m(x).logits.float()[:, 8:-1]; lp = torch.log_softmax(lg, -1)
            ce.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 9:].reshape(-1)).item())
            if kind: c = CLEAN[r // 10].cuda().float(); kl.append((c.exp() * (c - lp)).sum(-1).mean().item()); del c
            else: CLEAN.append(lp.half().cpu())
    for h_ in hs: h_.remove()
    return float(np.mean(ce)), (float(np.mean(kl)) if kl else 0.)
c0, _ = run(None); res = dict(model=NAME, clean=c0)
for k in ('Z', 'C', 'S', 'LEAK', 'LEAK2', 'USIGN', 'GATEX', 'LIN'):
    ce, kl = run(k); res[k] = dict(dCE=ce - c0, KL=kl); print(k, res[k], flush=True)
res['rec'] = {k: 1 - res[k]['KL'] / res['Z']['KL'] for k in ('C', 'S', 'LEAK', 'LEAK2', 'USIGN', 'GATEX', 'LIN')}
print(json.dumps(res['rec'], indent=1)); json.dump(res, open(os.path.join(H, f'w36_{TAG}.json'), 'w'), indent=1)
