# LIN2: is each quiet neuron a fixed low-order function of its own pre-activations? + per-position damage concentration (theory 3)
import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')]
CPU = bool(os.environ.get('CPU'))
if CPU: src = src.replace('.cuda()', '')
exec(src)
dev = 'cpu' if CPU else 'cuda'; nL = len(downs); mlps = [b.mlp for b in blocks]
GATED = hasattr(mlps[0], 'gate_proj')
acc = [[] for _ in downs]
hk = [d.register_forward_pre_hook(lambda mod, a, i=i: acc[i].append(a[0][:, 8:].reshape(-1, a[0].shape[-1])[::8].half().cpu())) for i, d in enumerate(downs)]
with torch.no_grad():
    for r in range(0, 100, 10): m(seqs[r:r + 10].to(dev))
for h in hk: h.remove()
for i in range(nL):
    A_ = torch.cat(acc[i]).float().to(dev); acc[i] = None; w = A_.abs() < st[i]['p90']; st[i]['wm'] = (A_ * w).sum(0) / w.sum(0).clamp_min(1)
del acc
PRE = {}
def pre_mods(i):
    mm = mlps[i]
    if GATED: return [(mm.gate_proj, 'g'), (mm.up_proj, 'u')]
    return [(mm.c_fc if hasattr(mm, 'c_fc') else mm.dense_h_to_4h, 'z')]
phs = [mod.register_forward_hook(lambda mod, a, out, i=i, k=k: PRE.__setitem__((i, k), out)) for i in range(nL) for mod, k in pre_mods(i)]
def feats(i):
    if GATED:
        g, u = PRE[(i, 'g')][:, 8:].float(), PRE[(i, 'u')][:, 8:].float(); return torch.stack([torch.ones_like(u), u, g * u, g], -1)
    z = PRE[(i, 'z')][:, 8:].float(); return torch.stack([torch.ones_like(z), z, z * z], -1)
K = 4 if GATED else 3; G = [None] * nL; C = [None] * nL
def capt(i):
    def hk(mod, a):
        v = a[0][:, 8:].float(); q = (v.abs() < st[i]['p90']).double(); Fz = feats(i).double()
        Fq = Fz * q[..., None]; Gi = torch.einsum('btnk,btnl->nkl', Fq, Fz); Ci = torch.einsum('btnk,btn->nk', Fq, v.double())
        if G[i] is None: G[i], C[i] = Gi, Ci
        else: G[i] += Gi; C[i] += Ci
    return hk
cap = [d.register_forward_pre_hook(capt(i)) for i, d in enumerate(downs)]
with torch.no_grad():
    for r in range(0, 100, 5): m(seqs[r:r + 5].to(dev))
for h in cap: h.remove()
COEF = []
for i in range(nL):
    Gi = G[i] + 1e-6 * torch.eye(K, dtype=torch.float64, device=dev) * G[i].diagonal(dim1=1, dim2=2).mean(1)[:, None, None].clamp_min(1e-9)
    COEF.append(torch.linalg.solve(Gi, C[i][..., None])[..., 0].float()); G[i] = C[i] = None
EV = seqs[100:220]; R2 = {'poly': [0., 0.], 'bit': [0., 0.]}; POSKL = []
def run(fill):
    def mk(i):
        s = st[i]
        def hk(mod, a):
            x = a[0]; v = x[:, 8:].float(); weak = v.abs() < s['p90']
            if fill == 'R2':
                P = (feats(i) * COEF[i]).sum(-1); B = torch.where(v >= 0, s['mp'], s['mn']); mu = (v * weak).sum((0, 1)) / weak.sum((0, 1)).clamp_min(1)
                for k, Pk in (('poly', P), ('bit', B)): R2[k][0] += float((((v - Pk) ** 2) * weak).sum()); R2[k][1] += float((((v - mu) ** 2) * weak).sum())
                return None
            if fill == 'sign': f = torch.where(v >= 0, s['mp'], s['mn'])
            elif fill == 'wmean': f = s['wm'].expand_as(v)
            elif fill == 'poly': f = (feats(i) * COEF[i]).sum(-1)
            else: f = torch.zeros_like(v)
            nv = torch.where(weak, f, v); x = x.clone(); x[:, 8:] = nv.to(x.dtype); return (x,) + tuple(a[1:])
        return hk
    hs = [d.register_forward_pre_hook(mk(i)) for i, d in enumerate(downs)] if fill else []
    kl = []
    with torch.no_grad():
        for b in range(0, EV.shape[0], 10):
            x = EV[b:b + 10].to(dev); lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
            if fill is None: CLEAN.append(lp.half().cpu())
            elif fill != 'R2':
                c = CLEAN[b // 10].to(dev).float(); kt = (c.exp() * (c - lp)).sum(-1); kl.append(kt.mean().item())
                if fill == 'zero': POSKL.append(kt.cpu())
    for h in hs: h.remove()
    return kl
CLEAN = []; run(None); run('R2')
KL = {f: run(f) for f in ('zero', 'wmean', 'sign', 'poly')}
res = dict(model=NAME, gated=GATED, R2_quiet={k: 1 - v[0] / max(v[1], 1e-12) for k, v in R2.items()}, KL={f: float(np.mean(v)) for f, v in KL.items()})
for f in ('wmean', 'sign', 'poly'): res[f'repair_{f}'] = float(1 - np.sum(KL[f]) / np.sum(KL['zero']))
P = torch.cat(POSKL); flat = P.reshape(-1); srt = flat.sort(descending=True).values
res['sink_top1pct_share'] = float(srt[:max(1, len(srt) // 100)].sum() / srt.sum()); res['sink_first4_share'] = float(P[:, :4].sum() / P.sum())
toks = EV[:, 9:]; punct = torch.tensor([any(c in tok.decode([int(t)]) for c in '.,;:!?\n"()') for t in toks.reshape(-1)]).view(toks.shape)
res['sink_punct_share'] = float(P[punct].sum() / P.sum()); res['punct_frac'] = float(punct.float().mean())
for h in phs: h.remove()
print(json.dumps(res), flush=True); json.dump(res, open(os.path.join(H, f'lin2_{TAG}.json'), 'w'), indent=1)
