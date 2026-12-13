# LIN1: is the quiet band an affine bypass A x + b?  (all layers at once; same calibration/eval split as w32)
import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')]
CPU = bool(os.environ.get('CPU'))
if CPU: src = src.replace('.cuda()', '')
exec(src)
mlps = [b.mlp for b in blocks]; nL = len(downs); dev = 'cpu' if CPU else 'cuda'
acc = [[] for _ in downs]
hk = [d.register_forward_pre_hook(lambda mod, a, i=i: acc[i].append(a[0][:, 8:].reshape(-1, a[0].shape[-1])[::8].half().cpu())) for i, d in enumerate(downs)]
with torch.no_grad():
    for r in range(0, 100, 10): m(seqs[r:r + 10].to(dev))
for h in hk: h.remove()
for i in range(nL):
    A_ = torch.cat(acc[i]).float().to(dev); acc[i] = None; w = A_.abs() < st[i]['p90']; st[i]['wm'] = (A_ * w).sum(0) / w.sum(0).clamp_min(1)
del acc
def qwrite(i, hq):   # down projection of the quiet part, without the down bias
    d = downs[i]; z = torch.zeros(1, hq.shape[-1], device=dev, dtype=hq.dtype)
    return (d.forward(hq) - d.forward(z)).float()
# 1) fit A, b per layer by ridge on calibration rows 0-99
XIN = {}; CUR = {}
pre = [mm.register_forward_pre_hook(lambda mod, a, i=i: XIN.__setitem__(i, a[0])) for i, mm in enumerate(mlps)]
def capt(i):
    def hk(mod, a):
        h = a[0][:, 8:]; v = h.float(); weak = v.abs() < st[i]['p90']; x = XIN[i][:, 8:].float()
        X1 = torch.cat([x.reshape(-1, x.shape[-1]), torch.ones(x.shape[0] * x.shape[1], 1, device=dev)], 1).double()
        Q = qwrite(i, (v * weak).to(h.dtype)).reshape(-1, X1.shape[1] - 1).double()
        if i not in CUR: CUR[i] = [torch.zeros(X1.shape[1], X1.shape[1], device=dev, dtype=torch.float64), torch.zeros(X1.shape[1], Q.shape[1], device=dev, dtype=torch.float64)]
        CUR[i][0] += X1.T @ X1; CUR[i][1] += X1.T @ Q
    return hk
cap = [d.register_forward_pre_hook(capt(i)) for i, d in enumerate(downs)]
with torch.no_grad():
    for r in range(0, 100, 5): m(seqs[r:r + 5].to(dev))
for h in cap: h.remove()
AB = []
for i in range(nL):
    G, C = CUR[i]; lam = 1e-3 * torch.trace(G) / G.shape[0]
    AB.append(torch.linalg.solve(G + lam * torch.eye(G.shape[0], device=dev, dtype=torch.float64), C).float()); CUR[i] = None
del CUR; torch.cuda.empty_cache()
EV = seqs[100:220]; R2 = {k: [np.zeros(nL), np.zeros(nL)] for k in ('affine', 'bit', 'mean')}
def run(fill):
    MOD = {}
    def mk(i):
        s = st[i]
        def hk(mod, a):
            x = a[0]; v = x[:, 8:].float(); weak = v.abs() < s['p90']
            if fill == 'R2':
                xin = XIN[i][:, 8:].float(); X1 = torch.cat([xin, torch.ones(*xin.shape[:2], 1, device=dev)], -1)
                Qt = qwrite(i, (v * weak).to(x.dtype)); mu = Qt.reshape(-1, Qt.shape[-1]).mean(0)
                preds = dict(affine=X1 @ AB[i], bit=qwrite(i, (torch.where(v >= 0, s['mp'], s['mn']) * weak).to(x.dtype)), mean=qwrite(i, (s['wm'].expand_as(v) * weak).to(x.dtype)))
                for k, P in preds.items(): R2[k][0][i] += float(((Qt - P) ** 2).sum()); R2[k][1][i] += float(((Qt - mu) ** 2).sum())
                return None
            if fill == 'sign': f = torch.where(v >= 0, s['mp'], s['mn'])
            elif fill == 'wmean': f = s['wm'].expand_as(v)
            else: f = torch.zeros_like(v)
            nv = torch.where(weak, f, v); x = x.clone(); x[:, 8:] = nv.to(x.dtype); return (x,) + tuple(a[1:])
        return hk
    def post(i):
        def hk(mod, a, out):
            xin = XIN[i][:, 8:].float(); X1 = torch.cat([xin, torch.ones(*xin.shape[:2], 1, device=dev)], -1)
            out = out.clone(); out[:, 8:] = (out[:, 8:].float() + X1 @ AB[i]).to(out.dtype); return out
        return hk
    hs = [d.register_forward_pre_hook(mk(i)) for i, d in enumerate(downs)] if fill else []
    if fill == 'affine': hs += [d.register_forward_hook(post(i)) for i, d in enumerate(downs)]
    kl = []
    with torch.no_grad():
        for b in range(0, EV.shape[0], 10):
            x = EV[b:b + 10].to(dev); lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
            if fill in (None, 'R2'):
                if fill is None: CLEAN.append(lp.half().cpu())
            else:
                c = CLEAN[b // 10].to(dev).float(); kl.append((c.exp() * (c - lp)).sum(-1).mean().item()); del c
    for h in hs: h.remove()
    return kl
CLEAN = []; run(None); run('R2')
res = dict(model=NAME, R2={k: float(np.mean(1 - v[0] / np.maximum(v[1], 1e-12))) for k, v in R2.items()},
           R2_layers={k: (1 - v[0] / np.maximum(v[1], 1e-12)).round(3).tolist() for k, v in R2.items()})
KL = {f: run(f) for f in ('zero', 'wmean', 'sign', 'affine')}
for f in ('wmean', 'sign', 'affine'): res[f'repair_{f}'] = float(1 - np.sum(KL[f]) / np.sum(KL['zero']))
res['KL'] = {f: float(np.mean(v)) for f, v in KL.items()}; rng = np.random.default_rng(0); Z = np.array(KL['zero']); bs = []
for _ in range(2000):
    k = rng.integers(0, len(Z), len(Z)); bs.append(np.sum(np.array(KL['affine'])[k]) / Z[k].sum() - np.sum(np.array(KL['sign'])[k]) / Z[k].sum())
res['ci95_bit_minus_affine_repair'] = np.percentile(bs, [2.5, 97.5]).tolist()
print(json.dumps({k: v for k, v in res.items() if k != 'R2_layers'}), flush=True); json.dump(res, open(os.path.join(H, f'lin1_{TAG}.json'), 'w'), indent=1)
