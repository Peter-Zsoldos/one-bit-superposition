import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')]
exec(src)
gpt = hasattr(blocks[0], 'ln_2')
ups = [b.mlp.c_fc if gpt else b.mlp.dense_h_to_4h for b in blocks]
nL = len(blocks); CAL = seqs[0:100]; EV = seqs[100:220]
UQ = torch.unique(torch.cat([CAL.reshape(-1), seqs[0:220].reshape(-1)])); V = len(UQ) + 1
LUT = torch.full((max(int(seqs.max()), int(UQ.max())) + 1,), V - 1, dtype=torch.long); LUT[UQ] = torch.arange(len(UQ))
cmp = lambda t: LUT[t]
Z, X, A = {}, {}, {}
hz = [u.register_forward_hook(lambda mod, inp, out, i=i: (Z.__setitem__(i, out), X.__setitem__(i, inp[0]), None)[-1]) for i, u in enumerate(ups)]
# --- calibration: ridge (x -> a on weak entries), token / prev-token / position means of weak a
d = ups[0].weight.shape[1] if gpt else ups[0].weight.shape[0]
dm = X0 = None
XtX = [None] * nL; XtY = [None] * nL
tok_sum = [None] * nL; tok_cnt = torch.zeros(V); prv_sum = [None] * nL; prv_cnt = torch.zeros(V); pos_sum = [None] * nL
hk = [dn.register_forward_pre_hook(lambda mod, a, i=i: A.__setitem__(i, a[0])) for i, dn in enumerate(downs)]
with torch.no_grad():
    for r in range(0, CAL.shape[0], 10):
        x = CAL[r:r + 10].cuda(); m(x)
        t = cmp(x[:, 8:].reshape(-1).cpu()); p = cmp(x[:, 7:-1].reshape(-1).cpu())
        tok_cnt += torch.bincount(t, minlength=V).float(); prv_cnt += torch.bincount(p, minlength=V).float()
        for i in range(nL):
            a = A[i][:, 8:].float(); w = a.abs() < st[i]['p90']; aw = torch.where(w, a, torch.zeros_like(a))
            xi = X[i][:, 8:].float().reshape(-1, X[i].shape[-1]); xi = torch.cat([xi, torch.ones(xi.shape[0], 1, device=xi.device)], 1)
            Y = aw.reshape(-1, a.shape[-1])
            XtX[i] = xi.T @ xi + (XtX[i] if XtX[i] is not None else 0); XtY[i] = xi.T @ Y + (XtY[i] if XtY[i] is not None else 0)
            Yc = Y.cpu()
            tok_sum[i] = (tok_sum[i] if tok_sum[i] is not None else torch.zeros(V, Y.shape[1])).index_add_(0, t, Yc)
            prv_sum[i] = (prv_sum[i] if prv_sum[i] is not None else torch.zeros(V, Y.shape[1])).index_add_(0, p, Yc)
            ps = aw.sum(0).cpu(); pos_sum[i] = ps if pos_sum[i] is None else pos_sum[i] + ps
for h in hk: h.remove()
NM = {}; NC = {}
hk2 = [dn.register_forward_pre_hook(lambda mod, a, i=i: A.__setitem__(i, a[0])) for i, dn in enumerate(downs)]
with torch.no_grad():
    for r in range(0, CAL.shape[0], 10):
        m(CAL[r:r + 10].cuda())
        for i in range(nL):
            a = A[i][:, 8:].float().reshape(-1, A[i].shape[-1]); z = Z[i][:, 8:].float().reshape(-1, A[i].shape[-1]); w = a.abs() < st[i]['p90']
            for c in (-0.5, -1.0, -2.0):
                for nm, msk in (('n', w & (z > c)), ('d', w & (z <= c))):
                    k = (i, c, nm); NM[k] = NM.get(k, 0) + (a * msk).sum(0); NC[k] = NC.get(k, 0) + msk.sum(0).float()
for h in hk2: h.remove()
NEARM = {k: NM[k] / NC[k].clamp_min(1) for k in NM}
FRAC = {c: float(sum(NC[(i, c, 'n')].sum() for i in range(nL)) / sum((NC[(i, c, 'n')] + NC[(i, c, 'd')]).sum() for i in range(nL))) for c in (-0.5, -1.0, -2.0)}
Bm = []
for i in range(nL):
    lam = 1e-2 * XtX[i].diagonal().mean(); Bm.append(torch.linalg.solve(XtX[i] + lam * torch.eye(XtX[i].shape[0], device='cuda'), XtY[i]))
glob = [tok_sum[i].sum(0) / tok_cnt.sum() for i in range(nL)]
tokm = [torch.where((tok_cnt[:, None] > 0) & (torch.arange(V)[:, None] < V - 1), tok_sum[i] / tok_cnt.clamp_min(1)[:, None], glob[i]) for i in range(nL)]
prvm = [torch.where((prv_cnt[:, None] > 0) & (torch.arange(V)[:, None] < V - 1), prv_sum[i] / prv_cnt.clamp_min(1)[:, None], glob[i]) for i in range(nL)]
posm = [(pos_sum[i] / CAL.shape[0]).cuda() for i in range(nL)]
del tok_sum, prv_sum, XtX, XtY
CUR = {}
def mk(i, kind):
    s = st[i]
    def hk(mod, a):
        x = a[0]; v = x[:, 8:].float(); weak = v.abs() < s['p90']; z = Z[i][:, 8:].float(); S = torch.where(v >= 0, s['mp'], s['mn'])
        if kind == 'Z': f = torch.zeros_like(v)
        elif kind == 'S': f = S
        elif kind == 'LIN':
            xi = X[i][:, 8:].float(); f = (xi @ Bm[i][:-1] + Bm[i][-1])
        elif kind == 'GL': f = 0.5 * z
        elif kind == 'GQ': f = 0.5 * z + 0.3989 * z * z
        elif kind == 'TOK': f = tokm[i][CUR['t']].cuda().view_as(v)
        elif kind == 'PREV': f = prvm[i][CUR['p']].cuda().view_as(v)
        elif kind == 'POS': f = posm[i].expand_as(v)
        elif kind == 'NEAR': f = torch.where(z > -1, v, S)
        elif kind.startswith('NEAR_'): c = float(kind[5:]); f = torch.where(z > c, v, NEARM[(i, c, 'd')])
        elif kind.startswith('T3_'): c = float(kind[3:]); f = torch.where(z > c, NEARM[(i, c, 'n')], NEARM[(i, c, 'd')])
        elif kind == 'DIP': f = torch.where(z <= -1, v, S)
        nv = torch.where(weak, f, v); y = x.clone(); y[:, 8:] = nv.to(x.dtype); return (y,) + tuple(a[1:])
    return hk
def run(kind):
    hs = [dn.register_forward_pre_hook(mk(i, kind)) for i, dn in enumerate(downs)] if kind else []; ce = []
    with torch.no_grad():
        for r in range(0, EV.shape[0], 10):
            x = EV[r:r + 10].cuda(); CUR['t'] = cmp(x[:, 8:].reshape(-1).cpu()); CUR['p'] = cmp(x[:, 7:-1].reshape(-1).cpu())
            lg = m(x).logits.float()[:, 8:-1]; ce.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 9:].reshape(-1)).item())
    for h in hs: h.remove()
    return float(np.mean(ce))
c0 = run(None); res = dict(model=NAME, clean=c0)
KS = ['Z', 'S'] + [f'{p}_{c}' for c in (-0.5, -1.0, -2.0) for p in ('NEAR', 'T3')]
for k in KS: res[k] = run(k) - c0; print(k, round(res[k], 4), flush=True)
dz = res['Z']; res['recovery'] = {k: 1 - res[k] / dz for k in KS[1:]}; res['near_frac'] = FRAC
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(H, f'w34_{TAG}.json'), 'w'), indent=1)
