import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]
src = open(os.path.join(H, 'w37.py'), encoding='utf-8').read(); src = src[:src.index("RG = torch.Generator()")]
exec(src)
Wd2 = [d.weight.float() for d in downs]   # d_model x d_ff
TOP = []
for i in range(nL):
    imp = (st[i]['mp'] - st[i]['mn']).abs() * Wd2[i].norm(dim=0); k = int(.1 * imp.shape[0]); msk = torch.zeros_like(imp, dtype=torch.bool); msk[imp.topk(k).indices] = True; TOP.append(msk)
cf_all, cf_top, en_top = [], [], []
with torch.no_grad():
    pass  # HV and G both hold the last calibration batch from w37
    for i in range(nL):
        h = HV[i][:, 8:].float(); g = G[i][:, 8:].float(); w = h.abs() < st[i]['p90']; cl = w & (g < 0); t = TOP[i]
        cf_all.append(float(cl.sum() / w.sum())); cf_top.append(float((cl & t).sum() / (w & t).sum())); en_top.append(float(((h * (cl & t)) ** 2).sum() / ((h * (w & t)) ** 2).sum()))
res = dict(model=NAME, closed_frac_all=float(np.mean(cf_all)), closed_frac_top=float(np.mean(cf_top)), closed_energy_top=float(np.mean(en_top)), per_layer_top=cf_top)
def mk2(i, kind):
    s = st[i]
    def hk(mod, a):
        x = a[0]; v = x[:, 8:].float(); weak = (v.abs() < s['p90']) & TOP[i]; g = G[i][:, 8:].float()
        msk = weak & (g < 0) if kind == 'ZCt' else (weak & (g >= 0) if kind == 'ZOt' else weak)
        y = x.clone(); y[:, 8:] = torch.where(msk, torch.zeros_like(v), v).to(x.dtype); return (y,) + tuple(a[1:])
    return hk
def run2(kind):
    out = []
    with torch.no_grad():
        for r in range(0, 60, 10):
            x = EV[r:r + 10].cuda(); lp0 = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
            hs = [d.register_forward_pre_hook(mk2(i, kind)) for i, d in enumerate(downs)]
            lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1)
            for h_ in hs: h_.remove()
            out.append((lp0.exp() * (lp0 - lp)).sum(-1).mean().item())
    return float(np.mean(out))
for k in ('ZWt', 'ZCt', 'ZOt'): res[k] = run2(k)
print(json.dumps({k: v for k, v in res.items() if k != 'per_layer_top'}, indent=1)); json.dump(res, open(os.path.join(H, f'w44_{TAG}.json'), 'w'), indent=1)
