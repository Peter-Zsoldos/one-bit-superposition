# Foundation F1 from another angle: all layers at once, several fills, CE and KL, any text format / threshold
import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]
src = open(os.path.join(H, 'w21.py'), encoding='utf-8').read(); src = src[:src.index('def lesion(kind')]
exec(src)
# per-neuron weak-band mean (sign-blind) needs another pass
acc = [[] for _ in downs]
hk = [d.register_forward_pre_hook(lambda mod, a, i=i: acc[i].append(a[0][:, 8:].reshape(-1, a[0].shape[-1])[::8].half().cpu())) for i, d in enumerate(downs)]
with torch.no_grad():
    for r in range(0, 100, 10): m(seqs[r:r + 10].cuda())
for h in hk: h.remove()
for i in range(len(downs)):
    A = torch.cat(acc[i]).float().cuda(); acc[i] = None; w = A.abs() < st[i]['p90']; st[i]['wm'] = (A * w).sum(0) / w.sum(0).clamp_min(1)
del acc
EV = seqs[100:300] if os.environ.get('CORPUS') or os.environ.get('BIGEV') else seqs[100:220]
def run(fill):
    def mk(i):
        s = st[i]
        def hk(mod, a):
            x = a[0]; v = x[:, 8:].float(); weak = v.abs() < s['p90']
            if fill == 'sign': f = torch.where(v >= 0, s['mp'], s['mn'])
            elif fill == 'zero': f = torch.zeros_like(v)
            elif fill == 'wmean': f = s['wm'].expand_as(v)
            elif fill == 'signbit': f = torch.sign(v) * s['p90'] * 0.25      # magnitude-blind sign at a fixed small size
            nv = torch.where(weak, f, v); x = x.clone(); x[:, 8:] = nv.to(x.dtype); return (x,) + tuple(a[1:])
        return hk
    hs = [d.register_forward_pre_hook(mk(i)) for i, d in enumerate(downs)] if fill else []
    ce, kl = [], []
    with torch.no_grad():
        for b in range(0, EV.shape[0], 10):
            x = EV[b:b + 10].cuda(); lg = m(x).logits.float()[:, 8:-1]; lp = torch.log_softmax(lg, -1)
            ce.append(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 9:].reshape(-1)).item())
            if fill:
                c = CLEAN[b // 10].cuda().float(); kl.append((c.exp() * (c - lp)).sum(-1).mean().item()); del c
            else: CLEAN.append(lp.half().cpu())
    for h in hs: h.remove()
    KLB[fill] = kl
    return float(np.mean(ce)), (float(np.mean(kl)) if kl else 0.)
CLEAN = []; KLB = {}; c0, _ = run(None)
res = dict(model=NAME, fmt=os.environ.get('FMT', 'raw'), pct=os.environ.get('PCT', '.9'), clean_ce=c0)
for f in ('zero', 'wmean', 'signbit', 'sign'):
    ce, kl = run(f); res[f] = dict(dCE=ce - c0, KL=kl); print(f, res[f], flush=True)
res['recovery_KL_sign_vs_zero'] = 1 - res['sign']['KL'] / res['zero']['KL']; res['recovery_KL_wmean_vs_zero'] = 1 - res['wmean']['KL'] / res['zero']['KL']
rng = np.random.default_rng(0); Zb, Sb, Wb = map(np.array, (KLB['zero'], KLB['sign'], KLB['wmean'])); bs = []
for _ in range(2000):
    k = rng.integers(0, len(Zb), len(Zb)); bs.append((1 - Sb[k].sum() / Zb[k].sum(), 1 - Wb[k].sum() / Zb[k].sum()))
bs = np.array(bs); res['ci95_sign'] = np.percentile(bs[:, 0], [2.5, 97.5]).tolist(); res['ci95_wmean'] = np.percentile(bs[:, 1], [2.5, 97.5]).tolist(); res['KL_batches'] = KLB; res['n_eval_seqs'] = int(EV.shape[0])
print(json.dumps({k: v for k, v in res.items() if k != 'KL_batches'}, indent=1)); json.dump(res, open(os.path.join(H, f'w32_{TAG}.json'), 'w'), indent=1)
