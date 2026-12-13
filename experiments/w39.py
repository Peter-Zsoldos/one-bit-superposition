import os, sys, json, numpy as np, torch
from scipy.stats import spearmanr
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]
src = open(os.path.join(H, 'w38.py'), encoding='utf-8').read(); src = src[:src.index("res = dict(model=NAME")]
exec(src)
LI = [None] * nL; acc = [[] for _ in range(nL)]
hk = [d.register_forward_pre_hook(lambda mod, a, i=i: (acc[i].append(a[0][:, 8:].reshape(-1, a[0].shape[-1])[::8].half().cpu()), None)[-1]) for i, d in enumerate(downs)]
with torch.no_grad():
    for r in range(0, 100, 10): m(seqs[r:r + 10].cuda())
for h_ in hk: h_.remove()
sp, ov = [], []
for i in range(nL):
    A = torch.cat(acc[i]).float().cuda(); acc[i] = None; L = A.abs() >= st[i]['p90']
    LI[i] = ((A.abs() * L).sum(0) / A.shape[0] * (1 if NONORM else Wd[i].norm(dim=0))).detach()
    a, b = IMP[i].detach().float().cpu().numpy(), LI[i].detach().float().cpu().numpy(); sp.append(float(spearmanr(a, b).correlation))
    k = max(1, int(.1 * len(a))); ov.append(len(set(np.argsort(-a)[:k]) & set(np.argsort(-b)[:k])) / k)
IMP_Q = IMP
res = dict(model=NAME, spearman=sp, top10_overlap=ov, median_spearman=float(np.median(sp)), mean_overlap=float(np.mean(ov)))
print('spearman median', res['median_spearman'], 'overlap mean', res['mean_overlap'], flush=True)
res['base'] = kl('BASE'); res['const'] = kl('CONST')
for f in (.1, .25):
    res[f'keeptop_{f}'] = kl('KEEPTOP', f)
    IMP = LI; res[f'keeploud_{f}'] = kl('KEEPTOP', f); IMP = IMP_Q
    res[f'keep_{f}'] = kl('KEEP', f)
gain = res['const'] - res['base']
for f in (.1, .25):
    for k in ('keeptop', 'keeploud', 'keep'): res[f'rec_{k}_{f}'] = (res['const'] - res[f'{k}_{f}']) / gain
print(json.dumps({k: v for k, v in res.items() if k.startswith('rec_')}, indent=1)); json.dump(res, open(os.path.join(H, f'w39_{TAG}.json'), 'w'), indent=1)
