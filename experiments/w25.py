import os, sys, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); NAME = sys.argv[1]; TAG0 = NAME.split('/')[-1]
src = open(os.path.join(H, 'w24.py'), encoding='utf-8').read(); src = src[:src.index('base = losses(); D = {}')]
TAG = TAG0; exec(src)
base = losses(); dbg = losses('bg', Q) - base; dhd = losses('hd', Q) - base
# clean-model properties
with torch.no_grad():
    ENT, RK = [], []
    for b in range(0, EV.shape[0], 10):
        x = EV[b:b + 10].cuda(); lp = torch.log_softmax(m(x).logits.float()[:, 8:-1], -1); y_ = x[:, 9:]
        ENT.append((-(lp.exp() * lp).sum(-1)).reshape(-1).cpu()); RK.append(((lp > lp.gather(-1, y_[..., None])).sum(-1) + 1).reshape(-1).cpu())
ENT = torch.cat(ENT).numpy(); RK = np.log(torch.cat(RK).numpy())
freq = torch.bincount(torch.tensor(ids), minlength=max(ids) + 1).float(); T = EV[:, 9:]; Pv = EV[:, 8:-1]
lf = torch.log1p(freq[T.reshape(-1)]).numpy(); pos = np.tile(np.arange(9, 128), EV.shape[0])
nl = tok.encode('\n')[0]; rep, cop, dist = [], [], []
for r in range(EV.shape[0]):
    row = EV[r].tolist(); last = 0
    for j in range(9, 128):
        if row[j - 1] == nl: last = j - 1
        rep.append(float(row[j] in row[:j])); cop.append(float(any(row[k] == row[j - 1] and row[k + 1] == row[j] for k in range(j - 1))))
        dist.append(j - last)
X = np.stack([RK, ENT, lf, pos, np.array(dist), np.array(rep), np.array(cop)], 1); names = ['log_target_rank', 'entropy', 'log_freq', 'position', 'dist_newline', 'repeated', 'copyable']
diff = dbg - dhd; q = np.quantile(diff, [.05, .95]); Qi = np.where(diff >= q[1])[0]; Li = np.where(diff <= q[0])[0]
res = {'QUIET_mean': dict(zip(names, X[Qi].mean(0).round(3).tolist())), 'LOUD_mean': dict(zip(names, X[Li].mean(0).round(3).tolist())), 'ALL_mean': dict(zip(names, X.mean(0).round(3).tolist()))}
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
Z = StandardScaler().fit_transform(np.concatenate([X[Qi], X[Li]])); yv = np.r_[np.ones(len(Qi)), np.zeros(len(Li))]
res['AUROC_cv'] = float(cross_val_score(LogisticRegression(max_iter=2000), Z, yv, cv=5, scoring='roc_auc').mean())
lr = LogisticRegression(max_iter=2000).fit(Z, yv); res['coef'] = dict(zip(names, lr.coef_[0].round(3).tolist()))
def ctx(i):
    r, j = divmod(int(i), 119); j += 9; return tok.decode(EV[r, max(0, j - 12):j].tolist()).replace('\n', ' ')[-60:] + ' [' + tok.decode([int(EV[r, j])]) + ']'
res['QUIET_examples'] = [ctx(i) for i in Qi[np.argsort(-diff[Qi])][:40]]; res['LOUD_examples'] = [ctx(i) for i in Li[np.argsort(diff[Li])][:40]]
print(json.dumps({k: v for k, v in res.items() if 'examples' not in k}, indent=1)); print('QUIET:', res['QUIET_examples'][:15]); print('LOUD:', res['LOUD_examples'][:15])
json.dump(res, open(os.path.join(H, f'w25_{TAG}.json'), 'w'), indent=1)
